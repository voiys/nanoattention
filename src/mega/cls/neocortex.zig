//! Stage 2: Native Metal Neocortex Fast Weights & Residual-Direct Online-TTT.
//!
//! Implements:
//!   - Hybrid GQA + Gated DeltaNet target discovery (7 verified projections, deepest-first)
//!   - FP32 / non-Q4 MoE router verification (`verifyFp32Routers`)
//!   - Certified O(1) rank planning (`planRank` via `plan.neoBudgetBytes` & `plan.loraPackedBytes`)
//!   - Exact O(r^2 (d_in + d_out)) Gram-trace Frobenius trust-region clamp (`clampFrobeniusCpu`)
//!   - Synaptic habituation (`shingleNovelty`, low-loss skip, length-invariant LR schedule)
//!   - Deterministic symmetric INT8 pack/unpack into `cartridge.PackedNeocortexBlob`
//!   - O(1) zero-alloc GPU forward adapter table (`ClsLoraBinding`)
//!   - Native Metal Stage-2 Online-TTT trainer (`OnlineTttTrainer`) over last-K residual writers
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const cartridge = @import("cartridge.zig");
const ir = @import("../ir.zig");
const gpu = @import("../gpu.zig");
const weights = @import("weights");
const metal = weights.metal;

/// Binary header size per packed target inside `PackedNeocortexBlob.payload`:
/// `op_idx (u32), d_in (u32), d_out (u32), rank (u32), scale_a (f32), scale_b (f32)`.
pub const target_header_bytes: usize = 24;

/// 7 verified hybrid GQA + Gated DeltaNet LoRA target leaf names.
pub const cls_lora_targets = [_][]const u8{
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
};

const max_seen_shingles: usize = 65536;
const shingle_len: usize = 8;

pub const TargetSpec = struct {
    step_idx: u32,
    op_idx: u32,
    weight_id: ir.WeightId,
    x_state: ir.StateId,
    x_off: u32,
    y_state: ir.StateId,
    y_off: u32,
    d_in: u32,
    d_out: u32,
    is_residual_direct: bool,
    post_norm_op: ?u32 = null,
    post_norm_weight: ?ir.WeightId = null,
    post_norm_eps: f32 = 1e-5,
    post_norm_add_one: bool = false,
};

pub const TargetWeights = struct {
    op_idx: u32,
    d_in: u32,
    d_out: u32,
    rank: u32,
    a_f32: []const f32,
    b_f32: []const f32,
};

pub const UnpackedTarget = struct {
    op_idx: u32,
    d_in: u32,
    d_out: u32,
    rank: u32,
    scale_a: f32,
    scale_b: f32,
    a_f32: []f32,
    b_f32: []f32,

    pub fn deinit(self: *UnpackedTarget, a: std.mem.Allocator) void {
        if (self.a_f32.len > 0) a.free(self.a_f32);
        if (self.b_f32.len > 0) a.free(self.b_f32);
        self.a_f32 = &.{};
        self.b_f32 = &.{};
    }
};

pub fn freeUnpackedTargets(a: std.mem.Allocator, targets: []UnpackedTarget) void {
    for (targets) |*t| t.deinit(a);
    if (targets.len > 0) a.free(targets);
}

/// Extract leaf projection name from an IR weight name (strips trailing `.weight`).
pub fn weightLeafName(weight_name: []const u8) []const u8 {
    var base = weight_name;
    if (std.mem.endsWith(u8, base, ".weight")) {
        base = base[0 .. base.len - ".weight".len];
    }
    if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| {
        return base[dot + 1 ..];
    }
    return base;
}

fn isClsLoraLeaf(leaf: []const u8) bool {
    for (cls_lora_targets) |allowed| {
        if (std.mem.eql(u8, leaf, allowed)) return true;
    }
    return false;
}

fn isResidualDirectLeaf(leaf: []const u8) bool {
    return std.mem.eql(u8, leaf, "o_proj") or std.mem.eql(u8, leaf, "out_proj");
}

fn isRouterLeaf(leaf: []const u8) bool {
    return std.mem.eql(u8, leaf, "gate") or std.mem.eql(u8, leaf, "router");
}

const PostNormInfo = struct {
    op_idx: u32,
    weight: ?ir.WeightId,
    eps: f32,
    add_one: bool,
};

fn viewsEqual(a: ir.View, b: ir.View) bool {
    return a.state == b.state and a.col == b.col and a.width == b.width;
}

fn viewsOverlap(a: ir.View, b: ir.View) bool {
    return a.state == b.state and a.col < b.col + b.width and b.col < a.col + a.width;
}

fn isResidualAddConsumer(op: ir.Op, v: ir.View) bool {
    return switch (op) {
        .binary => |b| b.kind == .add and (viewsOverlap(b.a, v) or viewsOverlap(b.b, v)),
        .hyper_combine => |h| viewsOverlap(h.branch, v),
        .hc_write => |h| viewsOverlap(h.bo, v),
        else => false,
    };
}

fn opReadsView(op: ir.Op, v: ir.View) bool {
    return switch (op) {
        .embed => |e| viewsOverlap(e.tokens, v),
        .rmsnorm => |n| viewsOverlap(n.x, v),
        .linear => |l| viewsOverlap(l.x, v),
        .binary => |b| viewsOverlap(b.a, v) or viewsOverlap(b.b, v),
        .concat => |c| viewsOverlap(c.a, v) or viewsOverlap(c.b, v),
        .activate => |a| viewsOverlap(a.x, v),
        .row_transform => |t| viewsOverlap(t.x, v),
        .grouped_project => |g| viewsOverlap(g.x, v),
        .softcapped_swiglu => |s| viewsOverlap(s.gate, v) or viewsOverlap(s.up, v),
        .l2_clip => |l| viewsOverlap(l.x, v),
        .depth_attention => |d| viewsOverlap(d.bank, v) or viewsOverlap(d.partial, v),
        .store => |s| viewsOverlap(s.src, v),
        .conv => false,
        .inkling_short_conv => |c| viewsOverlap(c.residual, v),
        .inkling_dynamic_conv => |c| viewsOverlap(c.dynamic, v) or viewsOverlap(c.residual, v),
        .inkling_message_merge => |m| viewsOverlap(m.hidden, v) or viewsOverlap(m.message, v) or viewsOverlap(m.gates, v),
        .rope => |r| viewsOverlap(r.x, v),
        .attention => |a| viewsOverlap(a.q, v) or if (a.qsa) |q| (viewsOverlap(q.iq, v) or viewsOverlap(q.ik, v)) else false,
        .relative_attention => |a| viewsOverlap(a.q, v) or viewsOverlap(a.bias, v) or viewsOverlap(a.sink, v),
        .route_topk => |r| viewsOverlap(r.logits, v),
        .expert_gate_up => |e| viewsOverlap(e.x, v) or viewsOverlap(e.routes, v),
        .expert_down => |e| viewsOverlap(e.x, v) or viewsOverlap(e.routes, v),
        .select_halves => |s| viewsOverlap(s.x, v),
        .gated_delta_net => |g| viewsOverlap(g.qkv, v) or viewsOverlap(g.a, v) or viewsOverlap(g.b, v),
        .argmax => |a| viewsOverlap(a.x, v),
        .loopcd_contrast => |l| viewsOverlap(l.strong, v) or viewsOverlap(l.weak, v),
        .hyper_init => |h| viewsOverlap(h.x, v),
        .hyper_low_gate => |h| viewsOverlap(h.down, v),
        .hyper_mix => |h| viewsOverlap(h.normed, v) or viewsOverlap(h.gate, v),
        .hyper_combine => |h| viewsOverlap(h.streams, v) or viewsOverlap(h.branch, v) or viewsOverlap(h.inject, v),
        .ple_hash => |p| viewsOverlap(p.tokens, v),
        .ple_gather => |p| viewsOverlap(p.indices, v),
        .ple_gate_conv => |p| viewsOverlap(p.key, v) or viewsOverlap(p.value, v) or viewsOverlap(p.streams, v),
        .route_topk_softmax => |r| viewsOverlap(r.logits, v),
        .mlx_expert_gate_up => |e| viewsOverlap(e.x, v) or viewsOverlap(e.routes, v),
        .mlx_expert_down => |e| viewsOverlap(e.x, v) or viewsOverlap(e.routes, v),
        .qsa_attention => |q| viewsOverlap(q.in, v),
        .hc_broadcast => |h| viewsOverlap(h.x, v),
        .hc_mix => |h| viewsOverlap(h.xn, v) or viewsOverlap(h.g, v),
        .hc_write => |h| viewsOverlap(h.r, v) or viewsOverlap(h.bo, v) or viewsOverlap(h.inj, v),
        .ple_gather_cuda => false,
        .ple_gate_broadcast => |p| viewsOverlap(p.nk, v) or viewsOverlap(p.nq, v) or viewsOverlap(p.val, v),
        .route_softmax_topk => |r| viewsOverlap(r.logits, v),
        .expert_moe_modelopt => |e| viewsOverlap(e.x, v) or viewsOverlap(e.routes, v),
    };
}

fn opWritesView(op: ir.Op, v: ir.View) bool {
    return switch (op) {
        .embed => |e| viewsOverlap(e.out, v),
        .rmsnorm => |n| viewsOverlap(n.out, v),
        .linear => |l| viewsOverlap(l.out, v),
        .binary => |b| viewsOverlap(b.out, v),
        .concat => |c| viewsOverlap(c.out, v),
        .activate => |a| viewsOverlap(a.out, v),
        .row_transform => |t| viewsOverlap(t.out, v),
        .grouped_project => |g| viewsOverlap(g.out, v),
        .softcapped_swiglu => |s| viewsOverlap(s.out, v),
        .l2_clip => |l| viewsOverlap(l.out, v),
        .depth_attention => |d| viewsOverlap(d.out, v),
        .store => false,
        .conv => |c| viewsOverlap(c.out, v),
        .inkling_short_conv => |c| viewsOverlap(c.out, v),
        .inkling_dynamic_conv => |c| viewsOverlap(c.out, v),
        .inkling_message_merge => |m| viewsOverlap(m.out, v),
        .rope => |r| viewsOverlap(r.x, v),
        .attention => |a| viewsOverlap(a.out, v),
        .relative_attention => |a| viewsOverlap(a.out, v),
        .route_topk => |r| viewsOverlap(r.out, v),
        .expert_gate_up => |e| viewsOverlap(e.out, v),
        .expert_down => |e| viewsOverlap(e.out, v),
        .select_halves => |s| viewsOverlap(s.out, v),
        .gated_delta_net => |g| viewsOverlap(g.out, v),
        .argmax => |a| viewsOverlap(a.out, v),
        .loopcd_contrast => |l| viewsOverlap(l.out, v),
        .hyper_init => |h| viewsOverlap(h.out, v),
        .hyper_low_gate => |h| viewsOverlap(h.out, v),
        .hyper_mix => |h| viewsOverlap(h.out, v),
        .hyper_combine => |h| viewsOverlap(h.streams, v),
        .ple_hash => |p| viewsOverlap(p.out, v),
        .ple_gather => |p| viewsOverlap(p.out, v),
        .ple_gate_conv => |p| viewsOverlap(p.streams, v),
        .route_topk_softmax => |r| viewsOverlap(r.out, v),
        .mlx_expert_gate_up => |e| viewsOverlap(e.out, v),
        .mlx_expert_down => |e| viewsOverlap(e.out, v),
        .qsa_attention => |q| viewsOverlap(q.out, v),
        .hc_broadcast => |h| viewsOverlap(h.out, v),
        .hc_mix => |h| viewsOverlap(h.out, v),
        .hc_write => |h| viewsOverlap(h.r, v),
        .ple_gather_cuda => |p| viewsOverlap(p.out, v),
        .ple_gate_broadcast => |p| viewsOverlap(p.out, v),
        .route_softmax_topk => |r| viewsOverlap(r.out, v),
        .expert_moe_modelopt => |e| viewsOverlap(e.out, v),
    };
}

/// Detect LFM3-style sandwich `post_operator_norm`: scans `ops[lin_idx + 1 ..]` to see if
/// `lin_out` is consumed by a whole-vector `.rmsnorm` op BEFORE being added into the residual
/// stream (`rmsnorm(o, post_operator_norm) -> t; add(x, t) -> x`).
fn findPostOperatorNorm(ops: []const ir.Op, lin_idx: usize, lin_out: ir.View) ?PostNormInfo {
    var j: usize = lin_idx + 1;
    while (j < ops.len) : (j += 1) {
        const op = ops[j];
        if (isResidualAddConsumer(op, lin_out)) return null;
        switch (op) {
            .rmsnorm => |rn| {
                if (viewsEqual(rn.x, lin_out) and rn.group == lin_out.width) {
                    var k: usize = j + 1;
                    while (k < ops.len) : (k += 1) {
                        const next_op = ops[k];
                        if (isResidualAddConsumer(next_op, rn.out)) {
                            return .{
                                .op_idx = @intCast(j),
                                .weight = rn.weight,
                                .eps = rn.eps,
                                .add_one = rn.add_one,
                            };
                        }
                        if (opReadsView(next_op, rn.out) or opWritesView(next_op, rn.out)) {
                            return null;
                        }
                    }
                    return null;
                }
            },
            else => {},
        }
        if (opReadsView(op, lin_out) or opWritesView(op, lin_out)) return null;
    }
    return null;
}

/// Walk `program.ops` and discover `.linear` ops matching the 7 CLS targets.
/// Returned deepest-first (closest to `lm_head` first), marking up to
/// `max_layers_for_ttt` deepest `o_proj`/`out_proj` direct residual writers for
/// native Stage-2 Online-TTT (and detecting LFM3 sandwich `post_operator_norm`).
pub fn discoverTargets(
    a: std.mem.Allocator,
    program: *const ir.Program,
    max_layers_for_ttt: u32,
) ![]TargetSpec {
    var found: std.ArrayList(TargetSpec) = .empty;
    errdefer found.deinit(a);

    const limit: usize = @min(program.ops.len, @as(usize, program.head_start));
    for (program.ops[0..limit], 0..) |op, idx| {
        switch (op) {
            .linear => |lin| {
                if (lin.w >= program.weights.len) continue;
                const w = program.weights[lin.w];
                const leaf = weightLeafName(w.name);
                if (!isClsLoraLeaf(leaf)) continue;
                const op_u32: u32 = @intCast(idx);
                var post_norm_op: ?u32 = null;
                var post_norm_weight: ?ir.WeightId = null;
                var post_norm_eps: f32 = 1e-5;
                var post_norm_add_one: bool = false;
                if (isResidualDirectLeaf(leaf)) {
                    if (findPostOperatorNorm(program.ops[0..limit], idx, lin.out)) |pn| {
                        post_norm_op = pn.op_idx;
                        post_norm_weight = pn.weight;
                        post_norm_eps = pn.eps;
                        post_norm_add_one = pn.add_one;
                    }
                }
                try found.append(a, .{
                    .step_idx = op_u32,
                    .op_idx = op_u32,
                    .weight_id = lin.w,
                    .x_state = lin.x.state,
                    .x_off = lin.x.col,
                    .y_state = lin.out.state,
                    .y_off = lin.out.col,
                    .d_in = lin.x.width,
                    .d_out = lin.out.width,
                    .is_residual_direct = false,
                    .post_norm_op = post_norm_op,
                    .post_norm_weight = post_norm_weight,
                    .post_norm_eps = post_norm_eps,
                    .post_norm_add_one = post_norm_add_one,
                });
            },
            else => {},
        }
    }

    // Prioritize deepest layers (closest to lm_head) first.
    std.mem.reverse(TargetSpec, found.items);

    var ttt_marked: u32 = 0;
    for (found.items) |*spec| {
        const leaf = weightLeafName(program.weights[spec.weight_id].name);
        if (isResidualDirectLeaf(leaf) and ttt_marked < max_layers_for_ttt) {
            spec.is_residual_direct = true;
            ttt_marked += 1;
        }
    }

    return found.toOwnedSlice(a);
}

/// Verify every MoE `mlp.gate`/`router` linear op in `program` uses non-packed IR
/// weights (`raw_dtype == null`) and is never part of the LoRA target list.
/// Returns the number of verified router ops.
pub fn verifyFp32Routers(program: *const ir.Program) !u32 {
    var count: u32 = 0;
    for (program.ops) |op| {
        switch (op) {
            .linear => |lin| {
                if (lin.w >= program.weights.len) return error.InvalidWeight;
                const w = program.weights[lin.w];
                const leaf = weightLeafName(w.name);
                if (!isRouterLeaf(leaf) or lin.out.width <= 1) continue;
                if (w.raw_dtype != null) return error.QuantizedRouterWeight;
                if (isClsLoraLeaf(leaf)) return error.RouterInLoraTargets;
                count += 1;
            },
            else => {},
        }
    }
    return count;
}

/// Bound-weight router guard: verifies every `mlp.gate`/`router` op has `quant == null`
/// (non-Q4/non-Q8 floating weights) and is never targeted by LoRA.
pub fn verifyFp32RoutersBound(program: *const ir.Program, bound: []const weights.Weight) !u32 {
    _ = try verifyFp32Routers(program);
    var count: u32 = 0;
    for (program.ops) |op| {
        switch (op) {
            .linear => |lin| {
                const w = program.weights[lin.w];
                const leaf = weightLeafName(w.name);
                if (!isRouterLeaf(leaf) or lin.out.width <= 1) continue;
                if (lin.w >= bound.len) return error.InvalidWeight;
                const bw = bound[lin.w];
                if (bw.quant != null or !bw.tensor.dtype.isFloat()) {
                    return error.QuantizedRouterWeight;
                }
                count += 1;
            },
            else => {},
        }
    }
    return count;
}

/// Exact serialized payload size in bytes for `targets` at rank `r`.
pub fn serializedPayloadBytes(targets: []const TargetSpec, r: u32) u64 {
    if (targets.len == 0 or r == 0) return 0;
    var total_param_per_rank: u64 = 0;
    for (targets) |t| {
        total_param_per_rank += @as(u64, t.d_in) + @as(u64, t.d_out);
    }
    const n_targets: u32 = @intCast(targets.len);
    const extra_hdr: u64 = @as(u64, n_targets) * @as(u64, target_header_bytes - 8);
    return plan.loraPackedBytes(total_param_per_rank, n_targets, r) + extra_hdr;
}

/// Choose the largest rank `r <= cfg.ttt_rank` fitting strictly inside
/// `plan.neoBudgetBytes(cfg.budget_bytes)` (returns 0 if even rank=1 exceeds budget).
pub fn planRank(cfg: config.Config, targets: []const TargetSpec) u32 {
    if (targets.len == 0 or cfg.ttt_rank == 0) return 0;
    const neo_budget = plan.neoBudgetBytes(cfg.budget_bytes);
    var total_param_per_rank: u64 = 0;
    for (targets) |t| {
        total_param_per_rank += @as(u64, t.d_in) + @as(u64, t.d_out);
    }
    if (total_param_per_rank == 0) return 0;
    const n_targets: u32 = @intCast(targets.len);
    const extra_hdr: u64 = @as(u64, n_targets) * @as(u64, target_header_bytes - 8);

    var r: u32 = cfg.ttt_rank;
    while (r >= 1) : (r -= 1) {
        const packed_bytes = plan.loraPackedBytes(total_param_per_rank, n_targets, r) + extra_hdr;
        if (packed_bytes <= neo_budget) return r;
    }
    return 0;
}

/// Exact Gram-trace Frobenius norm `||rs_scale * (B @ A)||_F = |s| * sqrt(Tr(G_B @ G_A))`
/// computed in `f64` in `O(r^2 * (d_in + d_out))` time and O(1) extra memory.
pub fn frobeniusNormCpu(
    a_f32: []const f32,
    b_f32: []const f32,
    r: u32,
    d_in: u32,
    d_out: u32,
    rs_scale: f32,
) f32 {
    if (r == 0 or d_in == 0 or d_out == 0) return 0.0;
    const ru: usize = r;
    const din: usize = d_in;
    const dout: usize = d_out;
    std.debug.assert(a_f32.len >= ru * din);
    std.debug.assert(b_f32.len >= dout * ru);

    var trace: f64 = 0.0;
    for (0..ru) |i| {
        const a_i = a_f32[i * din ..][0..din];
        var ga_ii: f64 = 0.0;
        for (a_i) |v| {
            const vf: f64 = v;
            ga_ii += vf * vf;
        }
        var gb_ii: f64 = 0.0;
        for (0..dout) |n| {
            const vf: f64 = b_f32[n * ru + i];
            gb_ii += vf * vf;
        }
        trace += ga_ii * gb_ii;

        for (i + 1..ru) |j| {
            const a_j = a_f32[j * din ..][0..din];
            var ga_ij: f64 = 0.0;
            for (0..din) |k| {
                ga_ij += @as(f64, a_i[k]) * @as(f64, a_j[k]);
            }
            var gb_ij: f64 = 0.0;
            for (0..dout) |n| {
                const row = b_f32[n * ru ..][0..ru];
                gb_ij += @as(f64, row[i]) * @as(f64, row[j]);
            }
            trace += 2.0 * ga_ij * gb_ij;
        }
    }
    if (!(trace > 0.0) or !std.math.isFinite(trace)) return 0.0;
    return @floatCast(@abs(@as(f64, rs_scale)) * @sqrt(trace));
}

/// Exact Gram-trace Frobenius trust-region clamp: computes `||rs_scale * (B @ A)||_F`
/// in `f64` and scales `B` in-place by `max_frob / frob` whenever `frob > max_frob`.
/// Returns the resulting Frobenius norm (strictly `<= max_frob` when `max_frob > 0`).
pub fn clampFrobeniusCpu(
    a_f32: []f32,
    b_f32: []f32,
    r: u32,
    d_in: u32,
    d_out: u32,
    rs_scale: f32,
    max_frob: f32,
) f32 {
    const frob = frobeniusNormCpu(a_f32, b_f32, r, d_in, d_out, rs_scale);
    if (!(max_frob > 0.0) or frob <= max_frob) return frob;

    const dout: usize = d_out;
    const ru: usize = r;
    const raw_ratio: f64 = @as(f64, max_frob) / @as(f64, frob);
    // Tiny safety factor (1 - 1e-6) guarantees f32-rounded B stays strictly <= max_frob.
    const ratio: f32 = @floatCast(raw_ratio * (1.0 - 1e-6));
    for (b_f32[0 .. dout * ru]) |*v| {
        v.* *= ratio;
    }
    return frobeniusNormCpu(a_f32, b_f32, r, d_in, d_out, rs_scale);
}

fn fnv1aShingle8(slice: []const u32) u64 {
    std.debug.assert(slice.len == shingle_len);
    var h: u64 = 0xcbf29ce484222325;
    for (slice) |tok| {
        var x = tok;
        inline for (0..4) |_| {
            h ^= @as(u64, x & 0xff);
            h *%= 0x100000001b3;
            x >>= 8;
        }
    }
    return h;
}

/// Synaptic habituation 8-token FNV-1a shingle novelty ratio in `[0, 1]`.
/// Updates `seen_shingles` (bounded at 65,536 entries). Returns `1.0` when `tokens.len < 8`.
pub fn shingleNovelty(seen_shingles: *std.AutoHashMap(u64, void), tokens: []const u32) !f32 {
    if (tokens.len < shingle_len) return 1.0;
    const total: usize = tokens.len - shingle_len + 1;
    var novel: usize = 0;
    for (0..total) |i| {
        const h = fnv1aShingle8(tokens[i .. i + shingle_len]);
        if (!seen_shingles.contains(h)) {
            novel += 1;
            if (seen_shingles.count() < max_seen_shingles) {
                try seen_shingles.put(h, {});
            }
        }
    }
    return @as(f32, @floatFromInt(novel)) / @as(f32, @floatFromInt(total));
}

/// Length-invariant Online-TTT learning rate schedule:
/// `eff_lr = cfg.ttt_lr * min(1.0, 4.0 / max(1.0, n_active_chunks))`.
pub fn effectiveLr(cfg: config.Config, n_active_chunks: f32) f32 {
    const denom = @max(@as(f32, 1.0), n_active_chunks);
    return cfg.ttt_lr * @min(@as(f32, 1.0), 4.0 / denom);
}

/// Synaptic habituation chunk skip law: skip when novelty `< cfg.ttt_novelty_min`
/// or `mean_loss < cfg.ttt_loss_min`.
pub fn shouldSkipChunk(cfg: config.Config, novelty: f32, mean_loss: f32) bool {
    return novelty < cfg.ttt_novelty_min or mean_loss < cfg.ttt_loss_min;
}

/// Symmetric INT8 quantization into `[-127, 127]` with single FP32 scale `max_abs / 127`.
pub fn quantizeInt8Sym(src: []const f32, dst: []i8) f32 {
    std.debug.assert(src.len == dst.len);
    var max_abs: f32 = 0.0;
    for (src) |v| {
        const av = @abs(v);
        if (std.math.isFinite(av) and av > max_abs) max_abs = av;
    }
    if (max_abs < 1e-12) {
        @memset(dst, 0);
        return 0.0;
    }
    const scale: f32 = max_abs / 127.0;
    const inv_scale: f32 = 127.0 / max_abs;
    for (src, dst) |v, *out| {
        if (!std.math.isFinite(v)) {
            out.* = 0;
        } else {
            const clamped = std.math.clamp(@round(v * inv_scale), @as(f32, -127.0), @as(f32, 127.0));
            out.* = @intFromFloat(clamped);
        }
    }
    return scale;
}

fn writeU32Le(dst: []u8, v: u32) void {
    std.mem.writeInt(u32, dst[0..4], v, .little);
}

fn readU32Le(src: []const u8) u32 {
    return std.mem.readInt(u32, src[0..4], .little);
}

fn writeF32Le(dst: []u8, v: f32) void {
    writeU32Le(dst, @bitCast(v));
}

fn readF32Le(src: []const u8) f32 {
    return @bitCast(readU32Le(src));
}

/// Pack FP32 LoRA `(A, B)` pairs into a deterministic symmetric INT8 `PackedNeocortexBlob`.
/// Binary format per target:
///   `[op_idx: u32, d_in: u32, d_out: u32, rank: u32, scale_a: f32, scale_b: f32]` (24 B LE)
///   followed by `int8 A[rank * d_in]` and `int8 B[d_out * rank]`.
pub fn packToBlob(
    a: std.mem.Allocator,
    targets: []const TargetWeights,
    rank: u32,
    alpha: f32,
) !cartridge.PackedNeocortexBlob {
    if (targets.len == 0 or rank == 0) {
        return .{
            .rank = rank,
            .alpha = alpha,
            .target_count = 0,
            .payload = &.{},
        };
    }

    var total_bytes: usize = 0;
    for (targets) |t| {
        if (t.rank == 0 or t.d_in == 0 or t.d_out == 0) return error.InvalidTargetShape;
        const n_a = try std.math.mul(usize, t.rank, t.d_in);
        const n_b = try std.math.mul(usize, t.d_out, t.rank);
        if (t.a_f32.len != n_a or t.b_f32.len != n_b) return error.InvalidTargetShape;
        total_bytes = try std.math.add(usize, total_bytes, target_header_bytes);
        total_bytes = try std.math.add(usize, total_bytes, n_a);
        total_bytes = try std.math.add(usize, total_bytes, n_b);
    }

    const payload = try a.alloc(u8, total_bytes);
    errdefer a.free(payload);

    var cursor: usize = 0;
    for (targets) |t| {
        const n_a = @as(usize, t.rank) * @as(usize, t.d_in);
        const n_b = @as(usize, t.d_out) * @as(usize, t.rank);

        const hdr = payload[cursor .. cursor + target_header_bytes];
        cursor += target_header_bytes;

        const qa_u8 = payload[cursor .. cursor + n_a];
        cursor += n_a;
        const qb_u8 = payload[cursor .. cursor + n_b];
        cursor += n_b;

        const qa_i8: []i8 = @ptrCast(qa_u8);
        const qb_i8: []i8 = @ptrCast(qb_u8);
        const scale_a = quantizeInt8Sym(t.a_f32, qa_i8);
        const scale_b = quantizeInt8Sym(t.b_f32, qb_i8);

        writeU32Le(hdr[0..4], t.op_idx);
        writeU32Le(hdr[4..8], t.d_in);
        writeU32Le(hdr[8..12], t.d_out);
        writeU32Le(hdr[12..16], t.rank);
        writeF32Le(hdr[16..20], scale_a);
        writeF32Le(hdr[20..24], scale_b);
    }
    std.debug.assert(cursor == total_bytes);

    return .{
        .rank = rank,
        .alpha = alpha,
        .target_count = @intCast(targets.len),
        .payload = payload,
    };
}

/// Unpack a `PackedNeocortexBlob` back into FP32 `(A, B)` slices.
pub fn unpackFromBlob(
    a: std.mem.Allocator,
    blob: *const cartridge.PackedNeocortexBlob,
) ![]UnpackedTarget {
    if (blob.target_count == 0) {
        if (blob.payload.len != 0) return error.CorruptNeocortexBlob;
        return &.{};
    }

    const out = try a.alloc(UnpackedTarget, blob.target_count);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*item| item.deinit(a);
        a.free(out);
    }

    var cursor: usize = 0;
    for (0..blob.target_count) |i| {
        if (cursor + target_header_bytes > blob.payload.len) return error.CorruptNeocortexBlob;
        const hdr = blob.payload[cursor .. cursor + target_header_bytes];
        cursor += target_header_bytes;

        const op_idx = readU32Le(hdr[0..4]);
        const d_in = readU32Le(hdr[4..8]);
        const d_out = readU32Le(hdr[8..12]);
        const rank = readU32Le(hdr[12..16]);
        const scale_a = readF32Le(hdr[16..20]);
        const scale_b = readF32Le(hdr[20..24]);

        if (rank == 0 or d_in == 0 or d_out == 0 or !std.math.isFinite(scale_a) or !std.math.isFinite(scale_b)) {
            return error.CorruptNeocortexBlob;
        }

        const n_a = std.math.mul(usize, rank, d_in) catch return error.CorruptNeocortexBlob;
        const n_b = std.math.mul(usize, d_out, rank) catch return error.CorruptNeocortexBlob;
        const need = std.math.add(usize, n_a, n_b) catch return error.CorruptNeocortexBlob;
        if (cursor + need > blob.payload.len) return error.CorruptNeocortexBlob;

        const qa_i8: []const i8 = @ptrCast(blob.payload[cursor .. cursor + n_a]);
        cursor += n_a;
        const qb_i8: []const i8 = @ptrCast(blob.payload[cursor .. cursor + n_b]);
        cursor += n_b;

        const a_f32 = try a.alloc(f32, n_a);
        errdefer a.free(a_f32);
        const b_f32 = try a.alloc(f32, n_b);
        errdefer a.free(b_f32);

        for (qa_i8, a_f32) |q, *dst| dst.* = @as(f32, @floatFromInt(q)) * scale_a;
        for (qb_i8, b_f32) |q, *dst| dst.* = @as(f32, @floatFromInt(q)) * scale_b;

        out[i] = .{
            .op_idx = op_idx,
            .d_in = d_in,
            .d_out = d_out,
            .rank = rank,
            .scale_a = scale_a,
            .scale_b = scale_b,
            .a_f32 = a_f32,
            .b_f32 = b_f32,
        };
        built += 1;
    }

    if (cursor != blob.payload.len) return error.CorruptNeocortexBlob;
    return out;
}

// ---------------------------------------------------------------------------
// Metal Dispatch Helpers (exact match with src/mega/cls/cls.metal)
// ---------------------------------------------------------------------------

fn align4(v: u64) u64 {
    return (v + 3) & ~@as(u64, 3);
}

fn simdGroupSize(total_threads: usize) usize {
    if (total_threads >= 128) return 128;
    if (total_threads >= 64) return 64;
    return 32;
}

/// Dispatch Stage-1 telemetry kernel: computes exact `(nll_bits, entropy_bits, p1, p2, p3, p4)`
/// per row in 2 linear reads of `logits` without sorting `V`.
pub fn dispatchStage1Telemetry(
    ctx: metal.Context,
    logits_buf: metal.Buffer,
    targets_buf: metal.Buffer,
    out_stats_buf: metal.Buffer,
    rows: u32,
    vocab: u32,
    logits_off: u32,
    logits_stride: u32,
    out_off: u32,
    out_stride: u32,
    targets_off: u32,
) !void {
    if (rows == 0 or vocab == 0) return;
    const p: gpu.ClsParams = .{
        .m = rows,
        .n = vocab,
        .x_off = logits_off,
        .x_stride = logits_stride,
        .y_off = out_off,
        .y_stride = out_stride,
        .pad0 = targets_off,
    };
    try gpu.dispatch(
        ctx,
        "mk_cls_stage1_telemetry",
        &.{ logits_buf, targets_buf, out_stats_buf },
        &p,
        @as(usize, rows) * 256,
        256,
    );
}

/// Dispatch in-place masked cross-entropy backward:
/// `dlogits[row, v] = (softmax(logits[row])[v] - 1[v == target]) * inv_n` (0 if inactive).
pub fn dispatchCeDlogits(
    ctx: metal.Context,
    logits_buf: metal.Buffer,
    targets_buf: metal.Buffer,
    active_buf: metal.Buffer,
    rows: u32,
    vocab: u32,
    logits_off: u32,
    logits_stride: u32,
    inv_n: f32,
) !void {
    if (rows == 0 or vocab == 0) return;
    const p: gpu.ClsParams = .{
        .m = rows,
        .n = vocab,
        .x_off = logits_off,
        .x_stride = logits_stride,
        .inv_n = inv_n,
    };
    try gpu.dispatch(
        ctx,
        "mk_cls_ce_dlogits",
        &.{ logits_buf, targets_buf, active_buf },
        &p,
        @as(usize, rows) * 256,
        256,
    );
}

/// Dispatch exact LM-head backward: `dx_out [M, D] = dlogits [M, V] @ W [V, D]`.
/// Supports dense `f32`/`f16`/`bf16` and MLX affine `Q4`/`Q8` (`group` 32/64/128).
pub fn dispatchLmHeadDx(
    ctx: metal.Context,
    lm_head: weights.Weight,
    dlogits_buf: metal.Buffer,
    dx_out_buf: metal.Buffer,
    rows: u32,
    hidden_dim: u32,
    vocab: u32,
    dlogits_off: u32,
    dlogits_stride: u32,
    dx_off: u32,
    dx_stride: u32,
) !void {
    if (rows == 0 or hidden_dim == 0 or vocab == 0) return;
    var p: gpu.ClsParams = .{
        .w_off = lm_head.tensor.offset,
        .m = rows,
        .n = hidden_dim,
        .k = vocab,
        .x_off = dlogits_off,
        .x_stride = dlogits_stride,
        .y_off = dx_off,
        .y_stride = dx_stride,
        .dtype = @backingInt(lm_head.tensor.dtype),
    };
    var s_buf = lm_head.buffer;
    var b_buf = lm_head.buffer;
    if (lm_head.quant) |q| {
        s_buf = q.scales;
        b_buf = q.biases;
        p.s_off = q.scale_offset;
        p.b_off = q.bias_offset;
        p.bits = q.bits;
        p.group = q.group_size;
        p.sdtype = q.scale_dtype;
        p.bdtype = q.bias_dtype;
    }
    const tm: u32 = if (rows == 1) 1 else 8;
    const m_tiles: usize = (rows + tm - 1) / tm;
    const d_tiles: usize = (hidden_dim + 63) / 64;
    try gpu.dispatch(
        ctx,
        "mk_cls_lmhead_dx",
        &.{ lm_head.buffer, s_buf, b_buf, dlogits_buf, dx_out_buf },
        &p,
        m_tiles * d_tiles * 256,
        256,
    );
}

/// Dispatch exact RMSNorm backward: `y = (x / rms(x)) * (w + add_one)`.
pub fn dispatchRmsNormBwd(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    dy_buf: metal.Buffer,
    norm_weight: ?weights.Weight,
    fallback_w_buf: metal.Buffer,
    dx_buf: metal.Buffer,
    rows: u32,
    hidden_dim: u32,
    x_off: u32,
    x_stride: u32,
    dy_off: u32,
    dy_stride: u32,
    dx_off: u32,
    dx_stride: u32,
    eps: f32,
    add_one: bool,
) !void {
    if (rows == 0 or hidden_dim == 0) return;
    var flags: u32 = if (add_one) 1 else 0;
    var w_buf = fallback_w_buf;
    var w_off: u64 = 0;
    var w_dtype: u32 = 0;
    if (norm_weight) |nw| {
        w_buf = nw.buffer;
        w_off = nw.tensor.offset;
        w_dtype = @backingInt(nw.tensor.dtype);
    } else {
        flags |= 2;
    }
    const p: gpu.ClsParams = .{
        .w_off = w_off,
        .m = rows,
        .n = hidden_dim,
        .k = dx_stride,
        .x_off = x_off,
        .x_stride = x_stride,
        .y_off = dy_off,
        .y_stride = dy_stride,
        .dtype = w_dtype,
        .flags = flags,
        .pad0 = dx_off,
        .eps = eps,
    };
    try gpu.dispatch(
        ctx,
        "mk_cls_rmsnorm_bwd",
        &.{ x_buf, dy_buf, w_buf, dx_buf },
        &p,
        @as(usize, rows) * 256,
        256,
    );
}

/// Dispatch FP32 LoRA forward A: `H [M, R] = scale * (X [M, K] @ A [R, K]^T)`.
pub fn dispatchLoraAF32(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    a_buf: metal.Buffer,
    h_buf: metal.Buffer,
    rows: u32,
    d_in: u32,
    rank: u32,
    x_off: u32,
    x_stride: u32,
    a_off: u64,
    h_off: u32,
    h_stride: u32,
    scale: f32,
) !void {
    if (rows == 0 or d_in == 0 or rank == 0) return;
    const p: gpu.ClsParams = .{
        .a_off = a_off,
        .m = rows,
        .k = d_in,
        .r = rank,
        .x_off = x_off,
        .x_stride = x_stride,
        .y_off = h_off,
        .y_stride = h_stride,
        .scale = scale,
    };
    const tt: u32 = if (rows == 1) 1 else 4;
    const m_tiles: usize = (rows + tt - 1) / tt;
    const total_threads = m_tiles * @as(usize, rank) * 32;
    try gpu.dispatch(
        ctx,
        "mk_cls_lora_a_f32",
        &.{ x_buf, a_buf, h_buf },
        &p,
        total_threads,
        simdGroupSize(total_threads),
    );
}

/// Dispatch FP32 LoRA forward B accumulate: `Y [M, N] += scale * (H [M, R] @ B [N, R]^T)`.
pub fn dispatchLoraBAddF32(
    ctx: metal.Context,
    h_buf: metal.Buffer,
    b_buf: metal.Buffer,
    y_buf: metal.Buffer,
    rows: u32,
    d_out: u32,
    rank: u32,
    h_off: u32,
    h_stride: u32,
    b_off: u64,
    y_off: u32,
    y_stride: u32,
    scale: f32,
) !void {
    if (rows == 0 or d_out == 0 or rank == 0) return;
    const p: gpu.ClsParams = .{
        .a_off = b_off,
        .m = rows,
        .n = d_out,
        .r = rank,
        .x_off = h_off,
        .x_stride = h_stride,
        .y_off = y_off,
        .y_stride = y_stride,
        .scale = scale,
    };
    const tt: u32 = if (rows == 1) 1 else 4;
    const m_tiles: usize = (rows + tt - 1) / tt;
    const n_tiles: usize = (d_out + 255) / 256;
    try gpu.dispatch(
        ctx,
        "mk_cls_lora_b_add_f32",
        &.{ h_buf, b_buf, y_buf },
        &p,
        m_tiles * n_tiles * 256,
        256,
    );
}

/// Dispatch exact LoRA backward for one adapter `(A [R, K], B [N, R])`:
///   1. `U [M, R] = X @ A^T`
///   2. `dB [N, R] (=|+=) scale * (dY^T @ U)`
///   3. `G [M, R] = dY @ B`
///   4. `dA [R, K] (=|+=) scale * (G^T @ X)`
pub fn dispatchLoraBwdAb(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    dy_buf: metal.Buffer,
    a_buf: metal.Buffer,
    b_buf: metal.Buffer,
    u_buf: metal.Buffer,
    du_buf: metal.Buffer,
    da_buf: metal.Buffer,
    db_buf: metal.Buffer,
    rows: u32,
    d_in: u32,
    d_out: u32,
    rank: u32,
    x_off: u32,
    x_stride: u32,
    dy_off: u32,
    dy_stride: u32,
    rs_scale: f32,
    overwrite: bool,
) !void {
    if (rows == 0 or d_in == 0 or d_out == 0 or rank == 0) return;
    const flags: u32 = if (overwrite) 1 else 0;

    // 1. U [M, R] = X [M, K] @ A [R, K]^T
    try dispatchLoraAF32(ctx, x_buf, a_buf, u_buf, rows, d_in, rank, x_off, x_stride, 0, 0, rank, 1.0);

    // 2. dB [N, R] (=|+=) scale * (dY^T @ U)
    {
        const p_db: gpu.ClsParams = .{
            .m = rows,
            .n = d_out,
            .r = rank,
            .x_off = dy_off,
            .x_stride = dy_stride,
            .y_off = 0,
            .y_stride = rank,
            .flags = flags,
            .scale = rs_scale,
        };
        const n_tiles: usize = (d_out + 31) / 32;
        const r_tiles: usize = (rank + 7) / 8;
        try gpu.dispatch(
            ctx,
            "mk_cls_lora_bwd_db",
            &.{ dy_buf, u_buf, db_buf },
            &p_db,
            r_tiles * n_tiles * 256,
            256,
        );
    }

    // 3. G [M, R] = dY [M, N] @ B [N, R]
    {
        const p_du: gpu.ClsParams = .{
            .m = rows,
            .n = d_out,
            .r = rank,
            .x_off = dy_off,
            .x_stride = dy_stride,
            .y_off = 0,
            .y_stride = rank,
        };
        const tt: u32 = if (rows == 1) 1 else 4;
        const m_tiles: usize = (rows + tt - 1) / tt;
        const total_threads = m_tiles * @as(usize, rank) * 32;
        try gpu.dispatch(
            ctx,
            "mk_cls_lora_bwd_du",
            &.{ dy_buf, b_buf, du_buf },
            &p_du,
            total_threads,
            simdGroupSize(total_threads),
        );
    }

    // 4. dA [R, K] (=|+=) scale * (G^T @ X)
    {
        const p_da: gpu.ClsParams = .{
            .m = rows,
            .k = d_in,
            .r = rank,
            .x_off = x_off,
            .x_stride = x_stride,
            .y_off = 0,
            .y_stride = rank,
            .flags = flags,
            .scale = rs_scale,
        };
        const k_tiles: usize = (d_in + 31) / 32;
        const r_tiles: usize = (rank + 7) / 8;
        try gpu.dispatch(
            ctx,
            "mk_cls_lora_bwd_da",
            &.{ x_buf, du_buf, da_buf },
            &p_da,
            r_tiles * k_tiles * 256,
            256,
        );
    }
}

/// Dispatch exact FP32 decoupled AdamW step with bias correction.
pub fn dispatchAdamwStep(
    ctx: metal.Context,
    param_buf: metal.Buffer,
    grad_buf: metal.Buffer,
    m_buf: metal.Buffer,
    v_buf: metal.Buffer,
    count: u32,
    step: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) !void {
    if (count == 0) return;
    const p: gpu.ClsParams = .{
        .n = count,
        .step = @max(1, step),
        .lr = lr,
        .beta1 = beta1,
        .beta2 = beta2,
        .eps = eps,
        .weight_decay = weight_decay,
    };
    const n_u: usize = count;
    try gpu.dispatch(
        ctx,
        "mk_cls_adamw_step",
        &.{ param_buf, grad_buf, m_buf, v_buf },
        &p,
        n_u,
        @min(n_u, 256),
    );
}

// ---------------------------------------------------------------------------
// ClsLoraBinding: GPU-Resident Packed INT8 Adapter Table (O(1) lookup)
// ---------------------------------------------------------------------------

pub const BindingEntry = struct {
    op_idx: u32,
    d_in: u32,
    d_out: u32,
    rank: u32,
    a_off: u64,
    b_off: u64,
    scale_a: f32,
    scale_b: f32,
    rs_scale: f32,
};

pub const ClsLoraBinding = struct {
    gpa: std.mem.Allocator,
    buf_weights: metal.Buffer,
    buf_mid: metal.Buffer,
    by_op: []?BindingEntry,
    max_batch: u32,
    max_rank: u32,
    alpha: f32,
    active_count: u32,

    /// Upload a `PackedNeocortexBlob` directly into a single contiguous GPU INT8 buffer
    /// and construct an `op_idx`-indexed lookup table for O(1) zero-alloc dispatch in `Engine.forward`.
    pub fn initFromBlob(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        blob: *const cartridge.PackedNeocortexBlob,
        num_ops: usize,
        max_batch: u32,
    ) !ClsLoraBinding {
        const by_op = try gpa.alloc(?BindingEntry, num_ops);
        errdefer gpa.free(by_op);
        @memset(by_op, null);

        if (blob.target_count == 0) {
            if (blob.payload.len != 0) return error.CorruptNeocortexBlob;
            const buf_w = try ctx.allocBytes(64);
            errdefer buf_w.deinit();
            const buf_m = try ctx.alloc(@max(@as(usize, 1), @as(usize, max_batch)));
            errdefer buf_m.deinit();
            return .{
                .gpa = gpa,
                .buf_weights = buf_w,
                .buf_mid = buf_m,
                .by_op = by_op,
                .max_batch = max_batch,
                .max_rank = 0,
                .alpha = blob.alpha,
                .active_count = 0,
            };
        }

        // Pass 1: validate payload & compute 4-byte aligned GPU byte layout.
        var cursor: usize = 0;
        var gpu_bytes: u64 = 0;
        var max_rank: u32 = 0;
        for (0..blob.target_count) |_| {
            if (cursor + target_header_bytes > blob.payload.len) return error.CorruptNeocortexBlob;
            const hdr = blob.payload[cursor .. cursor + target_header_bytes];
            cursor += target_header_bytes;

            const op_idx = readU32Le(hdr[0..4]);
            const d_in = readU32Le(hdr[4..8]);
            const d_out = readU32Le(hdr[8..12]);
            const rank = readU32Le(hdr[12..16]);
            const scale_a = readF32Le(hdr[16..20]);
            const scale_b = readF32Le(hdr[20..24]);

            if (rank == 0 or d_in == 0 or d_out == 0 or !std.math.isFinite(scale_a) or !std.math.isFinite(scale_b)) {
                return error.CorruptNeocortexBlob;
            }
            if (op_idx >= num_ops) return error.TargetOpOutOfRange;
            if (by_op[op_idx] != null) return error.DuplicateTargetOp;

            const n_a = std.math.mul(usize, rank, d_in) catch return error.CorruptNeocortexBlob;
            const n_b = std.math.mul(usize, d_out, rank) catch return error.CorruptNeocortexBlob;
            const need = std.math.add(usize, n_a, n_b) catch return error.CorruptNeocortexBlob;
            if (cursor + need > blob.payload.len) return error.CorruptNeocortexBlob;
            cursor += need;

            const a_off = align4(gpu_bytes);
            const b_off = align4(a_off + @as(u64, n_a));
            gpu_bytes = align4(b_off + @as(u64, n_b));
            if (rank > max_rank) max_rank = rank;

            const rs_scale = blob.alpha / @sqrt(@as(f32, @floatFromInt(rank)));
            by_op[op_idx] = .{
                .op_idx = op_idx,
                .d_in = d_in,
                .d_out = d_out,
                .rank = rank,
                .a_off = a_off,
                .b_off = b_off,
                .scale_a = scale_a,
                .scale_b = scale_b,
                .rs_scale = rs_scale,
            };
        }
        if (cursor != blob.payload.len) return error.CorruptNeocortexBlob;

        const alloc_bytes: usize = @max(@as(usize, 64), @as(usize, @intCast(gpu_bytes)));
        const buf_weights = try ctx.allocBytes(alloc_bytes);
        errdefer buf_weights.deinit();
        try buf_weights.zero(ctx);

        const mid_elems = @max(@as(usize, 1), @as(usize, max_batch) * @as(usize, max_rank));
        const buf_mid = try ctx.alloc(mid_elems);
        errdefer buf_mid.deinit();

        // Pass 2: upload packed int8 weights directly into GPU buffer.
        cursor = 0;
        for (0..blob.target_count) |_| {
            const hdr = blob.payload[cursor .. cursor + target_header_bytes];
            cursor += target_header_bytes;
            const op_idx = readU32Le(hdr[0..4]);
            const entry = by_op[op_idx].?;
            const n_a = @as(usize, entry.rank) * @as(usize, entry.d_in);
            const n_b = @as(usize, entry.d_out) * @as(usize, entry.rank);
            try buf_weights.upload(ctx, @intCast(entry.a_off), blob.payload[cursor .. cursor + n_a]);
            cursor += n_a;
            try buf_weights.upload(ctx, @intCast(entry.b_off), blob.payload[cursor .. cursor + n_b]);
            cursor += n_b;
        }

        return .{
            .gpa = gpa,
            .buf_weights = buf_weights,
            .buf_mid = buf_mid,
            .by_op = by_op,
            .max_batch = max_batch,
            .max_rank = max_rank,
            .alpha = blob.alpha,
            .active_count = blob.target_count,
        };
    }

    pub fn deinit(self: *ClsLoraBinding) void {
        self.buf_weights.deinit();
        self.buf_mid.deinit();
        self.gpa.free(self.by_op);
        self.* = undefined;
    }

    pub inline fn lookup(self: *const ClsLoraBinding, op_idx: u32) ?BindingEntry {
        if (op_idx >= self.by_op.len) return null;
        return self.by_op[op_idx];
    }

    /// Forward hook step 1: `buf_mid [rows, rank] = scale_a * (X [rows, d_in] @ A^T)`.
    pub fn applyForwardA(
        self: *const ClsLoraBinding,
        ctx: metal.Context,
        entry: BindingEntry,
        arena_buf: metal.Buffer,
        x_off: u32,
        x_stride: u32,
        row0: u32,
        rows: u32,
    ) !void {
        if (rows == 0 or entry.scale_a == 0.0) return;
        if (rows > self.max_batch) return error.BatchExceedsMidBuffer;
        const p: gpu.ClsParams = .{
            .a_off = entry.a_off,
            .m = rows,
            .k = entry.d_in,
            .r = entry.rank,
            .x_off = x_off + row0 * x_stride,
            .x_stride = x_stride,
            .y_off = 0,
            .y_stride = entry.rank,
            .scale = entry.scale_a,
        };
        const tt: u32 = if (rows == 1) 1 else 4;
        const m_tiles: usize = (rows + tt - 1) / tt;
        const total_threads = m_tiles * @as(usize, entry.rank) * 32;
        try gpu.dispatch(
            ctx,
            "mk_cls_lora_a_i8",
            &.{ arena_buf, self.buf_weights, self.buf_mid },
            &p,
            total_threads,
            simdGroupSize(total_threads),
        );
    }

    /// Forward hook step 2: `Y [rows, d_out] += (scale_b * rs_scale) * (buf_mid [rows, rank] @ B^T)`.
    pub fn applyForwardBAdd(
        self: *const ClsLoraBinding,
        ctx: metal.Context,
        entry: BindingEntry,
        arena_buf: metal.Buffer,
        y_off: u32,
        y_stride: u32,
        row0: u32,
        rows: u32,
    ) !void {
        if (rows == 0 or entry.scale_a == 0.0 or entry.scale_b == 0.0) return;
        if (rows > self.max_batch) return error.BatchExceedsMidBuffer;
        const scale_eff = entry.scale_b * entry.rs_scale;
        if (scale_eff == 0.0) return;
        const p: gpu.ClsParams = .{
            .a_off = entry.b_off,
            .m = rows,
            .n = entry.d_out,
            .r = entry.rank,
            .x_off = 0,
            .x_stride = entry.rank,
            .y_off = y_off + row0 * y_stride,
            .y_stride = y_stride,
            .scale = scale_eff,
        };
        const tt: u32 = if (rows == 1) 1 else 4;
        const m_tiles: usize = (rows + tt - 1) / tt;
        const n_tiles: usize = (entry.d_out + 255) / 256;
        try gpu.dispatch(
            ctx,
            "mk_cls_lora_b_add_i8",
            &.{ self.buf_mid, self.buf_weights, arena_buf },
            &p,
            m_tiles * n_tiles * 256,
            256,
        );
    }

    /// Convenience O(1) hook for `Engine.forward`: runs A then B_add iff `op_idx` is bound.
    pub fn applyIfBound(
        self: *const ClsLoraBinding,
        ctx: metal.Context,
        op_idx: u32,
        arena_buf: metal.Buffer,
        x_off: u32,
        x_stride: u32,
        y_off: u32,
        y_stride: u32,
        row0: u32,
        rows: u32,
    ) !bool {
        const entry = self.lookup(op_idx) orelse return false;
        try self.applyForwardA(ctx, entry, arena_buf, x_off, x_stride, row0, rows);
        try self.applyForwardBAdd(ctx, entry, arena_buf, y_off, y_stride, row0, rows);
        return true;
    }
};

// ---------------------------------------------------------------------------
// OnlineTttTrainer: Native Metal Last-K Residual-Direct Online-TTT
// ---------------------------------------------------------------------------

pub const TrainChunkResult = struct {
    ran: bool = false,
    skipped_low_loss: bool = false,
    skipped_low_novelty: bool = false,
    skipped_no_active: bool = false,
    novelty: f32 = 1.0,
    eff_lr: f32 = 0.0,
    peak_frob: f32 = 0.0,
    clamps: u32 = 0,
};

pub const TrainerSlot = struct {
    spec: TargetSpec,
    buf_a: metal.Buffer,
    buf_b: metal.Buffer,
    buf_ma: metal.Buffer,
    buf_va: metal.Buffer,
    buf_mb: metal.Buffer,
    buf_vb: metal.Buffer,
    buf_da: metal.Buffer,
    buf_db: metal.Buffer,

    pub fn deinit(self: *TrainerSlot) void {
        self.buf_a.deinit();
        self.buf_b.deinit();
        self.buf_ma.deinit();
        self.buf_va.deinit();
        self.buf_mb.deinit();
        self.buf_vb.deinit();
        self.buf_da.deinit();
        self.buf_db.deinit();
    }
};

pub const OnlineTttTrainer = struct {
    gpa: std.mem.Allocator,
    cfg: config.Config,
    rank: u32,
    rs_scale: f32,
    hidden_dim: u32,
    vocab_size: u32,
    max_chunk_tokens: u32,
    slots: []TrainerSlot,
    post_norm_weights: []?weights.Weight,
    buf_dx_norm: metal.Buffer,
    buf_dh: metal.Buffer,
    buf_dy_target: metal.Buffer,
    buf_u: metal.Buffer,
    buf_du: metal.Buffer,
    seen_shingles: std.AutoHashMap(u64, void),
    step: u32 = 0,
    steps_run: u32 = 0,
    chunks_skipped: u32 = 0,
    trust_clamps: u32 = 0,
    peak_frob: f32 = 0.0,

    pub fn init(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.Config,
        targets: []const TargetSpec,
        max_chunk_tokens: u32,
        hidden_dim: u32,
        vocab_size: u32,
        seed: u64,
        bound_weights: []const weights.Weight,
    ) !OnlineTttTrainer {
        var selected: std.ArrayList(TargetSpec) = .empty;
        defer selected.deinit(gpa);
        for (targets) |t| {
            if (!t.is_residual_direct) continue;
            if (selected.items.len >= cfg.ttt_layers) break;
            if (t.d_out != hidden_dim) continue;
            try selected.append(gpa, t);
        }

        const rank = planRank(cfg, selected.items);
        const rs_scale: f32 = if (rank > 0) cfg.ttt_alpha / @sqrt(@as(f32, @floatFromInt(rank))) else 0.0;

        const n_slots: usize = if (rank > 0) selected.items.len else 0;
        const slots = try gpa.alloc(TrainerSlot, n_slots);
        var built: usize = 0;
        errdefer {
            for (slots[0..built]) |*s| s.deinit();
            gpa.free(slots);
        }
        const post_norm_weights = try gpa.alloc(?weights.Weight, n_slots);
        errdefer gpa.free(post_norm_weights);
        @memset(post_norm_weights, null);

        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        for (0..n_slots) |i| {
            const spec = selected.items[i];
            if (spec.post_norm_op != null) {
                if (spec.post_norm_weight) |wid| {
                    if (wid >= bound_weights.len) return error.InvalidWeight;
                    post_norm_weights[i] = bound_weights[wid];
                }
            }

            const a_elems = @as(usize, rank) * @as(usize, spec.d_in);
            const b_elems = @as(usize, spec.d_out) * @as(usize, rank);

            const buf_a = try ctx.alloc(a_elems);
            errdefer buf_a.deinit();
            const buf_b = try ctx.alloc(b_elems);
            errdefer buf_b.deinit();
            const buf_ma = try ctx.alloc(a_elems);
            errdefer buf_ma.deinit();
            const buf_va = try ctx.alloc(a_elems);
            errdefer buf_va.deinit();
            const buf_mb = try ctx.alloc(b_elems);
            errdefer buf_mb.deinit();
            const buf_vb = try ctx.alloc(b_elems);
            errdefer buf_vb.deinit();
            const buf_da = try ctx.alloc(a_elems);
            errdefer buf_da.deinit();
            const buf_db = try ctx.alloc(b_elems);
            errdefer buf_db.deinit();

            // Deterministic Kaiming-normal init for A (1 / sqrt(d_in)), exact zeros for B.
            const inv_sqrt_din: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(spec.d_in)));
            for (buf_a.floats()[0..a_elems]) |*v| {
                v.* = rand.floatNorm(f32) * inv_sqrt_din;
            }
            try buf_b.zero(ctx);
            try buf_ma.zero(ctx);
            try buf_va.zero(ctx);
            try buf_mb.zero(ctx);
            try buf_vb.zero(ctx);
            try buf_da.zero(ctx);
            try buf_db.zero(ctx);

            slots[i] = .{
                .spec = spec,
                .buf_a = buf_a,
                .buf_b = buf_b,
                .buf_ma = buf_ma,
                .buf_va = buf_va,
                .buf_mb = buf_mb,
                .buf_vb = buf_vb,
                .buf_da = buf_da,
                .buf_db = buf_db,
            };
            built += 1;
        }

        var max_d_out: u32 = hidden_dim;
        for (slots) |s| {
            if (s.spec.d_out > max_d_out) max_d_out = s.spec.d_out;
        }

        const hd_elems = @max(@as(usize, 1), @as(usize, max_chunk_tokens) * @as(usize, hidden_dim));
        const dy_target_elems = @max(@as(usize, 1), @as(usize, max_chunk_tokens) * @as(usize, max_d_out));
        const ur_elems = @max(@as(usize, 1), @as(usize, max_chunk_tokens) * @as(usize, @max(rank, 1)));
        const buf_dx_norm = try ctx.alloc(hd_elems);
        errdefer buf_dx_norm.deinit();
        const buf_dh = try ctx.alloc(hd_elems);
        errdefer buf_dh.deinit();
        const buf_dy_target = try ctx.alloc(dy_target_elems);
        errdefer buf_dy_target.deinit();
        const buf_u = try ctx.alloc(ur_elems);
        errdefer buf_u.deinit();
        const buf_du = try ctx.alloc(ur_elems);
        errdefer buf_du.deinit();

        return .{
            .gpa = gpa,
            .cfg = cfg,
            .rank = rank,
            .rs_scale = rs_scale,
            .hidden_dim = hidden_dim,
            .vocab_size = vocab_size,
            .max_chunk_tokens = max_chunk_tokens,
            .slots = slots,
            .post_norm_weights = post_norm_weights,
            .buf_dx_norm = buf_dx_norm,
            .buf_dh = buf_dh,
            .buf_dy_target = buf_dy_target,
            .buf_u = buf_u,
            .buf_du = buf_du,
            .seen_shingles = std.AutoHashMap(u64, void).init(gpa),
        };
    }

    pub fn deinit(self: *OnlineTttTrainer) void {
        for (self.slots) |*s| s.deinit();
        self.gpa.free(self.slots);
        self.gpa.free(self.post_norm_weights);
        self.buf_dx_norm.deinit();
        self.buf_dh.deinit();
        self.buf_dy_target.deinit();
        self.buf_u.deinit();
        self.buf_du.deinit();
        self.seen_shingles.deinit();
        self.* = undefined;
    }

    /// Apply current FP32 training LoRA weights in forward for `op_idx` if present.
    pub fn applyForwardF32(
        self: *const OnlineTttTrainer,
        ctx: metal.Context,
        op_idx: u32,
        arena_buf: metal.Buffer,
        x_off: u32,
        x_stride: u32,
        y_off: u32,
        y_stride: u32,
        row0: u32,
        rows: u32,
    ) !bool {
        if (self.rank == 0 or rows == 0) return false;
        if (rows > self.max_chunk_tokens) return error.ChunkTooLarge;
        for (self.slots) |slot| {
            if (slot.spec.op_idx != op_idx) continue;
            try dispatchLoraAF32(
                ctx,
                arena_buf,
                slot.buf_a,
                self.buf_u,
                rows,
                slot.spec.d_in,
                self.rank,
                x_off + row0 * x_stride,
                x_stride,
                0,
                0,
                self.rank,
                1.0,
            );
            try dispatchLoraBAddF32(
                ctx,
                self.buf_u,
                slot.buf_b,
                arena_buf,
                rows,
                slot.spec.d_out,
                self.rank,
                0,
                self.rank,
                0,
                y_off + row0 * y_stride,
                y_stride,
                self.rs_scale,
            );
            return true;
        }
        return false;
    }

    /// Run one native Metal Online-TTT backward + AdamW + Frobenius trust-region step
    /// across all selected top-K residual-direct targets:
    ///   `mk_cls_ce_dlogits -> mk_cls_lmhead_dx -> mk_cls_rmsnorm_bwd -> mk_cls_lora_bwd_ab -> mk_cls_adamw_step -> clampFrobeniusCpu`
    pub fn trainChunk(
        self: *OnlineTttTrainer,
        ctx: metal.Context,
        logits_buf: metal.Buffer,
        targets_buf: metal.Buffer,
        active_buf: metal.Buffer,
        h_final_buf: metal.Buffer,
        saved_xs: []const metal.Buffer,
        saved_os: []const ?metal.Buffer,
        lm_head_weight: weights.Weight,
        norm_weight: ?weights.Weight,
        norm_eps: f32,
        add_one: bool,
        has_final_norm: bool,
        weight_buf: ?metal.Buffer,
        chunk_loss: f32,
        n_active_chunks: u32,
        m: u32,
        chunk_tokens: ?[]const u32,
    ) !TrainChunkResult {
        if (self.slots.len == 0 or self.rank == 0 or m == 0) {
            return .{};
        }
        if (m > self.max_chunk_tokens) return error.ChunkTooLarge;
        if (saved_xs.len != self.slots.len) return error.TargetCountMismatch;
        if (saved_os.len != 0 and saved_os.len != self.slots.len) return error.TargetCountMismatch;

        // Synaptic habituation: low-loss skip.
        if (chunk_loss < self.cfg.ttt_loss_min) {
            self.chunks_skipped += 1;
            return .{ .skipped_low_loss = true };
        }

        // Synaptic habituation: 8-token shingle novelty skip.
        var novelty: f32 = 1.0;
        if (chunk_tokens) |toks| {
            novelty = try shingleNovelty(&self.seen_shingles, toks);
            if (novelty < self.cfg.ttt_novelty_min) {
                self.chunks_skipped += 1;
                return .{ .skipped_low_novelty = true, .novelty = novelty };
            }
        }

        // Count active non-masked rows to form exact inv_n = 1 / n_active.
        const targets_u32 = targets_buf.structs(u32);
        const active_u32 = active_buf.structs(u32);
        var n_active: u32 = 0;
        for (0..m) |r| {
            if (active_u32[r] != 0 and targets_u32[r] < self.vocab_size) {
                n_active += 1;
            }
        }
        if (n_active == 0) {
            self.chunks_skipped += 1;
            return .{ .skipped_no_active = true, .novelty = novelty };
        }

        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_active));
        const eff_lr = effectiveLr(self.cfg, @floatFromInt(@max(n_active_chunks, 1)));
        self.step += 1;

        // 1. In-place cross-entropy backward: logits -> dlogits [m, V]
        try dispatchCeDlogits(
            ctx,
            logits_buf,
            targets_buf,
            active_buf,
            m,
            self.vocab_size,
            0,
            self.vocab_size,
            inv_n,
        );

        // 2. LM-head backward: dX_norm [m, D] = dlogits [m, V] @ W_lm_head [V, D]
        try dispatchLmHeadDx(
            ctx,
            lm_head_weight,
            logits_buf,
            self.buf_dx_norm,
            m,
            self.hidden_dim,
            self.vocab_size,
            0,
            self.vocab_size,
            0,
            self.hidden_dim,
        );

        // 3. Final RMSNorm backward: dH [m, D] (or identity blitCopy when model has no final RMSNorm).
        const fallback_w = weight_buf orelse lm_head_weight.buffer;
        if (has_final_norm) {
            try dispatchRmsNormBwd(
                ctx,
                h_final_buf,
                self.buf_dx_norm,
                norm_weight,
                fallback_w,
                self.buf_dh,
                m,
                self.hidden_dim,
                0,
                self.hidden_dim,
                0,
                self.hidden_dim,
                0,
                self.hidden_dim,
                norm_eps,
                add_one,
            );
        } else {
            const copy_bytes = @as(usize, m) * @as(usize, self.hidden_dim) * @sizeOf(f32);
            try ctx.blitCopy(self.buf_dx_norm, 0, self.buf_dh, 0, copy_bytes);
        }

        // 4. Residual-direct LoRA backward (+ optional LFM3 post_operator_norm sandwich RMSNorm backward)
        //    + AdamW step for every selected target slot.
        for (self.slots, 0..) |slot, i| {
            var dy_buf = self.buf_dh;
            var dy_stride = self.hidden_dim;
            if (slot.spec.post_norm_op != null) {
                const saved_o = (if (i < saved_os.len) saved_os[i] else null) orelse return error.MissingPostNormCapture;
                try dispatchRmsNormBwd(
                    ctx,
                    saved_o,
                    self.buf_dh,
                    self.post_norm_weights[i],
                    fallback_w,
                    self.buf_dy_target,
                    m,
                    slot.spec.d_out,
                    0,
                    slot.spec.d_out,
                    0,
                    self.hidden_dim,
                    0,
                    slot.spec.d_out,
                    slot.spec.post_norm_eps,
                    slot.spec.post_norm_add_one,
                );
                dy_buf = self.buf_dy_target;
                dy_stride = slot.spec.d_out;
            }

            try dispatchLoraBwdAb(
                ctx,
                saved_xs[i],
                dy_buf,
                slot.buf_a,
                slot.buf_b,
                self.buf_u,
                self.buf_du,
                slot.buf_da,
                slot.buf_db,
                m,
                slot.spec.d_in,
                slot.spec.d_out,
                self.rank,
                0,
                slot.spec.d_in,
                0,
                dy_stride,
                self.rs_scale,
                true,
            );

            const a_elems: u32 = self.rank * slot.spec.d_in;
            const b_elems: u32 = slot.spec.d_out * self.rank;
            try dispatchAdamwStep(
                ctx,
                slot.buf_a,
                slot.buf_da,
                slot.buf_ma,
                slot.buf_va,
                a_elems,
                self.step,
                eff_lr,
                0.9,
                0.999,
                1e-8,
                0.0,
            );
            try dispatchAdamwStep(
                ctx,
                slot.buf_b,
                slot.buf_db,
                slot.buf_mb,
                slot.buf_vb,
                b_elems,
                self.step,
                eff_lr,
                0.9,
                0.999,
                1e-8,
                0.0,
            );
        }

        try ctx.finish();

        // 5. Exact Gram-trace Frobenius trust-region clamp on unified memory.
        var clamps: u32 = 0;
        var chunk_peak_frob: f32 = 0.0;
        for (self.slots) |slot| {
            const a_elems = @as(usize, self.rank) * @as(usize, slot.spec.d_in);
            const b_elems = @as(usize, slot.spec.d_out) * @as(usize, self.rank);
            const a_slice = slot.buf_a.floats()[0..a_elems];
            const b_slice = slot.buf_b.floats()[0..b_elems];
            const before = frobeniusNormCpu(a_slice, b_slice, self.rank, slot.spec.d_in, slot.spec.d_out, self.rs_scale);
            const after = clampFrobeniusCpu(a_slice, b_slice, self.rank, slot.spec.d_in, slot.spec.d_out, self.rs_scale, self.cfg.ttt_frob_clamp);
            if (before > self.cfg.ttt_frob_clamp) clamps += 1;
            if (after > chunk_peak_frob) chunk_peak_frob = after;
        }

        self.steps_run += 1;
        self.trust_clamps += clamps;
        if (chunk_peak_frob > self.peak_frob) self.peak_frob = chunk_peak_frob;

        return .{
            .ran = true,
            .novelty = novelty,
            .eff_lr = eff_lr,
            .peak_frob = chunk_peak_frob,
            .clamps = clamps,
        };
    }

    /// Apply final pre-pack trust-region clamp (3% INT8 quantization headroom) and pack
    /// all trained LoRA adapters into a `cartridge.PackedNeocortexBlob`.
    pub fn finalizeToBlob(self: *OnlineTttTrainer, a: std.mem.Allocator) !cartridge.PackedNeocortexBlob {
        if (self.slots.len == 0 or self.rank == 0) {
            return .{
                .rank = self.rank,
                .alpha = self.cfg.ttt_alpha,
                .target_count = 0,
                .payload = &.{},
            };
        }

        const prepack_cap = self.cfg.ttt_frob_clamp * 0.97;
        const tws = try a.alloc(TargetWeights, self.slots.len);
        defer a.free(tws);

        for (self.slots, 0..) |slot, i| {
            const a_elems = @as(usize, self.rank) * @as(usize, slot.spec.d_in);
            const b_elems = @as(usize, slot.spec.d_out) * @as(usize, self.rank);
            const a_slice = slot.buf_a.floats()[0..a_elems];
            const b_slice = slot.buf_b.floats()[0..b_elems];
            _ = clampFrobeniusCpu(a_slice, b_slice, self.rank, slot.spec.d_in, slot.spec.d_out, self.rs_scale, prepack_cap);
            tws[i] = .{
                .op_idx = slot.spec.op_idx,
                .d_in = slot.spec.d_in,
                .d_out = slot.spec.d_out,
                .rank = self.rank,
                .a_f32 = a_slice,
                .b_f32 = b_slice,
            };
        }

        return packToBlob(a, tws, self.rank, self.cfg.ttt_alpha);
    }
};

// ---------------------------------------------------------------------------
// Unit & Headless Metal GPU Verification Tests
// ---------------------------------------------------------------------------

fn testBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn testFromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "Gram-trace Frobenius norm matches brute-force B@A to <1e-6 and clamp enforces <=0.15 strictly" {
    const gpa = std.testing.allocator;
    const r: u32 = 8;
    const d_in: u32 = 37;
    const d_out: u32 = 53;
    const rs_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(r)));

    const a_mat = try gpa.alloc(f32, r * d_in);
    defer gpa.free(a_mat);
    const b_mat = try gpa.alloc(f32, d_out * r);
    defer gpa.free(b_mat);

    var prng = std.Random.DefaultPrng.init(2026);
    for (a_mat) |*v| v.* = prng.random().floatNorm(f32) * 0.4;
    for (b_mat) |*v| v.* = prng.random().floatNorm(f32) * 0.4;

    // Brute-force ||rs_scale * (B @ A)||_F in f64.
    var sum_sq: f64 = 0.0;
    for (0..d_out) |n| {
        for (0..d_in) |k| {
            var dot_v: f64 = 0.0;
            for (0..r) |rr| {
                dot_v += @as(f64, b_mat[n * r + rr]) * @as(f64, a_mat[rr * d_in + k]);
            }
            const scaled = @as(f64, rs_scale) * dot_v;
            sum_sq += scaled * scaled;
        }
    }
    const brute_frob: f64 = @sqrt(sum_sq);
    const gram_frob = frobeniusNormCpu(a_mat, b_mat, r, d_in, d_out, rs_scale);

    try std.testing.expect(brute_frob > 0.15);
    try std.testing.expect(@abs(brute_frob - @as(f64, gram_frob)) < 1e-6);

    const clamped = clampFrobeniusCpu(a_mat, b_mat, r, d_in, d_out, rs_scale, 0.15);
    try std.testing.expect(clamped <= 0.15);
    try std.testing.expect(@abs(clamped - 0.15) < 1e-5);

    // Verify brute-force Frobenius after clamp is ALSO strictly <= 0.15.
    var sum_sq_after: f64 = 0.0;
    for (0..d_out) |n| {
        for (0..d_in) |k| {
            var dot_v: f64 = 0.0;
            for (0..r) |rr| {
                dot_v += @as(f64, b_mat[n * r + rr]) * @as(f64, a_mat[rr * d_in + k]);
            }
            const scaled = @as(f64, rs_scale) * dot_v;
            sum_sq_after += scaled * scaled;
        }
    }
    try std.testing.expect(@sqrt(sum_sq_after) <= 0.15);

    // Calling clamp again when already <= 0.15 is a no-op.
    const second = clampFrobeniusCpu(a_mat, b_mat, r, d_in, d_out, rs_scale, 0.15);
    try std.testing.expectApproxEqAbs(clamped, second, 1e-7);
}

test "shingle novelty skip, length-invariant LR schedule, INT8 pack/unpack, target discovery, router guard, and rank plan" {
    const gpa = std.testing.allocator;
    const cfg: config.Config = .{};

    // 1. Shingle novelty habituation.
    var seen = std.AutoHashMap(u64, void).init(gpa);
    defer seen.deinit();

    var chunk1: [32]u32 = undefined;
    var chunk2_new: [32]u32 = undefined;
    for (0..32) |i| {
        chunk1[i] = @intCast(100 + i);
        chunk2_new[i] = @intCast(500 + i);
    }

    const nov1 = try shingleNovelty(&seen, &chunk1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), nov1, 1e-6);
    try std.testing.expect(!shouldSkipChunk(cfg, nov1, 1.2));

    // Exact repeat of chunk1 has novelty 0.0 < 0.08 -> skipped!
    const nov_rep = try shingleNovelty(&seen, &chunk1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), nov_rep, 1e-6);
    try std.testing.expect(shouldSkipChunk(cfg, nov_rep, 2.0));

    // Low loss < 0.35 -> skipped even with novelty 1.0!
    const nov2 = try shingleNovelty(&seen, &chunk2_new);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), nov2, 1e-6);
    try std.testing.expect(shouldSkipChunk(cfg, nov2, 0.34));

    // 2. Length-invariant LR schedule.
    try std.testing.expectApproxEqAbs(cfg.ttt_lr, effectiveLr(cfg, 1.0), 1e-7);
    try std.testing.expectApproxEqAbs(cfg.ttt_lr, effectiveLr(cfg, 4.0), 1e-7);
    try std.testing.expectApproxEqAbs(cfg.ttt_lr * 0.5, effectiveLr(cfg, 8.0), 1e-7);
    try std.testing.expectApproxEqAbs(cfg.ttt_lr * 0.25, effectiveLr(cfg, 16.0), 1e-7);

    // 3. Symmetric INT8 pack / unpack roundtrip.
    var prng = std.Random.DefaultPrng.init(77);
    const r: u32 = 4;
    const d_in: u32 = 16;
    const d_out: u32 = 12;
    var a_orig: [r * d_in]f32 = undefined;
    var b_orig: [d_out * r]f32 = undefined;
    for (&a_orig) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
    for (&b_orig) |*v| v.* = prng.random().floatNorm(f32) * 0.10;

    const tw = [_]TargetWeights{.{
        .op_idx = 7,
        .d_in = d_in,
        .d_out = d_out,
        .rank = r,
        .a_f32 = &a_orig,
        .b_f32 = &b_orig,
    }};
    var blob = try packToBlob(gpa, &tw, r, 1.5);
    defer blob.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 1), blob.target_count);
    try std.testing.expectEqual(@as(usize, target_header_bytes + r * (d_in + d_out)), blob.payload.len);

    const unpacked = try unpackFromBlob(gpa, &blob);
    defer freeUnpackedTargets(gpa, unpacked);
    try std.testing.expectEqual(@as(usize, 1), unpacked.len);
    try std.testing.expectEqual(@as(u32, 7), unpacked[0].op_idx);
    try std.testing.expectEqual(d_in, unpacked[0].d_in);
    try std.testing.expectEqual(d_out, unpacked[0].d_out);
    try std.testing.expectEqual(r, unpacked[0].rank);

    for (a_orig, unpacked[0].a_f32) |orig, rec| {
        try std.testing.expect(@abs(orig - rec) <= unpacked[0].scale_a * 0.501);
    }
    for (b_orig, unpacked[0].b_f32) |orig, rec| {
        try std.testing.expect(@abs(orig - rec) <= unpacked[0].scale_b * 0.501);
    }

    // 4. Target discovery + FP32 router guard + rank planning.
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const tok = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const h = try b.state(.{ .name = "h", .kind = .scratch, .width = 16 });
    const q = try b.state(.{ .name = "q", .kind = .scratch, .width = 16 });
    const rlog = try b.state(.{ .name = "rlog", .kind = .scratch, .width = 8 });
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = 32 });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    const w_emb = try b.weight("model.embed_tokens.weight", &.{ 32, 16 });
    const w_q0 = try b.weight("model.layers.0.self_attn.q_proj.weight", &.{ 16, 16 });
    const w_o0 = try b.weight("model.layers.0.self_attn.o_proj.weight", &.{ 16, 16 });
    const w_gate0 = try b.weight("model.layers.0.mlp.gate.weight", &.{ 8, 16 });
    const w_qkv1 = try b.weight("model.layers.1.linear_attn.in_proj_qkv.weight", &.{ 16, 16 });
    const w_out1 = try b.weight("model.layers.1.linear_attn.out_proj.weight", &.{ 16, 16 });

    try b.op(.{ .embed = .{ .table = w_emb, .tokens = b.view(tok), .out = b.view(h) } });
    try b.op(.{ .linear = .{ .w = w_q0, .x = b.view(h), .out = b.view(q) } });
    try b.op(.{ .linear = .{ .w = w_o0, .x = b.view(q), .out = b.view(h) } });
    try b.op(.{ .linear = .{ .w = w_gate0, .x = b.view(h), .out = b.view(rlog) } });
    try b.op(.{ .linear = .{ .w = w_qkv1, .x = b.view(h), .out = b.view(q) } });
    try b.op(.{ .linear = .{ .w = w_out1, .x = b.view(q), .out = b.view(h) } });
    const head = b.mark();
    try b.op(.{ .linear = .{ .w = w_emb, .x = b.view(h), .out = b.view(logits) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    var prog = try b.finish(.{ .model_type = "tiny_cls", .vocab = 32, .eos = &.{0}, .max_context = 64 }, head, b.view(tok), b.view(logits), b.view(next));
    defer prog.deinit();

    const routers = try verifyFp32Routers(&prog);
    try std.testing.expectEqual(@as(u32, 1), routers);

    const discovered = try discoverTargets(gpa, &prog, 1);
    defer gpa.free(discovered);
    // 4 matching targets (q_proj, o_proj, in_proj_qkv, out_proj); router excluded; deepest-first.
    try std.testing.expectEqual(@as(usize, 4), discovered.len);
    try std.testing.expectEqual(@as(u32, 5), discovered[0].op_idx); // layer 1 out_proj
    try std.testing.expect(discovered[0].is_residual_direct);
    try std.testing.expectEqual(@as(u32, 4), discovered[1].op_idx); // layer 1 in_proj_qkv
    try std.testing.expect(!discovered[1].is_residual_direct);
    try std.testing.expectEqual(@as(u32, 2), discovered[2].op_idx); // layer 0 o_proj (exceeds max_layers_for_ttt=1)
    try std.testing.expect(!discovered[2].is_residual_direct);

    // Rank planning respects neoBudgetBytes strictly.
    var tight_cfg = cfg;
    tight_cfg.budget_bytes = 1024; // neoBudgetBytes = 922 B
    const planned_r = planRank(tight_cfg, discovered);
    try std.testing.expectEqual(@as(u32, 6), planned_r);
    try std.testing.expect(serializedPayloadBytes(discovered, planned_r) <= plan.neoBudgetBytes(tight_cfg.budget_bytes));
    try std.testing.expect(serializedPayloadBytes(discovered, planned_r + 1) > plan.neoBudgetBytes(tight_cfg.budget_bytes));
}

test "Metal mk_cls_stage1_telemetry matches exact CPU f64 (nll_bits, entropy_bits, p1..p4)" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    const M: u32 = 5;
    const V: u32 = 1031; // non-power-of-2, > 256 to exercise multi-stride reduction
    const stride: u32 = 1040;
    const x_off: u32 = 7;

    const logits_buf = try ctx.alloc(x_off + M * stride);
    defer logits_buf.deinit();
    const targets_buf = try ctx.alloc(M);
    defer targets_buf.deinit();
    const out_buf = try ctx.alloc(M * 6);
    defer out_buf.deinit();

    var prng = std.Random.DefaultPrng.init(314159);
    const lf = logits_buf.floats();
    @memset(lf, 0.0);
    for (0..M) |row| {
        const base = x_off + row * stride;
        for (0..V) |v| {
            lf[base + v] = prng.random().floatNorm(f32) * 2.5 - 1.0;
        }
        // Inject an exact tie on row 1 and a sharp peak on row 2 to verify top-4 tie handling.
        if (row == 1) {
            lf[base + 11] = 9.5;
            lf[base + 777] = 9.5;
            lf[base + 500] = 8.25;
        } else if (row == 2) {
            lf[base + 42] = 25.0;
        }
    }

    const targets = targets_buf.structs(u32);
    targets[0] = 0;
    targets[1] = 777;
    targets[2] = 42;
    targets[3] = V - 1;
    targets[4] = 0xFFFFFFFF; // masked last token

    try dispatchStage1Telemetry(ctx, logits_buf, targets_buf, out_buf, M, V, x_off, stride, 0, 6, 0);
    try ctx.finish();

    const gpu_out = out_buf.floats();
    const log2e: f64 = 1.44269504088896340736;
    const sorted = try gpa.alloc(f64, V);
    defer gpa.free(sorted);

    for (0..M) |row| {
        const base = x_off + row * stride;
        var max_v: f64 = -std.math.inf(f64);
        for (0..V) |v| {
            const val: f64 = lf[base + v];
            sorted[v] = val;
            if (val > max_v) max_v = val;
        }
        std.mem.sort(f64, sorted, {}, std.sort.desc(f64));

        var sum_exp: f64 = 0.0;
        var sum_ve: f64 = 0.0;
        for (0..V) |v| {
            const diff = @as(f64, lf[base + v]) - max_v;
            const e = @exp(diff);
            sum_exp += e;
            sum_ve += diff * e;
        }
        const log_se = @log(sum_exp);
        const h_bits = @max(0.0, (log_se - sum_ve / sum_exp) * log2e);
        const tgt = targets[row];
        const nll_bits: f64 = if (tgt < V)
            @max(0.0, (max_v + log_se - @as(f64, lf[base + tgt])) * log2e)
        else
            0.0;

        const expected = [6]f64{
            nll_bits,
            h_bits,
            @exp(sorted[0] - max_v) / sum_exp,
            @exp(sorted[1] - max_v) / sum_exp,
            @exp(sorted[2] - max_v) / sum_exp,
            @exp(sorted[3] - max_v) / sum_exp,
        };
        for (0..6) |k| {
            const diff = @abs(expected[k] - @as(f64, gpu_out[row * 6 + k]));
            try std.testing.expect(diff < 1e-4);
        }
    }
}

test "Metal mk_cls_lora_a_i8 + mk_cls_lora_b_add_i8 matches CPU reference for M=1 decode and M>1 prefill" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    const K: u32 = 131; // odd K to exercise tail path
    const N: u32 = 277; // > 256 to exercise multi-TG B_add path
    const R: u32 = 9;
    const alpha: f32 = 1.5;
    const op_idx: u32 = 3;

    var prng = std.Random.DefaultPrng.init(9911);
    const a_f32 = try gpa.alloc(f32, R * K);
    defer gpa.free(a_f32);
    const b_f32 = try gpa.alloc(f32, N * R);
    defer gpa.free(b_f32);
    for (a_f32) |*v| v.* = prng.random().floatNorm(f32) * 0.2;
    for (b_f32) |*v| v.* = prng.random().floatNorm(f32) * 0.15;

    const tw = [_]TargetWeights{.{
        .op_idx = op_idx,
        .d_in = K,
        .d_out = N,
        .rank = R,
        .a_f32 = a_f32,
        .b_f32 = b_f32,
    }};
    var blob = try packToBlob(gpa, &tw, R, alpha);
    defer blob.deinit(gpa);

    const unpacked = try unpackFromBlob(gpa, &blob);
    defer freeUnpackedTargets(gpa, unpacked);

    var binding = try ClsLoraBinding.initFromBlob(gpa, ctx, &blob, 8, 8);
    defer binding.deinit();

    const rs_scale: f64 = @as(f64, alpha) / @sqrt(@as(f64, @floatFromInt(R)));
    for ([_]u32{ 1, 5 }) |M| {
        const x_off: u32 = 13;
        const x_stride: u32 = K + 5;
        const y_off: u32 = x_off + M * x_stride + 11;
        const y_stride: u32 = N + 3;
        const arena_buf = try ctx.alloc(y_off + M * y_stride);
        defer arena_buf.deinit();
        const af = arena_buf.floats();
        @memset(af, 0.0);

        const y_init = try gpa.alloc(f32, M * N);
        defer gpa.free(y_init);
        for (0..M) |row| {
            for (0..K) |k| af[x_off + row * x_stride + k] = prng.random().floatNorm(f32);
            for (0..N) |n| {
                const v = prng.random().floatNorm(f32) * 0.5;
                af[y_off + row * y_stride + n] = v;
                y_init[row * N + n] = v;
            }
        }

        const ran = try binding.applyIfBound(ctx, op_idx, arena_buf, x_off, x_stride, y_off, y_stride, 0, M);
        try std.testing.expect(ran);
        try std.testing.expect(!try binding.applyIfBound(ctx, 2, arena_buf, x_off, x_stride, y_off, y_stride, 0, M));
        try ctx.finish();

        // Exact CPU reference using unpacked INT8 weights (exact same dequantized values).
        for (0..M) |row| {
            var h_row: [R]f64 = undefined;
            for (0..R) |rr| {
                var dot_a: f64 = 0.0;
                for (0..K) |k| {
                    dot_a += @as(f64, af[x_off + row * x_stride + k]) * @as(f64, unpacked[0].a_f32[rr * K + k]);
                }
                h_row[rr] = dot_a;
            }
            for (0..N) |n| {
                var dot_b: f64 = 0.0;
                for (0..R) |rr| {
                    dot_b += h_row[rr] * @as(f64, unpacked[0].b_f32[n * R + rr]);
                }
                const expected: f64 = @as(f64, y_init[row * N + n]) + rs_scale * dot_b;
                const actual: f64 = af[y_off + row * y_stride + n];
                try std.testing.expect(@abs(expected - actual) < 1e-4);
            }
        }
    }
}

fn evalBackwardTestLoss(
    M: usize,
    D: usize,
    V: usize,
    K: usize,
    R: usize,
    x: []const f32,
    h_base: []const f32,
    a_f64: []const f64,
    b_f64: []const f64,
    w_norm: []const f32,
    w_lm_dense: []const f32,
    targets: []const u32,
    active: []const u32,
    rs_scale: f64,
    norm_eps: f64,
    add_one: bool,
) f64 {
    var n_active: f64 = 0.0;
    for (0..M) |t| {
        if (active[t] != 0 and targets[t] < V) n_active += 1.0;
    }
    var total_loss: f64 = 0.0;
    var u_row: [16]f64 = undefined;
    var h_row: [128]f64 = undefined;
    var hn_row: [128]f64 = undefined;
    var logits_row: [64]f64 = undefined;

    for (0..M) |t| {
        if (active[t] == 0 or targets[t] >= V) continue;
        for (0..R) |rr| {
            var dot_a: f64 = 0.0;
            for (0..K) |k| dot_a += @as(f64, x[t * K + k]) * a_f64[rr * K + k];
            u_row[rr] = dot_a;
        }
        var ss: f64 = 0.0;
        for (0..D) |d| {
            var dot_b: f64 = 0.0;
            for (0..R) |rr| dot_b += u_row[rr] * b_f64[d * R + rr];
            const hv = @as(f64, h_base[t * D + d]) + rs_scale * dot_b;
            h_row[d] = hv;
            ss += hv * hv;
        }
        const inv_rms = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + norm_eps);
        for (0..D) |d| {
            const we = @as(f64, w_norm[d]) + (if (add_one) @as(f64, 1.0) else @as(f64, 0.0));
            hn_row[d] = h_row[d] * inv_rms * we;
        }
        var max_l: f64 = -std.math.inf(f64);
        for (0..V) |v| {
            var dot_l: f64 = 0.0;
            for (0..D) |d| dot_l += hn_row[d] * @as(f64, w_lm_dense[v * D + d]);
            logits_row[v] = dot_l;
            if (dot_l > max_l) max_l = dot_l;
        }
        var se: f64 = 0.0;
        for (0..V) |v| se += @exp(logits_row[v] - max_l);
        total_loss += (max_l + @log(se) - logits_row[targets[t]]);
    }
    return total_loss / n_active;
}

test "Metal finite-difference gradient check: CE -> lmhead_dx (Q4_g64 AND f32) -> rmsnorm_bwd -> lora_bwd_ab + AdamW" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    const M: u32 = 4;
    const D: u32 = 64;
    const V: u32 = 32;
    const K: u32 = 48;
    const R: u32 = 4;
    const rs_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(R)));
    const norm_eps: f32 = 1e-5;

    var prng = std.Random.DefaultPrng.init(4242);

    const x_buf = try ctx.alloc(M * K);
    defer x_buf.deinit();
    const h_base_host = try gpa.alloc(f32, M * D);
    defer gpa.free(h_base_host);
    const h_buf = try ctx.alloc(M * D);
    defer h_buf.deinit();
    const a_buf = try ctx.alloc(R * K);
    defer a_buf.deinit();
    const b_buf = try ctx.alloc(D * R);
    defer b_buf.deinit();
    const u_buf = try ctx.alloc(M * R);
    defer u_buf.deinit();
    const du_buf = try ctx.alloc(M * R);
    defer du_buf.deinit();
    const da_buf = try ctx.alloc(R * K);
    defer da_buf.deinit();
    const db_buf = try ctx.alloc(D * R);
    defer db_buf.deinit();
    const logits_buf = try ctx.alloc(M * V);
    defer logits_buf.deinit();
    const dx_norm_buf = try ctx.alloc(M * D);
    defer dx_norm_buf.deinit();
    const dh_buf = try ctx.alloc(M * D);
    defer dh_buf.deinit();
    const targets_buf = try ctx.alloc(M);
    defer targets_buf.deinit();
    const active_buf = try ctx.alloc(M);
    defer active_buf.deinit();
    const norm_w_buf = try ctx.alloc(D);
    defer norm_w_buf.deinit();

    for (x_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
    for (h_base_host) |*v| v.* = prng.random().floatNorm(f32) * 0.6;
    for (a_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
    for (b_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
    for (norm_w_buf.floats()) |*v| v.* = 0.8 + prng.random().floatNorm(f32) * 0.15;

    const targets = targets_buf.structs(u32);
    const active = active_buf.structs(u32);
    targets[0] = 5;
    targets[1] = 17;
    targets[2] = 29;
    targets[3] = 0xFFFFFFFF;
    active[0] = 1;
    active[1] = 1;
    active[2] = 1;
    active[3] = 0;

    // Build BOTH an f32 lm_head AND a Q4_g64 MLX-affine lm_head.
    const w_f32_buf = try ctx.alloc(V * D);
    defer w_f32_buf.deinit();
    for (w_f32_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.3;

    const group_sz: usize = 64;
    const w_q4_buf = try ctx.alloc(V * D / 8);
    defer w_q4_buf.deinit();
    const s_q4_buf = try ctx.alloc((V * D / group_sz + 1) / 2);
    defer s_q4_buf.deinit();
    const b_q4_buf = try ctx.alloc((V * D / group_sz + 1) / 2);
    defer b_q4_buf.deinit();
    const q4_dense = try gpa.alloc(f32, V * D);
    defer gpa.free(q4_dense);

    const q4_words = w_q4_buf.structs(u32);
    @memset(q4_words, 0);
    const scales_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s_q4_buf.floats()));
    const biases_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(b_q4_buf.floats()));
    for (0..V * D / group_sz) |g| {
        scales_u16[g] = testBf16(0.02 + 0.04 * prng.random().float(f32));
        biases_u16[g] = testBf16(-0.25 + 0.1 * prng.random().float(f32));
    }
    for (0..V * D) |idx| {
        const code: u32 = prng.random().uintLessThan(u32, 16);
        q4_words[idx / 8] |= code << @intCast((idx % 8) * 4);
        q4_dense[idx] = @as(f32, @floatFromInt(code)) * testFromBf16(scales_u16[idx / group_sz]) + testFromBf16(biases_u16[idx / group_sz]);
    }

    const shape_lm = [_]usize{ V, D };
    const shape_norm = [_]usize{D};
    const norm_weight: weights.Weight = .{
        .buffer = norm_w_buf,
        .tensor = .{ .dtype = .f32, .shape = &shape_norm, .offset = 0, .len = D * 4 },
        .quant = null,
    };
    const lm_f32: weights.Weight = .{
        .buffer = w_f32_buf,
        .tensor = .{ .dtype = .f32, .shape = &shape_lm, .offset = 0, .len = V * D * 4 },
        .quant = null,
    };
    const lm_q4: weights.Weight = .{
        .buffer = w_q4_buf,
        .tensor = .{ .dtype = .u32, .shape = &shape_lm, .offset = 0, .len = V * D / 2 },
        .quant = .{
            .scales = s_q4_buf,
            .biases = b_q4_buf,
            .scale_offset = 0,
            .bias_offset = 0,
            .scale_dtype = 2,
            .bias_dtype = 2,
            .bits = 4,
            .group_size = 64,
        },
    };

    const a_f64 = try gpa.alloc(f64, R * K);
    defer gpa.free(a_f64);
    const b_f64 = try gpa.alloc(f64, D * R);
    defer gpa.free(b_f64);
    for (a_buf.floats(), a_f64) |v, *d| d.* = v;
    for (b_buf.floats(), b_f64) |v, *d| d.* = v;

    const Case = struct { w: weights.Weight, dense: []const f32, add_one: bool };
    const cases = [_]Case{
        .{ .w = lm_f32, .dense = w_f32_buf.floats(), .add_one = false },
        .{ .w = lm_q4, .dense = q4_dense, .add_one = true },
    };

    for (cases) |tc| {
        // Compute forward H on GPU via mk_cls_lora_a_f32 + mk_cls_lora_b_add_f32.
        @memcpy(h_buf.floats(), h_base_host);
        try dispatchLoraAF32(ctx, x_buf, a_buf, u_buf, M, K, R, 0, K, 0, 0, R, 1.0);
        try dispatchLoraBAddF32(ctx, u_buf, b_buf, h_buf, M, D, R, 0, R, 0, 0, D, rs_scale);
        try ctx.finish();

        // Populate exact forward logits from H.
        const hf = h_buf.floats();
        const lf = logits_buf.floats();
        const nw = norm_w_buf.floats();
        for (0..M) |t| {
            var ss: f64 = 0.0;
            for (0..D) |d| ss += @as(f64, hf[t * D + d]) * @as(f64, hf[t * D + d]);
            const inv_rms = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + @as(f64, norm_eps));
            for (0..V) |v| {
                var dot_v: f64 = 0.0;
                for (0..D) |d| {
                    const we = @as(f64, nw[d]) + (if (tc.add_one) @as(f64, 1.0) else @as(f64, 0.0));
                    dot_v += @as(f64, hf[t * D + d]) * inv_rms * we * @as(f64, tc.dense[v * D + d]);
                }
                lf[t * V + v] = @floatCast(dot_v);
            }
        }

        // Run full backward chain on Metal GPU.
        const inv_n: f32 = 1.0 / 3.0;
        try dispatchCeDlogits(ctx, logits_buf, targets_buf, active_buf, M, V, 0, V, inv_n);
        try dispatchLmHeadDx(ctx, tc.w, logits_buf, dx_norm_buf, M, D, V, 0, V, 0, D);
        try dispatchRmsNormBwd(ctx, h_buf, dx_norm_buf, norm_weight, w_f32_buf, dh_buf, M, D, 0, D, 0, D, 0, D, norm_eps, tc.add_one);
        try dispatchLoraBwdAb(ctx, x_buf, dh_buf, a_buf, b_buf, u_buf, du_buf, da_buf, db_buf, M, K, D, R, 0, K, 0, D, rs_scale, true);
        try ctx.finish();

        // Verify analytical Metal dA and dB against central finite differences.
        const eps_fd: f64 = 1e-5;
        const da_gpu = da_buf.floats();
        for (0..R * K) |idx| {
            const orig = a_f64[idx];
            a_f64[idx] = orig + eps_fd;
            const l_pos = evalBackwardTestLoss(M, D, V, K, R, x_buf.floats(), h_base_host, a_f64, b_f64, nw, tc.dense, targets, active, rs_scale, norm_eps, tc.add_one);
            a_f64[idx] = orig - eps_fd;
            const l_neg = evalBackwardTestLoss(M, D, V, K, R, x_buf.floats(), h_base_host, a_f64, b_f64, nw, tc.dense, targets, active, rs_scale, norm_eps, tc.add_one);
            a_f64[idx] = orig;

            const num_g = (l_pos - l_neg) / (2.0 * eps_fd);
            const gpu_g: f64 = da_gpu[idx];
            const rel_err = @abs(gpu_g - num_g) / @max(@as(f64, 1e-4), @abs(num_g) + @abs(gpu_g));
            try std.testing.expect(rel_err < 2e-3);
        }

        const db_gpu = db_buf.floats();
        for (0..D * R) |idx| {
            const orig = b_f64[idx];
            b_f64[idx] = orig + eps_fd;
            const l_pos = evalBackwardTestLoss(M, D, V, K, R, x_buf.floats(), h_base_host, a_f64, b_f64, nw, tc.dense, targets, active, rs_scale, norm_eps, tc.add_one);
            b_f64[idx] = orig - eps_fd;
            const l_neg = evalBackwardTestLoss(M, D, V, K, R, x_buf.floats(), h_base_host, a_f64, b_f64, nw, tc.dense, targets, active, rs_scale, norm_eps, tc.add_one);
            b_f64[idx] = orig;

            const num_g = (l_pos - l_neg) / (2.0 * eps_fd);
            const gpu_g: f64 = db_gpu[idx];
            const rel_err = @abs(gpu_g - num_g) / @max(@as(f64, 1e-4), @abs(num_g) + @abs(gpu_g));
            try std.testing.expect(rel_err < 2e-3);
        }
    }

    // Verify mk_cls_adamw_step against exact CPU f64 decoupled AdamW over 3 steps.
    const n_p: u32 = 64;
    const p_buf = try ctx.alloc(n_p);
    defer p_buf.deinit();
    const g_buf = try ctx.alloc(n_p);
    defer g_buf.deinit();
    const m_buf = try ctx.alloc(n_p);
    defer m_buf.deinit();
    const v_buf = try ctx.alloc(n_p);
    defer v_buf.deinit();
    try m_buf.zero(ctx);
    try v_buf.zero(ctx);

    var cpu_p: [n_p]f64 = undefined;
    var cpu_m: [n_p]f64 = @splat(0.0);
    var cpu_v: [n_p]f64 = @splat(0.0);
    for (0..n_p) |i| {
        const pv = prng.random().floatNorm(f32) * 0.5;
        p_buf.floats()[i] = pv;
        cpu_p[i] = pv;
    }

    const lr: f32 = 3e-3;
    const b1: f32 = 0.9;
    const b2: f32 = 0.999;
    const eps_a: f32 = 1e-8;
    const wd: f32 = 1e-2;
    for (1..4) |step_u| {
        const step: u32 = @intCast(step_u);
        for (0..n_p) |i| g_buf.floats()[i] = prng.random().floatNorm(f32) * 0.2;
        try dispatchAdamwStep(ctx, p_buf, g_buf, m_buf, v_buf, n_p, step, lr, b1, b2, eps_a, wd);
        try ctx.finish();

        const bc1 = 1.0 - std.math.pow(f64, @as(f64, b1), @as(f64, @floatFromInt(step)));
        const bc2 = 1.0 - std.math.pow(f64, @as(f64, b2), @as(f64, @floatFromInt(step)));
        for (0..n_p) |i| {
            const g: f64 = g_buf.floats()[i];
            cpu_p[i] *= (1.0 - @as(f64, lr) * @as(f64, wd));
            cpu_m[i] = @as(f64, b1) * cpu_m[i] + (1.0 - @as(f64, b1)) * g;
            cpu_v[i] = @as(f64, b2) * cpu_v[i] + (1.0 - @as(f64, b2)) * g * g;
            cpu_p[i] -= @as(f64, lr) * ((cpu_m[i] / bc1) / (@sqrt(cpu_v[i] / bc2) + @as(f64, eps_a)));
            try std.testing.expect(@abs(cpu_p[i] - @as(f64, p_buf.floats()[i])) < 1e-5);
        }
    }
}

fn evalPostNormBackwardTestLoss(
    M: usize,
    D: usize,
    V: usize,
    K: usize,
    R: usize,
    x: []const f32,
    o_base: []const f32,
    x_res: []const f32,
    a_f64: []const f64,
    b_f64: []const f64,
    w_post_op: []const f32,
    w_final_norm: []const f32,
    w_lm_dense: []const f32,
    targets: []const u32,
    active: []const u32,
    rs_scale: f64,
    post_norm_eps: f64,
    post_norm_add_one: bool,
    final_norm_eps: f64,
    final_norm_add_one: bool,
    has_final_norm: bool,
) f64 {
    var n_active: f64 = 0.0;
    for (0..M) |t| {
        if (active[t] != 0 and targets[t] < V) n_active += 1.0;
    }
    var total_loss: f64 = 0.0;
    var u_row: [16]f64 = undefined;
    var o_row: [128]f64 = undefined;
    var h_row: [128]f64 = undefined;
    var hn_row: [128]f64 = undefined;
    var logits_row: [64]f64 = undefined;

    for (0..M) |t| {
        if (active[t] == 0 or targets[t] >= V) continue;
        for (0..R) |rr| {
            var dot_a: f64 = 0.0;
            for (0..K) |k| dot_a += @as(f64, x[t * K + k]) * a_f64[rr * K + k];
            u_row[rr] = dot_a;
        }
        var ss_o: f64 = 0.0;
        for (0..D) |d| {
            var dot_b: f64 = 0.0;
            for (0..R) |rr| dot_b += u_row[rr] * b_f64[d * R + rr];
            const ov = @as(f64, o_base[t * D + d]) + rs_scale * dot_b;
            o_row[d] = ov;
            ss_o += ov * ov;
        }
        const inv_rms_post = 1.0 / @sqrt(ss_o / @as(f64, @floatFromInt(D)) + post_norm_eps);
        var ss_h: f64 = 0.0;
        for (0..D) |d| {
            const wp = @as(f64, w_post_op[d]) + (if (post_norm_add_one) @as(f64, 1.0) else @as(f64, 0.0));
            const tv = o_row[d] * inv_rms_post * wp;
            const hv = @as(f64, x_res[t * D + d]) + tv;
            h_row[d] = hv;
            ss_h += hv * hv;
        }
        if (has_final_norm) {
            const inv_rms_fin = 1.0 / @sqrt(ss_h / @as(f64, @floatFromInt(D)) + final_norm_eps);
            for (0..D) |d| {
                const wf = @as(f64, w_final_norm[d]) + (if (final_norm_add_one) @as(f64, 1.0) else @as(f64, 0.0));
                hn_row[d] = h_row[d] * inv_rms_fin * wf;
            }
        } else {
            for (0..D) |d| hn_row[d] = h_row[d];
        }
        var max_l: f64 = -std.math.inf(f64);
        for (0..V) |v| {
            var dot_l: f64 = 0.0;
            for (0..D) |d| dot_l += hn_row[d] * @as(f64, w_lm_dense[v * D + d]);
            logits_row[v] = dot_l;
            if (dot_l > max_l) max_l = dot_l;
        }
        var se: f64 = 0.0;
        for (0..V) |v| se += @exp(logits_row[v] - max_l);
        total_loss += (max_l + @log(se) - logits_row[targets[t]]);
    }
    return total_loss / n_active;
}

test "discoverTargets detects LFM3 sandwich post_operator_norm and ignores post-add norms" {
    const gpa = std.testing.allocator;
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();

    const tok = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const x = try b.state(.{ .name = "x", .kind = .scratch, .width = 16 });
    const n = try b.state(.{ .name = "n", .kind = .scratch, .width = 16 });
    const o = try b.state(.{ .name = "o", .kind = .scratch, .width = 16 });
    const t = try b.state(.{ .name = "t", .kind = .scratch, .width = 16 });
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = 32 });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    const w_emb = try b.weight("model.embed_tokens.weight", &.{ 32, 16 });
    const w_out0 = try b.weight("model.layers.0.conv.out_proj.weight", &.{ 16, 16 });
    const w_post0 = try b.weight("model.layers.0.post_operator_norm.weight", &.{16});
    const w_o1 = try b.weight("model.layers.1.self_attn.o_proj.weight", &.{ 16, 16 });
    const w_post1 = try b.weight("model.layers.1.post_operator_norm.weight", &.{16});
    const w_o2 = try b.weight("model.layers.2.self_attn.o_proj.weight", &.{ 16, 16 });
    const w_ffn2 = try b.weight("model.layers.2.ffn_norm.weight", &.{16});

    try b.op(.{ .embed = .{ .table = w_emb, .tokens = b.view(tok), .out = b.view(x) } });
    // Layer 0 (LFM3 conv + post_operator_norm):
    try b.op(.{ .linear = .{ .w = w_out0, .x = b.view(n), .out = b.view(o) } });
    const post0_op: u32 = @intCast(b.ops.items.len);
    try b.op(.{ .rmsnorm = .{ .x = b.view(o), .weight = w_post0, .out = b.view(t), .group = 16, .eps = 1e-5 } });
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(t), .out = b.view(x) } });
    // Layer 1 (LFM3 attn + post_operator_norm with add_one=true):
    try b.op(.{ .linear = .{ .w = w_o1, .x = b.view(n), .out = b.view(o) } });
    const post1_op: u32 = @intCast(b.ops.items.len);
    try b.op(.{ .rmsnorm = .{ .x = b.view(o), .weight = w_post1, .out = b.view(t), .group = 16, .eps = 1e-6, .add_one = true } });
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(t), .out = b.view(x) } });
    // Layer 2 (no sandwich norm: o added directly to x, then ffn_norm on x):
    try b.op(.{ .linear = .{ .w = w_o2, .x = b.view(n), .out = b.view(o) } });
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(o), .out = b.view(x) } });
    try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = w_ffn2, .out = b.view(n), .group = 16, .eps = 1e-5 } });

    const head = b.mark();
    try b.op(.{ .linear = .{ .w = w_emb, .x = b.view(x), .out = b.view(logits) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    var prog = try b.finish(.{ .model_type = "lfm3_test", .vocab = 32, .eos = &.{0}, .max_context = 64 }, head, b.view(tok), b.view(logits), b.view(next));
    defer prog.deinit();

    const discovered = try discoverTargets(gpa, &prog, 3);
    defer gpa.free(discovered);
    try std.testing.expectEqual(@as(usize, 3), discovered.len);

    // Deepest-first: layer 2 (no post_norm), layer 1 (post1), layer 0 (post0).
    try std.testing.expectEqual(@as(?u32, null), discovered[0].post_norm_op);
    try std.testing.expectEqual(@as(?ir.WeightId, null), discovered[0].post_norm_weight);

    try std.testing.expectEqual(@as(?u32, post1_op), discovered[1].post_norm_op);
    try std.testing.expectEqual(@as(?ir.WeightId, w_post1), discovered[1].post_norm_weight);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), discovered[1].post_norm_eps, 1e-9);
    try std.testing.expect(discovered[1].post_norm_add_one);

    try std.testing.expectEqual(@as(?u32, post0_op), discovered[2].post_norm_op);
    try std.testing.expectEqual(@as(?ir.WeightId, w_post0), discovered[2].post_norm_weight);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), discovered[2].post_norm_eps, 1e-9);
    try std.testing.expect(!discovered[2].post_norm_add_one);
}

test "Metal finite-difference gradient check: LFM3 post_operator_norm with negative weights, no-final-norm, 8-row lmhead_dx, and CE NaN guard" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    // M=10 exercises both a full 8-row tile AND a 2-row remainder tile in mk_cls_lmhead_dx.
    const M: u32 = 10;
    const D: u32 = 64;
    const V: u32 = 32;
    const K: u32 = 32;
    const R: u32 = 4;
    const post_norm_eps: f32 = 1e-5;
    const final_norm_eps: f32 = 1e-5;

    var prng = std.Random.DefaultPrng.init(20261225);

    const x_buf = try ctx.alloc(M * K);
    defer x_buf.deinit();
    const o_base_host = try gpa.alloc(f32, M * D);
    defer gpa.free(o_base_host);
    const x_res_host = try gpa.alloc(f32, M * D);
    defer gpa.free(x_res_host);
    const o_buf = try ctx.alloc(M * D);
    defer o_buf.deinit();
    const h_final_buf = try ctx.alloc(M * D);
    defer h_final_buf.deinit();
    const logits_buf = try ctx.alloc(M * V);
    defer logits_buf.deinit();
    const targets_buf = try ctx.alloc(M);
    defer targets_buf.deinit();
    const active_buf = try ctx.alloc(M);
    defer active_buf.deinit();
    const post_norm_w_buf = try ctx.alloc(D);
    defer post_norm_w_buf.deinit();
    const final_norm_w_buf = try ctx.alloc(D);
    defer final_norm_w_buf.deinit();

    for (x_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
    for (o_base_host) |*v| v.* = prng.random().floatNorm(f32) * 0.6;
    for (x_res_host) |*v| v.* = prng.random().floatNorm(f32) * 0.4;
    // LFM3 post_operator_norm explicitly containing negative weights (w_post_op[j] < 0).
    for (post_norm_w_buf.floats(), 0..) |*v, j| {
        const mag = 0.5 + 0.8 * prng.random().float(f32);
        v.* = if ((j & 1) == 0) -mag else mag;
    }
    try std.testing.expect(post_norm_w_buf.floats()[0] < 0.0);
    for (final_norm_w_buf.floats()) |*v| v.* = 0.85 + prng.random().floatNorm(f32) * 0.15;

    const targets = targets_buf.structs(u32);
    const active = active_buf.structs(u32);
    for (0..M) |row| {
        if (row == M - 1) {
            targets[row] = 0xFFFFFFFF;
            active[row] = 0;
        } else {
            targets[row] = @intCast((row * 7 + 3) % V);
            active[row] = 1;
        }
    }

    // Build BOTH dense f32 and MLX-affine Q4_g64 lm_head weights.
    const w_f32_buf = try ctx.alloc(V * D);
    defer w_f32_buf.deinit();
    for (w_f32_buf.floats()) |*v| v.* = prng.random().floatNorm(f32) * 0.25;

    const group_sz: usize = 64;
    const w_q4_buf = try ctx.alloc(V * D / 8);
    defer w_q4_buf.deinit();
    const s_q4_buf = try ctx.alloc((V * D / group_sz + 1) / 2);
    defer s_q4_buf.deinit();
    const b_q4_buf = try ctx.alloc((V * D / group_sz + 1) / 2);
    defer b_q4_buf.deinit();
    const q4_dense = try gpa.alloc(f32, V * D);
    defer gpa.free(q4_dense);

    const q4_words = w_q4_buf.structs(u32);
    @memset(q4_words, 0);
    const scales_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s_q4_buf.floats()));
    const biases_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(b_q4_buf.floats()));
    for (0..V * D / group_sz) |g| {
        scales_u16[g] = testBf16(0.02 + 0.03 * prng.random().float(f32));
        biases_u16[g] = testBf16(-0.2 + 0.1 * prng.random().float(f32));
    }
    for (0..V * D) |idx| {
        const code: u32 = prng.random().uintLessThan(u32, 16);
        q4_words[idx / 8] |= code << @intCast((idx % 8) * 4);
        q4_dense[idx] = @as(f32, @floatFromInt(code)) * testFromBf16(scales_u16[idx / group_sz]) + testFromBf16(biases_u16[idx / group_sz]);
    }

    const shape_lm = [_]usize{ V, D };
    const shape_norm = [_]usize{D};
    const post_norm_weight: weights.Weight = .{
        .buffer = post_norm_w_buf,
        .tensor = .{ .dtype = .f32, .shape = &shape_norm, .offset = 0, .len = D * 4 },
        .quant = null,
    };
    const final_norm_weight: weights.Weight = .{
        .buffer = final_norm_w_buf,
        .tensor = .{ .dtype = .f32, .shape = &shape_norm, .offset = 0, .len = D * 4 },
        .quant = null,
    };
    const lm_f32: weights.Weight = .{
        .buffer = w_f32_buf,
        .tensor = .{ .dtype = .f32, .shape = &shape_lm, .offset = 0, .len = V * D * 4 },
        .quant = null,
    };
    const lm_q4: weights.Weight = .{
        .buffer = w_q4_buf,
        .tensor = .{ .dtype = .u32, .shape = &shape_lm, .offset = 0, .len = V * D / 2 },
        .quant = .{
            .scales = s_q4_buf,
            .biases = b_q4_buf,
            .scale_offset = 0,
            .bias_offset = 0,
            .scale_dtype = 2,
            .bias_dtype = 2,
            .bits = 4,
            .group_size = 64,
        },
    };

    const bound_weights = [_]weights.Weight{post_norm_weight};
    const target_specs = [_]TargetSpec{.{
        .step_idx = 1,
        .op_idx = 1,
        .weight_id = 0,
        .x_state = 0,
        .x_off = 0,
        .y_state = 1,
        .y_off = 0,
        .d_in = K,
        .d_out = D,
        .is_residual_direct = true,
        .post_norm_op = 2,
        .post_norm_weight = 0,
        .post_norm_eps = post_norm_eps,
        .post_norm_add_one = false,
    }};

    const cfg: config.Config = .{
        .ttt_enabled = true,
        .ttt_layers = 1,
        .ttt_rank = R,
        .ttt_alpha = 1.0,
        .ttt_loss_min = 0.0,
        .ttt_frob_clamp = 10.0,
    };

    const a_f64 = try gpa.alloc(f64, R * K);
    defer gpa.free(a_f64);
    const b_f64 = try gpa.alloc(f64, D * R);
    defer gpa.free(b_f64);

    const Case = struct { w: weights.Weight, dense: []const f32, has_final_norm: bool };
    const cases = [_]Case{
        .{ .w = lm_q4, .dense = q4_dense, .has_final_norm = true },
        .{ .w = lm_f32, .dense = w_f32_buf.floats(), .has_final_norm = false },
    };

    for (cases, 0..) |tc, ci| {
        var trainer = try OnlineTttTrainer.init(
            gpa,
            ctx,
            cfg,
            &target_specs,
            M,
            D,
            V,
            1000 + @as(u64, ci),
            &bound_weights,
        );
        defer trainer.deinit();
        try std.testing.expectEqual(@as(usize, 1), trainer.slots.len);
        try std.testing.expectEqual(R, trainer.rank);

        // Populate non-zero B so both dA and dB are non-trivial, then snapshot (A, B) before trainChunk.
        const slot = trainer.slots[0];
        for (slot.buf_b.floats()[0 .. D * R]) |*v| v.* = prng.random().floatNorm(f32) * 0.25;
        for (slot.buf_a.floats()[0 .. R * K], a_f64) |v, *d| d.* = v;
        for (slot.buf_b.floats()[0 .. D * R], b_f64) |v, *d| d.* = v;

        // Forward: o = o_base + rs_scale * (X @ A^T) @ B^T (captured pre-post_operator_norm in o_buf).
        @memcpy(o_buf.floats(), o_base_host);
        try dispatchLoraAF32(ctx, x_buf, slot.buf_a, trainer.buf_u, M, K, R, 0, K, 0, 0, R, 1.0);
        try dispatchLoraBAddF32(ctx, trainer.buf_u, slot.buf_b, o_buf, M, D, R, 0, R, 0, 0, D, trainer.rs_scale);
        try ctx.finish();

        // Forward: t = RMSNorm(o, w_post_op), h_final = x_res + t, optional final RMSNorm -> logits.
        const of = o_buf.floats();
        const hf = h_final_buf.floats();
        const lf = logits_buf.floats();
        const wpost = post_norm_w_buf.floats();
        const wfin = final_norm_w_buf.floats();
        for (0..M) |row| {
            var ss_o: f64 = 0.0;
            for (0..D) |d| ss_o += @as(f64, of[row * D + d]) * @as(f64, of[row * D + d]);
            const inv_rms_post = 1.0 / @sqrt(ss_o / @as(f64, @floatFromInt(D)) + @as(f64, post_norm_eps));
            var ss_h: f64 = 0.0;
            for (0..D) |d| {
                const tv = @as(f64, of[row * D + d]) * inv_rms_post * @as(f64, wpost[d]);
                const hv = @as(f64, x_res_host[row * D + d]) + tv;
                hf[row * D + d] = @floatCast(hv);
                ss_h += hv * hv;
            }
            const inv_rms_fin = 1.0 / @sqrt(ss_h / @as(f64, @floatFromInt(D)) + @as(f64, final_norm_eps));
            for (0..V) |v| {
                var dot_v: f64 = 0.0;
                for (0..D) |d| {
                    const hn = if (tc.has_final_norm)
                        @as(f64, hf[row * D + d]) * inv_rms_fin * @as(f64, wfin[d])
                    else
                        @as(f64, hf[row * D + d]);
                    dot_v += hn * @as(f64, tc.dense[v * D + d]);
                }
                lf[row * V + v] = @floatCast(dot_v);
            }
        }

        const saved_xs = [_]metal.Buffer{x_buf};
        const saved_os = [_]?metal.Buffer{o_buf};
        const tres = try trainer.trainChunk(
            ctx,
            logits_buf,
            targets_buf,
            active_buf,
            h_final_buf,
            &saved_xs,
            &saved_os,
            tc.w,
            if (tc.has_final_norm) final_norm_weight else null,
            final_norm_eps,
            false,
            tc.has_final_norm,
            w_f32_buf,
            2.0,
            1,
            M,
            null,
        );
        try std.testing.expect(tres.ran);

        // Verify exact analytical gradients stored in slot.buf_da and slot.buf_db against central finite differences.
        const eps_fd: f64 = 1e-5;
        const da_gpu = slot.buf_da.floats();
        for (0..R * K) |idx| {
            const orig = a_f64[idx];
            a_f64[idx] = orig + eps_fd;
            const l_pos = evalPostNormBackwardTestLoss(M, D, V, K, R, x_buf.floats(), o_base_host, x_res_host, a_f64, b_f64, wpost, wfin, tc.dense, targets, active, trainer.rs_scale, post_norm_eps, false, final_norm_eps, false, tc.has_final_norm);
            a_f64[idx] = orig - eps_fd;
            const l_neg = evalPostNormBackwardTestLoss(M, D, V, K, R, x_buf.floats(), o_base_host, x_res_host, a_f64, b_f64, wpost, wfin, tc.dense, targets, active, trainer.rs_scale, post_norm_eps, false, final_norm_eps, false, tc.has_final_norm);
            a_f64[idx] = orig;

            const num_g = (l_pos - l_neg) / (2.0 * eps_fd);
            const gpu_g: f64 = da_gpu[idx];
            const rel_err = @abs(gpu_g - num_g) / @max(@as(f64, 1e-4), @abs(num_g) + @abs(gpu_g));
            try std.testing.expect(rel_err < 2e-3);
        }

        const db_gpu = slot.buf_db.floats();
        for (0..D * R) |idx| {
            const orig = b_f64[idx];
            b_f64[idx] = orig + eps_fd;
            const l_pos = evalPostNormBackwardTestLoss(M, D, V, K, R, x_buf.floats(), o_base_host, x_res_host, a_f64, b_f64, wpost, wfin, tc.dense, targets, active, trainer.rs_scale, post_norm_eps, false, final_norm_eps, false, tc.has_final_norm);
            b_f64[idx] = orig - eps_fd;
            const l_neg = evalPostNormBackwardTestLoss(M, D, V, K, R, x_buf.floats(), o_base_host, x_res_host, a_f64, b_f64, wpost, wfin, tc.dense, targets, active, trainer.rs_scale, post_norm_eps, false, final_norm_eps, false, tc.has_final_norm);
            b_f64[idx] = orig;

            const num_g = (l_pos - l_neg) / (2.0 * eps_fd);
            const gpu_g: f64 = db_gpu[idx];
            const rel_err = @abs(gpu_g - num_g) / @max(@as(f64, 1e-4), @abs(num_g) + @abs(gpu_g));
            try std.testing.expect(rel_err < 2e-3);
        }
    }

    // Verify mk_cls_ce_dlogits NaN/Inf guard zeroes corrupted rows without injecting NaN.
    const nan_rows: u32 = 4;
    const nan_logits = try ctx.alloc(nan_rows * V);
    defer nan_logits.deinit();
    const nan_targets = try ctx.alloc(nan_rows);
    defer nan_targets.deinit();
    const nan_active = try ctx.alloc(nan_rows);
    defer nan_active.deinit();

    const nlf = nan_logits.floats();
    for (0..nan_rows) |r| {
        nan_targets.structs(u32)[r] = 3;
        nan_active.structs(u32)[r] = 1;
        for (0..V) |v| nlf[r * V + v] = 0.25 * @as(f32, @floatFromInt(v % 5));
    }
    nlf[1 * V + 7] = std.math.nan(f32); // Single corrupted NaN logit
    nlf[2 * V + 11] = std.math.inf(f32); // Single +Inf logit
    for (0..V) |v| nlf[3 * V + v] = -std.math.inf(f32); // All -Inf row

    try dispatchCeDlogits(ctx, nan_logits, nan_targets, nan_active, nan_rows, V, 0, V, 0.25);
    try ctx.finish();

    for (0..V) |v| {
        try std.testing.expect(std.math.isFinite(nlf[0 * V + v]));
        try std.testing.expectEqual(@as(f32, 0.0), nlf[1 * V + v]);
        try std.testing.expectEqual(@as(f32, 0.0), nlf[2 * V + v]);
        try std.testing.expectEqual(@as(f32, 0.0), nlf[3 * V + v]);
    }
}
