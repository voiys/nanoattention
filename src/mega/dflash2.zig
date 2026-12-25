//! DFlash 2 block-diffusion speculative decoding draft engine (`DFlash2DraftModel`).
//! Runs natively on Apple Silicon via `src/mega/dflash2.metal` + shared `kernels.metal`
//! alongside a target `exec.Engine` (e.g. Inkling 2 Mini) using `exec.Capture` and `rewind`.
const std = @import("std");
const gpu = @import("gpu.zig");
const exec = @import("exec.zig");
const inkling_plan = @import("inkling_plan.zig");
const loader = @import("loader.zig");
const io = @import("io.zig");
const sample_mod = @import("sample.zig");
const weights = @import("weights");
const metal = weights.metal;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(c_int) c_int;
extern "c" fn rename([*:0]const u8, [*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

pub const SoftcapMode = enum { before_correction, after_correction };

pub const Config = struct {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    sliding_window: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    vocab_size: u32,
    block_size: u32,
    conv_group_size: u32,
    conv_kernel_size: u32,
    final_logit_softcapping: f32,
    mask_token_id: u32,
    selector_rank: u32,
    selector_top_k: u32,
    selector_softcap_mode: SoftcapMode,
    is_causal: bool = false,
    num_target_layers: u32,
    target_layer_ids: []u32,
};

fn jsonObj(v: ?std.json.Value) !std.json.ObjectMap {
    const val = v orelse return error.MissingConfigField;
    return switch (val) {
        .object => |o| o,
        else => error.InvalidConfigObject,
    };
}

fn jsonU32(v: ?std.json.Value, default: ?u32) !u32 {
    const val = v orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .null => default orelse error.InvalidConfigInteger,
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfigInteger,
        else => error.InvalidConfigInteger,
    };
}

fn jsonF32(v: ?std.json.Value, default: ?f32) !f32 {
    const val = v orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .null => default orelse error.InvalidConfigNumber,
        .integer => |n| @floatFromInt(n),
        .float => |n| @floatCast(n),
        else => error.InvalidConfigNumber,
    };
}

fn jsonBool(v: ?std.json.Value, default: ?bool) !bool {
    const val = v orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .null => default orelse error.InvalidConfigBool,
        .bool => |b| b,
        else => error.InvalidConfigBool,
    };
}

pub fn parseConfig(gpa: std.mem.Allocator, scratch: std.mem.Allocator, bytes: []const u8) !Config {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, scratch, bytes, .{});
    const root = try jsonObj(parsed);
    const dc = try jsonObj(root.get("dflash_config"));
    const rope_theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
        const o = try jsonObj(rp);
        break :blk try jsonF32(o.get("rope_theta"), 10000.0);
    } else if (root.get("rope_scaling")) |rs| blk: {
        const o = try jsonObj(rs);
        break :blk try jsonF32(o.get("rope_theta"), 10000.0);
    } else try jsonF32(root.get("rope_theta"), 10000.0);

    const ids_val = dc.get("target_layer_ids") orelse return error.MissingConfigField;
    const ids_arr = switch (ids_val) {
        .array => |arr| arr.items,
        else => return error.InvalidConfigField,
    };
    if (ids_arr.len == 0) return error.InvalidDraftCaptureLayers;
    const ids = try gpa.alloc(u32, ids_arr.len);
    errdefer gpa.free(ids);
    for (ids_arr, ids) |item, *dst| dst.* = try jsonU32(item, null);

    const mode_str = if (dc.get("selector_softcap_mode")) |mv| switch (mv) {
        .string => |s| s,
        else => return error.InvalidConfigField,
    } else "before_correction";
    const mode: SoftcapMode = if (std.mem.eql(u8, mode_str, "after_correction"))
        .after_correction
    else if (std.mem.eql(u8, mode_str, "before_correction"))
        .before_correction
    else
        return error.UnsupportedSelectorSoftcapMode;

    const cfg: Config = .{
        .hidden_size = try jsonU32(root.get("hidden_size"), null),
        .intermediate_size = try jsonU32(root.get("intermediate_size"), null),
        .num_hidden_layers = try jsonU32(root.get("num_hidden_layers"), null),
        .num_attention_heads = try jsonU32(root.get("num_attention_heads"), null),
        .num_key_value_heads = try jsonU32(root.get("num_key_value_heads"), null),
        .head_dim = try jsonU32(root.get("head_dim"), null),
        .sliding_window = blk: {
            const use_sw = try jsonBool(root.get("use_sliding_window"), true);
            if (!use_sw) break :blk 0;
            if (root.get("sliding_window")) |sw| {
                if (sw == .null) break :blk 0;
                break :blk try jsonU32(sw, 2048);
            }
            break :blk 2048;
        },
        .rms_norm_eps = try jsonF32(root.get("rms_norm_eps"), 1e-6),
        .rope_theta = rope_theta,
        .vocab_size = try jsonU32(root.get("vocab_size"), null),
        .block_size = try jsonU32(dc.get("block_size") orelse root.get("block_size"), 8),
        .conv_group_size = try jsonU32(dc.get("conv_group_size"), 16),
        .conv_kernel_size = try jsonU32(dc.get("conv_kernel_size"), 2),
        .final_logit_softcapping = try jsonF32(dc.get("final_logit_softcapping"), 0.0),
        .mask_token_id = try jsonU32(dc.get("mask_token_id"), null),
        .selector_rank = try jsonU32(dc.get("selector_rank"), 256),
        .selector_top_k = try jsonU32(dc.get("selector_top_k"), 16),
        .selector_softcap_mode = mode,
        .is_causal = try jsonBool(root.get("is_causal"), false),
        .num_target_layers = try jsonU32(root.get("num_target_layers"), ids[ids.len - 1]),
        .target_layer_ids = ids,
    };
    if (cfg.block_size < 2 or cfg.hidden_size % cfg.conv_group_size != 0 or cfg.hidden_size % 4 != 0 or cfg.head_dim % 2 != 0 or cfg.head_dim > 256) return error.InvalidDraftConfig;
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) return error.InvalidDraftConfig;
    if (cfg.selector_top_k == 0 or cfg.selector_top_k > 16 or cfg.sliding_window == 1) return error.InvalidDraftConfig;
    return cfg;
}

const LayerWeights = struct {
    input_layernorm: weights.Weight,
    post_attention_layernorm: weights.Weight,
    attn_conv_base: weights.Weight,
    attn_conv_proj: weights.Weight,
    mlp_conv_base: weights.Weight,
    mlp_conv_proj: weights.Weight,
    q_proj: weights.Weight,
    k_proj: weights.Weight,
    v_proj: weights.Weight,
    o_proj: weights.Weight,
    q_norm: weights.Weight,
    k_norm: weights.Weight,
    gate_proj: weights.Weight,
    up_proj: weights.Weight,
    down_proj: weights.Weight,
};

pub const PrefillResult = struct {
    last_row: u32,
    dispatches: u64,
    forwards: usize,
};

pub const StreamHook = struct {
    ctx: *anyopaque,
    on_token: *const fn (ctx: *anyopaque, tok: u32, is_eos: bool) anyerror!void,
    should_stop: ?*const fn (ctx: *anyopaque) bool = null,
};

pub const DecodeOptions = struct {
    stop_on_eos: bool = true,
    commit_all: bool = false,
    stream: ?StreamHook = null,
    /// Optional token id (e.g. `</think>`) that ends this decode phase once emitted (without setting `eos`).
    stop_token: ?u32 = null,
    /// Optional host sampler for lossless speculative sampling (temperature/top_p/top_k/min_p/penalties).
    sampler: ?*sample_mod.Sampler = null,
    sampler_gpa: ?std.mem.Allocator = null,
};

pub const DecodeResult = struct {
    count: usize,
    eos: bool,
    interrupted: bool = false,
    context_full: bool = false,
    last_row: u32,
    next_token: u32,
    batches: usize,
    proposed: usize,
    accepted: usize,
    dispatches: u64,
    draft_seconds: f64,
    verify_seconds: f64,
    draft_gpu_seconds: f64 = 0,
    verify_gpu_seconds: f64 = 0,
};

/// Adaptive verify-depth controller combining confidence-weighted survival with
/// oMLX-style dual-regime acceptance calibration (`gamma_full` after a full-accept
/// block vs `gamma_reject` after a rejection) and 4 context-length timing buckets
/// (<4K, 4K-16K, 16K-64K, 64K+). Adapted from jundot/omlx
/// (`omlx/speculative/dflash/depth.py`, Apache-2.0).
pub const DCutState = struct {
    pub const default_verify_ratios = if (metal.is_cuda) [_]f64{
        0.820, 0.850, 0.880, 0.910, 0.940, 0.960, 0.980, 1.000,
        1.287, 1.332, 1.358, 1.376, 1.404, 1.434, 1.467, 1.498,
    } else [_]f64{
        0.680, 0.705, 0.760, 0.815, 0.885, 0.936, 0.975, 1.000,
        1.287, 1.332, 1.358, 1.376, 1.404, 1.434, 1.467, 1.498,
    };
    pub const num_ctx_buckets: usize = 4;

    adaptive: bool = true,
    draft_init: bool = false,
    draft_ms: f64 = if (metal.is_cuda) 1.5 else 2.4,
    bucket_init: [num_ctx_buckets]bool = @splat(false),
    verify_ms: [num_ctx_buckets][16]f64 = @splat(initVerifyMs()),
    gamma_reject: f64 = 1.0,
    gamma_full: f64 = 0.85,
    after_full: bool = false,

    fn initVerifyMs() [16]f64 {
        var v: [16]f64 = undefined;
        const base_8: f64 = if (metal.is_cuda) 6.0 else 18.875;
        for (0..16) |i| {
            const ratio = if (i < default_verify_ratios.len) default_verify_ratios[i] else (1.0 + 0.08 * @as(f64, @floatFromInt(i + 1 - default_verify_ratios.len)));
            v[i] = base_8 * ratio;
        }
        return v;
    }

    pub fn ctxBucket(self: *const DCutState, context_pos: u32) usize {
        if (!self.adaptive) return 0;
        if (context_pos < 4096) return 0;
        if (context_pos < 16384) return 1;
        if (context_pos < 65536) return 2;
        return 3;
    }

    fn bucketTable(self: *const DCutState, b: usize) *const [16]f64 {
        if (self.bucket_init[b]) return &self.verify_ms[b];
        var best_dist: usize = num_ctx_buckets + 1;
        var best_idx: ?usize = null;
        for (0..num_ctx_buckets) |k| {
            if (!self.bucket_init[k]) continue;
            const d = if (k >= b) k - b else b - k;
            if (d < best_dist) {
                best_dist = d;
                best_idx = k;
            }
        }
        return if (best_idx) |idx| &self.verify_ms[idx] else &self.verify_ms[b];
    }

    pub fn reset(self: *DCutState) void {
        self.gamma_reject = 1.0;
        self.gamma_full = 0.85;
        self.after_full = false;
    }

    pub fn selectVerifyLen(self: *const DCutState, confs: []const f32, max_len: u32, r_min_in: u32, context_pos: u32) u32 {
        if (max_len <= 1) return max_len;
        const r_min = @min(max_len, @max(@as(u32, 1), r_min_in));
        const g = if (self.adaptive and self.after_full) self.gamma_full else self.gamma_reject;
        const vms = self.bucketTable(self.ctxBucket(context_pos));
        var surv: [16]f64 = undefined;
        var util: [16]f64 = undefined;
        surv[0] = 1.0;
        util[0] = 1.0;
        var k: usize = 1;
        while (k < max_len) : (k += 1) {
            const c_raw: f64 = if (k - 1 < confs.len) @floatCast(confs[k - 1]) else 0.0;
            const c = std.math.clamp(c_raw, 1e-6, 1.0);
            surv[k] = surv[k - 1] * std.math.pow(f64, c, g);
            util[k] = util[k - 1] + surv[k];
        }
        var best_r: u32 = max_len;
        var best_tp: f64 = -1.0;
        var r: u32 = r_min;
        while (r <= max_len) : (r += 1) {
            const idx = @as(usize, r - 1);
            const cost = @max(1e-3, self.draft_ms + vms[idx]);
            const tp = util[idx] / cost;
            if (tp > best_tp) {
                best_tp = tp;
                best_r = r;
            }
        }
        return best_r;
    }

    pub fn observe(self: *DCutState, draft_ms_obs: f64, verify_r: u32, verify_ms_obs: f64, confs: []const f32, acc: u32, max_len: u32, context_pos: u32) void {
        if (verify_r == 0 or verify_r > 16) return;
        const r_idx = @as(usize, verify_r - 1);
        const b = self.ctxBucket(context_pos);
        const alpha: f64 = 0.25;
        if (!self.draft_init) {
            self.draft_init = true;
            if (draft_ms_obs > 0.1 and draft_ms_obs < 1000.0) self.draft_ms = draft_ms_obs;
        } else if (draft_ms_obs > 0.1 and draft_ms_obs < 1000.0) {
            self.draft_ms = (1.0 - alpha) * self.draft_ms + alpha * draft_ms_obs;
        }
        if (!self.bucket_init[b]) {
            self.bucket_init[b] = true;
            const r_ref = if (r_idx < default_verify_ratios.len) default_verify_ratios[r_idx] else 1.0;
            if (verify_ms_obs > 0.5 and verify_ms_obs < 5000.0) {
                for (0..@min(@as(usize, max_len), 16)) |j| {
                    const ratio = if (j < default_verify_ratios.len) default_verify_ratios[j] else (1.0 + 0.08 * @as(f64, @floatFromInt(j + 1 - default_verify_ratios.len)));
                    self.verify_ms[b][j] = @max(0.5, verify_ms_obs * (ratio / r_ref));
                }
            }
        } else if (verify_ms_obs > 0.5 and verify_ms_obs < 5000.0) {
            self.verify_ms[b][r_idx] = (1.0 - alpha) * self.verify_ms[b][r_idx] + alpha * verify_ms_obs;
            var j: usize = r_idx + 1;
            while (j < 16) : (j += 1) {
                if (self.verify_ms[b][j] < self.verify_ms[b][j - 1] + 0.15) {
                    self.verify_ms[b][j] = self.verify_ms[b][j - 1] + 0.15;
                }
            }
            j = r_idx;
            while (j > 0) : (j -= 1) {
                if (self.verify_ms[b][j - 1] > self.verify_ms[b][j] - 0.15) {
                    self.verify_ms[b][j - 1] = @max(0.5, self.verify_ms[b][j] - 0.15);
                }
            }
        }
        if (verify_r > 1 and acc + 1 <= verify_r) {
            const g_ptr: *f64 = if (self.adaptive and self.after_full) &self.gamma_full else &self.gamma_reject;
            var s: f64 = 1.0;
            var pred: f64 = 0.0;
            var k: usize = 0;
            while (k + 1 < verify_r and k < confs.len) : (k += 1) {
                const c = std.math.clamp(@as(f64, @floatCast(confs[k])), 1e-6, 1.0);
                s *= std.math.pow(f64, c, g_ptr.*);
                pred += s;
            }
            const err = std.math.clamp((pred - @as(f64, @floatFromInt(acc))) / @as(f64, @floatFromInt(verify_r - 1)), -1.0, 1.0);
            g_ptr.* = std.math.clamp(g_ptr.* * @exp(0.08 * err), 0.25, 4.0);
            self.after_full = (acc + 1 == verify_r);
        } else {
            self.after_full = false;
        }
    }
};

pub const HistoryMatcher = struct {
    const table3_buckets: usize = 16384;
    const bucket3_mask: u32 = table3_buckets - 1;
    const table3_slots: usize = 4;

    const table4_buckets: usize = 65536;
    const bucket4_mask: u32 = table4_buckets - 1;
    const table4_slots: usize = 8;

    tokens: std.ArrayList(u32) = .empty,
    table3: *[table3_buckets][table3_slots]u32,
    table4: *[table4_buckets][table4_slots]u32,

    pub fn init(gpa: std.mem.Allocator) !HistoryMatcher {
        const table3 = try gpa.create([table3_buckets][table3_slots]u32);
        errdefer gpa.destroy(table3);
        const table4 = try gpa.create([table4_buckets][table4_slots]u32);
        @memset(std.mem.asBytes(table3), 0);
        @memset(std.mem.asBytes(table4), 0);
        return .{ .table3 = table3, .table4 = table4 };
    }

    pub fn deinit(self: *HistoryMatcher, gpa: std.mem.Allocator) void {
        self.tokens.deinit(gpa);
        gpa.destroy(self.table3);
        gpa.destroy(self.table4);
    }

    pub fn clear(self: *HistoryMatcher) void {
        self.tokens.clearRetainingCapacity();
        @memset(std.mem.asBytes(self.table3), 0);
        @memset(std.mem.asBytes(self.table4), 0);
    }

    fn hash4(a: u32, b: u32, c: u32, d: u32) u32 {
        var h: u32 = a *% 0x9e3779b1;
        h = (h ^ b) *% 0x85ebca77;
        h = (h ^ c) *% 0xc2b2ae3d;
        h = (h ^ d) *% 0x27d4eb2f;
        return (h ^ (h >> 16)) & bucket4_mask;
    }

    fn hash3(a: u32, b: u32, c: u32) u32 {
        var h: u32 = 0x517cc1b7;
        h = (h ^ a) *% 0x9e3779b1;
        h = (h ^ b) *% 0x85ebca77;
        h = (h ^ c) *% 0xc2b2ae3d;
        return (h ^ (h >> 16)) & bucket3_mask;
    }

    fn insertSlot(comptime N: usize, bucket: *[N]u32, pos1: u32) void {
        if (bucket[0] == pos1) return;
        var i: usize = N - 1;
        while (i > 0) : (i -= 1) {
            bucket[i] = bucket[i - 1];
        }
        bucket[0] = pos1;
    }

    fn indexAt(self: *HistoryMatcher, idx: usize) void {
        const toks = self.tokens.items;
        const tok = toks[idx];
        const pos1: u32 = @intCast(idx + 1);
        if (idx >= 2) {
            insertSlot(table3_slots, &self.table3[hash3(toks[idx - 2], toks[idx - 1], tok)], pos1);
        }
        if (idx >= 3) {
            insertSlot(table4_slots, &self.table4[hash4(toks[idx - 3], toks[idx - 2], toks[idx - 1], tok)], pos1);
        }
    }

    pub fn append(self: *HistoryMatcher, gpa: std.mem.Allocator, tok: u32) !void {
        const idx = self.tokens.items.len;
        try self.tokens.append(gpa, tok);
        self.indexAt(idx);
    }

    pub fn appendSlice(self: *HistoryMatcher, gpa: std.mem.Allocator, slice: []const u32) !void {
        try self.tokens.ensureUnusedCapacity(gpa, slice.len);
        for (slice) |tok| {
            const idx = self.tokens.items.len;
            self.tokens.appendAssumeCapacity(tok);
            self.indexAt(idx);
        }
    }

    pub fn truncate(self: *HistoryMatcher, new_len: usize) void {
        if (new_len >= self.tokens.items.len) return;
        self.tokens.items.len = new_len;
        @memset(std.mem.asBytes(self.table3), 0);
        @memset(std.mem.asBytes(self.table4), 0);
        for (0..new_len) |idx| self.indexAt(idx);
    }

    pub fn matchNgram(self: *const HistoryMatcher, anchor: u32, min_copy: u32, allow_3gram: bool, out: []u32) u32 {
        if (out.len < min_copy or min_copy < 2) return 0;
        const toks = self.tokens.items;
        const len = toks.len;
        if (len >= 3) {
            const b4 = self.table4[hash4(toks[len - 3], toks[len - 2], toks[len - 1], anchor)];
            var best_back: usize = 0;
            var best_len: usize = 0;
            var best_idx: usize = 0;
            for (b4) |pos1| {
                if (pos1 == 0) continue;
                const idx: usize = pos1 - 1;
                if (idx >= 3 and idx + 1 < len and
                    toks[idx] == anchor and toks[idx - 1] == toks[len - 1] and
                    toks[idx - 2] == toks[len - 2] and toks[idx - 3] == toks[len - 3])
                {
                    const cand_len = @min(out.len, 1 + (len - (idx + 1)));
                    if (cand_len >= min_copy) {
                        const max_back = @min(@as(usize, 32), @min(idx + 1, len + 1));
                        var back: usize = 4;
                        while (back < max_back and toks[idx - back] == toks[len - back]) : (back += 1) {}
                        if (back > best_back) {
                            best_back = back;
                            best_len = cand_len;
                            best_idx = idx;
                        }
                    }
                }
            }
            if (best_len >= min_copy) {
                out[0] = anchor;
                @memcpy(out[1..best_len], toks[best_idx + 1 .. best_idx + best_len]);
                return @intCast(best_len);
            }
        }
        if (allow_3gram and len >= 2) {
            const b3 = self.table3[hash3(toks[len - 2], toks[len - 1], anchor)];
            for (b3) |pos1| {
                if (pos1 == 0) continue;
                const idx: usize = pos1 - 1;
                if (idx >= 2 and idx + 1 < len and
                    toks[idx] == anchor and toks[idx - 1] == toks[len - 1] and
                    toks[idx - 2] == toks[len - 2])
                {
                    const cand_len = @min(out.len, 1 + (len - (idx + 1)));
                    if (cand_len >= min_copy) {
                        out[0] = anchor;
                        @memcpy(out[1..cand_len], toks[idx + 1 .. idx + cand_len]);
                        return @intCast(cand_len);
                    }
                }
            }
        }
        return 0;
    }

    pub fn matchLongNgram(
        self: *const HistoryMatcher,
        anchor: u32,
        min_ngram: u32,
        draft: []const u32,
        min_agree: u32,
        min_copy: u32,
        out: []u32,
    ) u32 {
        if (out.len < min_copy or min_copy < 2 or min_ngram < 4 or draft.len < min_agree) return 0;
        const toks = self.tokens.items;
        const len = toks.len;
        if (len + 1 < min_ngram) return 0;
        const b4 = self.table4[hash4(toks[len - 3], toks[len - 2], toks[len - 1], anchor)];
        var best_back: usize = 0;
        var best_agree: u32 = 0;
        var best_len: usize = 0;
        var best_idx: usize = 0;
        for (b4) |pos1| {
            if (pos1 == 0) continue;
            const idx: usize = pos1 - 1;
            if (idx + 1 < min_ngram or idx + 1 >= len) continue;
            if (toks[idx] != anchor or toks[idx - 1] != toks[len - 1] or
                toks[idx - 2] != toks[len - 2] or toks[idx - 3] != toks[len - 3]) continue;
            const cand_len = @min(out.len, 1 + (len - (idx + 1)));
            if (cand_len < min_copy) continue;
            const max_back = @min(@as(usize, 32), @min(idx + 1, len + 1));
            var back: usize = 4;
            while (back < max_back and toks[idx - back] == toks[len - back]) : (back += 1) {}
            if (back < min_ngram) continue;
            var agree: u32 = 0;
            while (agree < draft.len and 1 + @as(usize, agree) < cand_len and
                toks[idx + 1 + agree] == draft[agree])
            {
                agree += 1;
            }
            if (agree < min_agree) continue;
            const better = (back > best_back) or
                (back == best_back and (agree > best_agree or (agree == best_agree and cand_len > best_len)));
            if (better) {
                best_back = back;
                best_agree = agree;
                best_len = cand_len;
                best_idx = idx;
            }
        }
        if (best_len == 0) return 0;
        out[0] = anchor;
        @memcpy(out[1..best_len], toks[best_idx + 1 .. best_idx + best_len]);
        return @intCast(best_len);
    }

    pub fn matchDraftVerified(
        self: *const HistoryMatcher,
        anchor: u32,
        draft: []const u32,
        min_agree: u32,
        min_copy: u32,
        out: []u32,
    ) u32 {
        if (out.len < min_copy or min_copy < 2 or draft.len < min_agree or min_agree < 1) return 0;
        const toks = self.tokens.items;
        const len = toks.len;
        if (len < 3) return 0;
        const b4 = self.table4[hash4(toks[len - 3], toks[len - 2], toks[len - 1], anchor)];
        var best_agree: u32 = 0;
        var best_len: usize = 0;
        var best_idx: usize = 0;
        for (b4) |pos1| {
            if (pos1 == 0) continue;
            const idx: usize = pos1 - 1;
            if (idx >= 3 and idx + 1 < len and
                toks[idx] == anchor and toks[idx - 1] == toks[len - 1] and
                toks[idx - 2] == toks[len - 2] and toks[idx - 3] == toks[len - 3])
            {
                const cand_len = @min(out.len, 1 + (len - (idx + 1)));
                if (cand_len < min_copy) continue;
                var agree: u32 = 0;
                while (agree < draft.len and 1 + @as(usize, agree) < cand_len and
                    toks[idx + 1 + agree] == draft[agree])
                {
                    agree += 1;
                }
                if (agree >= min_agree and (agree > best_agree or (agree == best_agree and cand_len > best_len))) {
                    best_agree = agree;
                    best_len = cand_len;
                    best_idx = idx;
                }
            }
        }
        if (best_agree < min_agree) return 0;
        out[0] = anchor;
        @memcpy(out[1..best_len], toks[best_idx + 1 .. best_idx + best_len]);
        return @intCast(best_len);
    }

    pub fn match(self: *const HistoryMatcher, anchor: u32, min_copy: u32, out: []u32) u32 {
        return self.matchNgram(anchor, min_copy, true, out);
    }
};

pub const QuantMode = enum(u32) {
    bf16 = 0,
    q8 = 1,
    q4 = 2,
    q4_q8head = 3,
    q8_q4head = 4,
};

pub const QuantSlice = struct {
    q_off: u64,
    s_off: u64,
    m: u32,
    n: u32,
    is_q8: bool,
};

pub const QuantLayer = struct {
    q_proj: QuantSlice,
    k_proj: QuantSlice,
    v_proj: QuantSlice,
    o_proj: QuantSlice,
    gate_proj: QuantSlice,
    up_proj: QuantSlice,
    down_proj: QuantSlice,
};

pub const Draft = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    valid_vocab: u32,
    store: weights.Store,

    trace_indices: []u32,
    include_final_norm: bool,
    capture_stream_count: u32 = 1,
    num_capture: u32,
    max_block: u32,
    capture_cap: u32,
    commit_chunk: u32,
    ring_cap: u32,
    shards: u32 = 64,

    // Bound draft weights
    fc: weights.Weight,
    hidden_norm: weights.Weight,
    norm: weights.Weight,
    sel_hidden_proj: weights.Weight,
    sel_pred_cb: weights.Weight,
    sel_succ_cb: weights.Weight,
    layers: []LayerWeights,

    // Shared target weights (owned by target Store)
    embed: weights.Weight,
    embed_norm: ?weights.Weight,
    unembed: weights.Weight,

    // GPU buffers (owned by Draft; released before target.ctx.deinit)
    capture_buf: metal.Buffer,
    k_rings: []metal.Buffer,
    v_rings: []metal.Buffer,
    arena: metal.Buffer,
    rope_tables: metal.Buffer,
    top_part_vals: metal.Buffer,
    top_part_ids: metal.Buffer,
    top_vals: metal.Buffer,
    top_ids: metal.Buffer,
    out_tokens: metal.Buffer,
    pipe_state: metal.Buffer,
    splitk_buf: metal.Buffer,
    att_partials: metal.Buffer,
    splitk_max_m: u32,
    wide_gpu: bool = false,
    quant_mode: QuantMode = .bf16,
    q_buf: ?metal.Buffer = null,
    s_buf: ?metal.Buffer = null,
    fc_q: ?QuantSlice = null,
    unembed_q: ?QuantSlice = null,
    quant_layers: ?[]QuantLayer = null,

    // Scratch offsets inside `arena` (words)
    off_ctx_proj: u32,
    off_k_ctx: u32,
    off_v_ctx: u32,
    off_tokens: u32,
    off_hidden: u32,
    off_norm: u32,
    off_conv_dyn: u32,
    off_conv_x: u32,
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_att: u32,
    off_proj: u32,
    off_gate: u32,
    off_up: u32,
    off_hsel: u32,
    off_logits: u32,
    off_sel_scratch: u32,

    d2_spin: bool = false,
    dcut_enabled: bool = false,
    dcut_r_min: u32 = 1,
    dcut: DCutState = .{},
    history: HistoryMatcher,
    history_copy: bool = false,
    // Active vocab subset for DFlash2 lm_head ([0..vsplit) || [vtail_start..valid_vocab))
    // with auto-widening when >= 3 out-of-band tokens appear. Adapted from zouyee/dmlx (MIT).
    active_vocab_enabled: bool = false,
    vsplit: u32 = 0,
    vtail_start: u32 = 0,
    oob_hits: u32 = 0,
    vocab_widened: bool = false,
    ctx_pos: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, target: *exec.Engine, draft_dir: []const u8) !*Draft {
        var scratch_arena = std.heap.ArenaAllocator.init(gpa);
        defer scratch_arena.deinit();
        const sa = scratch_arena.allocator();

        const cfg_path = try std.fs.path.join(sa, &.{ draft_dir, "config.json" });
        const cfg_bytes = try loader.readFile(sa, cfg_path);
        const cfg = try parseConfig(gpa, sa, cfg_bytes);
        errdefer gpa.free(cfg.target_layer_ids);

        const valid_vocab = target.program.meta.vocab;
        if (valid_vocab > cfg.vocab_size) return error.DraftVocabMismatch;
        if (cfg.selector_softcap_mode != .after_correction and cfg.final_logit_softcapping > 0) {
            return error.UnsupportedSelectorSoftcapMode;
        }

        // Resolve target capture slots.
        const total_ids = cfg.target_layer_ids.len;
        if (total_ids == 0) return error.InvalidDraftCaptureLayers;
        const traces_len = target.program.traces.len;
        var include_final_norm = false;
        var trace_count = total_ids;
        if (traces_len > 0 and cfg.target_layer_ids[total_ids - 1] == traces_len - 1 and target.program.draft_final_norm != null) {
            include_final_norm = true;
            trace_count = total_ids - 1;
        } else if (std.mem.eql(u8, target.program.meta.model_type, "inkling2_loop") and
            traces_len > 1 and cfg.target_layer_ids[total_ids - 1] >= traces_len and
            cfg.target_layer_ids[total_ids - 1] == cfg.num_target_layers and
            target.program.draft_final_norm != null)
        {
            include_final_norm = true;
            trace_count = total_ids - 1;
        }
        const trace_indices = try gpa.alloc(u32, trace_count);
        errdefer gpa.free(trace_indices);
        const remapping = traces_len > 1 and std.mem.eql(u8, target.program.meta.model_type, "inkling2_loop") and
            cfg.target_layer_ids[total_ids - 1] >= traces_len;
        var capture_stream_count: u32 = 1;
        if (remapping) {
            if (std.c.getenv("NANO_DFLASH_REMAP")) |raw| {
                const spec = std.mem.span(raw);
                if (spec.len > 0) {
                    var it = std.mem.splitScalar(u8, spec, ',');
                    var idx: usize = 0;
                    while (it.next()) |tok| {
                        const trimmed = std.mem.trim(u8, tok, " \t");
                        if (trimmed.len == 0 or idx >= trace_count) return error.InvalidDraftCaptureLayers;
                        const tid = std.fmt.parseInt(u32, trimmed, 10) catch return error.InvalidDraftCaptureLayers;
                        if (tid >= traces_len) return error.InvalidDraftCaptureLayers;
                        trace_indices[idx] = tid;
                        idx += 1;
                    }
                    if (idx != trace_count) return error.InvalidDraftCaptureLayers;
                } else if (traces_len == inkling_plan.dflash_2p_traces and trace_count == 3) {
                    trace_indices[0] = inkling_plan.dflash_2p_remap_0;
                    trace_indices[1] = inkling_plan.dflash_2p_remap_1;
                    trace_indices[2] = inkling_plan.dflash_2p_remap_2;
                } else {
                    for (0..trace_count) |i| {
                        const tid = cfg.target_layer_ids[i];
                        trace_indices[i] = @min(@as(u32, @intCast(traces_len - 1)), @as(u32, @intCast((@as(u64, tid) * (traces_len - 1) + cfg.num_target_layers / 2) / cfg.num_target_layers)));
                    }
                }
            } else if (traces_len == inkling_plan.dflash_2p_traces and trace_count == 3) {
                trace_indices[0] = inkling_plan.dflash_2p_remap_0;
                trace_indices[1] = inkling_plan.dflash_2p_remap_1;
                trace_indices[2] = inkling_plan.dflash_2p_remap_2;
            } else {
                for (0..trace_count) |i| {
                    const tid = cfg.target_layer_ids[i];
                    trace_indices[i] = @min(@as(u32, @intCast(traces_len - 1)), @as(u32, @intCast((@as(u64, tid) * (traces_len - 1) + cfg.num_target_layers / 2) / cfg.num_target_layers)));
                }
            }
            for (trace_indices, 0..) |tid, i| {
                if (tid >= traces_len) return error.InvalidDraftCaptureLayers;
                const w = target.program.traces[tid].view.width;
                if (w == 0 or w % cfg.hidden_size != 0) return error.DraftHiddenSizeMismatch;
                const sc = w / cfg.hidden_size;
                if (i == 0) capture_stream_count = sc else if (sc != capture_stream_count) return error.DraftHiddenSizeMismatch;
            }
        } else {
            for (0..trace_count) |i| {
                const tid = cfg.target_layer_ids[i];
                if (tid >= traces_len) return error.InvalidDraftCaptureLayers;
                const w = target.program.traces[tid].view.width;
                if (w == 0 or w % cfg.hidden_size != 0) return error.DraftHiddenSizeMismatch;
                const sc = w / cfg.hidden_size;
                if (i == 0) capture_stream_count = sc else if (sc != capture_stream_count) return error.DraftHiddenSizeMismatch;
                trace_indices[i] = tid;
            }
        }
        if (include_final_norm) {
            if (target.program.draft_final_norm.?.view.width != cfg.hidden_size) return error.DraftHiddenSizeMismatch;
        }

        const embed = target.findWeight("model.llm.embed.weight") orelse
            target.findWeight("embed.weight") orelse
            target.findWeight("model.embed_tokens.weight") orelse
            target.findWeight("model.language_model.embed_tokens.weight") orelse
            target.findWeight("language_model.embed_tokens.weight") orelse
            target.findWeight("embed_tokens.weight") orelse
            return error.MissingWeight;
        const embed_norm = target.findWeight("model.llm.embed_norm.weight") orelse target.findWeight("embed_norm.weight");
        const unembed = target.findWeight("model.llm.unembed.weight") orelse
            target.findWeight("unembed.weight") orelse
            target.findWeight("lm_head.weight") orelse
            target.findWeight("model.lm_head.weight") orelse
            target.findWeight("language_model.lm_head.weight") orelse
            if (std.mem.eql(u8, target.program.meta.model_type, "qwen4_moe")) embed else return error.MissingWeight;
        if (embed.tensor.shape.len != 2 or embed.tensor.shape[1] != cfg.hidden_size or embed.tensor.shape[0] < valid_vocab) return error.DraftWeightShapeMismatch;
        if (unembed.tensor.shape.len != 2 or unembed.tensor.shape[1] != cfg.hidden_size or unembed.tensor.shape[0] < valid_vocab) return error.DraftWeightShapeMismatch;
        var max_block: u32 = if (cfg.is_causal and target.knobs.dflash_max_block != 0)
            target.knobs.dflash_max_block
        else
            cfg.block_size;
        if (std.c.getenv("NANO_DFLASH_MAX_BLOCK")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (s.len > 0) {
                const v = std.fmt.parseInt(u32, s, 10) catch return error.InvalidDraftBlock;
                if (v < 2 or v > 16) return error.InvalidDraftBlock;
                max_block = if (cfg.is_causal) v else @min(v, cfg.block_size);
            }
        }
        max_block = @min(@as(u32, 16), @max(@as(u32, 2), max_block));
        if (!cfg.is_causal) max_block = cfg.block_size;

        if (embed.quant) |eq| {
            if (eq.bits != 4 and eq.bits != 8) return error.UnsupportedQuantizedDraftTargetHead;
        }
        if (unembed.quant) |uq| {
            const q4_ok = uq.bits == 4 and uq.group_size == 64;
            const q8_ok = uq.bits == 8 and (uq.group_size == 32 or uq.group_size == 64 or uq.group_size == 128);
            if (!((q4_ok or q8_ok) and cfg.hidden_size % uq.group_size == 0 and max_block <= 16))
                return error.UnsupportedQuantizedDraftTargetHead;
        }
        if (embed_norm) |en| if (en.tensor.shape.len != 1 or en.tensor.shape[0] != cfg.hidden_size) return error.DraftWeightShapeMismatch;

        var store = try weights.Store.init(gpa, target.ctx, draft_dir, 0);
        errdefer store.deinit();

        const H = cfg.hidden_size;
        const I = cfg.intermediate_size;
        const q_dim = cfg.num_attention_heads * cfg.head_dim;
        const kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        const groups = H / cfg.conv_group_size;
        const conv_proj_dim = 2 * cfg.conv_kernel_size * groups;
        const num_capture: u32 = @intCast(total_ids);

        const fc = try store.get("fc.weight", &.{ H, num_capture * H });
        const hidden_norm = try store.get("hidden_norm.weight", &.{H});
        const norm = try store.get("norm.weight", &.{H});
        const sel_hidden_proj = try store.get("candidate_selector.hidden_projection.weight", &.{ cfg.selector_rank, H });
        const sel_pred_cb = try store.get("candidate_selector.predecessor_codebook", &.{ cfg.vocab_size, cfg.selector_rank });
        const sel_succ_cb = try store.get("candidate_selector.successor_codebook", &.{ cfg.vocab_size, cfg.selector_rank });

        const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer gpa.free(layers);
        for (layers, 0..) |*lw, l| {
            lw.* = .{
                .input_layernorm = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.input_layernorm.weight", .{l}), &.{H}),
                .post_attention_layernorm = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.post_attention_layernorm.weight", .{l}), &.{H}),
                .attn_conv_base = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.attention_conv.base_kernel", .{l}), &.{ 2, cfg.conv_kernel_size, H }),
                .attn_conv_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), &.{ conv_proj_dim, H }),
                .mlp_conv_base = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.mlp_conv.base_kernel", .{l}), &.{ 2, cfg.conv_kernel_size, H }),
                .mlp_conv_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), &.{ conv_proj_dim, H }),
                .q_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.q_proj.weight", .{l}), &.{ q_dim, H }),
                .k_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.k_proj.weight", .{l}), &.{ kv_dim, H }),
                .v_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.v_proj.weight", .{l}), &.{ kv_dim, H }),
                .o_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.o_proj.weight", .{l}), &.{ H, q_dim }),
                .q_norm = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.q_norm.weight", .{l}), &.{cfg.head_dim}),
                .k_norm = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.self_attn.k_norm.weight", .{l}), &.{cfg.head_dim}),
                .gate_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.mlp.gate_proj.weight", .{l}), &.{ I, H }),
                .up_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.mlp.up_proj.weight", .{l}), &.{ I, H }),
                .down_proj = try store.get(try std.fmt.allocPrint(sa, "layers.{d}.mlp.down_proj.weight", .{l}), &.{ H, I }),
            };
        }

        const eff_window: u32 = if (cfg.sliding_window == 0) target.context else cfg.sliding_window;
        const cap_window: u32 = if (eff_window > 1) eff_window - 1 else target.context;
        const capture_cap = @max(max_block, @min(cap_window, @max(target.batch, @as(u32, 512))));
        const commit_chunk = @min(@as(u32, 512), capture_cap);
        const ring_cap = eff_window + max_block;
        const B = max_block;
        const P = B - 1;
        const shards: u32 = if (valid_vocab >= 131072 and cfg.selector_top_k <= 16) 128 else @max(@as(u32, 64), (valid_vocab + 24 * 256 - 1) / (24 * 256));

        const capture_buf = try target.ctx.alloc(@as(usize, capture_cap) * num_capture * H);
        errdefer capture_buf.deinit();

        const k_rings = try gpa.alloc(metal.Buffer, cfg.num_hidden_layers);
        errdefer gpa.free(k_rings);
        const v_rings = try gpa.alloc(metal.Buffer, cfg.num_hidden_layers);
        errdefer gpa.free(v_rings);
        var allocated_rings: usize = 0;
        errdefer for (0..allocated_rings) |j| {
            k_rings[j].deinit();
            v_rings[j].deinit();
        };
        const ring_words = (@as(usize, ring_cap) * kv_dim + 1) / 2;
        for (0..cfg.num_hidden_layers) |j| {
            k_rings[j] = try target.ctx.alloc(ring_words);
            errdefer k_rings[j].deinit();
            v_rings[j] = try target.ctx.alloc(ring_words);
            allocated_rings += 1;
        }

        // Lay out unified scratch `arena`. Region A (`ctx_proj`, `k_ctx`, `v_ctx`) and
        // Region B (block execution) do not overlap temporally, so we can overlap or keep separate.
        const align64 = struct {
            fn pad(x: usize) usize {
                return (x + 63) / 64 * 64;
            }
        }.pad;

        const nextOff = struct {
            fn alloc(c: *usize, words: usize) u32 {
                const res: u32 = @intCast(c.*);
                c.* += (words + 63) / 64 * 64;
                return res;
            }
        }.alloc;

        var cur: usize = 0;
        const off_tokens = nextOff(&cur, B);
        // Commit region starts strictly after `off_tokens` so `commitContext` and CPU token setup
        // never alias inside the same command buffer.
        const off_ctx_proj: u32 = @intCast(cur);
        const off_k_ctx: u32 = @intCast(@as(usize, off_ctx_proj) + align64(@as(usize, commit_chunk) * H));
        const off_v_ctx: u32 = @intCast(@as(usize, off_k_ctx) + align64(@as(usize, commit_chunk) * kv_dim));
        const commit_words = @as(usize, off_v_ctx) + align64(@as(usize, commit_chunk) * kv_dim);

        const off_hidden = nextOff(&cur, B * H);
        const off_norm = nextOff(&cur, B * H);
        const off_conv_dyn = nextOff(&cur, B * conv_proj_dim);
        const off_conv_x = nextOff(&cur, B * H);
        const off_q = nextOff(&cur, B * q_dim);
        const off_k = nextOff(&cur, B * kv_dim);
        const off_v = nextOff(&cur, B * kv_dim);
        const off_att = nextOff(&cur, B * q_dim);
        const off_proj = nextOff(&cur, B * H);
        const off_gate = nextOff(&cur, B * I);
        const off_up = nextOff(&cur, B * I);
        const off_hsel = nextOff(&cur, P * cfg.selector_rank);
        const off_logits = nextOff(&cur, P * valid_vocab);
        const sel_rows: usize = if (P > 0) 1 + (2 * P - 1) * @as(usize, cfg.selector_top_k) else 0;
        const sel_words: usize = (sel_rows * @as(usize, cfg.selector_rank) + 1) / 2;
        const off_sel_scratch = nextOff(&cur, sel_words);
        const block_words = cur;

        const arena = try target.ctx.alloc(@max(commit_words, block_words));
        errdefer arena.deinit();

        const rope_tables = try target.ctx.alloc(cfg.head_dim / 2);
        errdefer rope_tables.deinit();
        {
            const inv = if (metal.is_cuda) try gpa.alloc(f32, cfg.head_dim / 2) else rope_tables.floats();
            defer if (metal.is_cuda) gpa.free(inv);
            const d_f64: f64 = @floatFromInt(cfg.head_dim);
            const theta_f64: f64 = @floatCast(cfg.rope_theta);
            for (0..cfg.head_dim / 2) |j| {
                const exp: f64 = @as(f64, @floatFromInt(2 * j)) / d_f64;
                inv[j] = @floatCast(1.0 / std.math.pow(f64, theta_f64, exp));
            }
            if (metal.is_cuda) try rope_tables.upload(target.ctx, 0, std.mem.sliceAsBytes(inv));
        }

        const top_part_vals = try target.ctx.alloc(P * shards * (cfg.selector_top_k + 2));
        errdefer top_part_vals.deinit();
        const top_part_ids = try target.ctx.alloc(P * shards * cfg.selector_top_k);
        errdefer top_part_ids.deinit();
        const top_vals = try target.ctx.alloc(P * (cfg.selector_top_k + 1));
        errdefer top_vals.deinit();
        const top_ids = try target.ctx.alloc(P * cfg.selector_top_k);
        errdefer top_ids.deinit();
        const out_tokens = try target.ctx.alloc(2 * B + 16);
        errdefer out_tokens.deinit();
        const pipe_state = try target.ctx.alloc(16);
        errdefer pipe_state.deinit();
        const splitk_max_m: u32 = @max(H, q_dim);
        const splitk_buf = try target.ctx.alloc(8 * @as(usize, B) * splitk_max_m);
        errdefer splitk_buf.deinit();
        const att_partials = try target.ctx.alloc(32 * @as(usize, cfg.num_attention_heads) * B * 132);
        errdefer att_partials.deinit();

        var d2_spin = target.knobs.d2_spin;
        if (std.c.getenv("NANO_DFLASH_SPIN")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) {
                d2_spin = true;
            } else if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
                d2_spin = false;
            }
        }
        var dcut_enabled = target.knobs.dflash_dcut;
        if (std.c.getenv("NANO_DFLASH_DCUT")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) {
                dcut_enabled = true;
            } else if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
                dcut_enabled = false;
            }
        }
        var dcut_r_min: u32 = if (target.m1_tuned) 1 else 2;
        if (std.c.getenv("NANO_DFLASH_DCUT_RMIN")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (s.len > 0) {
                dcut_r_min = std.fmt.parseInt(u32, s, 10) catch return error.InvalidDraftBlock;
            }
        }
        var dcut_adaptive = true;
        if (std.c.getenv("NANO_ADAPTIVE_DCUT")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
                dcut_adaptive = false;
            }
        }
        var active_vocab_env = true;
        if (std.c.getenv("NANO_DFLASH_ACTIVE_VOCAB")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
                active_vocab_env = false;
            }
        }
        // Enable 98,304 + 320 trailing special tokens active vocab subset on large-vocab models (e.g. Qwen4 248K).
        const vsplit: u32 = 98304;
        const vtail_len_min: u32 = 320;
        const vtail_start: u32 = if (valid_vocab > vsplit + vtail_len_min + 32) ((valid_vocab - vtail_len_min) / 32) * 32 else 0;
        const active_vocab_enabled = active_vocab_env and valid_vocab >= 200000 and vtail_start > vsplit and
            unembed.quant != null and unembed.quant.?.bits == 4 and unembed.quant.?.group_size == 64 and
            unembed.quant.?.scale_dtype == 2 and unembed.quant.?.bias_dtype == 2 and H % 128 == 0;

        var history_copy = target.knobs.dflash_history_copy;
        if (std.c.getenv("NANO_DFLASH_COPY")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) {
                history_copy = true;
            } else if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
                history_copy = false;
            }
        }

        var raw_quant: u32 = target.knobs.dflash_quant;
        if (std.c.getenv("NANO_DFLASH_QUANT")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "0")) {
                raw_quant = 0;
            } else if (std.mem.eql(u8, s, "q8") or std.mem.eql(u8, s, "1")) {
                raw_quant = 1;
            } else if (std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "2")) {
                raw_quant = 2;
            } else if (std.mem.eql(u8, s, "q4_q8head") or std.mem.eql(u8, s, "3")) {
                raw_quant = 3;
            } else if (std.mem.eql(u8, s, "q8_q4head") or std.mem.eql(u8, s, "4")) {
                raw_quant = 4;
            } else return error.InvalidDflashQuant;
        }
        if (raw_quant > 4) return error.InvalidDflashQuant;
        var quant_mode: QuantMode = @enumFromInt(raw_quant);

        var q_buf: ?metal.Buffer = null;
        errdefer if (q_buf) |qb| qb.deinit();
        var s_buf: ?metal.Buffer = null;
        errdefer if (s_buf) |sb| sb.deinit();
        var fc_q: ?QuantSlice = null;
        var unembed_q: ?QuantSlice = null;
        var quant_layers: ?[]QuantLayer = null;
        errdefer if (quant_layers) |ql| gpa.free(ql);

        if (quant_mode != .bf16) {
            const in_w = num_capture * H;
            const quantize_unembed = (unembed.quant == null);
            const can_quant = blk: {
                if (H % 128 != 0 or in_w % 128 != 0 or q_dim % 128 != 0 or I % 128 != 0) break :blk false;
                if (q_dim % 16 != 0 or kv_dim % 16 != 0 or I % 16 != 0 or H % 16 != 0) break :blk false;
                if (fc.tensor.dtype != .bf16 or fc.quant != null) break :blk false;
                if (quantize_unembed and unembed.tensor.dtype != .bf16) break :blk false;
                for (layers) |lw| {
                    for ([_]weights.Weight{ lw.q_proj, lw.k_proj, lw.v_proj, lw.o_proj, lw.gate_proj, lw.up_proj, lw.down_proj }) |w| {
                        if (w.tensor.dtype != .bf16 or w.quant != null) break :blk false;
                    }
                }
                break :blk true;
            };
            if (can_quant) {
                const layers_q8 = quant_mode == .q8 or quant_mode == .q8_q4head;
                const head_q8 = quant_mode == .q8 or quant_mode == .q4_q8head;
                var q_cur: u64 = 0;
                var s_cur: u64 = 0;

                const ql = try gpa.alloc(QuantLayer, cfg.num_hidden_layers);
                quant_layers = ql;

                const head_pad_m: u32 = ((valid_vocab + 31) / 32) * 32;
                if (quantize_unembed) {
                    unembed_q = reserveQuantSlice(valid_vocab, head_pad_m, H, head_q8, &q_cur, &s_cur);
                }

                const fc_pad_m: u32 = ((H + 15) / 16) * 16;
                const f_qs = reserveQuantSlice(H, fc_pad_m, in_w, layers_q8, &q_cur, &s_cur);
                fc_q = f_qs;

                for (ql) |*dql| {
                    dql.* = .{
                        .q_proj = reserveQuantSlice(q_dim, ((q_dim + 15) / 16) * 16, H, layers_q8, &q_cur, &s_cur),
                        .k_proj = reserveQuantSlice(kv_dim, ((kv_dim + 15) / 16) * 16, H, layers_q8, &q_cur, &s_cur),
                        .v_proj = reserveQuantSlice(kv_dim, ((kv_dim + 15) / 16) * 16, H, layers_q8, &q_cur, &s_cur),
                        .o_proj = reserveQuantSlice(H, ((H + 15) / 16) * 16, q_dim, layers_q8, &q_cur, &s_cur),
                        .gate_proj = reserveQuantSlice(I, ((I + 15) / 16) * 16, H, layers_q8, &q_cur, &s_cur),
                        .up_proj = reserveQuantSlice(I, ((I + 15) / 16) * 16, H, layers_q8, &q_cur, &s_cur),
                        .down_proj = reserveQuantSlice(H, ((H + 15) / 16) * 16, I, layers_q8, &q_cur, &s_cur),
                    };
                }

                const qb = try target.ctx.alloc(@max(@as(usize, 1), @as(usize, @intCast((q_cur + 3) / 4))));
                q_buf = qb;
                const sb = try target.ctx.alloc(@max(@as(usize, 1), @as(usize, @intCast((s_cur + 3) / 4))));
                s_buf = sb;

                var qctx = target.ctx;
                qctx.nano_dispatch_flags = gpu.d2_concurrent;
                if (unembed_q) |u_qs| {
                    try dispatchQuantizeWeight(qctx, unembed, head_pad_m, u_qs, qb, sb);
                }
                try dispatchQuantizeWeight(qctx, fc, fc_pad_m, f_qs, qb, sb);
                for (layers, ql) |lw, dql| {
                    try dispatchQuantizeWeight(qctx, lw.q_proj, ((q_dim + 15) / 16) * 16, dql.q_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.k_proj, ((kv_dim + 15) / 16) * 16, dql.k_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.v_proj, ((kv_dim + 15) / 16) * 16, dql.v_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.o_proj, ((H + 15) / 16) * 16, dql.o_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.gate_proj, ((I + 15) / 16) * 16, dql.gate_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.up_proj, ((I + 15) / 16) * 16, dql.up_proj, qb, sb);
                    try dispatchQuantizeWeight(qctx, lw.down_proj, ((H + 15) / 16) * 16, dql.down_proj, qb, sb);
                }
                try gpu.finishWait(qctx, d2_spin, null);
            } else {
                quant_mode = .bf16;
            }
        }

        try target.enableGdnTape();

        var history = try HistoryMatcher.init(gpa);
        errdefer history.deinit(gpa);

        const self = try gpa.create(Draft);
        self.* = .{
            .gpa = gpa,
            .cfg = cfg,
            .valid_vocab = valid_vocab,
            .store = store,
            .trace_indices = trace_indices,
            .include_final_norm = include_final_norm,
            .capture_stream_count = capture_stream_count,
            .num_capture = num_capture,
            .max_block = max_block,
            .capture_cap = capture_cap,
            .commit_chunk = commit_chunk,
            .ring_cap = ring_cap,
            .shards = shards,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .sel_hidden_proj = sel_hidden_proj,
            .sel_pred_cb = sel_pred_cb,
            .sel_succ_cb = sel_succ_cb,
            .layers = layers,
            .embed = embed,
            .embed_norm = embed_norm,
            .unembed = unembed,
            .capture_buf = capture_buf,
            .k_rings = k_rings,
            .v_rings = v_rings,
            .arena = arena,
            .rope_tables = rope_tables,
            .top_part_vals = top_part_vals,
            .top_part_ids = top_part_ids,
            .top_vals = top_vals,
            .top_ids = top_ids,
            .out_tokens = out_tokens,
            .pipe_state = pipe_state,
            .splitk_buf = splitk_buf,
            .att_partials = att_partials,
            .splitk_max_m = splitk_max_m,
            .wide_gpu = target.wide_gpu,
            .quant_mode = quant_mode,
            .q_buf = q_buf,
            .s_buf = s_buf,
            .fc_q = fc_q,
            .unembed_q = unembed_q,
            .quant_layers = quant_layers,
            .off_ctx_proj = off_ctx_proj,
            .off_k_ctx = off_k_ctx,
            .off_v_ctx = off_v_ctx,
            .off_tokens = off_tokens,
            .off_hidden = off_hidden,
            .off_norm = off_norm,
            .off_conv_dyn = off_conv_dyn,
            .off_conv_x = off_conv_x,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_att = off_att,
            .off_proj = off_proj,
            .off_gate = off_gate,
            .off_up = off_up,
            .off_hsel = off_hsel,
            .off_logits = off_logits,
            .off_sel_scratch = off_sel_scratch,
            .d2_spin = d2_spin,
            .dcut_enabled = dcut_enabled,
            .dcut_r_min = dcut_r_min,
            .dcut = .{ .adaptive = dcut_adaptive },
            .history = history,
            .history_copy = history_copy,
            .active_vocab_enabled = active_vocab_enabled,
            .vsplit = vsplit,
            .vtail_start = vtail_start,
        };
        return self;
    }

    pub fn deinit(self: *Draft) void {
        self.history.deinit(self.gpa);
        if (self.quant_layers) |ql| self.gpa.free(ql);
        if (self.s_buf) |sb| sb.deinit();
        if (self.q_buf) |qb| qb.deinit();
        self.att_partials.deinit();
        self.splitk_buf.deinit();
        self.pipe_state.deinit();
        self.out_tokens.deinit();
        self.top_ids.deinit();
        self.top_vals.deinit();
        self.top_part_ids.deinit();
        self.top_part_vals.deinit();
        self.rope_tables.deinit();
        self.arena.deinit();
        for (self.k_rings, self.v_rings) |kr, vr| {
            kr.deinit();
            vr.deinit();
        }
        self.gpa.free(self.k_rings);
        self.gpa.free(self.v_rings);
        self.capture_buf.deinit();
        self.gpa.free(self.layers);
        self.store.deinit();
        self.gpa.free(self.trace_indices);
        self.gpa.free(self.cfg.target_layer_ids);
        self.gpa.destroy(self);
    }

    fn reserveQuantSlice(m: u32, pad_m: u32, n: u32, is_q8: bool, q_cur: *u64, s_cur: *u64) QuantSlice {
        const q_off = q_cur.*;
        const s_off = s_cur.*;
        const groups: u64 = @as(u64, pad_m) * (n / 32);
        const q_len = groups * (if (is_q8) @as(u64, 32) else 16);
        const s_len = groups * 2;
        q_cur.* += ((q_len + 15) / 16) * 16;
        s_cur.* += ((s_len + 15) / 16) * 16;
        return .{ .q_off = q_off, .s_off = s_off, .m = m, .n = n, .is_q8 = is_q8 };
    }

    fn dispatchQuantizeWeight(ctx: metal.Context, w: weights.Weight, pad_m: u32, qs: QuantSlice, q_buf: metal.Buffer, s_buf: metal.Buffer) !void {
        var qp: gpu.Params = .{
            .w = w.tensor.offset,
            .s = qs.q_off,
            .b = qs.s_off,
            .m = qs.m,
            .pad_r = pad_m,
            .n = qs.n,
        };
        try gpu.dispatch(ctx, if (qs.is_q8) "df_quantize_bf16_to_q8" else "df_quantize_bf16_to_q4", &.{ w.buffer, q_buf, s_buf }, &qp, @as(usize, pad_m) * qs.n, 256);
    }

    pub fn reset(self: *Draft) void {
        self.ctx_pos = 0;
        self.dcut.reset();
        self.history.clear();
        self.oob_hits = 0;
        self.vocab_widened = false;
    }

    /// Synchronize draft KV rings and position after CLS materialization or rollback.
    /// Because CLS does not snapshot draft KV rings or history, unconditionally clears
    /// draft rings and history on both cold switches and rollbacks so no prior-query
    /// or cross-tenant state leaks into draft attention or history copy.
    pub fn syncClsState(self: *Draft, ctx: metal.Context, hippo_pos: u32, clear_rings: bool) !void {
        _ = clear_rings;
        try ctx.finish();
        for (self.k_rings, self.v_rings) |kr, vr| {
            try kr.zero(ctx);
            try vr.zero(ctx);
        }
        self.reset();
        self.ctx_pos = hippo_pos;
    }

    fn observeVocabTokens(self: *Draft, ids: []const u32) void {
        if (!self.active_vocab_enabled or self.vocab_widened) return;
        for (ids) |tok| {
            if (tok >= self.vsplit and tok < self.vtail_start) {
                self.oob_hits += 1;
                if (self.oob_hits >= 3) {
                    self.vocab_widened = true;
                    return;
                }
            }
        }
    }

    pub fn serializeCartridge(self: *const Draft, a: std.mem.Allocator) ![]u8 {
        const kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        const ring_words: usize = (@as(usize, self.ring_cap) * kv_dim + 1) / 2;
        const ring_bytes: usize = ring_words * 4;
        if (metal.is_cuda) return error.UnsupportedBackend;
        const total_len: usize = 32 + self.layers.len * 2 * ring_bytes;
        const out = try a.alloc(u8, total_len);
        @memcpy(out[0..8], "NANODF01");
        std.mem.writeInt(u32, out[8..12], 1, .little);
        std.mem.writeInt(u32, out[12..16], self.ctx_pos, .little);
        std.mem.writeInt(u32, out[16..20], @intCast(self.layers.len), .little);
        std.mem.writeInt(u32, out[20..24], self.ring_cap, .little);
        std.mem.writeInt(u32, out[24..28], kv_dim, .little);
        std.mem.writeInt(u32, out[28..32], @intCast(ring_words), .little);
        var off: usize = 32;
        for (self.k_rings, self.v_rings) |kr, vr| {
            @memcpy(out[off..][0..ring_bytes], std.mem.sliceAsBytes(kr.floats()[0..ring_words]));
            off += ring_bytes;
            @memcpy(out[off..][0..ring_bytes], std.mem.sliceAsBytes(vr.floats()[0..ring_words]));
            off += ring_bytes;
        }
        return out;
    }

    pub fn saveCartridge(self: *const Draft, a: std.mem.Allocator, path: []const u8) !void {
        if (metal.is_cuda) return error.UnsupportedBackend;
        const kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        const ring_words: usize = (@as(usize, self.ring_cap) * kv_dim + 1) / 2;
        const tmp = try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0);
        const final = try a.dupeSentinel(u8, path, 0);
        const fd = open(tmp, 0x1 | 0x200 | 0x400, @as(c_uint, 0o644));
        if (fd < 0) return error.CannotCreateFile;
        errdefer {
            _ = close(fd);
            _ = unlink(tmp);
        }
        var hdr: [32]u8 = @splat(0);
        @memcpy(hdr[0..8], "NANODF01");
        std.mem.writeInt(u32, hdr[8..12], 1, .little);
        std.mem.writeInt(u32, hdr[12..16], self.ctx_pos, .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(self.layers.len), .little);
        std.mem.writeInt(u32, hdr[20..24], self.ring_cap, .little);
        std.mem.writeInt(u32, hdr[24..28], kv_dim, .little);
        std.mem.writeInt(u32, hdr[28..32], @intCast(ring_words), .little);
        try io.writeAll(fd, &hdr);
        for (self.k_rings, self.v_rings) |kr, vr| {
            try io.writeAll(fd, std.mem.sliceAsBytes(kr.floats()[0..ring_words]));
            try io.writeAll(fd, std.mem.sliceAsBytes(vr.floats()[0..ring_words]));
        }
        if (close(fd) != 0) return error.OutputFailed;
        if (rename(tmp, final) != 0) return error.CannotRenameFile;
    }

    pub fn loadCartridge(self: *Draft, a: std.mem.Allocator, path: []const u8, expected_pos: u32) !void {
        const map = try metal.Mapping.open(a, path);
        defer map.deinit();
        return self.loadCartridgeFromBytes(map.bytes, expected_pos);
    }

    pub fn loadCartridgeFromBytes(self: *Draft, raw: []const u8, expected_pos: u32) !void {
        if (metal.is_cuda) return error.UnsupportedBackend;
        const kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        const ring_words: usize = (@as(usize, self.ring_cap) * kv_dim + 1) / 2;
        const ring_bytes: usize = ring_words * 4;
        const expected_len: usize = 32 + self.layers.len * 2 * ring_bytes;
        if (raw.len != expected_len) return error.TruncatedCartridge;
        if (!std.mem.eql(u8, raw[0..8], "NANODF01")) return error.InvalidCartridgeMagic;
        if (std.mem.readInt(u32, raw[8..12], .little) != 1) return error.UnsupportedCartridgeVersion;
        const ctx_pos = std.mem.readInt(u32, raw[12..16], .little);
        const n_layers = std.mem.readInt(u32, raw[16..20], .little);
        const r_cap = std.mem.readInt(u32, raw[20..24], .little);
        const k_dim = std.mem.readInt(u32, raw[24..28], .little);
        const r_words = std.mem.readInt(u32, raw[28..32], .little);
        if (ctx_pos != expected_pos or n_layers != self.layers.len or r_cap != self.ring_cap or k_dim != kv_dim or r_words != ring_words) return error.CartridgeStateMismatch;
        var off: usize = 32;
        for (self.k_rings, self.v_rings) |kr, vr| {
            @memcpy(std.mem.sliceAsBytes(kr.floats()[0..ring_words]), raw[off..][0..ring_bytes]);
            off += ring_bytes;
            @memcpy(std.mem.sliceAsBytes(vr.floats()[0..ring_words]), raw[off..][0..ring_bytes]);
            off += ring_bytes;
        }
        self.ctx_pos = ctx_pos;
        self.dcut.reset();
        self.history.clear();
        self.oob_hits = 0;
        self.vocab_widened = false;
    }

    pub fn makeCapture(self: *const Draft, row0: u32, rows: u32, dst_row0: u32) exec.Capture {
        return .{
            .trace_indices = self.trace_indices,
            .include_final_norm = self.include_final_norm,
            .stream_count = self.capture_stream_count,
            .row0 = row0,
            .rows = rows,
            .dest = self.capture_buf,
            .width = self.cfg.hidden_size,
            .stride = self.num_capture * self.cfg.hidden_size,
            .dst_row0 = dst_row0,
        };
    }

    fn dispatchLinear(
        self: *const Draft,
        ctx: metal.Context,
        src_buf: metal.Buffer,
        src_off: u32,
        src_stride: u32,
        w: weights.Weight,
        dst_buf: metal.Buffer,
        dst_off: u32,
        dst_stride: u32,
        rows: u32,
        m: u32,
        n: u32,
        round_in: bool,
        round_out: bool,
        concurrent_first: bool,
    ) !void {
        if (n % 4 != 0) return error.InvalidDraftLinearWidth;
        var first_ctx = ctx;
        if (concurrent_first) first_ctx.nano_dispatch_flags = gpu.d2_concurrent;
        var barrier_ctx = ctx;
        barrier_ctx.nano_dispatch_flags = null;
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .dtype = @backingInt(w.tensor.dtype),
            .rows = rows,
            .row0 = 0,
            .x = src_off,
            .xs = src_stride,
            .y = dst_off,
            .ys = dst_stride,
            .n = n,
            .m = m,
            .flags = (if (round_in) gpu.flag_round_bf16 else 0) | (if (round_out) gpu.flag_round_out else 0),
        };
        if (w.quant) |q| {
            if (!metal.is_cuda and rows <= 16 and q.bits == 4 and q.group_size == 64 and n % 64 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                p.s = q.scale_offset;
                p.b = q.bias_offset;
                p.sdtype = q.scale_dtype;
                p.bdtype = q.bias_dtype;
                p.bits = q.bits;
                p.group = q.group_size;
                if (q.scale_dtype == 2 and q.bias_dtype == 2 and !round_in and !round_out and n % 128 == 0) {
                    const al16 = w.tensor.offset % 16 == 0 and q.scale_offset % 2 == 0 and q.bias_offset % 2 == 0;
                    if (al16 and rows >= 3 and rows <= 8 and m >= 32768 and
                        (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true))
                    {
                        if (if (std.c.getenv("NANO_VERIFY_DSPARK_V2")) |v| v[0] != '0' else !self.wide_gpu) {
                            try gpu.dispatch(first_ctx, "mk_m1_df_q4_verify_dspark_nt4_s4", &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 31) / 32) * 128, 128);
                        } else {
                            try gpu.dispatch(first_ctx, "mk_m1_df_q4_verify_dspark_nt4_s8", &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 31) / 32) * 256, 256);
                        }
                    } else if (!self.wide_gpu and al16 and rows >= 1 and rows <= 8) {
                        try gpu.dispatch(first_ctx, "mk_m1_df_linear_regmma_4s_nt4_k128_db_al16", &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 127) / 128) * 128, 128);
                    } else {
                        const kname: [:0]const u8 = if (rows > 8)
                            (if (al16) "df_mlx_q4_g64_regmma_half_4s_nt2_m16_k128_db_al16" else "df_mlx_q4_g64_regmma_half_4s_nt2_m16_k128_db")
                        else if (al16)
                            "df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_al16"
                        else
                            "df_mlx_q4_g64_regmma_half_4s_nt2_k128_db";
                        try gpu.dispatch(first_ctx, kname, &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 63) / 64) * 128, 128);
                    }
                } else {
                    var r0: u32 = 0;
                    while (r0 < rows) : (r0 += 8) {
                        const cr = @min(@as(u32, 8), rows - r0);
                        p.row0 = r0;
                        p.rows = cr;
                        var chunk_ctx = if (r0 == 0) first_ctx else ctx;
                        if (r0 > 0) chunk_ctx.nano_dispatch_flags = gpu.d2_concurrent;
                        if (q.scale_dtype == 2 and q.bias_dtype == 2 and !round_in and !round_out) {
                            try gpu.dispatch(chunk_ctx, "df_mlx_q4_g64_half_mma_4s_bn64_bk64_fast", &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 63) / 64) * 128, 128);
                        } else {
                            try gpu.dispatch(chunk_ctx, "df_mlx_q4_g64_half_mma_1s_bn16_bk32", &.{ src_buf, w.buffer, q.scales, q.biases, dst_buf }, &p, ((@as(usize, m) + 15) / 16) * 32, 32);
                        }
                    }
                }
                return;
            }
            if (!metal.is_cuda and q.bits == 8 and src_buf.handle == dst_buf.handle) {
                p.s = q.scale_offset;
                p.b = q.bias_offset;
                p.sdtype = q.scale_dtype;
                p.bdtype = q.bias_dtype;
                p.bits = q.bits;
                p.group = q.group_size;
                const al16 = w.tensor.offset % 16 == 0;
                const fast_q8 = (q.group_size == 32 or q.group_size == 64 or q.group_size == 128) and
                    n % 16 == 0 and n % q.group_size == 0 and q.scale_dtype <= 2 and q.bias_dtype <= 2 and !round_in;
                if (fast_q8 and rows == 1) {
                    const threads = ((@as(usize, m) + 3) / 4) * 32;
                    const kn: [:0]const u8 = if (al16) "mk_linear_q8_r4_al16" else "mk_linear_q8_r4";
                    try gpu.dispatch(first_ctx, kn, &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, threads, @min(threads, 128));
                } else if (fast_q8 and rows >= 2 and rows <= 8 and n % 32 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    if (m > 32768) {
                        const threads = ((@as(usize, m) + 31) / 32) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_q8_verify_dspark_nt4_s1_al16" else "mk_q8_verify_dspark_nt4_s1";
                        try gpu.dispatch(first_ctx, kn, &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, threads, 32);
                    } else {
                        const threads = ((@as(usize, m) + 15) / 16) * 128;
                        const kn: [:0]const u8 = if (al16) "mk_q8_verify_dspark_nt2_s4_al16" else "mk_q8_verify_dspark_nt2_s4";
                        try gpu.dispatch(first_ctx, kn, &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, threads, 128);
                    }
                } else if (fast_q8 and (rows <= 8 or n % 64 != 0)) {
                    const threads = ((@as(usize, m) + 1) / 2) * 32;
                    const kn: [:0]const u8 = if (al16) "mk_linear_q8_verify_r2_al16" else "mk_linear_q8_verify_r2";
                    try gpu.dispatch(first_ctx, kn, &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, threads, @min(threads, 128));
                } else if (fast_q8) {
                    const tgs = ((@as(usize, m) + 15) / 16) * ((@as(usize, rows) + 31) / 32);
                    const kn: [:0]const u8 = if (al16) "mk_q8_prefill_mma_32x16_al16" else "mk_q8_prefill_mma_32x16";
                    try gpu.dispatch(first_ctx, kn, &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, tgs * 64, 64);
                } else {
                    try gpu.dispatch(first_ctx, "mk_linear_generic", &.{ w.buffer, q.scales, q.biases, dst_buf }, &p, @as(usize, m) * rows * 32, 128);
                }
                return;
            }
            return error.UnsupportedQuantizedDraftLinear;
        }
        if (metal.is_cuda) {
            const threads = ((@as(usize, m) + 15) / 16) * 128;
            try gpu.dispatch(first_ctx, "df_bf16_linear", &.{ src_buf, w.buffer, dst_buf }, &p, threads, 128);
            return;
        }
        if (rows <= 16) {
            const w_rows: u32 = @intCast(w.tensor.shape[0]);
            const tile16 = inkling_plan.bf16_mma_tile_n16;
            const tile32 = inkling_plan.bf16_mma_tile_n32;
            const pad16_m: u32 = ((m + tile16 - 1) / tile16) * tile16;
            const pad32_m: u32 = ((m + tile32 - 1) / tile32) * tile32;
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += 8) {
                const cr = @min(@as(u32, 8), rows - r0);
                p.row0 = r0;
                p.rows = cr;
                var chunk_ctx = if (r0 == 0) first_ctx else ctx;
                if (r0 > 0) chunk_ctx.nano_dispatch_flags = gpu.d2_concurrent;
                if (w.tensor.dtype == .bf16 and m <= 256 and n % 256 == 0 and w.tensor.offset % 16 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    try gpu.dispatch(chunk_ctx, "df_bf16_linear_splitk_rows_vec8", &.{ src_buf, w.buffer, dst_buf }, &p, @as(usize, m) * 256, 256);
                } else if (w.tensor.dtype == .bf16 and m <= 256 and n % 128 == 0 and w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    try gpu.dispatch(chunk_ctx, "df_bf16_linear_splitk_rows", &.{ src_buf, w.buffer, dst_buf }, &p, @as(usize, m) * 256, 256);
                } else if (w.tensor.dtype == .bf16 and m >= 16384 and w_rows >= pad32_m and n % 64 == 0 and w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    try gpu.dispatch(chunk_ctx, "df_bf16_mma_m8n32_direct", &.{ src_buf, w.buffer, dst_buf }, &p, ((@as(usize, m) + 31) / 32) * 128, 128);
                } else if (w.tensor.dtype == .bf16 and m >= 512 and m <= 4096 and m % 8 == 0 and n >= 256 and n % 64 == 0 and w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    const al16 = w.tensor.offset % 16 == 0;
                    if (cr >= 2 and n % 256 == 0 and (if (std.c.getenv("NANO_MOE_B28_SK4")) |v| v[0] != '0' else true)) {
                        if (m >= 1024) {
                            const kn: [:0]const u8 = if (al16) "mk_m1_df_bf16_verify_dspark_nt2_s8" else "mk_m1_df_bf16_verify_dspark_nt2_s8_al8";
                            try gpu.dispatch(chunk_ctx, kn, &.{ src_buf, w.buffer, dst_buf }, &p, ((@as(usize, m) + 15) / 16) * 256, 256);
                        } else {
                            const kn: [:0]const u8 = if (al16) "mk_m1_df_bf16_verify_dspark_nt1_s8" else "mk_m1_df_bf16_verify_dspark_nt1_s8_al8";
                            try gpu.dispatch(chunk_ctx, kn, &.{ src_buf, w.buffer, dst_buf }, &p, ((@as(usize, m) + 7) / 8) * 256, 256);
                        }
                    } else {
                        const kname: [:0]const u8 = if (self.wide_gpu)
                            (if (al16) "mk_bf16_mma_m8n8_intg_splitk_sg" else "mk_bf16_mma_m8n8_intg_splitk_sg_al8")
                        else
                            (if (al16) "mk_bf16_mma_m8n8_intg_splitk" else "mk_bf16_mma_m8n8_intg_splitk_al8");
                        try gpu.dispatch(chunk_ctx, kname, &.{ src_buf, w.buffer, dst_buf }, &p, @as(usize, m / 8) * 128, 128);
                    }
                } else if (w.tensor.dtype == .bf16 and (m % 16 == 0 or w_rows >= pad16_m) and n % 64 == 0 and w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0 and (m % 16 != 0 or (dst_off % 4 == 0 and dst_stride % 4 == 0))) {
                    const n_tiles: u32 = (m + 15) / 16;
                    const k_blocks: u32 = n / 64;
                    const desired: u32 = if (n_tiles >= 256 or (n_tiles >= 120 and n <= 2304)) 1 else (384 + n_tiles - 1) / n_tiles;
                    const max_by_k: u32 = @max(@as(u32, 1), k_blocks / 4);
                    const can_split = (m % 16 == 0) and (dst_off % 4 == 0) and (dst_stride % 4 == 0) and (m <= self.splitk_max_m);
                    const splits: u32 = if (can_split) @min(@as(u32, 8), @min(desired, max_by_k)) else 1;
                    p.taps = splits;
                    if (splits == 1) {
                        try gpu.dispatch(chunk_ctx, "df_bf16_mma_m8n16_direct", &.{ src_buf, w.buffer, dst_buf }, &p, @as(usize, n_tiles) * 64, 64);
                    } else {
                        const split_ctx = if (r0 == 0) first_ctx else barrier_ctx;
                        try gpu.dispatch(split_ctx, "df_bf16_mma_m8n16_direct", &.{ src_buf, w.buffer, self.splitk_buf }, &p, @as(usize, splits) * n_tiles * 64, 64);
                        try gpu.dispatch(barrier_ctx, "df_bf16_splitk_reduce", &.{ self.splitk_buf, dst_buf }, &p, @as(usize, cr) * (m / 4), 256);
                    }
                } else if (w.tensor.dtype == .bf16 and n % 64 == 0 and w.tensor.offset % 16 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    try gpu.dispatch(chunk_ctx, "df_bf16_mma_m8n16", &.{ src_buf, w.buffer, dst_buf }, &p, ((@as(usize, m) + 15) / 16) * 64, 64);
                } else if (w.tensor.dtype == .bf16 and n % 128 == 0 and w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0) {
                    try gpu.dispatch(chunk_ctx, "df_bf16_linear_2xR_vec", &.{ src_buf, w.buffer, dst_buf }, &p, ((@as(usize, m) + 1) / 2) * 32, 128);
                } else {
                    const threads = ((@as(usize, m) + 15) / 16) * 128;
                    try gpu.dispatch(chunk_ctx, "df_bf16_linear", &.{ src_buf, w.buffer, dst_buf }, &p, threads, 128);
                }
            }
            return;
        }
        const w_rows: u32 = @intCast(w.tensor.shape[0]);
        const tiles_n: u32 = (m + 63) / 64;
        const can_mma = w.tensor.dtype == .bf16 and w_rows >= tiles_n * 64 and n >= 32 and n % 32 == 0 and
            w.tensor.offset % 8 == 0 and src_off % 4 == 0 and src_stride % 4 == 0;
        if (can_mma) {
            const tiles_r = (@as(usize, rows) + 31) / 32;
            try gpu.dispatch(first_ctx, "df_bf16_matrix32", &.{ src_buf, w.buffer, dst_buf }, &p, @as(usize, tiles_n) * tiles_r * 128, 128);
            return;
        }
        const tiles_m = (@as(usize, m) + 31) / 32;
        const tiles_r = (@as(usize, rows) + 31) / 32;
        try gpu.dispatch(first_ctx, "df_bf16_linear_tile", &.{ src_buf, w.buffer, dst_buf }, &p, tiles_m * tiles_r * 128, 128);
    }

    fn useDfBodyDspark() bool {
        if (metal.is_cuda) return false;
        if (std.c.getenv("NANO_DF_BODY_DSPARK")) |v| return v[0] != '0';
        return true;
    }

    fn dispatchQuantLinear(
        self: *const Draft,
        ctx: metal.Context,
        src_buf: metal.Buffer,
        src_off: u32,
        src_stride: u32,
        wq: QuantSlice,
        dst_buf: metal.Buffer,
        dst_off: u32,
        dst_stride: u32,
        rows: u32,
        round_out: bool,
        concurrent_first: bool,
    ) !void {
        const qb = self.q_buf orelse return error.MissingQuantBuffers;
        const sb = self.s_buf orelse return error.MissingQuantBuffers;
        var first_ctx = ctx;
        if (concurrent_first) first_ctx.nano_dispatch_flags = gpu.d2_concurrent;
        var barrier_ctx = ctx;
        barrier_ctx.nano_dispatch_flags = null;
        var p: gpu.Params = .{
            .w = wq.q_off,
            .s = wq.s_off,
            .rows = rows,
            .row0 = 0,
            .x = src_off,
            .xs = src_stride,
            .y = dst_off,
            .ys = dst_stride,
            .n = wq.n,
            .m = wq.m,
            .flags = if (round_out) gpu.flag_round_out else 0,
        };
        if (!wq.is_q8 and rows >= 1 and rows <= 8 and wq.n % 64 == 0 and useDfBodyDspark()) {
            if (wq.m >= 16384) {
                try gpu.dispatch(first_ctx, "df_q4_dspark_nt4_s8", &.{ src_buf, qb, sb, dst_buf }, &p, ((@as(usize, wq.m) + 31) / 32) * 256, 256);
            } else {
                try gpu.dispatch(first_ctx, "df_q4_dspark_nt2_s8", &.{ src_buf, qb, sb, dst_buf }, &p, ((@as(usize, wq.m) + 15) / 16) * 256, 256);
            }
            return;
        }
        if (wq.m >= 16384) {
            try gpu.dispatch(first_ctx, if (wq.is_q8) "df_q8_mma_m8n32" else "df_q4_mma_m8n32", &.{ src_buf, qb, sb, dst_buf }, &p, ((@as(usize, wq.m) + 31) / 32) * 128, 128);
            return;
        }
        const n_tiles: u32 = (wq.m + 15) / 16;
        const k_blocks: u32 = wq.n / 128;
        const desired: u32 = if (n_tiles >= 256 or (n_tiles >= 120 and wq.n <= 2304)) 1 else (384 + n_tiles - 1) / n_tiles;
        const max_by_k: u32 = @max(@as(u32, 1), k_blocks / 4);
        const can_split = (wq.m % 16 == 0) and (dst_off % 4 == 0) and (dst_stride % 4 == 0) and (wq.m <= self.splitk_max_m);
        const splits: u32 = if (can_split) @min(@as(u32, 8), @min(desired, max_by_k)) else 1;
        p.taps = splits;
        const kname: [:0]const u8 = if (wq.is_q8) "df_q8_mma_m8n16" else "df_q4_mma_m8n16";
        if (splits == 1) {
            try gpu.dispatch(first_ctx, kname, &.{ src_buf, qb, sb, dst_buf }, &p, @as(usize, n_tiles) * 64, 64);
        } else {
            try gpu.dispatch(first_ctx, kname, &.{ src_buf, qb, sb, self.splitk_buf }, &p, @as(usize, splits) * n_tiles * 64, 64);
            try gpu.dispatch(barrier_ctx, "df_bf16_splitk_reduce", &.{ self.splitk_buf, dst_buf }, &p, @as(usize, rows) * (wq.m / 4), 256);
        }
    }

    fn dispatchNorm(ctx: metal.Context, buf: metal.Buffer, w: weights.Weight, x_off: u32, xs: u32, y_off: u32, ys: u32, rows: u32, heads: u32, n: u32, eps: f32, round_out: bool) !void {
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .dtype = @backingInt(w.tensor.dtype),
            .rows = rows,
            .row0 = 0,
            .x = x_off,
            .xs = xs,
            .y = y_off,
            .ys = ys,
            .heads = heads,
            .n = n,
            .eps = eps,
            .flags = gpu.flag_has_weight | (if (round_out) gpu.flag_round_out else 0),
        };
        const grp = gpu.normThreads(n);
        const fast = n % 4 == 0 and n <= 4 * grp and x_off % 4 == 0 and xs % 4 == 0 and y_off % 4 == 0 and ys % 4 == 0 and
            ((w.tensor.dtype == .bf16 and w.tensor.offset % 8 == 0) or (w.tensor.dtype == .f32 and w.tensor.offset % 16 == 0));
        try gpu.dispatch(ctx, if (fast) "mk_rmsnorm_vec" else "mk_rmsnorm", &.{ w.buffer, buf }, &p, @as(usize, rows) * heads * grp, grp);
    }

    fn fastWeightAligned(w: weights.Weight) bool {
        return switch (w.tensor.dtype) {
            .f32 => w.tensor.offset % 16 == 0,
            .f16, .bf16 => w.tensor.offset % 8 == 0,
            else => false,
        };
    }

    /// Project captured target features into draft KV rings for `rows` consecutive positions starting at `self.ctx_pos`.
    pub fn commitContext(self: *Draft, ctx: metal.Context, rows: u32, finish_after: bool) !void {
        if (rows == 0) return;
        var mctx = ctx;
        const H = self.cfg.hidden_size;
        const in_w = self.num_capture * H;
        const kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        const Hkv = self.cfg.num_key_value_heads;
        const D = self.cfg.head_dim;
        const can_kv_fused = Hkv * D == kv_dim and D == 128 and self.off_k_ctx % 4 == 0 and kv_dim % 4 == 0 and fastWeightAligned(self.layers[0].k_norm);
        const can_v_vec4 = self.off_v_ctx % 4 == 0 and kv_dim % 4 == 0;

        var start: u32 = 0;
        while (start < rows) {
            const chunk = @min(self.commit_chunk, rows - start);
            const src_off = start * in_w;
            if (chunk <= 8 and self.fc_q != null and self.q_buf != null and self.s_buf != null and in_w % 128 == 0 and src_off % 4 == 0 and self.off_ctx_proj % 4 == 0 and H % 16 == 0) {
                try self.dispatchQuantLinear(mctx, self.capture_buf, src_off, in_w, self.fc_q.?, self.arena, self.off_ctx_proj, H, chunk, false, start == 0);
            } else {
                try self.dispatchLinear(mctx, self.capture_buf, src_off, in_w, self.fc, self.arena, self.off_ctx_proj, H, chunk, H, in_w, false, false, start == 0);
            }
            try dispatchNorm(mctx, self.arena, self.hidden_norm, self.off_ctx_proj, H, self.off_ctx_proj, H, chunk, 1, H, self.cfg.rms_norm_eps, false);

            for (self.layers, self.k_rings, self.v_rings, 0..) |lw, k_ring, v_ring, li| {
                const use_q_kv = chunk <= 8 and self.quant_layers != null and self.q_buf != null and self.s_buf != null and
                    H % 128 == 0 and kv_dim % 16 == 0 and self.off_ctx_proj % 4 == 0 and H % 4 == 0 and
                    self.off_k_ctx % 4 == 0 and self.off_v_ctx % 4 == 0 and kv_dim % 4 == 0;
                if (use_q_kv) {
                    const lq = self.quant_layers.?[li];
                    var mx: gpu.ParamsX = .{
                        .p = .{ .rows = chunk, .row0 = 0, .x = self.off_ctx_proj, .xs = H, .n = H },
                        .count = 2,
                    };
                    mx.mat[0] = .{ .w = lq.k_proj.q_off, .s = lq.k_proj.s_off, .m = kv_dim, .y = self.off_k_ctx, .ys = kv_dim };
                    mx.mat[1] = .{ .w = lq.v_proj.q_off, .s = lq.v_proj.s_off, .m = kv_dim, .y = self.off_v_ctx, .ys = kv_dim };
                    if (!lq.k_proj.is_q8 and chunk >= 1 and chunk <= 8 and useDfBodyDspark()) {
                        const total_t8: usize = 2 * ((@as(usize, kv_dim) + 7) / 8);
                        try gpu.dispatch(ctx, "df_multi_q4_dspark_nt1_s8", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, total_t8 * 256, 256);
                    } else {
                        const total_tiles: usize = 2 * @as(usize, kv_dim / 16);
                        try gpu.dispatch(ctx, if (lq.k_proj.is_q8) "df_multi_q8_mma_m8n16" else "df_multi_q4_mma_m8n16", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, total_tiles * 64, 64);
                    }
                } else {
                    const can_multi_kv = !metal.is_cuda and chunk <= 16 and lw.k_proj.buffer.handle == lw.v_proj.buffer.handle and
                        lw.k_proj.tensor.dtype == .bf16 and lw.v_proj.tensor.dtype == .bf16 and
                        H % 64 == 0 and kv_dim % 16 == 0 and self.off_ctx_proj % 4 == 0 and H % 4 == 0 and
                        lw.k_proj.tensor.offset % 8 == 0 and lw.v_proj.tensor.offset % 8 == 0 and
                        self.off_k_ctx % 4 == 0 and self.off_v_ctx % 4 == 0 and kv_dim % 4 == 0;
                    if (can_multi_kv) {
                        var mx: gpu.ParamsX = .{
                            .p = .{ .rows = chunk, .row0 = 0, .x = self.off_ctx_proj, .xs = H, .n = H },
                            .count = 2,
                        };
                        mx.mat[0] = .{ .w = lw.k_proj.tensor.offset, .m = kv_dim, .y = self.off_k_ctx, .ys = kv_dim };
                        mx.mat[1] = .{ .w = lw.v_proj.tensor.offset, .m = kv_dim, .y = self.off_v_ctx, .ys = kv_dim };
                        const kv_al16 = lw.k_proj.tensor.offset % 16 == 0 and lw.v_proj.tensor.offset % 16 == 0;
                        const kv_kn: [:0]const u8 = if (kv_al16) "df_multi_bf16_mma_m8n8_coal_sk4" else "df_multi_bf16_mma_m8n8_coal_sk4_al8";
                        const total_tiles: usize = 2 * @as(usize, kv_dim / 8);
                        var r0: u32 = 0;
                        while (r0 < chunk) : (r0 += 8) {
                            mx.p.row0 = r0;
                            mx.p.rows = @min(@as(u32, 8), chunk - r0);
                            var cctx = ctx;
                            if (r0 > 0) cctx.nano_dispatch_flags = gpu.d2_concurrent;
                            try gpu.dispatch(cctx, kv_kn, &.{ self.arena, lw.k_proj.buffer, self.arena }, &mx, total_tiles * 128, 128);
                        }
                    } else {
                        try self.dispatchLinear(ctx, self.arena, self.off_ctx_proj, H, lw.k_proj, self.arena, self.off_k_ctx, kv_dim, chunk, kv_dim, H, false, false, false);
                        try self.dispatchLinear(ctx, self.arena, self.off_ctx_proj, H, lw.v_proj, self.arena, self.off_v_ctx, kv_dim, chunk, kv_dim, H, false, false, false);
                    }
                }

                if (can_kv_fused and fastWeightAligned(lw.k_norm)) {
                    var kr_p: gpu.Params = .{
                        .w = lw.k_norm.tensor.offset,
                        .dtype = @backingInt(lw.k_norm.tensor.dtype),
                        .rows = chunk,
                        .row0 = 0,
                        .pos = self.ctx_pos + start,
                        .capacity = self.ring_cap,
                        .x = self.off_k_ctx,
                        .xs = kv_dim,
                        .heads = Hkv,
                        .dim = D,
                        .rot = D,
                        .z = 0,
                        .eps = self.cfg.rms_norm_eps,
                    };
                    const total_heads = @as(usize, chunk) * Hkv;
                    try gpu.dispatch(ctx, "df_rmsnorm_rope_ring_store", &.{ lw.k_norm.buffer, self.arena, self.rope_tables, k_ring }, &kr_p, ((total_heads + 3) / 4) * 128, 128);
                } else {
                    try dispatchNorm(ctx, self.arena, lw.k_norm, self.off_k_ctx, kv_dim, self.off_k_ctx, kv_dim, chunk, Hkv, D, self.cfg.rms_norm_eps, false);

                    var rope_p: gpu.Params = .{
                        .rows = chunk,
                        .row0 = 0,
                        .pos = self.ctx_pos + start,
                        .x = self.off_k_ctx,
                        .xs = kv_dim,
                        .heads = Hkv,
                        .dim = D,
                        .rot = D,
                        .z = 0,
                    };
                    try gpu.dispatch(ctx, "mk_rope", &.{ self.arena, self.rope_tables }, &rope_p, @as(usize, chunk) * Hkv * (D / 2), 256);

                    var sk_p: gpu.Params = .{ .rows = chunk, .row0 = 0, .pos = self.ctx_pos + start, .capacity = self.ring_cap, .x = self.off_k_ctx, .xs = kv_dim, .n = kv_dim };
                    try gpu.dispatch(ctx, if (can_kv_fused or (self.off_k_ctx % 4 == 0 and kv_dim % 4 == 0)) "df_kv_ring_store_vec4" else "df_kv_ring_store", &.{ self.arena, k_ring }, &sk_p, @as(usize, chunk) * (if (self.off_k_ctx % 4 == 0 and kv_dim % 4 == 0) kv_dim / 4 else kv_dim), 256);
                }

                // V store reads off_v_ctx and writes v_ring cleanly in parallel with K norm+rope+ring_store.
                mctx.nano_dispatch_flags = gpu.d2_concurrent;
                defer mctx.nano_dispatch_flags = null;
                var sv_p: gpu.Params = .{ .rows = chunk, .row0 = 0, .pos = self.ctx_pos + start, .capacity = self.ring_cap, .x = self.off_v_ctx, .xs = kv_dim, .n = kv_dim };
                if (can_v_vec4) {
                    try gpu.dispatch(mctx, "df_kv_ring_store_vec4", &.{ self.arena, v_ring }, &sv_p, @as(usize, chunk) * (kv_dim / 4), 256);
                } else {
                    try gpu.dispatch(mctx, "df_kv_ring_store", &.{ self.arena, v_ring }, &sv_p, @as(usize, chunk) * kv_dim, 256);
                }
            }
            start += chunk;
        }
        self.ctx_pos += rows;
        if (finish_after) try gpu.finishWait(mctx, self.d2_spin, null);
    }

    pub fn canPipeline(self: *const Draft) bool {
        const Hq = self.cfg.num_attention_heads;
        const Hkv = self.cfg.num_key_value_heads;
        const D = self.cfg.head_dim;
        const q_dim = Hq * D;
        const kv_dim = Hkv * D;
        const is_gqa4 = (Hq == inkling_plan.dflash_gqa4_ratio * Hkv);
        const is_gqa6 = (Hq == 6 * Hkv);
        const is_gqa8 = (Hq == 8 * Hkv);
        if (D != inkling_plan.dflash_head_dim or (!is_gqa4 and !is_gqa6 and !is_gqa8)) return false;
        if (q_dim % 4 != 0 or kv_dim % 4 != 0) return false;
        if (self.off_q % 4 != 0 or self.off_k % 4 != 0 or self.off_v % 4 != 0 or self.off_att % 4 != 0) return false;
        for (self.layers) |lw| {
            if (!fastWeightAligned(lw.q_norm) or !fastWeightAligned(lw.k_norm)) return false;
        }
        return true;
    }

    pub fn readDraftOutput(self: *const Draft, ctx: metal.Context, verify_size: u32, out_block: []u32, out_confs: ?[]f32) !void {
        if (verify_size < 2 or out_block.len < verify_size) return error.InvalidDraftBlock;
        const P = verify_size - 1;
        var host_out: [64]u32 = undefined;
        const need = verify_size + (if (out_confs != null) P else 0);
        if (metal.is_cuda) {
            if (need > host_out.len) return error.InvalidDraftBlock;
            try self.out_tokens.download(ctx, 0, std.mem.sliceAsBytes(host_out[0..need]));
        }
        const out_u32: []const u32 = if (metal.is_cuda) host_out[0..need] else self.out_tokens.structs(u32);
        for (0..verify_size) |i| {
            const tok = out_u32[i];
            if (tok >= self.valid_vocab) return error.InvalidDraftToken;
            out_block[i] = tok;
        }
        if (out_confs) |confs| {
            if (confs.len < P) return error.InvalidDraftBlock;
            for (0..P) |i| confs[i] = @bitCast(out_u32[verify_size + i]);
        }
    }

    /// Propose `verify_size - 1` draft tokens after `anchor`; writes `[anchor, d0, ...]` to `out_block[0..verify_size]`,
    /// and optionally writes post-selector top-1 confidence for each proposed token to `out_confs[0..verify_size-1]`.
    pub fn propose(self: *Draft, ctx: metal.Context, anchor: u32, verify_size: u32, fresh_cmd: bool, out_block: []u32, out_confs: ?[]f32) !void {
        if (verify_size < 2 or verify_size > self.max_block or out_block.len < verify_size) return error.InvalidDraftBlock;
        if (metal.is_cuda) {
            var tmp_toks: [32]u32 = undefined;
            if (verify_size > tmp_toks.len) return error.InvalidDraftBlock;
            tmp_toks[0] = anchor;
            for (1..verify_size) |i| tmp_toks[i] = self.cfg.mask_token_id;
            try ctx.uploadTokens(self.arena, self.off_tokens, 1, tmp_toks[0..verify_size]);
        } else {
            const tok_words = self.arena.structs(u32);
            tok_words[self.off_tokens] = anchor;
            for (1..verify_size) |i| tok_words[self.off_tokens + i] = self.cfg.mask_token_id;
        }
        try self.proposeCore(ctx, anchor, verify_size, fresh_cmd, false, self.ctx_pos, out_confs != null, 0, 0);
        try gpu.finishWait(ctx, self.d2_spin, null);
        try self.readDraftOutput(ctx, verify_size, out_block, out_confs);
    }

    pub fn proposeCore(self: *Draft, ctx: metal.Context, anchor: u32, verify_size: u32, fresh_cmd: bool, use_pipe_state: bool, min_ctx_pos: u32, want_confs: bool, done_slot: u32, done_val: u32) !void {
        if (verify_size < 2 or verify_size > self.max_block) return error.InvalidDraftBlock;
        if (use_pipe_state and !self.canPipeline()) return error.UnsupportedPipelineConfig;
        var mctx = ctx;
        const B = verify_size;
        const P = B - 1;
        const H = self.cfg.hidden_size;
        const I = self.cfg.intermediate_size;
        const Hq = self.cfg.num_attention_heads;
        const Hkv = self.cfg.num_key_value_heads;
        const D = self.cfg.head_dim;
        const q_dim = Hq * D;
        const kv_dim = Hkv * D;
        const groups = H / self.cfg.conv_group_size;
        const conv_proj_dim = 2 * self.cfg.conv_kernel_size * groups;
        const vec4_conv_ok = (H % 4 == 0) and (self.cfg.conv_group_size % 4 == 0) and
            (self.off_norm % 4 == 0) and (self.off_conv_x % 4 == 0) and (self.off_proj % 4 == 0) and (self.off_hidden % 4 == 0);
        const can_gqa4 = (Hq == inkling_plan.dflash_gqa4_ratio * Hkv) and (D == inkling_plan.dflash_head_dim) and (kv_dim % 4 == 0) and (q_dim % 4 == 0) and
            (self.off_q % 4 == 0) and (self.off_k % 4 == 0) and (self.off_v % 4 == 0) and (self.off_att % 4 == 0);
        const can_gqa6 = (Hq == 6 * Hkv) and (D == inkling_plan.dflash_head_dim) and (kv_dim % 4 == 0) and (q_dim % 4 == 0) and
            (self.off_q % 4 == 0) and (self.off_k % 4 == 0) and (self.off_v % 4 == 0) and (self.off_att % 4 == 0);
        const can_gqa8 = (Hq == 8 * Hkv) and (D == inkling_plan.dflash_head_dim) and (kv_dim % 4 == 0) and (q_dim % 4 == 0) and
            (self.off_q % 4 == 0) and (self.off_k % 4 == 0) and (self.off_v % 4 == 0) and (self.off_att % 4 == 0);

        if (fresh_cmd) mctx.nano_dispatch_flags = gpu.d2_concurrent;
        var emb_p: gpu.Params = .{
            .rows = B,
            .row0 = 0,
            .x = self.off_tokens,
            .xs = 1,
            .y = self.off_hidden,
            .ys = H,
            .n = H,
        };
        exec.Engine.quantParams(&emb_p, self.embed);
        const eb = exec.Engine.quantBuffers(self.embed);
        {
            defer mctx.nano_dispatch_flags = null;
            try gpu.dispatch(mctx, "mk_embed", &.{ eb[0], eb[1], eb[2], self.arena }, &emb_p, @as(usize, B) * H, 256);
        }
        if (self.embed_norm) |en| {
            try dispatchNorm(ctx, self.arena, en, self.off_hidden, H, self.off_hidden, H, B, 1, H, self.cfg.rms_norm_eps, true);
        }

        for (self.layers, self.k_rings, self.v_rings, 0..) |lw, k_ring, v_ring, li| {
            const has_q = self.quant_layers != null and self.q_buf != null and self.s_buf != null and B <= 8;
            // Attention block
            try dispatchNorm(ctx, self.arena, lw.input_layernorm, self.off_hidden, H, self.off_norm, H, B, 1, H, self.cfg.rms_norm_eps, false);
            try self.dispatchLinear(ctx, self.arena, self.off_norm, H, lw.attn_conv_proj, self.arena, self.off_conv_dyn, conv_proj_dim, B, conv_proj_dim, H, false, false, false);
            var ac0: gpu.Params = .{
                .rows = B,
                .row0 = 0,
                .kind = 0,
                .heads = groups,
                .dim = self.cfg.conv_group_size,
                .taps = self.cfg.conv_kernel_size,
                .n = H,
                .x = self.off_norm,
                .xs = H,
                .y = self.off_conv_x,
                .ys = H,
                .z = self.off_conv_dyn,
                .zs = conv_proj_dim,
                .w = lw.attn_conv_base.tensor.offset,
                .dtype = @backingInt(lw.attn_conv_base.tensor.dtype),
            };
            if (vec4_conv_ok and fastWeightAligned(lw.attn_conv_base)) {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv_vec4", &.{ self.arena, lw.attn_conv_base.buffer }, &ac0, @as(usize, B) * (H / 4), 256);
            } else {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv", &.{ self.arena, lw.attn_conv_base.buffer }, &ac0, @as(usize, B) * H, 256);
            }

            const use_q_qkv = has_q and H % 128 == 0 and q_dim % 16 == 0 and kv_dim % 16 == 0 and
                self.off_conv_x % 4 == 0 and H % 4 == 0 and
                self.off_q % 4 == 0 and self.off_k % 4 == 0 and self.off_v % 4 == 0 and q_dim % 4 == 0 and kv_dim % 4 == 0;
            if (use_q_qkv) {
                const lq = self.quant_layers.?[li];
                var mx: gpu.ParamsX = .{
                    .p = .{ .rows = B, .row0 = 0, .x = self.off_conv_x, .xs = H, .n = H },
                    .count = 3,
                };
                mx.mat[0] = .{ .w = lq.q_proj.q_off, .s = lq.q_proj.s_off, .m = q_dim, .y = self.off_q, .ys = q_dim };
                mx.mat[1] = .{ .w = lq.k_proj.q_off, .s = lq.k_proj.s_off, .m = kv_dim, .y = self.off_k, .ys = kv_dim };
                mx.mat[2] = .{ .w = lq.v_proj.q_off, .s = lq.v_proj.s_off, .m = kv_dim, .y = self.off_v, .ys = kv_dim };
                if (!lq.q_proj.is_q8 and B >= 1 and B <= 8 and useDfBodyDspark()) {
                    const total_t16: usize = ((@as(usize, q_dim) + 15) / 16) + 2 * ((@as(usize, kv_dim) + 15) / 16);
                    try gpu.dispatch(ctx, "df_multi_q4_dspark_nt2_s4", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, total_t16 * 128, 128);
                } else {
                    const total_tiles: usize = @as(usize, q_dim / 16) + 2 * @as(usize, kv_dim / 16);
                    try gpu.dispatch(ctx, if (lq.q_proj.is_q8) "df_multi_q8_mma_m8n16" else "df_multi_q4_mma_m8n16", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, total_tiles * 64, 64);
                }
            } else {
                const can_multi_qkv = !metal.is_cuda and B <= 16 and
                    lw.q_proj.buffer.handle == lw.k_proj.buffer.handle and
                    lw.q_proj.buffer.handle == lw.v_proj.buffer.handle and
                    lw.q_proj.tensor.dtype == .bf16 and lw.k_proj.tensor.dtype == .bf16 and lw.v_proj.tensor.dtype == .bf16 and
                    H % 64 == 0 and q_dim % 16 == 0 and kv_dim % 16 == 0 and self.off_conv_x % 4 == 0 and H % 4 == 0 and
                    lw.q_proj.tensor.offset % 8 == 0 and lw.k_proj.tensor.offset % 8 == 0 and lw.v_proj.tensor.offset % 8 == 0 and
                    self.off_q % 4 == 0 and self.off_k % 4 == 0 and self.off_v % 4 == 0 and q_dim % 4 == 0 and kv_dim % 4 == 0;
                if (can_multi_qkv) {
                    var mx: gpu.ParamsX = .{
                        .p = .{ .rows = B, .row0 = 0, .x = self.off_conv_x, .xs = H, .n = H },
                        .count = 3,
                    };
                    mx.mat[0] = .{ .w = lw.q_proj.tensor.offset, .m = q_dim, .y = self.off_q, .ys = q_dim };
                    mx.mat[1] = .{ .w = lw.k_proj.tensor.offset, .m = kv_dim, .y = self.off_k, .ys = kv_dim };
                    mx.mat[2] = .{ .w = lw.v_proj.tensor.offset, .m = kv_dim, .y = self.off_v, .ys = kv_dim };
                    const qkv_al16 = lw.q_proj.tensor.offset % 16 == 0 and lw.k_proj.tensor.offset % 16 == 0 and lw.v_proj.tensor.offset % 16 == 0;
                    const qkv_kn: [:0]const u8 = if (qkv_al16) "df_multi_bf16_mma_m8n8_coal_sk4" else "df_multi_bf16_mma_m8n8_coal_sk4_al8";
                    const total_tiles: usize = @as(usize, q_dim / 8) + 2 * @as(usize, kv_dim / 8);
                    var r0: u32 = 0;
                    while (r0 < B) : (r0 += 8) {
                        mx.p.row0 = r0;
                        mx.p.rows = @min(@as(u32, 8), B - r0);
                        var qctx = ctx;
                        if (r0 > 0) qctx.nano_dispatch_flags = gpu.d2_concurrent;
                        try gpu.dispatch(qctx, qkv_kn, &.{ self.arena, lw.q_proj.buffer, self.arena }, &mx, total_tiles * 128, 128);
                    }
                } else {
                    try self.dispatchLinear(ctx, self.arena, self.off_conv_x, H, lw.q_proj, self.arena, self.off_q, q_dim, B, q_dim, H, false, false, false);
                    try self.dispatchLinear(ctx, self.arena, self.off_conv_x, H, lw.k_proj, self.arena, self.off_k, kv_dim, B, kv_dim, H, false, false, false);
                    try self.dispatchLinear(ctx, self.arena, self.off_conv_x, H, lw.v_proj, self.arena, self.off_v, kv_dim, B, kv_dim, H, false, false, false);
                }
            }

            if (D == 128 and q_dim % 4 == 0 and kv_dim % 4 == 0 and self.off_q % 4 == 0 and self.off_k % 4 == 0 and fastWeightAligned(lw.q_norm) and fastWeightAligned(lw.k_norm)) {
                var rnq: gpu.Params = .{
                    .w = lw.q_norm.tensor.offset,
                    .dtype = @backingInt(lw.q_norm.tensor.dtype),
                    .rows = B,
                    .row0 = 0,
                    .pos = self.ctx_pos,
                    .x = self.off_q,
                    .xs = q_dim,
                    .heads = Hq,
                    .dim = D,
                    .rot = D,
                    .z = 0,
                    .eps = self.cfg.rms_norm_eps,
                };
                if (use_pipe_state) {
                    try gpu.dispatch(ctx, "df_rmsnorm_rope_dyn", &.{ lw.q_norm.buffer, self.arena, self.rope_tables, self.pipe_state }, &rnq, ((@as(usize, B) * Hq + 3) / 4) * 128, 128);
                } else {
                    try gpu.dispatch(ctx, "df_rmsnorm_rope", &.{ lw.q_norm.buffer, self.arena, self.rope_tables }, &rnq, ((@as(usize, B) * Hq + 3) / 4) * 128, 128);
                }

                mctx.nano_dispatch_flags = gpu.d2_concurrent;
                defer mctx.nano_dispatch_flags = null;
                var rnk: gpu.Params = .{
                    .w = lw.k_norm.tensor.offset,
                    .dtype = @backingInt(lw.k_norm.tensor.dtype),
                    .rows = B,
                    .row0 = 0,
                    .pos = self.ctx_pos,
                    .x = self.off_k,
                    .xs = kv_dim,
                    .heads = Hkv,
                    .dim = D,
                    .rot = D,
                    .z = 0,
                    .eps = self.cfg.rms_norm_eps,
                };
                if (use_pipe_state) {
                    try gpu.dispatch(mctx, "df_rmsnorm_rope_dyn", &.{ lw.k_norm.buffer, self.arena, self.rope_tables, self.pipe_state }, &rnk, ((@as(usize, B) * Hkv + 3) / 4) * 128, 128);
                } else {
                    try gpu.dispatch(mctx, "df_rmsnorm_rope", &.{ lw.k_norm.buffer, self.arena, self.rope_tables }, &rnk, ((@as(usize, B) * Hkv + 3) / 4) * 128, 128);
                }
            } else {
                try dispatchNorm(mctx, self.arena, lw.q_norm, self.off_q, q_dim, self.off_q, q_dim, B, Hq, D, self.cfg.rms_norm_eps, false);
                try dispatchNorm(mctx, self.arena, lw.k_norm, self.off_k, kv_dim, self.off_k, kv_dim, B, Hkv, D, self.cfg.rms_norm_eps, false);

                var rq: gpu.Params = .{ .rows = B, .pos = self.ctx_pos, .x = self.off_q, .xs = q_dim, .heads = Hq, .dim = D, .rot = D, .z = 0 };
                try gpu.dispatch(mctx, "mk_rope", &.{ self.arena, self.rope_tables }, &rq, @as(usize, B) * Hq * (D / 2), 256);
                mctx.nano_dispatch_flags = gpu.d2_concurrent;
                defer mctx.nano_dispatch_flags = null;
                var rk: gpu.Params = .{ .rows = B, .pos = self.ctx_pos, .x = self.off_k, .xs = kv_dim, .heads = Hkv, .dim = D, .rot = D, .z = 0 };
                try gpu.dispatch(mctx, "mk_rope", &.{ self.arena, self.rope_tables }, &rk, @as(usize, B) * Hkv * (D / 2), 256);
            }

            var att_p: gpu.Params = .{
                .rows = B,
                .pos = self.ctx_pos,
                .heads = Hq,
                .kv_heads = Hkv,
                .dim = D,
                .window = self.cfg.sliding_window,
                .capacity = self.ring_cap,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
                .x = self.off_q,
                .xs = q_dim,
                .y = self.off_k,
                .ys = kv_dim,
                .z = self.off_v,
                .zs = kv_dim,
                .every = self.off_att,
                .pad_k = q_dim,
                .flags = if (self.cfg.is_causal) 1 else 0,
            };
            const ctx_pos_eff = if (use_pipe_state) min_ctx_pos else self.ctx_pos;
            const min_ctx_start: u32 = if (self.cfg.sliding_window != 0 and ctx_pos_eff + 1 > self.cfg.sliding_window)
                ctx_pos_eff + 1 - self.cfg.sliding_window
            else
                0;
            const span = (ctx_pos_eff - min_ctx_start) + B;
            const gqa6_mma = !metal.is_cuda and can_gqa6;
            const span_min: u32 = if (metal.is_cuda and can_gqa8) 16 else 64;
            if ((can_gqa4 or gqa6_mma or can_gqa8) and B <= 16 and (span >= span_min or (metal.is_cuda and can_gqa8 and use_pipe_state))) {
                const num_tiles = (span + 15) / 16;
                const max_stripes: u32 = if (Hkv <= 2) 32 else 16;
                const stripes: u32 = if (use_pipe_state)
                    (if (span >= 512 and max_stripes == 32) @as(u32, 32) else if (span >= 256) @as(u32, 16) else 8)
                else
                    @min(max_stripes, @max(@as(u32, 1), num_tiles));
                att_p.taps = stripes;
                att_p.pad_r = B;
                const mma_tg: usize = if (can_gqa8) 256 else if (gqa6_mma) 192 else 128;
                const use_half_attn = if (metal.is_cuda) false else if (std.c.getenv("NANO_DF_ATTN_HALF")) |v| v[0] != '0' else true;
                const kname = if (can_gqa8)
                    (if (use_half_attn)
                        (if (use_pipe_state) "df_attention_gqa8_half_mma_keys_dyn" else "df_attention_gqa8_half_mma_keys")
                    else
                        (if (use_pipe_state) "df_attention_gqa8_mma_keys_dyn" else "df_attention_gqa8_mma_keys"))
                else if (gqa6_mma)
                    (if (use_pipe_state) "df_attention_gqa6_half_mma_keys_dyn" else "df_attention_gqa6_half_mma_keys")
                else if (use_pipe_state)
                    "df_attention_gqa4_mma_keys_dyn"
                else
                    "df_attention_gqa4_mma_keys";
                var r0: u32 = 0;
                while (r0 < B) : (r0 += 8) {
                    att_p.row0 = r0;
                    att_p.rows = @min(@as(u32, 8), B - r0);
                    var actx = ctx;
                    if (r0 > 0) actx.nano_dispatch_flags = gpu.d2_concurrent;
                    if (use_pipe_state) {
                        try gpu.dispatch(actx, kname, &.{ self.arena, k_ring, v_ring, self.att_partials, self.pipe_state }, &att_p, @as(usize, Hkv) * stripes * mma_tg, mma_tg);
                    } else {
                        try gpu.dispatch(actx, kname, &.{ self.arena, k_ring, v_ring, self.att_partials }, &att_p, @as(usize, Hkv) * stripes * mma_tg, mma_tg);
                    }
                }
                att_p.row0 = 0;
                att_p.rows = B;
                try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ self.arena, self.att_partials }, &att_p, @as(usize, B) * Hq * 32, 128);
            } else if (!metal.is_cuda and can_gqa6) {
                if (use_pipe_state) {
                    try gpu.dispatch(ctx, "df_attention_gqa6_dyn", &.{ self.arena, k_ring, v_ring, self.pipe_state }, &att_p, @as(usize, B) * Hkv * 128, 128);
                } else {
                    try gpu.dispatch(ctx, "df_attention_gqa6", &.{ self.arena, k_ring, v_ring }, &att_p, @as(usize, B) * Hkv * 128, 128);
                }
            } else if (!metal.is_cuda and can_gqa8) {
                if (use_pipe_state) {
                    try gpu.dispatch(ctx, "df_attention_gqa8_dyn", &.{ self.arena, k_ring, v_ring, self.pipe_state }, &att_p, @as(usize, B) * Hkv * 128, 128);
                } else {
                    try gpu.dispatch(ctx, "df_attention_gqa8", &.{ self.arena, k_ring, v_ring }, &att_p, @as(usize, B) * Hkv * 128, 128);
                }
            } else if (can_gqa4) {
                if (use_pipe_state) {
                    try gpu.dispatch(ctx, "df_attention_gqa4_dyn", &.{ self.arena, k_ring, v_ring, self.pipe_state }, &att_p, @as(usize, B) * Hkv * 256, 256);
                } else {
                    try gpu.dispatch(ctx, "df_attention_gqa4", &.{ self.arena, k_ring, v_ring }, &att_p, @as(usize, B) * Hkv * 256, 256);
                }
            } else {
                if (use_pipe_state) {
                    try gpu.dispatch(ctx, "df_attention_dyn", &.{ self.arena, k_ring, v_ring, self.pipe_state }, &att_p, @as(usize, B) * Hq * 256, 256);
                } else {
                    try gpu.dispatch(ctx, "df_attention", &.{ self.arena, k_ring, v_ring }, &att_p, @as(usize, B) * Hq * 256, 256);
                }
            }

            if (has_q and q_dim % 128 == 0 and H % 16 == 0 and self.off_att % 4 == 0 and self.off_proj % 4 == 0) {
                try self.dispatchQuantLinear(ctx, self.arena, self.off_att, q_dim, self.quant_layers.?[li].o_proj, self.arena, self.off_proj, H, B, false, false);
            } else {
                try self.dispatchLinear(ctx, self.arena, self.off_att, q_dim, lw.o_proj, self.arena, self.off_proj, H, B, H, q_dim, false, false, false);
            }
            var ac1: gpu.Params = .{
                .rows = B,
                .row0 = 0,
                .kind = 1,
                .heads = groups,
                .dim = self.cfg.conv_group_size,
                .taps = self.cfg.conv_kernel_size,
                .n = H,
                .x = self.off_proj,
                .xs = H,
                .y = self.off_hidden,
                .ys = H,
                .z = self.off_conv_dyn,
                .zs = conv_proj_dim,
                .pad_r = self.off_hidden,
                .pad_k = H,
                .w = lw.attn_conv_base.tensor.offset,
                .dtype = @backingInt(lw.attn_conv_base.tensor.dtype),
            };
            if (vec4_conv_ok and fastWeightAligned(lw.attn_conv_base)) {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv_vec4", &.{ self.arena, lw.attn_conv_base.buffer }, &ac1, @as(usize, B) * (H / 4), 256);
            } else {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv", &.{ self.arena, lw.attn_conv_base.buffer }, &ac1, @as(usize, B) * H, 256);
            }

            // MLP block
            try dispatchNorm(ctx, self.arena, lw.post_attention_layernorm, self.off_hidden, H, self.off_norm, H, B, 1, H, self.cfg.rms_norm_eps, false);
            try self.dispatchLinear(ctx, self.arena, self.off_norm, H, lw.mlp_conv_proj, self.arena, self.off_conv_dyn, conv_proj_dim, B, conv_proj_dim, H, false, false, false);
            var mc0: gpu.Params = .{
                .rows = B,
                .row0 = 0,
                .kind = 0,
                .heads = groups,
                .dim = self.cfg.conv_group_size,
                .taps = self.cfg.conv_kernel_size,
                .n = H,
                .x = self.off_norm,
                .xs = H,
                .y = self.off_conv_x,
                .ys = H,
                .z = self.off_conv_dyn,
                .zs = conv_proj_dim,
                .w = lw.mlp_conv_base.tensor.offset,
                .dtype = @backingInt(lw.mlp_conv_base.tensor.dtype),
            };
            if (vec4_conv_ok and fastWeightAligned(lw.mlp_conv_base)) {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv_vec4", &.{ self.arena, lw.mlp_conv_base.buffer }, &mc0, @as(usize, B) * (H / 4), 256);
            } else {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv", &.{ self.arena, lw.mlp_conv_base.buffer }, &mc0, @as(usize, B) * H, 256);
            }

            const use_q_glu = has_q and I % 16 == 0 and H % 128 == 0 and self.off_conv_x % 4 == 0 and H % 4 == 0;
            if (use_q_glu) {
                const lq = self.quant_layers.?[li];
                var mx: gpu.ParamsX = .{
                    .p = .{ .rows = B, .row0 = 0, .x = self.off_conv_x, .xs = H, .n = H },
                    .count = 2,
                };
                mx.mat[0] = .{ .w = lq.gate_proj.q_off, .s = lq.gate_proj.s_off, .m = I, .y = self.off_gate, .ys = I };
                mx.mat[1] = .{ .w = lq.up_proj.q_off, .s = lq.up_proj.s_off, .m = I, .y = self.off_up, .ys = I };
                if (!lq.gate_proj.is_q8 and B >= 1 and B <= 8 and useDfBodyDspark()) {
                    try gpu.dispatch(ctx, "df_q4_dspark_gate_up_swiglu_nt2_s4", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, ((@as(usize, I) + 15) / 16) * 128, 128);
                } else {
                    try gpu.dispatch(ctx, if (lq.gate_proj.is_q8) "df_q8_gate_up_swiglu_mma" else "df_q4_gate_up_swiglu_mma", &.{ self.arena, self.q_buf.?, self.s_buf.?, self.arena }, &mx, ((@as(usize, I) + 15) / 16) * 64, 64);
                }
            } else {
                const gate_rows: u32 = @intCast(lw.gate_proj.tensor.shape[0]);
                const up_rows: u32 = @intCast(lw.up_proj.tensor.shape[0]);
                const pad16_I: u32 = ((I + 15) / 16) * 16;
                const can_fused_glu = B <= 16 and
                    lw.gate_proj.buffer.handle == lw.up_proj.buffer.handle and
                    lw.gate_proj.tensor.dtype == .bf16 and lw.up_proj.tensor.dtype == .bf16 and
                    (I % 16 == 0 or (gate_rows >= pad16_I and up_rows >= pad16_I)) and
                    H % 64 == 0 and lw.gate_proj.tensor.offset % 8 == 0 and lw.up_proj.tensor.offset % 8 == 0 and
                    self.off_conv_x % 4 == 0 and H % 4 == 0;
                if (can_fused_glu) {
                    var gu_p: gpu.Params = .{
                        .w = lw.gate_proj.tensor.offset,
                        .s = lw.up_proj.tensor.offset,
                        .dtype = @backingInt(lw.gate_proj.tensor.dtype),
                        .rows = B,
                        .row0 = 0,
                        .x = self.off_conv_x,
                        .xs = H,
                        .y = self.off_gate,
                        .ys = I,
                        .n = H,
                        .m = I,
                    };
                    var r0: u32 = 0;
                    while (r0 < B) : (r0 += 8) {
                        gu_p.row0 = r0;
                        gu_p.rows = @min(@as(u32, 8), B - r0);
                        var gctx = ctx;
                        if (r0 > 0) gctx.nano_dispatch_flags = gpu.d2_concurrent;
                        try gpu.dispatch(gctx, "df_bf16_gate_up_swiglu_mma", &.{ self.arena, lw.gate_proj.buffer, self.arena }, &gu_p, ((@as(usize, I) + 15) / 16) * 64, 64);
                    }
                } else {
                    try self.dispatchLinear(ctx, self.arena, self.off_conv_x, H, lw.gate_proj, self.arena, self.off_gate, I, B, I, H, false, false, false);
                    try self.dispatchLinear(ctx, self.arena, self.off_conv_x, H, lw.up_proj, self.arena, self.off_up, I, B, I, H, false, false, false);
                    var sg_p: gpu.Params = .{ .rows = B, .n = I, .x = self.off_gate, .xs = I, .y = self.off_up, .ys = I, .z = self.off_gate, .zs = I };
                    try gpu.dispatch(ctx, "df_swiglu_mul", &.{self.arena}, &sg_p, @as(usize, B) * I, 256);
                }
            }
            if (has_q and I % 128 == 0 and H % 16 == 0 and self.off_gate % 4 == 0 and self.off_proj % 4 == 0) {
                try self.dispatchQuantLinear(ctx, self.arena, self.off_gate, I, self.quant_layers.?[li].down_proj, self.arena, self.off_proj, H, B, false, false);
            } else {
                try self.dispatchLinear(ctx, self.arena, self.off_gate, I, lw.down_proj, self.arena, self.off_proj, H, B, H, I, false, false, false);
            }

            var mc1: gpu.Params = .{
                .rows = B,
                .row0 = 0,
                .kind = 1,
                .heads = groups,
                .dim = self.cfg.conv_group_size,
                .taps = self.cfg.conv_kernel_size,
                .n = H,
                .x = self.off_proj,
                .xs = H,
                .y = self.off_hidden,
                .ys = H,
                .z = self.off_conv_dyn,
                .zs = conv_proj_dim,
                .pad_r = self.off_hidden,
                .pad_k = H,
                .w = lw.mlp_conv_base.tensor.offset,
                .dtype = @backingInt(lw.mlp_conv_base.tensor.dtype),
            };
            if (vec4_conv_ok and fastWeightAligned(lw.mlp_conv_base)) {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv_vec4", &.{ self.arena, lw.mlp_conv_base.buffer }, &mc1, @as(usize, B) * (H / 4), 256);
            } else {
                try gpu.dispatch(ctx, "df_grouped_dyn_conv", &.{ self.arena, lw.mlp_conv_base.buffer }, &mc1, @as(usize, B) * H, 256);
            }
        }

        // Proposal rows [1 .. B-1] (logits_start = 1).
        try dispatchNorm(ctx, self.arena, self.norm, self.off_hidden + H, H, self.off_norm, H, P, 1, H, self.cfg.rms_norm_eps, false);
        const use_active_vocab = self.active_vocab_enabled and !self.vocab_widened and self.unembed.quant != null and P <= 8;
        const logit_vocab: u32 = if (use_active_vocab) self.vsplit + (self.valid_vocab - self.vtail_start) else self.valid_vocab;
        const active_shards: u32 = if (use_active_vocab) @min(self.shards, @as(u32, 64)) else self.shards;
        if (use_active_vocab) {
            const vtail_len = self.valid_vocab - self.vtail_start;
            var tail_w = self.unembed;
            var tail_q = tail_w.quant.?;
            tail_w.tensor.offset += @as(u64, self.vtail_start) * (H / 2);
            tail_q.scale_offset += @as(u64, self.vtail_start) * (H / 64) * 2;
            tail_q.bias_offset += @as(u64, self.vtail_start) * (H / 64) * 2;
            tail_w.quant = tail_q;
            try self.dispatchLinear(ctx, self.arena, self.off_norm, H, self.unembed, self.arena, self.off_logits, logit_vocab, P, self.vsplit, H, false, false, false);
            try self.dispatchLinear(ctx, self.arena, self.off_norm, H, tail_w, self.arena, self.off_logits + self.vsplit, logit_vocab, P, vtail_len, H, false, false, true);
        } else if (P <= 8 and self.unembed_q != null and self.q_buf != null and self.s_buf != null and H % 128 == 0 and self.off_norm % 4 == 0) {
            try self.dispatchQuantLinear(ctx, self.arena, self.off_norm, H, self.unembed_q.?, self.arena, self.off_logits, self.valid_vocab, P, false, false);
        } else {
            try self.dispatchLinear(ctx, self.arena, self.off_norm, H, self.unembed, self.arena, self.off_logits, self.valid_vocab, P, self.valid_vocab, H, false, false, false);
        }
        // Disjoint output (`off_hsel` vs `off_logits`) reading same immutable `off_norm`.
        try self.dispatchLinear(ctx, self.arena, self.off_norm, H, self.sel_hidden_proj, self.arena, self.off_hsel, self.cfg.selector_rank, P, self.cfg.selector_rank, H, false, false, true);

        const softcap: f32 = if (self.cfg.selector_softcap_mode == .after_correction) self.cfg.final_logit_softcapping else 0.0;
        const need_conf: u32 = if (want_confs) 1 else 0;
        var t1_p: gpu.Params = .{
            .rows = P,
            .row0 = 0,
            .x = self.off_logits,
            .xs = logit_vocab,
            .m = logit_vocab,
            .heads = active_shards,
            .n = self.cfg.selector_top_k,
            .kind = need_conf,
            .eps = softcap,
            .pad_r = if (use_active_vocab) self.vsplit else 0,
            .pad_k = if (use_active_vocab) self.vtail_start - self.vsplit else 0,
        };
        try gpu.dispatch(ctx, "df_top16_part", &.{ self.arena, self.top_part_vals, self.top_part_ids }, &t1_p, @as(usize, P) * active_shards * 256, 256);

        var t2_p: gpu.Params = .{ .rows = P, .heads = active_shards, .n = self.cfg.selector_top_k, .kind = need_conf, .eps = softcap };
        try gpu.dispatch(ctx, "df_top16_merge", &.{ self.top_part_vals, self.top_part_ids, self.top_vals, self.top_ids }, &t2_p, @as(usize, P) * 256, 256);

        var sp_p: gpu.Params = .{
            .rows = P,
            .n = self.cfg.selector_rank,
            .m = self.cfg.selector_top_k,
            .pos = anchor,
            .x = self.off_hsel,
            .xs = self.cfg.selector_rank,
            .w = self.sel_pred_cb.tensor.offset,
            .s = self.sel_succ_cb.tensor.offset,
            .dtype = @backingInt(self.sel_pred_cb.tensor.dtype),
            .kind = need_conf,
            .eps = softcap,
            .pad_k = done_slot,
            .pad_r = done_val,
        };
        const fast_sel = !metal.is_cuda and self.cfg.selector_rank == 256 and self.cfg.selector_top_k <= 16 and
            self.sel_pred_cb.tensor.dtype == .bf16 and self.sel_succ_cb.tensor.dtype == .bf16 and
            self.sel_pred_cb.tensor.offset % 16 == 0 and self.sel_succ_cb.tensor.offset % 16 == 0 and
            self.off_hsel % 4 == 0 and self.off_sel_scratch % 4 == 0;
        if (fast_sel) {
            sp_p.y = self.off_sel_scratch;
            const sel_rows_cur: usize = 1 + (2 * @as(usize, P) - 1) * @as(usize, self.cfg.selector_top_k);
            if (use_pipe_state) {
                try gpu.dispatch(ctx, "df_select_path_prep_dyn", &.{ self.sel_pred_cb.buffer, self.sel_succ_cb.buffer, self.top_ids, self.arena, self.pipe_state }, &sp_p, sel_rows_cur * 32, 32);
                try gpu.dispatch(ctx, "df_select_path_fast_dyn", &.{ self.arena, self.top_vals, self.top_ids, self.out_tokens, self.pipe_state }, &sp_p, 512, 512);
            } else {
                try gpu.dispatch(ctx, "df_select_path_prep", &.{ self.sel_pred_cb.buffer, self.sel_succ_cb.buffer, self.top_ids, self.arena }, &sp_p, sel_rows_cur * 32, 32);
                try gpu.dispatch(ctx, "df_select_path_fast", &.{ self.arena, self.top_vals, self.top_ids, self.out_tokens }, &sp_p, 512, 512);
            }
        } else if (use_pipe_state) {
            try gpu.dispatch(ctx, "df_select_path_dyn", &.{ self.arena, self.sel_pred_cb.buffer, self.sel_succ_cb.buffer, self.top_vals, self.top_ids, self.out_tokens, self.pipe_state }, &sp_p, 512, 512);
        } else {
            try gpu.dispatch(ctx, "df_select_path", &.{ self.arena, self.sel_pred_cb.buffer, self.sel_succ_cb.buffer, self.top_vals, self.top_ids, self.out_tokens }, &sp_p, 512, 512);
        }
    }

    pub fn prefill(self: *Draft, target: *exec.Engine, prompt: []const u32) !PrefillResult {
        return self.prefillWithVision(target, prompt, null);
    }

    pub fn prefillWithVision(self: *Draft, target: *exec.Engine, prompt: []const u32, vis: ?*exec.VisionStream) !PrefillResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        const pos0: u64 = target.position;
        const total_end: u64 = pos0 + prompt.len;
        const window_start: u64 = if (self.cfg.sliding_window == 0) 0 else total_end -| (self.cfg.sliding_window - 1);

        var dispatches: u64 = 0;
        var forwards: usize = 0;
        var last_row: u32 = 0;
        var i: usize = 0;
        while (i < prompt.len) {
            const n = @min(target.batch, prompt.len - i);
            const chunk = prompt[i..][0..n];
            const chunk_start_pos: u64 = pos0 + i;
            const chunk_end_pos: u64 = chunk_start_pos + n;
            const last = i + n == prompt.len;
            const req_out: u32 = if (last) @intCast(n - 1) else @intCast(n);

            var ov_val: ?exec.EmbedOverride = if (vis) |vs| try vs.prepareChunk(chunk) else null;
            target.embed_override = if (ov_val) |*ov| ov else null;
            defer target.embed_override = null;

            if (chunk_end_pos <= window_start) {
                try target.forward(chunk, req_out);
                self.ctx_pos = @intCast(chunk_end_pos);
            } else {
                const cap_start: u64 = @max(chunk_start_pos, window_start);
                const row0: u32 = @intCast(cap_start - chunk_start_pos);
                const rows: u32 = @intCast(chunk_end_pos - cap_start);
                var cap = self.makeCapture(row0, rows, 0);
                target.capture = &cap;
                defer target.capture = null;
                try target.forward(chunk, req_out);
                self.ctx_pos = @intCast(cap_start);
                try self.commitContext(target.ctx, rows, true);
            }
            dispatches += target.last.dispatches;
            forwards += 1;
            last_row = @intCast(n - 1);
            i += n;
        }
        if (vis) |vs| try vs.finish();
        if (self.history_copy) {
            if (pos0 == 0) {
                self.history.clear();
            } else if (self.history.tokens.items.len > pos0) {
                self.history.truncate(@intCast(pos0));
            }
            try self.history.appendSlice(self.gpa, prompt);
        }
        self.observeVocabTokens(prompt);
        return .{ .last_row = last_row, .dispatches = dispatches, .forwards = forwards };
    }

    fn isEos(target: *const exec.Engine, tok: u32) bool {
        return std.mem.indexOfScalar(u32, target.program.meta.eos, tok) != null;
    }

    const PipePending = struct {
        cbs: usize = 0,
        split: usize = 0,
        wake_s: f64 = 0,
        pipe_dt: f64 = 0,
        last_draft_ms_in: f64 = 0,
        verify_size: u32 = 0,
        propose_size: u32 = 0,
        acc: u32 = 0,
        context_pos: u32 = 0,
        has_obs: bool = false,
        conf: [16]f32 = @splat(0),
    };

    fn retirePendingPipe(
        self: *Draft,
        ctx: metal.Context,
        p: *PipePending,
        verify_seconds: *f64,
        draft_seconds: *f64,
        verify_gpu_seconds: *f64,
        draft_gpu_seconds: *f64,
        last_draft_ms: *f64,
    ) !void {
        if (p.cbs == 0) return;
        var v_gpu: f64 = 0;
        var d_gpu: f64 = 0;
        try gpu.retirePrefix(ctx, p.cbs, p.split, p.wake_s, &v_gpu, &d_gpu);
        p.cbs = 0;
        const v_ms = if (v_gpu > 0) v_gpu * 1000.0 else p.pipe_dt * 1000.0;
        const d_ms = if (d_gpu > 0) d_gpu * 1000.0 else p.last_draft_ms_in;
        if (v_gpu > 0 or d_gpu > 0) {
            verify_gpu_seconds.* += v_gpu;
            draft_gpu_seconds.* += d_gpu;
            verify_seconds.* += v_gpu;
            draft_seconds.* += d_gpu;
        } else {
            verify_seconds.* += p.pipe_dt;
        }
        last_draft_ms.* = d_ms;
        if (self.dcut_enabled and p.has_obs) {
            self.dcut.observe(d_ms, p.verify_size, v_ms, p.conf[0 .. p.propose_size - 1], p.acc, p.propose_size, p.context_pos);
            p.has_obs = false;
        }
    }

    fn encodePipeStep(self: *Draft, target: *exec.Engine, verify_size: u32, max_block: u32, old_ctx_pos: u32, done_slot: u32, done_val: u32) !void {
        const nv = target.nextTokenView();
        var mctx = target.ctx;
        mctx.nano_dispatch_flags = gpu.d2_concurrent;
        var ap_p: gpu.Params = .{
            .rows = verify_size,
            .n = max_block,
            .m = self.valid_vocab,
            .pos = old_ctx_pos,
            .x = nv.off,
            .xs = nv.stride,
            .y = self.off_tokens,
            .pad_k = self.cfg.mask_token_id,
        };
        try gpu.dispatch(mctx, "df_accept_and_prepare", &.{ target.arena, self.out_tokens, self.arena, self.pipe_state }, &ap_p, 32, 32);
        mctx.nano_dispatch_flags = null;

        self.ctx_pos = old_ctx_pos;
        try self.commitContext(target.ctx, verify_size, false);
        self.ctx_pos = old_ctx_pos;
        try self.proposeCore(target.ctx, 0, max_block, false, true, old_ctx_pos + 1, self.dcut_enabled, done_slot, done_val);
    }

    pub fn decodeGreedy(
        self: *Draft,
        target: *exec.Engine,
        first_token: u32,
        out_tokens: []u32,
        opts: DecodeOptions,
    ) !DecodeResult {
        const limit = out_tokens.len;
        if (limit == 0) {
            return .{ .count = 0, .eos = false, .last_row = target.out_end -| 1, .next_token = first_token, .batches = 0, .proposed = 0, .accepted = 0, .dispatches = 0, .draft_seconds = 0, .verify_seconds = 0 };
        }
        if (target.batch < self.max_block and !opts.commit_all) {
            // Fall through safely; `verify_size` clamps by `target.batch` below.
        }
        var block_buf: [16]u32 = undefined;
        var conf_buf: [16]f32 = undefined;
        if (self.max_block > block_buf.len) return error.InvalidDraftBlock;
        const block = &block_buf;
        var verify_cap: u32 = if (target.m1_tuned) @min(self.max_block, @as(u32, 8)) else self.max_block;
        if (std.c.getenv("NANO_DFLASH_VERIFY_MAX")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t");
            if (s.len > 0) {
                const v = std.fmt.parseInt(u32, s, 10) catch return error.InvalidDraftBlock;
                if (v < 1 or v > self.max_block) return error.InvalidDraftBlock;
                verify_cap = v;
            }
        }

        const done_slot: u32 = 2 * self.max_block;
        if (!metal.is_cuda) self.out_tokens.structs(u32)[done_slot] = 0;
        var pipe_gen: u32 = 1;
        var prev_pipe: PipePending = .{};
        errdefer if (gpu.pending(target.ctx) != 0) gpu.drain(target.ctx, 0) catch {};

        var anchor = first_token;
        var count: usize = 0;
        var last_row: u32 = target.out_end -| 1;
        var next_token: u32 = first_token;
        var pending_commit: u32 = 0;
        var prefetched = false;
        var prefetched_size: u32 = 0;
        var copy_streak: u32 = 0;
        var copy_cooldown: u32 = 0;
        var copy_cand: [16]u32 = undefined;
        var last_draft_ms: f64 = 0;
        var batches: usize = 0;
        var proposed: usize = 0;
        var accepted_total: usize = 0;
        var dispatches: u64 = 0;
        var draft_seconds: f64 = 0;
        var verify_seconds: f64 = 0;
        var draft_gpu_seconds: f64 = 0;
        var verify_gpu_seconds: f64 = 0;
        var eos = false;
        var interrupted = false;
        var context_full = false;
        // Speculation give-up guard (adapted from zouyee/dmlx, MIT): after `give_up_streak`
        // consecutive non-copy DFlash2 batches with 0 accepted tokens (e.g. random hashes,
        // UUIDs, base64), fall back to M=1 plain decode for the rest of this turn.
        // Per-request only; the next turn starts speculative again.
        const give_up_streak: u32 = blk: {
            const raw = std.c.getenv("NANO_DFLASH_GIVEUP") orelse break :blk 12;
            break :blk std.fmt.parseInt(u32, std.mem.trim(u8, std.mem.span(raw), " \t"), 10) catch 12;
        };
        var zero_acc_streak: u32 = 0;
        var spec_disabled = false;

        while (count < limit) {
            if (opts.stream) |sh| {
                if (sh.should_stop) |stop_fn| if (stop_fn(sh.ctx)) {
                    try self.retirePendingPipe(target.ctx, &prev_pipe, &verify_seconds, &draft_seconds, &verify_gpu_seconds, &draft_gpu_seconds, &last_draft_ms);
                    if (opts.commit_all and pending_commit > 0) {
                        const td_int = try io.now();
                        const d0 = target.ctx.stats();
                        try self.commitContext(target.ctx, pending_commit, true);
                        draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                        pending_commit = 0;
                        draft_seconds += (try io.now()) - td_int;
                    }
                    interrupted = true;
                    break;
                };
            }
            const remaining = limit - count;
            const avail_ctx = target.context -| target.position;
            const anchor_is_stop = (opts.stop_token != null and anchor == opts.stop_token.?);
            if ((opts.stop_on_eos and isEos(target, anchor)) or anchor_is_stop or remaining == 1 or avail_ctx == 0) {
                try self.retirePendingPipe(target.ctx, &prev_pipe, &verify_seconds, &draft_seconds, &verify_gpu_seconds, &draft_gpu_seconds, &last_draft_ms);
                if (opts.sampler) |smp| smp.observeGenerated(&.{anchor});
                if (self.history_copy) try self.history.append(self.gpa, anchor);
                const anchor_eos = opts.stop_on_eos and isEos(target, anchor);
                out_tokens[count] = anchor;
                count += 1;
                eos = anchor_eos;
                self.observeVocabTokens(&.{anchor});
                if (opts.stream) |sh| try sh.on_token(sh.ctx, anchor, anchor_eos);
                if (avail_ctx == 0) {
                    if (!eos) context_full = true;
                    if (opts.commit_all and pending_commit > 0) {
                        const td_ctx = try io.now();
                        const d0 = target.ctx.stats();
                        try self.commitContext(target.ctx, pending_commit, true);
                        draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                        pending_commit = 0;
                        draft_seconds += (try io.now()) - td_ctx;
                    }
                } else if (opts.commit_all) {
                    const tv0 = try io.now();
                    if (pending_commit > 0) {
                        const d0 = target.ctx.stats();
                        try self.commitContext(target.ctx, pending_commit, true);
                        draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                        pending_commit = 0;
                    }
                    {
                        var cap = self.makeCapture(0, 1, 0);
                        target.capture = &cap;
                        defer target.capture = null;
                        try target.forward(&.{anchor}, 0);
                    }
                    dispatches += target.last.dispatches;
                    verify_gpu_seconds += target.last.gpu_seconds;
                    verify_seconds += (try io.now()) - tv0;
                    last_row = 0;
                    next_token = try target.next(0);
                    const td0 = try io.now();
                    const d0 = target.ctx.stats();
                    try self.commitContext(target.ctx, 1, true);
                    draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                    draft_seconds += (try io.now()) - td0;
                }
                break;
            }

            const max_block = @min(verify_cap, @min(self.max_block, target.batch));
            const propose_size: u32 = if (spec_disabled) 1 else @intCast(@min(max_block, @min(remaining, avail_ctx)));
            const copy_cap: u32 = @intCast(@min(@as(usize, 16), @min(@as(usize, self.commit_chunk), @min(@as(usize, target.batch), @min(remaining, avail_ctx)))));
            var verify_size: u32 = propose_size;
            var draft_dt: f64 = 0;

            var used_copy = false;
            if (self.history_copy and opts.sampler == null and copy_cap >= 4) {
                if (copy_cooldown > 0) {
                    copy_cooldown -= 1;
                } else if (prefetched) {
                    // Tier 1: long exact verbatim n-gram match bypasses strict DCut horizon & 7/7 draft agreement
                    // so echoed signatures/docstrings/boilerplate copy immediately up to copy_cap.
                    if (copy_cap >= 10) {
                        const copy_len = self.history.matchLongNgram(anchor, 6, block[1..propose_size], 2, 10, copy_cand[0..copy_cap]);
                        if (copy_len >= 10) {
                            @memcpy(block[0..copy_len], copy_cand[0..copy_len]);
                            verify_size = copy_len;
                            used_copy = true;
                            prefetched = false;
                        }
                    }
                    // Tier 1b: 4-gram anchor with 3-token draft agreement up to copy_cap.
                    if (!used_copy and copy_cap >= 10) {
                        const copy_len = self.history.matchLongNgram(anchor, 4, block[1..propose_size], 3, 10, copy_cand[0..copy_cap]);
                        if (copy_len >= 10) {
                            @memcpy(block[0..copy_len], copy_cand[0..copy_len]);
                            verify_size = copy_len;
                            used_copy = true;
                            prefetched = false;
                        }
                    }
                    // Tier 2: shorter 4-gram draft-verified escalation when DCut selects full block and history agrees across all drafted tokens.
                    if (!used_copy and propose_size >= 6 and copy_cap >= 12) {
                        const dcut_horizon_ok = !self.dcut_enabled or
                            self.dcut.selectVerifyLen(conf_buf[0 .. propose_size - 1], propose_size, self.dcut_r_min, target.position) == propose_size;
                        if (dcut_horizon_ok) {
                            const min_agree: u32 = @min(@as(u32, 7), propose_size - 1);
                            const copy_len = self.history.matchDraftVerified(anchor, block[1..propose_size], min_agree, 12, copy_cand[0..copy_cap]);
                            if (copy_len >= 12) {
                                @memcpy(block[0..copy_len], copy_cand[0..copy_len]);
                                verify_size = copy_len;
                                used_copy = true;
                                prefetched = false;
                            }
                        }
                    }
                } else if (copy_streak >= 1) {
                    const min_copy: u32 = 8;
                    if (copy_cap >= min_copy) {
                        const copy_len = self.history.matchNgram(anchor, min_copy, false, copy_cand[0..copy_cap]);
                        if (copy_len >= min_copy) {
                            @memcpy(block[0..copy_len], copy_cand[0..copy_len]);
                            verify_size = copy_len;
                            used_copy = true;
                        }
                    }
                }
            }

            if (!used_copy) {
                if (prefetched) {
                    if (propose_size > prefetched_size or block[0] != anchor) return error.InvalidDraftBlock;
                    prefetched = false;
                } else if (propose_size > 1) {
                    const td0 = try io.now();
                    const d0 = target.ctx.stats();
                    const fresh_cmd = (pending_commit == 0);
                    if (pending_commit > 0) {
                        try self.commitContext(target.ctx, pending_commit, false);
                        pending_commit = 0;
                    }
                    const conf_slice: ?[]f32 = if (self.dcut_enabled) conf_buf[0 .. propose_size - 1] else null;
                    try self.propose(target.ctx, anchor, propose_size, fresh_cmd, block[0..propose_size], conf_slice);
                    draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                    draft_dt = (try io.now()) - td0;
                    draft_seconds += draft_dt;
                    last_draft_ms = draft_dt * 1000.0;
                } else {
                    const td0 = try io.now();
                    const d0 = target.ctx.stats();
                    if (pending_commit > 0 and (!spec_disabled or opts.commit_all)) {
                        try self.commitContext(target.ctx, pending_commit, true);
                        draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                        pending_commit = 0;
                    }
                    block[0] = anchor;
                    draft_dt = (try io.now()) - td0;
                    draft_seconds += draft_dt;
                }
            }

            if (self.dcut_enabled and propose_size > 1 and !used_copy) {
                verify_size = self.dcut.selectVerifyLen(conf_buf[0 .. propose_size - 1], propose_size, self.dcut_r_min, target.position);
            }
            if (verify_size > 1) {
                proposed += verify_size - 1;
            }
            batches += 1;

            const pos_before = target.position;
            const do_pipe = !used_copy and (opts.sampler == null) and (opts.stop_token == null) and pending_commit == 0 and self.canPipeline() and target.tap == null and (propose_size > 1) and (verify_size >= 2) and (remaining >= verify_size + 2) and (avail_ctx >= verify_size + max_block);

            if (do_pipe) {
                const old_ctx_pos = self.ctx_pos;
                const t_pipe0 = try io.now();
                {
                    var cap = self.makeCapture(0, verify_size, 0);
                    target.capture = &cap;
                    defer target.capture = null;
                    try target.forwardAsync(block[0..verify_size], 0);
                }
                try self.retirePendingPipe(target.ctx, &prev_pipe, &verify_seconds, &draft_seconds, &verify_gpu_seconds, &draft_gpu_seconds, &last_draft_ms);
                dispatches += target.last.dispatches;
                const split_count = gpu.pending(target.ctx);

                const use_sentinel = self.d2_spin and gpu.canSpinAsync(target.ctx);
                const expected_gen: u32 = if (use_sentinel) pipe_gen else 0;
                if (use_sentinel) {
                    pipe_gen +%= 1;
                    if (pipe_gen == 0) pipe_gen = 1;
                }
                const done_arg = if (use_sentinel) done_slot else 0;
                const Hq = self.cfg.num_attention_heads;
                const Hkv = self.cfg.num_key_value_heads;
                const D = self.cfg.head_dim;
                const q_dim = Hq * D;
                const kv_dim = Hkv * D;
                const can_gqa4_pipe = (Hq == inkling_plan.dflash_gqa4_ratio * Hkv or Hq == 8 * Hkv) and (D == inkling_plan.dflash_head_dim) and
                    (kv_dim % 4 == 0) and (q_dim % 4 == 0) and
                    (self.off_q % 4 == 0) and (self.off_k % 4 == 0) and (self.off_v % 4 == 0) and (self.off_att % 4 == 0);
                const ctx_pos_eff = old_ctx_pos + 1;
                const min_ctx_start_pipe: u32 = if (self.cfg.sliding_window != 0 and ctx_pos_eff + 1 > self.cfg.sliding_window)
                    ctx_pos_eff + 1 - self.cfg.sliding_window
                else
                    0;
                const span_pipe = (ctx_pos_eff - min_ctx_start_pipe) + max_block;
                const draft_use_mma = can_gqa4_pipe and max_block <= 16 and (Hq == 8 * Hkv or span_pipe >= 64);
                const can_draft_graph = metal.is_cuda and target.cuda_graph_enabled and verify_size <= self.commit_chunk and max_block <= 8;

                if (can_draft_graph) {
                    var h: u64 = 14695981039346656037;
                    const mix = struct {
                        fn add(st: *u64, v: u64) void {
                            st.* = (st.* ^ v) *% 1099511628211;
                        }
                    }.add;
                    mix(&h, 2);
                    mix(&h, @intFromPtr(self.arena.handle));
                    mix(&h, @intFromPtr(target.arena.handle));
                    mix(&h, verify_size);
                    mix(&h, max_block);
                    mix(&h, @intFromBool(draft_use_mma));
                    mix(&h, @intFromBool(self.dcut_enabled));
                    try target.ctx.graphSetPos(old_ctx_pos);
                    switch (try target.ctx.graphTryLaunch(h, 3)) {
                        .launched => {},
                        .capture => {
                            try target.ctx.graphBeginCapture(h);
                            errdefer target.ctx.graphAbortCapture();
                            try self.encodePipeStep(target, verify_size, max_block, old_ctx_pos, done_arg, expected_gen);
                            try target.ctx.graphEndAndLaunch();
                        },
                        .eager => try self.encodePipeStep(target, verify_size, max_block, old_ctx_pos, done_arg, expected_gen),
                    }
                } else {
                    try self.encodePipeStep(target, verify_size, max_block, old_ctx_pos, done_arg, expected_gen);
                }

                var deferred_retire = false;
                var n_cbs: usize = 0;
                var wake_s: f64 = 0;
                var v_gpu: f64 = 0;
                var d_gpu: f64 = 0;
                if (use_sentinel) {
                    try gpu.commitAndSpin(target.ctx, &self.out_tokens.structs(u32)[done_slot], expected_gen, &n_cbs, &wake_s);
                    deferred_retire = true;
                } else {
                    try gpu.finishWaitSplit(target.ctx, self.d2_spin, split_count, &v_gpu, &d_gpu);
                }
                const pipe_dt = (try io.now()) - t_pipe0;

                var next_ids: [16]u32 = undefined;
                try target.nextBatch(verify_size, next_ids[0..verify_size]);
                var acc: u32 = 0;
                while (acc + 1 < verify_size) : (acc += 1) {
                    if (block[1 + acc] != next_ids[acc]) break;
                }
                if (deferred_retire) {
                    prev_pipe.cbs = n_cbs;
                    prev_pipe.split = split_count;
                    prev_pipe.wake_s = wake_s;
                    prev_pipe.pipe_dt = pipe_dt;
                    prev_pipe.last_draft_ms_in = last_draft_ms;
                    prev_pipe.verify_size = verify_size;
                    prev_pipe.propose_size = propose_size;
                    prev_pipe.acc = acc;
                    prev_pipe.context_pos = pos_before;
                    prev_pipe.has_obs = self.dcut_enabled;
                    if (self.dcut_enabled) {
                        @memcpy(prev_pipe.conf[0 .. propose_size - 1], conf_buf[0 .. propose_size - 1]);
                    }
                } else {
                    const v_ms = if (v_gpu > 0) v_gpu * 1000.0 else pipe_dt * 1000.0;
                    const d_ms = if (d_gpu > 0) d_gpu * 1000.0 else last_draft_ms;
                    if (v_gpu > 0 or d_gpu > 0) {
                        verify_gpu_seconds += v_gpu;
                        draft_gpu_seconds += d_gpu;
                        verify_seconds += v_gpu;
                        draft_seconds += d_gpu;
                    } else {
                        verify_seconds += pipe_dt;
                    }
                    if (self.dcut_enabled) {
                        self.dcut.observe(d_ms, verify_size, v_ms, conf_buf[0 .. propose_size - 1], acc, propose_size, pos_before);
                    }
                    last_draft_ms = d_ms;
                }
                accepted_total += acc;
                copy_streak = 0;
                if (give_up_streak > 0) {
                    if (acc == 0) {
                        zero_acc_streak += 1;
                        if (zero_acc_streak >= give_up_streak) spec_disabled = true;
                    } else {
                        zero_acc_streak = 0;
                    }
                }

                const emit_start = count;
                out_tokens[count] = anchor;
                count += 1;
                if (self.history_copy) try self.history.append(self.gpa, anchor);
                if (opts.stream) |sh| try sh.on_token(sh.ctx, anchor, false);
                var kept: u32 = 1;
                for (0..acc) |k| {
                    const tok = block[1 + k];
                    out_tokens[count] = tok;
                    count += 1;
                    kept += 1;
                    if (self.history_copy) try self.history.append(self.gpa, tok);
                    const tok_eos = opts.stop_on_eos and isEos(target, tok);
                    if (opts.stream) |sh| try sh.on_token(sh.ctx, tok, tok_eos);
                    if (tok_eos) {
                        eos = true;
                        break;
                    }
                }
                self.observeVocabTokens(out_tokens[emit_start .. emit_start + kept]);
                last_row = kept - 1;
                const bonus = next_ids[last_row];
                next_token = bonus;

                if (kept < verify_size) {
                    if (deferred_retire) {
                        try target.rewindNoDrain(pos_before + kept);
                    } else {
                        try target.rewind(pos_before + kept);
                    }
                }
                var host_ps: [4]u32 = undefined;
                if (metal.is_cuda) {
                    try self.pipe_state.download(target.ctx, 0, std.mem.sliceAsBytes(&host_ps));
                }
                const ps: []const u32 = if (metal.is_cuda) &host_ps else self.pipe_state.structs(u32);
                if (ps[2] != acc) return error.PipelineStateMismatch;
                if (!eos) {
                    if (ps[3] != kept or ps[0] != old_ctx_pos + kept or ps[1] != bonus) return error.PipelineStateMismatch;
                }
                self.ctx_pos = old_ctx_pos + kept;
                pending_commit = 0;

                if (eos or count >= limit) break;
                if (!spec_disabled) {
                    const conf_next: ?[]f32 = if (self.dcut_enabled) conf_buf[0 .. max_block - 1] else null;
                    try self.readDraftOutput(target.ctx, max_block, block[0..max_block], conf_next);
                    prefetched = true;
                    prefetched_size = max_block;
                }
                anchor = bonus;
            } else {
                try self.retirePendingPipe(target.ctx, &prev_pipe, &verify_seconds, &draft_seconds, &verify_gpu_seconds, &draft_gpu_seconds, &last_draft_ms);
                if (pending_commit > 0 and pending_commit + verify_size > self.commit_chunk) {
                    const td_fl = try io.now();
                    const d0 = target.ctx.stats();
                    try self.commitContext(target.ctx, pending_commit, true);
                    draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                    pending_commit = 0;
                    draft_seconds += (try io.now()) - td_fl;
                }
                const tv0 = try io.now();
                {
                    const need_capture = !spec_disabled or used_copy or opts.commit_all;
                    if (need_capture) {
                        var cap = self.makeCapture(0, verify_size, pending_commit);
                        target.capture = &cap;
                        defer target.capture = null;
                        try target.forward(block[0..verify_size], 0);
                    } else {
                        try target.forward(block[0..verify_size], 0);
                    }
                }
                dispatches += target.last.dispatches;
                verify_gpu_seconds += target.last.gpu_seconds;
                const verify_dt = (try io.now()) - tv0;
                verify_seconds += verify_dt;

                var acc: u32 = 0;
                var rejected_bonus: ?u32 = null;
                var greedy_next_ids: [16]u32 = undefined;
                if (opts.sampler) |smp| {
                    const s_gpa = opts.sampler_gpa orelse return error.MissingSamplerAllocator;
                    smp.observeGenerated(&.{anchor});
                    while (acc + 1 < verify_size) : (acc += 1) {
                        const drawn = try smp.sample(s_gpa, try target.logits(acc));
                        if (block_buf[1 + acc] != drawn) {
                            rejected_bonus = drawn;
                            break;
                        }
                        smp.observeGenerated(&.{drawn});
                        const drawn_stop = (opts.stop_on_eos and isEos(target, drawn)) or (opts.stop_token != null and drawn == opts.stop_token.?);
                        if (drawn_stop) {
                            acc += 1;
                            break;
                        }
                    }
                } else {
                    try target.nextBatch(verify_size, greedy_next_ids[0..verify_size]);
                    while (acc + 1 < verify_size) : (acc += 1) {
                        const expected = greedy_next_ids[acc];
                        if (block_buf[1 + acc] != expected) break;
                        const exp_stop = (opts.stop_on_eos and isEos(target, expected)) or (opts.stop_token != null and expected == opts.stop_token.?);
                        if (exp_stop) {
                            acc += 1;
                            break;
                        }
                    }
                }
                if (self.dcut_enabled and propose_size > 1 and !used_copy) {
                    self.dcut.observe(last_draft_ms, verify_size, verify_dt * 1000.0, conf_buf[0 .. propose_size - 1], acc, propose_size, pos_before);
                }
                accepted_total += acc;
                if (used_copy) {
                    if (acc >= 4) {
                        copy_streak += 1;
                    } else {
                        copy_streak = 0;
                        if (acc <= 2) copy_cooldown = 3;
                    }
                } else {
                    copy_streak = 0;
                    if (verify_size > 1 and give_up_streak > 0) {
                        if (acc == 0) {
                            zero_acc_streak += 1;
                            if (zero_acc_streak >= give_up_streak) spec_disabled = true;
                        } else {
                            zero_acc_streak = 0;
                        }
                    }
                }
                // Emit `anchor` + matched prefix up to EOS, `stop_token`, or `limit`.
                const emit_start = count;
                out_tokens[count] = anchor;
                count += 1;
                if (self.history_copy) try self.history.append(self.gpa, anchor);
                if (opts.stream) |sh| try sh.on_token(sh.ctx, anchor, false);
                var kept: u32 = 1;
                var stopped_on_tok = false;
                for (0..acc) |k| {
                    const tok = block_buf[1 + k];
                    out_tokens[count] = tok;
                    count += 1;
                    kept += 1;
                    if (self.history_copy) try self.history.append(self.gpa, tok);
                    const tok_eos = opts.stop_on_eos and isEos(target, tok);
                    const tok_stop = tok_eos or (opts.stop_token != null and tok == opts.stop_token.?);
                    if (opts.stream) |sh| try sh.on_token(sh.ctx, tok, tok_eos);
                    if (tok_stop) {
                        if (tok_eos) eos = true else stopped_on_tok = true;
                        break;
                    }
                }
                self.observeVocabTokens(out_tokens[emit_start .. emit_start + kept]);
                last_row = kept - 1;
                const bonus: u32 = if (opts.sampler) |smp| blk: {
                    if (eos or stopped_on_tok or count >= limit) break :blk try target.next(last_row);
                    if (rejected_bonus) |rb| break :blk rb;
                    const s_gpa = opts.sampler_gpa orelse return error.MissingSamplerAllocator;
                    break :blk try smp.sample(s_gpa, try target.logits(last_row));
                } else greedy_next_ids[last_row];
                next_token = bonus;

                if (kept < verify_size) try target.rewind(pos_before + kept);
                if (spec_disabled and !used_copy) {
                    if (opts.commit_all) pending_commit += kept;
                } else {
                    pending_commit += kept;
                }

                if (eos or stopped_on_tok or count >= limit) {
                    if (opts.commit_all and pending_commit > 0) {
                        const td1 = try io.now();
                        const d0 = target.ctx.stats();
                        try self.commitContext(target.ctx, pending_commit, true);
                        draft_gpu_seconds += target.ctx.stats().gpu_seconds - d0.gpu_seconds;
                        pending_commit = 0;
                        draft_seconds += (try io.now()) - td1;
                    }
                    break;
                }
                anchor = bonus;
            }
        }
        try self.retirePendingPipe(target.ctx, &prev_pipe, &verify_seconds, &draft_seconds, &verify_gpu_seconds, &draft_gpu_seconds, &last_draft_ms);

        return .{
            .count = count,
            .eos = eos,
            .interrupted = interrupted,
            .context_full = context_full,
            .last_row = last_row,
            .next_token = next_token,
            .batches = batches,
            .proposed = proposed,
            .accepted = accepted_total,
            .dispatches = dispatches,
            .draft_seconds = draft_seconds,
            .verify_seconds = verify_seconds,
            .draft_gpu_seconds = draft_gpu_seconds,
            .verify_gpu_seconds = verify_gpu_seconds,
        };
    }
};

test "dflash2 HistoryMatcher" {
    const testing = std.testing;
    var hm = try HistoryMatcher.init(testing.allocator);
    defer hm.deinit(testing.allocator);

    // Older 4-gram [10,20,30,40] -> [101..104] vs newer 3-gram-only [55,20,30,40] -> [201..204].
    try hm.appendSlice(testing.allocator, &.{ 10, 20, 30, 40, 101, 102, 103, 104, 77, 55, 20, 30, 40, 201, 202, 203, 204, 10, 20, 30 });

    var out: [8]u32 = .{ 9, 9, 9, 9, 9, 9, 9, 9 };
    // Unknown anchor miss leaves `out` untouched (preserves prefetched draft tokens).
    try testing.expectEqual(@as(u32, 0), hm.match(999, 3, &out));
    try testing.expectEqualSlices(u32, &.{ 9, 9, 9, 9, 9, 9, 9, 9 }, &out);

    // 4-gram takes priority over the newer 3-gram-only [55,20,30,40] match.
    const got4 = hm.match(40, 4, out[0..5]);
    try testing.expectEqual(@as(u32, 5), got4);
    try testing.expectEqualSlices(u32, &.{ 40, 101, 102, 103, 104 }, out[0..got4]);

    // When two 4-grams match, newest occurrence wins; strict 4-gram mode agrees.
    try hm.append(testing.allocator, 40);
    try hm.appendSlice(testing.allocator, &.{ 301, 302, 303, 10, 20, 30 });
    const got4_newest = hm.match(40, 4, out[0..4]);
    try testing.expectEqual(@as(u32, 4), got4_newest);
    try testing.expectEqualSlices(u32, &.{ 40, 301, 302, 303 }, out[0..got4_newest]);
    try testing.expectEqual(@as(u32, 4), hm.matchNgram(40, 4, false, out[0..4]));

    // min_copy gating leaves `out` untouched when available continuation is too short.
    var guard_out: [4]u32 = .{ 7, 7, 7, 7 };
    try testing.expectEqual(@as(u32, 0), hm.match(301, 4, &guard_out));
    try testing.expectEqualSlices(u32, &.{ 7, 7, 7, 7 }, &guard_out);

    // 3-gram fallback when only [20, 30, 40] matches (suffix [88, 20, 30]); strict 4-gram rejects it.
    try hm.appendSlice(testing.allocator, &.{ 88, 20, 30 });
    try testing.expectEqual(@as(u32, 0), hm.matchNgram(40, 3, false, out[0..4]));
    const got3 = hm.match(40, 3, out[0..4]);
    try testing.expectEqual(@as(u32, 4), got3);
    try testing.expectEqualSlices(u32, &.{ 40, 301, 302, 303 }, out[0..got3]);

    // `truncate` drops suffix entries cleanly without stale hits, and `clear` resets table.
    hm.truncate(8); // back to [10, 20, 30, 40, 101, 102, 103, 104]
    try hm.appendSlice(testing.allocator, &.{ 10, 20, 30 });
    const got_trunc = hm.match(40, 3, out[0..5]);
    try testing.expectEqual(@as(u32, 5), got_trunc);
    try testing.expectEqualSlices(u32, &.{ 40, 101, 102, 103, 104 }, out[0..5]);

    hm.clear();
    try testing.expectEqual(@as(u32, 0), hm.match(40, 3, &out));
}

test "dflash2 HistoryMatcher matchDraftVerified" {
    const testing = std.testing;
    var hm = try HistoryMatcher.init(testing.allocator);
    defer hm.deinit(testing.allocator);

    // Older 4-gram [10,20,30,40] agrees on 5 tokens [501..505]; newer 4-gram [10,20,30,40] agrees on only 2 tokens [501,502,999...].
    try hm.appendSlice(testing.allocator, &.{
        10, 20, 30, 40, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510,
        90,
        10, 20, 30, 40, 501, 502, 999, 998, 997, 996, 995, 994, 993, 992,
        10, 20, 30,
    });

    var out: [16]u32 = @splat(0);
    const draft = [_]u32{ 501, 502, 503, 504, 505, 888, 887 };

    // Must skip newer slot (agree=2) and pick older slot agreeing on 5 tokens.
    const got = hm.matchDraftVerified(40, &draft, 4, 10, &out);
    try testing.expectEqual(@as(u32, 16), got);
    try testing.expectEqualSlices(u32, &.{ 40, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 90, 10, 20, 30, 40 }, out[0..got]);

    // Returns 0 when no slot meets min_agree.
    const short_draft = [_]u32{ 501, 502, 777, 776, 775 };
    try testing.expectEqual(@as(u32, 0), hm.matchDraftVerified(40, &short_draft, 4, 10, &out));

    // Returns 0 when candidate continuation is shorter than min_copy.
    var small_hm = try HistoryMatcher.init(testing.allocator);
    defer small_hm.deinit(testing.allocator);
    try small_hm.appendSlice(testing.allocator, &.{ 10, 20, 30, 40, 501, 502, 503, 504, 505, 10, 20, 30 });
    try testing.expectEqual(@as(u32, 0), small_hm.matchDraftVerified(40, &draft, 4, 10, &out));
}

test "dflash2 HistoryMatcher matchLongNgram" {
    const testing = std.testing;
    var hm = try HistoryMatcher.init(testing.allocator);
    defer hm.deinit(testing.allocator);

    // Older 8-gram [2,3,4,10,20,30,40] + anchor 50 -> [601..610]
    // vs newer 4-gram-only [99,10,20,30,40] + anchor 50 -> [701..710], ending on 7-token suffix [2,3,4,10,20,30,40].
    try hm.appendSlice(testing.allocator, &.{
        1, 2, 3, 4, 10, 20, 30, 40, 50, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610,
        88,
        99, 10, 20, 30, 40, 50, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710,
        1, 2, 3, 4, 10, 20, 30, 40,
    });

    var out: [16]u32 = @splat(123);
    const draft_agree1 = [_]u32{ 601, 888, 887, 886, 885 };
    // Rejects min_ngram=10 (max backward match is 9 tokens [1..40,50]); leaves out untouched.
    try testing.expectEqual(@as(u32, 0), hm.matchLongNgram(50, 10, &draft_agree1, 1, 10, &out));
    try testing.expectEqual(@as(u32, 123), out[0]);

    // Accepts min_ngram=6 with min_agree=1 and picks older 9-gram match over newer 5-gram collision.
    const expected_prefix = [_]u32{ 50, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 88, 99, 10, 20, 30 };
    const got6 = hm.matchLongNgram(50, 6, &draft_agree1, 1, 10, &out);
    try testing.expectEqual(@as(u32, 16), got6);
    try testing.expectEqualSlices(u32, &expected_prefix, out[0..got6]);

    // Supports min_agree=0 even when draft disagrees on draft[0].
    const draft_disagree = [_]u32{ 999, 888, 887 };
    try testing.expectEqual(@as(u32, 0), hm.matchLongNgram(50, 8, &draft_disagree, 1, 10, &out));
    const got8 = hm.matchLongNgram(50, 8, &draft_disagree, 0, 10, &out);
    try testing.expectEqual(@as(u32, 16), got8);

    // Enforces min_copy gate both when out.len < min_copy and when continuation < min_copy.
    try testing.expectEqual(@as(u32, 0), hm.matchLongNgram(50, 6, &draft_agree1, 1, 12, out[0..11]));
    var short_hm = try HistoryMatcher.init(testing.allocator);
    defer short_hm.deinit(testing.allocator);
    try short_hm.appendSlice(testing.allocator, &.{
        1, 2, 3, 4, 10, 20, 30, 40, 50, 601, 602, 603, 604, 605,
        1, 2, 3, 4, 10, 20, 30, 40,
    });
    try testing.expectEqual(@as(u32, 0), short_hm.matchLongNgram(50, 6, &draft_agree1, 1, 16, &out));

    // Verify matchNgram picks longest backward match over a newer shorter 4-gram collision,
    // while breaking equal backward-match ties in favor of the newest occurrence.
    try testing.expectEqual(@as(u32, 16), hm.matchNgram(50, 4, false, &out));
    try testing.expectEqualSlices(u32, &expected_prefix, out[0..16]);
}

test "dflash2 DCutState calibrated ratios and M=9 boundary" {
    const testing = std.testing;
    const ratios = DCutState.default_verify_ratios;
    for (1..ratios.len) |i| {
        try testing.expect(ratios[i] > ratios[i - 1]);
    }
    try testing.expectEqual(@as(f64, 1.000), ratios[7]);
    // M=9 crosses the 8-row verify kernel boundary (~29% jump on M3 Ultra).
    try testing.expect(ratios[8] - ratios[7] > 0.25);

    var dc: DCutState = .{};
    // High cumulative survival across all 16 tokens prefers full block 16 (even across the M=9 jump).
    // context_pos=0 uses the <4K bucket (the default verify_ms table when uncalibrated).
    const high_confs: [15]f32 = @splat(0.99);
    try testing.expectEqual(@as(u32, 16), dc.selectVerifyLen(&high_confs, 16, 1, 0));
    // Moderate tail confidence (~0.80 per step after index 7) stops at M=8 instead of crossing into M=9..16.
    const edge_confs = [_]f32{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80 };
    try testing.expect(dc.selectVerifyLen(&edge_confs, 16, 1, 0) <= 8);

    // reset() clears per-turn regime flags while preserving calibrated hardware timings.
    dc.observe(1.8, 8, 9.2, &high_confs, 7, 16, 0);
    try testing.expect(dc.draft_init);
    try testing.expect(dc.bucket_init[0]);
    try testing.expect(dc.after_full);
    const saved_draft_ms = dc.draft_ms;
    const saved_v8_ms = dc.verify_ms[0][7];
    dc.reset();
    try testing.expect(!dc.after_full);
    try testing.expect(dc.draft_init);
    try testing.expect(dc.bucket_init[0]);
    try testing.expectEqual(saved_draft_ms, dc.draft_ms);
    try testing.expectEqual(saved_v8_ms, dc.verify_ms[0][7]);
}
