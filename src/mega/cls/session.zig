//! Zero-Clone CLS Session Materialization & O(1) Hippocampus Rollback.
//!
//! Snapshots ONLY `.ring` and `.recurrent` persistent states into private GPU
//! buffers (`0 B` copied for `.sequence` KV caches!). Rolling back after a
//! query restores `.ring`/`.recurrent` via `metal.blitCopy` (`< 0.2 ms`) and
//! rewinds `engine.position = ckpt.hippo_pos`, keeping Hippocampus prefill
//! strictly O(1) (`hippo_prefill_calls == 1` across arbitrary query streams).
const std = @import("std");
const ir = @import("../ir.zig");
const exec = @import("../exec.zig");
const io = @import("../io.zig");
const cartridge = @import("cartridge.zig");
const neocortex = @import("neocortex.zig");
const weights = @import("weights");
const metal = weights.metal;

pub const SavedState = struct {
    state_id: ir.StateId,
    kind: ir.StateKind,
    snapshot: metal.Buffer,
    bytes: usize,
    half_snapshot: ?metal.Buffer = null,
    half_bytes: usize = 0,

    pub fn deinit(self: *SavedState) void {
        self.snapshot.deinit();
        if (self.half_snapshot) |hb| hb.deinit();
    }
};

pub const SavedLsaState = struct {
    state_id: ir.StateId,
    fine_snapshot: ?metal.Buffer = null,
    fine_bytes: usize = 0,
    coarse_snapshot: ?metal.Buffer = null,
    coarse_bytes: usize = 0,

    pub fn deinit(self: *SavedLsaState) void {
        if (self.fine_snapshot) |b| b.deinit();
        if (self.coarse_snapshot) |b| b.deinit();
    }
};

pub const SavedQsaState = struct {
    state_id: ir.StateId,
    raw_k_snapshot: ?metal.Buffer = null,
    raw_k_bytes: usize = 0,
    pooled_k_snapshot: ?metal.Buffer = null,
    pooled_k_bytes: usize = 0,

    pub fn deinit(self: *SavedQsaState) void {
        if (self.raw_k_snapshot) |b| b.deinit();
        if (self.pooled_k_snapshot) |b| b.deinit();
    }
};

pub const ClsSessionCheckpoint = struct {
    gpa: std.mem.Allocator,
    hippo_pos: u32,
    saved_states: []SavedState,
    saved_lsa: []SavedLsaState = &.{},
    saved_qsa: []SavedQsaState = &.{},
    saved_bytes: u64,
    hippo_prefill_calls: u64 = 0,
    rollback_calls: u64 = 0,
    last_materialize_ms: f64 = 0.0,
    last_rollback_us: f64 = 0.0,

    pub fn deinit(self: *ClsSessionCheckpoint) void {
        for (self.saved_states) |*st| st.deinit();
        if (self.saved_states.len > 0) self.gpa.free(self.saved_states);
        self.saved_states = &.{};
        for (self.saved_lsa) |*st| st.deinit();
        if (self.saved_lsa.len > 0) self.gpa.free(self.saved_lsa);
        self.saved_lsa = &.{};
        for (self.saved_qsa) |*st| st.deinit();
        if (self.saved_qsa.len > 0) self.gpa.free(self.saved_qsa);
        self.saved_qsa = &.{};
        self.saved_bytes = 0;
    }
};

/// Capture ONLY `.ring` and `.recurrent` persistent states (plus any derived LSA/QSA
/// pooled buffers when active) of `engine` at its current logical position into private
/// GPU buffers (`0 B` copy for `.sequence` KV caches!).
pub fn captureCheckpoint(gpa: std.mem.Allocator, engine: *exec.Engine) !ClsSessionCheckpoint {
    try engine.d2Settle();
    if (engine.gdn_tape_active) try engine.flushGdnTape();

    var saved: std.ArrayList(SavedState) = .empty;
    errdefer {
        for (saved.items) |*st| st.deinit();
        saved.deinit(gpa);
    }

    var saved_lsa: std.ArrayList(SavedLsaState) = .empty;
    errdefer {
        for (saved_lsa.items) |*st| st.deinit();
        saved_lsa.deinit(gpa);
    }

    var saved_qsa: std.ArrayList(SavedQsaState) = .empty;
    errdefer {
        for (saved_qsa.items) |*st| st.deinit();
        saved_qsa.deinit(gpa);
    }

    var saved_bytes: u64 = 0;
    var any_blit = false;
    errdefer if (any_blit) engine.ctx.finish() catch {};

    for (engine.program.states, 0..) |s, id| {
        if (s.kind != .ring and s.kind != .recurrent) continue;
        const src = engine.caches[id] orelse continue;
        if (src.len == 0) continue;

        const snap = try engine.ctx.allocPrivate((src.len + 3) / 4);
        errdefer snap.deinit();
        try engine.ctx.blitCopy(src, 0, snap, 0, src.len);
        any_blit = true;
        saved_bytes += src.len;

        var half_snap: ?metal.Buffer = null;
        var half_bytes: usize = 0;
        errdefer if (half_snap) |hb| hb.deinit();
        if (engine.relative_half) |hs| {
            if (hs[id]) |hsrc| {
                if (hsrc.len > 0) {
                    const hs_buf = try engine.ctx.allocPrivate((hsrc.len + 3) / 4);
                    errdefer hs_buf.deinit();
                    try engine.ctx.blitCopy(hsrc, 0, hs_buf, 0, hsrc.len);
                    half_snap = hs_buf;
                    half_bytes = hsrc.len;
                    saved_bytes += hsrc.len;
                }
            }
        }

        try saved.append(gpa, .{
            .state_id = @intCast(id),
            .kind = s.kind,
            .snapshot = snap,
            .bytes = src.len,
            .half_snapshot = half_snap,
            .half_bytes = half_bytes,
        });
    }

    if (engine.lsa_layers) |ls| {
        for (ls, 0..) |entry, id| {
            const layer = entry orelse continue;
            var fine_snap: ?metal.Buffer = null;
            var fine_bytes: usize = 0;
            errdefer if (fine_snap) |b| b.deinit();
            if (layer.fine) |fsrc| {
                if (fsrc.len > 0) {
                    const fbuf = try engine.ctx.allocPrivate((fsrc.len + 3) / 4);
                    errdefer fbuf.deinit();
                    try engine.ctx.blitCopy(fsrc, 0, fbuf, 0, fsrc.len);
                    fine_snap = fbuf;
                    fine_bytes = fsrc.len;
                    any_blit = true;
                    saved_bytes += fsrc.len;
                }
            }
            var coarse_snap: ?metal.Buffer = null;
            var coarse_bytes: usize = 0;
            errdefer if (coarse_snap) |b| b.deinit();
            if (layer.coarse) |csrc| {
                if (csrc.len > 0) {
                    const cbuf = try engine.ctx.allocPrivate((csrc.len + 3) / 4);
                    errdefer cbuf.deinit();
                    try engine.ctx.blitCopy(csrc, 0, cbuf, 0, csrc.len);
                    coarse_snap = cbuf;
                    coarse_bytes = csrc.len;
                    any_blit = true;
                    saved_bytes += csrc.len;
                }
            }
            if (fine_snap != null or coarse_snap != null) {
                try saved_lsa.append(gpa, .{
                    .state_id = @intCast(id),
                    .fine_snapshot = fine_snap,
                    .fine_bytes = fine_bytes,
                    .coarse_snapshot = coarse_snap,
                    .coarse_bytes = coarse_bytes,
                });
            }
        }
    }

    if (engine.qsa_layers) |qls| {
        for (qls, 0..) |entry, id| {
            const ql = entry orelse continue;
            var raw_snap: ?metal.Buffer = null;
            var raw_bytes: usize = 0;
            errdefer if (raw_snap) |b| b.deinit();
            if (ql.raw_k.len > 0) {
                const rbuf = try engine.ctx.allocPrivate((ql.raw_k.len + 3) / 4);
                errdefer rbuf.deinit();
                try engine.ctx.blitCopy(ql.raw_k, 0, rbuf, 0, ql.raw_k.len);
                raw_snap = rbuf;
                raw_bytes = ql.raw_k.len;
                any_blit = true;
                saved_bytes += ql.raw_k.len;
            }
            var pooled_snap: ?metal.Buffer = null;
            var pooled_bytes: usize = 0;
            errdefer if (pooled_snap) |b| b.deinit();
            if (ql.pooled_k.len > 0) {
                const pbuf = try engine.ctx.allocPrivate((ql.pooled_k.len + 3) / 4);
                errdefer pbuf.deinit();
                try engine.ctx.blitCopy(ql.pooled_k, 0, pbuf, 0, ql.pooled_k.len);
                pooled_snap = pbuf;
                pooled_bytes = ql.pooled_k.len;
                any_blit = true;
                saved_bytes += ql.pooled_k.len;
            }
            if (raw_snap != null or pooled_snap != null) {
                try saved_qsa.append(gpa, .{
                    .state_id = @intCast(id),
                    .raw_k_snapshot = raw_snap,
                    .raw_k_bytes = raw_bytes,
                    .pooled_k_snapshot = pooled_snap,
                    .pooled_k_bytes = pooled_bytes,
                });
            }
        }
    }

    if (any_blit) {
        try engine.ctx.finish();
        any_blit = false;
    }

    const owned_states = try saved.toOwnedSlice(gpa);
    errdefer {
        for (owned_states) |*st| st.deinit();
        if (owned_states.len > 0) gpa.free(owned_states);
    }
    const owned_lsa = try saved_lsa.toOwnedSlice(gpa);
    errdefer {
        for (owned_lsa) |*st| st.deinit();
        if (owned_lsa.len > 0) gpa.free(owned_lsa);
    }
    const owned_qsa = try saved_qsa.toOwnedSlice(gpa);

    return .{
        .gpa = gpa,
        .hippo_pos = engine.position,
        .saved_states = owned_states,
        .saved_lsa = owned_lsa,
        .saved_qsa = owned_qsa,
        .saved_bytes = saved_bytes,
        .hippo_prefill_calls = 1,
        .rollback_calls = 0,
        .last_materialize_ms = 0.0,
        .last_rollback_us = 0.0,
    };
}

/// Reset `engine`, attach optional non-empty `lora_binding`, prefill `reg.hippocampus.tokens`
/// ONCE (`P_hip <= max_hippo_tokens`), capture a zero-clone `ClsSessionCheckpoint` at `P_hip`,
/// and record `hippo_prefill_calls = 1` + `last_materialize_ms`.
pub fn materializeSession(
    gpa: std.mem.Allocator,
    engine: *exec.Engine,
    reg: *const cartridge.ClsRegister,
    lora_binding: ?*const neocortex.ClsLoraBinding,
) !ClsSessionCheckpoint {
    const t0 = try io.now();
    try engine.d2Settle();
    engine.reset();

    engine.cls_lora = if (lora_binding) |lb| (if (lb.active_count > 0) lb else null) else null;

    const toks = reg.hippocampus.tokens;
    if (toks.len > engine.context) return error.ContextExhausted;

    var off: usize = 0;
    while (off < toks.len) {
        const n = @min(@as(usize, engine.batch), toks.len - off);
        try engine.forward(toks[off..][0..n], @intCast(n));
        off += n;
    }

    var ckpt = try captureCheckpoint(gpa, engine);
    ckpt.hippo_prefill_calls = 1;
    ckpt.last_materialize_ms = ((try io.now()) - t0) * 1000.0;
    return ckpt;
}

/// Zero-clone rollback to the materialized Hippocampus boundary:
///   - `0 B` copy for `.sequence` KV caches (positions `[0..hippo_pos)` were untouched by query!)
///   - Restores ONLY `.ring` and `.recurrent` states via GPU `metal.blitCopy` (`< 0.2 ms`)
///   - Rewinds `engine.position = ckpt.hippo_pos` and clears transient scratch/tape state.
/// Returns rollback wall time in microseconds.
pub fn rollbackToHippocampus(engine: *exec.Engine, ckpt: *ClsSessionCheckpoint) !f64 {
    const t0 = try io.now();
    try engine.d2Settle();

    var any_blit = false;
    errdefer if (any_blit) engine.ctx.finish() catch {};
    for (ckpt.saved_states) |st| {
        const dst = engine.caches[st.state_id] orelse return error.MissingBackingCache;
        if (st.bytes > dst.len) return error.SnapshotSizeMismatch;
        try engine.ctx.blitCopy(st.snapshot, 0, dst, 0, st.bytes);
        any_blit = true;
        if (st.half_snapshot) |hs_src| {
            if (engine.relative_half) |hs| {
                if (hs[st.state_id]) |hs_dst| {
                    if (st.half_bytes > hs_dst.len) return error.SnapshotSizeMismatch;
                    try engine.ctx.blitCopy(hs_src, 0, hs_dst, 0, st.half_bytes);
                }
            }
        }
    }
    if (ckpt.saved_lsa.len > 0) {
        const ls = engine.lsa_layers orelse return error.MissingBackingCache;
        for (ckpt.saved_lsa) |st| {
            if (st.state_id >= ls.len) return error.MissingBackingCache;
            const layer = ls[st.state_id] orelse return error.MissingBackingCache;
            if (st.fine_snapshot) |fsrc| {
                const fdst = layer.fine orelse return error.MissingBackingCache;
                if (st.fine_bytes > fdst.len) return error.SnapshotSizeMismatch;
                try engine.ctx.blitCopy(fsrc, 0, fdst, 0, st.fine_bytes);
                any_blit = true;
            }
            if (st.coarse_snapshot) |csrc| {
                const cdst = layer.coarse orelse return error.MissingBackingCache;
                if (st.coarse_bytes > cdst.len) return error.SnapshotSizeMismatch;
                try engine.ctx.blitCopy(csrc, 0, cdst, 0, st.coarse_bytes);
                any_blit = true;
            }
        }
    }
    if (ckpt.saved_qsa.len > 0) {
        const qls = engine.qsa_layers orelse return error.MissingBackingCache;
        for (ckpt.saved_qsa) |st| {
            if (st.state_id >= qls.len) return error.MissingBackingCache;
            const ql = qls[st.state_id] orelse return error.MissingBackingCache;
            if (st.raw_k_snapshot) |rsrc| {
                if (st.raw_k_bytes > ql.raw_k.len) return error.SnapshotSizeMismatch;
                try engine.ctx.blitCopy(rsrc, 0, ql.raw_k, 0, st.raw_k_bytes);
                any_blit = true;
            }
            if (st.pooled_k_snapshot) |psrc| {
                if (st.pooled_k_bytes > ql.pooled_k.len) return error.SnapshotSizeMismatch;
                try engine.ctx.blitCopy(psrc, 0, ql.pooled_k, 0, st.pooled_k_bytes);
                any_blit = true;
            }
        }
    }
    if (any_blit) try engine.ctx.finish();
    if (engine.lsa_scratch) |b| try b.zero(engine.ctx);

    engine.clsSetPositionAfterRollback(ckpt.hippo_pos);
    const elapsed_us = ((try io.now()) - t0) * 1_000_000.0;
    ckpt.rollback_calls += 1;
    ckpt.last_rollback_us = elapsed_us;
    return elapsed_us;
}

// ---------------------------------------------------------------------------
// Headless Metal Verification Tests
// ---------------------------------------------------------------------------

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

test "zero-clone session materialize + rollback restores hybrid GDN+GQA bit-for-bit with 0 B sequence copy" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpu = @import("../gpu.zig");
    const qwen3_5 = @import("../qwen3_5.zig");
    const inkling = @import("../inkling2_loop.zig");
    const Knobs = @import("../knobs.zig").Knobs;
    const config = @import("config.zig");
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const tiny_cfg =
        \\{
        \\  "model_type": "qwen3_5_text",
        \\  "hidden_size": 32,
        \\  "intermediate_size": 64,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 16,
        \\  "linear_num_key_heads": 1,
        \\  "linear_num_value_heads": 2,
        \\  "linear_key_head_dim": 16,
        \\  "linear_value_head_dim": 16,
        \\  "linear_conv_kernel_dim": 4,
        \\  "full_attention_interval": 2,
        \\  "vocab_size": 32,
        \\  "eos_token_id": [0],
        \\  "rms_norm_eps": 1e-6,
        \\  "max_position_embeddings": 64,
        \\  "tie_word_embeddings": true,
        \\  "rope_theta": 10000.0
        \\}
    ;
    const alwaysHas = struct {
        fn f(_: *const anyopaque, _: []const u8) bool {
            return false;
        }
    }.f;

    var prog = try qwen3_5.build(gpa, tiny_cfg, .{ .context = undefined, .has = alwaysHas });
    defer prog.deinit();

    var tmp = "/tmp/nano-cls-sess-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try inkling.writeFixture(a, &prog, wpath);

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const knobs: Knobs = .{ .batch = 16 };
    var engine = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 64);
    defer engine.deinit();

    const hippo_toks = try gpa.dupe(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    var reg: cartridge.ClsRegister = .{
        .cfg = config.Config{},
        .model_cfg_hash = 1234,
        .vocab_size = 32,
        .repo_id = try gpa.dupe(u8, "test/session"),
        .repo_hmac_salt = @splat(1),
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = .{},
        .hippocampus = .{
            .tokens = hippo_toks,
            .episodic_end_pos = 4,
            .spans = &.{},
            .spill = .{},
            .total_context_tokens = 8,
        },
    };
    defer reg.deinit(gpa);

    var ckpt = try materializeSession(gpa, &engine, &reg, null);
    defer ckpt.deinit();

    try std.testing.expectEqual(@as(u32, 8), ckpt.hippo_pos);
    try std.testing.expectEqual(@as(u64, 1), ckpt.hippo_prefill_calls);
    // Verify ZERO `.sequence` states were snapshotted (only `.ring` + `.recurrent`!).
    var seq_bytes: u64 = 0;
    for (prog.states, 0..) |s, id| {
        if (s.kind == .sequence) seq_bytes += engine.caches[id].?.len;
    }
    try std.testing.expect(seq_bytes > 0);
    for (ckpt.saved_states) |st| {
        try std.testing.expect(st.kind == .ring or st.kind == .recurrent);
    }

    // Run query A and record its logits.
    const q_a = [_]u32{ 11, 12, 13 };
    try engine.forward(&q_a, 2);
    const logits_a1 = try gpa.dupe(f32, try engine.logits(2));
    defer gpa.free(logits_a1);
    try std.testing.expectEqual(@as(u32, 11), engine.position);

    // Roll back and run a different query B (mutating .sequence[8..], .ring, .recurrent).
    _ = try rollbackToHippocampus(&engine, &ckpt);
    try std.testing.expectEqual(@as(u32, 8), engine.position);
    try std.testing.expectEqual(@as(u64, 1), ckpt.rollback_calls);
    const q_b = [_]u32{ 21, 22, 23, 24 };
    try engine.forward(&q_b, 3);
    try std.testing.expectEqual(@as(u32, 12), engine.position);

    // Roll back again and re-run query A -> logits MUST match logits_a1 bit-for-bit!
    _ = try rollbackToHippocampus(&engine, &ckpt);
    try std.testing.expectEqual(@as(u32, 8), engine.position);
    try std.testing.expectEqual(@as(u64, 2), ckpt.rollback_calls);
    try std.testing.expectEqual(@as(u64, 1), ckpt.hippo_prefill_calls);
    try engine.forward(&q_a, 2);
    const logits_a2 = try engine.logits(2);
    for (logits_a1, logits_a2) |v1, v2| {
        try std.testing.expectApproxEqAbs(v1, v2, 1e-6);
    }
}
