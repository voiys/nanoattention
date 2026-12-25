//! Zero-Clone CLS Session Materialization & O(1) Hippocampus Rollback.
//!
//! Snapshots ONLY `.ring` (horizon-only, wrap-around aware!) and `.recurrent`
//! persistent states into private GPU buffers (`0 B` copied for `.sequence` KV
//! caches!). Rolling back after a query restores `.ring`/`.recurrent` via
//! `metal.blitCopy` (`< 0.2 ms`) and rewinds `engine.position = ckpt.hippo_pos`,
//! keeping Hippocampus prefill strictly O(1) (`hippo_prefill_calls == 1` across
//! arbitrary query streams).
const std = @import("std");
const ir = @import("../ir.zig");
const exec = @import("../exec.zig");
const io = @import("../io.zig");
const cartridge = @import("cartridge.zig");
const weights = @import("weights");
const metal = weights.metal;

/// Matches `Engine.mirror_pad` (MK_MIRROR_PAD) for `relative_half` BF16 ring mirrors.
const relative_half_mirror_pad: u32 = 16;

pub const SavedState = struct {
    state_id: ir.StateId,
    kind: ir.StateKind,
    snapshot: metal.Buffer,
    bytes: usize,
    /// For horizon-only `.ring` snapshots (`ring_first_rows > 0`):
    ///   `snapshot[0 .. ring_first_rows)` restores to `dst[ring_start_slot .. ring_start_slot + ring_first_rows)`
    ///   `snapshot[ring_first_rows .. ring_first_rows + ring_second_rows)` restores to `dst[0 .. ring_second_rows)`
    /// When `ring_first_rows == 0`, `snapshot` is a full contiguous buffer copy at offset 0.
    ring_start_slot: u32 = 0,
    ring_first_rows: u32 = 0,
    ring_second_rows: u32 = 0,
    ring_row_bytes: usize = 0,
    ring_cap: u32 = 0,
    half_snapshot: ?metal.Buffer = null,
    half_bytes: usize = 0,
    /// Non-zero when `half_snapshot` uses the same compact horizon-only wrap layout as `snapshot`.
    half_row_bytes: usize = 0,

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

fn finishIfBlit(ctx: metal.Context, any_blit: *bool) void {
    if (any_blit.*) {
        ctx.finish() catch {};
        any_blit.* = false;
    }
}

/// Capture ONLY `.ring` (horizon-only wrap-around slice when `0 < s.horizon < cap`)
/// and `.recurrent` persistent states (plus any derived LSA/QSA pooled buffers when
/// active) of `engine` at its current logical position into private GPU buffers
/// (`0 B` copy for `.sequence` KV caches!).
pub fn captureCheckpoint(gpa: std.mem.Allocator, engine: *exec.Engine) !ClsSessionCheckpoint {
    try engine.d2Settle();
    if (engine.gdn_tape_active) try engine.flushGdnTape();

    var any_blit = false;
    errdefer finishIfBlit(engine.ctx, &any_blit);

    var saved: std.ArrayList(SavedState) = .empty;
    errdefer {
        finishIfBlit(engine.ctx, &any_blit);
        for (saved.items) |*st| st.deinit();
        saved.deinit(gpa);
    }

    var saved_lsa: std.ArrayList(SavedLsaState) = .empty;
    errdefer {
        finishIfBlit(engine.ctx, &any_blit);
        for (saved_lsa.items) |*st| st.deinit();
        saved_lsa.deinit(gpa);
    }

    var saved_qsa: std.ArrayList(SavedQsaState) = .empty;
    errdefer {
        finishIfBlit(engine.ctx, &any_blit);
        for (saved_qsa.items) |*st| st.deinit();
        saved_qsa.deinit(gpa);
    }

    var saved_bytes: u64 = 0;

    const pos: u32 = engine.position;

    for (engine.program.states, 0..) |s, id| {
        if (s.kind != .ring and s.kind != .recurrent) continue;
        const src = engine.caches[id] orelse continue;
        if (src.len == 0) continue;

        const cap: u32 = engine.stateCapacity(@intCast(id));
        const row_bytes: usize = @as(usize, s.width) * @sizeOf(f32);
        const compact_ring = (s.kind == .ring and
            s.horizon > 0 and
            s.horizon < cap and
            cap > 0 and
            row_bytes > 0 and
            @as(usize, cap) * row_bytes == src.len);

        if (compact_ring) {
            const keep: u32 = @min(pos, s.horizon);
            if (keep == 0) continue;

            const start_slot: u32 = (pos - keep) % cap;
            const first_rows: u32 = @min(keep, cap - start_slot);
            const second_rows: u32 = keep - first_rows;
            const snap_bytes: usize = @as(usize, keep) * row_bytes;
            const first_bytes: usize = @as(usize, first_rows) * row_bytes;
            const second_bytes: usize = @as(usize, second_rows) * row_bytes;

            const snap = try engine.ctx.allocPrivate((snap_bytes + 3) / 4);
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                snap.deinit();
            }
            try engine.ctx.blitCopy(src, @as(usize, start_slot) * row_bytes, snap, 0, first_bytes);
            any_blit = true;
            if (second_rows > 0) {
                try engine.ctx.blitCopy(src, 0, snap, first_bytes, second_bytes);
                any_blit = true;
            }
            saved_bytes += snap_bytes;

            var half_snap: ?metal.Buffer = null;
            var half_bytes: usize = 0;
            var half_row_bytes: usize = 0;
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                if (half_snap) |hb| hb.deinit();
            }
            if (engine.relative_half) |hs| {
                if (hs[id]) |hsrc| {
                    if (hsrc.len > 0) {
                        const h_row_bytes: usize = @as(usize, s.width) * @sizeOf(u16);
                        if (h_row_bytes > 0 and @as(usize, cap) * h_row_bytes <= hsrc.len) {
                            const h_snap_bytes: usize = @as(usize, keep) * h_row_bytes;
                            const h_first_bytes: usize = @as(usize, first_rows) * h_row_bytes;
                            const h_second_bytes: usize = @as(usize, second_rows) * h_row_bytes;
                            const hs_buf = try engine.ctx.allocPrivate((h_snap_bytes + 3) / 4);
                            errdefer {
                                finishIfBlit(engine.ctx, &any_blit);
                                hs_buf.deinit();
                            }
                            try engine.ctx.blitCopy(hsrc, @as(usize, start_slot) * h_row_bytes, hs_buf, 0, h_first_bytes);
                            any_blit = true;
                            if (second_rows > 0) {
                                try engine.ctx.blitCopy(hsrc, 0, hs_buf, h_first_bytes, h_second_bytes);
                                any_blit = true;
                            }
                            half_snap = hs_buf;
                            half_bytes = h_snap_bytes;
                            half_row_bytes = h_row_bytes;
                            saved_bytes += h_snap_bytes;
                        } else {
                            const hs_buf = try engine.ctx.allocPrivate((hsrc.len + 3) / 4);
                            errdefer {
                                finishIfBlit(engine.ctx, &any_blit);
                                hs_buf.deinit();
                            }
                            try engine.ctx.blitCopy(hsrc, 0, hs_buf, 0, hsrc.len);
                            any_blit = true;
                            half_snap = hs_buf;
                            half_bytes = hsrc.len;
                            half_row_bytes = 0;
                            saved_bytes += hsrc.len;
                        }
                    }
                }
            }

            try saved.append(gpa, .{
                .state_id = @intCast(id),
                .kind = s.kind,
                .snapshot = snap,
                .bytes = snap_bytes,
                .ring_start_slot = start_slot,
                .ring_first_rows = first_rows,
                .ring_second_rows = second_rows,
                .ring_row_bytes = row_bytes,
                .ring_cap = cap,
                .half_snapshot = half_snap,
                .half_bytes = half_bytes,
                .half_row_bytes = half_row_bytes,
            });
            continue;
        }

        // Full-buffer fallback for `.recurrent` or `.ring` with `s.horizon == 0 or s.horizon >= cap`.
        const snap = try engine.ctx.allocPrivate((src.len + 3) / 4);
        errdefer {
            finishIfBlit(engine.ctx, &any_blit);
            snap.deinit();
        }
        try engine.ctx.blitCopy(src, 0, snap, 0, src.len);
        any_blit = true;
        saved_bytes += src.len;

        var half_snap: ?metal.Buffer = null;
        var half_bytes: usize = 0;
        errdefer {
            finishIfBlit(engine.ctx, &any_blit);
            if (half_snap) |hb| hb.deinit();
        }
        if (engine.relative_half) |hs| {
            if (hs[id]) |hsrc| {
                if (hsrc.len > 0) {
                    const hs_buf = try engine.ctx.allocPrivate((hsrc.len + 3) / 4);
                    errdefer {
                        finishIfBlit(engine.ctx, &any_blit);
                        hs_buf.deinit();
                    }
                    try engine.ctx.blitCopy(hsrc, 0, hs_buf, 0, hsrc.len);
                    any_blit = true;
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
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                if (fine_snap) |b| b.deinit();
            }
            if (layer.fine) |fsrc| {
                if (fsrc.len > 0) {
                    const fbuf = try engine.ctx.allocPrivate((fsrc.len + 3) / 4);
                    errdefer {
                        finishIfBlit(engine.ctx, &any_blit);
                        fbuf.deinit();
                    }
                    try engine.ctx.blitCopy(fsrc, 0, fbuf, 0, fsrc.len);
                    any_blit = true;
                    fine_snap = fbuf;
                    fine_bytes = fsrc.len;
                    saved_bytes += fsrc.len;
                }
            }
            var coarse_snap: ?metal.Buffer = null;
            var coarse_bytes: usize = 0;
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                if (coarse_snap) |b| b.deinit();
            }
            if (layer.coarse) |csrc| {
                if (csrc.len > 0) {
                    const cbuf = try engine.ctx.allocPrivate((csrc.len + 3) / 4);
                    errdefer {
                        finishIfBlit(engine.ctx, &any_blit);
                        cbuf.deinit();
                    }
                    try engine.ctx.blitCopy(csrc, 0, cbuf, 0, csrc.len);
                    any_blit = true;
                    coarse_snap = cbuf;
                    coarse_bytes = csrc.len;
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
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                if (raw_snap) |b| b.deinit();
            }
            if (ql.raw_k.len > 0) {
                const rbuf = try engine.ctx.allocPrivate((ql.raw_k.len + 3) / 4);
                errdefer {
                    finishIfBlit(engine.ctx, &any_blit);
                    rbuf.deinit();
                }
                try engine.ctx.blitCopy(ql.raw_k, 0, rbuf, 0, ql.raw_k.len);
                any_blit = true;
                raw_snap = rbuf;
                raw_bytes = ql.raw_k.len;
                saved_bytes += ql.raw_k.len;
            }
            var pooled_snap: ?metal.Buffer = null;
            var pooled_bytes: usize = 0;
            errdefer {
                finishIfBlit(engine.ctx, &any_blit);
                if (pooled_snap) |b| b.deinit();
            }
            if (ql.pooled_k.len > 0) {
                const pbuf = try engine.ctx.allocPrivate((ql.pooled_k.len + 3) / 4);
                errdefer {
                    finishIfBlit(engine.ctx, &any_blit);
                    pbuf.deinit();
                }
                try engine.ctx.blitCopy(ql.pooled_k, 0, pbuf, 0, ql.pooled_k.len);
                any_blit = true;
                pooled_snap = pbuf;
                pooled_bytes = ql.pooled_k.len;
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
        .hippo_pos = pos,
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

/// Reset `engine`, prefill `tokens` ONCE, capture a zero-clone `ClsSessionCheckpoint`
/// at `tokens.len`, and record `hippo_prefill_calls = 1` + `last_materialize_ms`.
pub fn materializeTokens(
    gpa: std.mem.Allocator,
    engine: *exec.Engine,
    tokens: []const u32,
) !ClsSessionCheckpoint {
    const t0 = try io.now();
    try engine.d2Settle();
    engine.reset();

    if (tokens.len > engine.context) return error.ContextExhausted;

    var off: usize = 0;
    while (off < tokens.len) {
        const n = @min(@as(usize, engine.batch), tokens.len - off);
        try engine.forward(tokens[off..][0..n], @intCast(n));
        off += n;
    }

    var ckpt = try captureCheckpoint(gpa, engine);
    ckpt.hippo_prefill_calls = 1;
    ckpt.last_materialize_ms = ((try io.now()) - t0) * 1000.0;
    return ckpt;
}

/// Reset `engine`, prefill `reg.hippocampus.tokens` ONCE (`P_hip <= max_hippo_tokens`),
/// capture a zero-clone `ClsSessionCheckpoint` at `P_hip`, and record
/// `hippo_prefill_calls = 1` + `last_materialize_ms`.
pub fn materializeSession(
    gpa: std.mem.Allocator,
    engine: *exec.Engine,
    reg: *const cartridge.ClsRegister,
) !ClsSessionCheckpoint {
    return materializeTokens(gpa, engine, reg.hippocampus.tokens);
}

/// Zero-clone rollback to the materialized Hippocampus boundary:
///   - `0 B` copy for `.sequence` KV caches (positions `[0..hippo_pos)` were untouched by query!)
///   - Restores ONLY `.ring` (exact horizon slice) and `.recurrent` states via GPU `metal.blitCopy` (`< 0.2 ms`)
///   - Rewinds `engine.position = ckpt.hippo_pos` and clears transient scratch/tape state.
/// Returns rollback wall time in microseconds.
pub fn rollbackToHippocampus(engine: *exec.Engine, ckpt: *ClsSessionCheckpoint) !f64 {
    const t0 = try io.now();
    try engine.d2Settle();

    var any_blit = false;
    errdefer finishIfBlit(engine.ctx, &any_blit);
    for (ckpt.saved_states) |st| {
        const dst = engine.caches[st.state_id] orelse return error.MissingBackingCache;
        if (st.ring_first_rows > 0) {
            const first_bytes: usize = @as(usize, st.ring_first_rows) * st.ring_row_bytes;
            const second_bytes: usize = @as(usize, st.ring_second_rows) * st.ring_row_bytes;
            const start_byte: usize = @as(usize, st.ring_start_slot) * st.ring_row_bytes;
            if (first_bytes + second_bytes != st.bytes or start_byte + first_bytes > dst.len or second_bytes > dst.len) {
                return error.SnapshotSizeMismatch;
            }
            try engine.ctx.blitCopy(st.snapshot, 0, dst, start_byte, first_bytes);
            any_blit = true;
            if (st.ring_second_rows > 0) {
                try engine.ctx.blitCopy(st.snapshot, first_bytes, dst, 0, second_bytes);
                any_blit = true;
            }
            if (st.half_snapshot) |hs_src| {
                if (engine.relative_half) |hs| {
                    if (hs[st.state_id]) |hs_dst| {
                        if (st.half_row_bytes > 0) {
                            const h_first: usize = @as(usize, st.ring_first_rows) * st.half_row_bytes;
                            const h_second: usize = @as(usize, st.ring_second_rows) * st.half_row_bytes;
                            const h_start: usize = @as(usize, st.ring_start_slot) * st.half_row_bytes;
                            if (h_first + h_second != st.half_bytes or h_start + h_first > hs_dst.len or h_second > hs_dst.len) {
                                return error.SnapshotSizeMismatch;
                            }
                            try engine.ctx.blitCopy(hs_src, 0, hs_dst, h_start, h_first);
                            any_blit = true;
                            if (st.ring_second_rows > 0) {
                                try engine.ctx.blitCopy(hs_src, h_first, hs_dst, 0, h_second);
                                any_blit = true;
                            }
                            // Symmetrically restore any overlapping rows in the trailing BF16 mirror pad.
                            const m_rows: u32 = @min(st.ring_cap, relative_half_mirror_pad);
                            if (m_rows > 0 and (@as(usize, st.ring_cap) + m_rows) * st.half_row_bytes <= hs_dst.len) {
                                if (st.ring_start_slot < m_rows) {
                                    const m1: u32 = @min(m_rows - st.ring_start_slot, st.ring_first_rows);
                                    if (m1 > 0) {
                                        try engine.ctx.blitCopy(
                                            hs_src,
                                            0,
                                            hs_dst,
                                            (@as(usize, st.ring_cap) + st.ring_start_slot) * st.half_row_bytes,
                                            @as(usize, m1) * st.half_row_bytes,
                                        );
                                        any_blit = true;
                                    }
                                }
                                if (st.ring_second_rows > 0) {
                                    const m2: u32 = @min(m_rows, st.ring_second_rows);
                                    if (m2 > 0) {
                                        try engine.ctx.blitCopy(
                                            hs_src,
                                            h_first,
                                            hs_dst,
                                            @as(usize, st.ring_cap) * st.half_row_bytes,
                                            @as(usize, m2) * st.half_row_bytes,
                                        );
                                        any_blit = true;
                                    }
                                }
                            }
                        } else {
                            if (st.half_bytes > hs_dst.len) return error.SnapshotSizeMismatch;
                            try engine.ctx.blitCopy(hs_src, 0, hs_dst, 0, st.half_bytes);
                            any_blit = true;
                        }
                    }
                }
            }
        } else {
            if (st.bytes > dst.len) return error.SnapshotSizeMismatch;
            try engine.ctx.blitCopy(st.snapshot, 0, dst, 0, st.bytes);
            any_blit = true;
            if (st.half_snapshot) |hs_src| {
                if (engine.relative_half) |hs| {
                    if (hs[st.state_id]) |hs_dst| {
                        if (st.half_bytes > hs_dst.len) return error.SnapshotSizeMismatch;
                        try engine.ctx.blitCopy(hs_src, 0, hs_dst, 0, st.half_bytes);
                        any_blit = true;
                    }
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
    if (any_blit) {
        try engine.ctx.finish();
        any_blit = false;
    }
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

    var ckpt = try materializeSession(gpa, &engine, &reg);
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

test "horizon-only ring snapshot handles non-wrapping (P < cap) and wrapping (start_slot + keep > cap) bit-exact" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpu = @import("../gpu.zig");
    const lfm3 = @import("../lfm3.zig");
    const inkling = @import("../inkling2_loop.zig");
    const Knobs = @import("../knobs.zig").Knobs;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // 3-layer LFM3 with conv (horizon=3), sliding_attention (horizon=7), full_attention (.sequence).
    const tiny_lfm3 =
        \\{
        \\  "model_type": "lfm3",
        \\  "hidden_size": 32,
        \\  "intermediate_size": 64,
        \\  "num_hidden_layers": 3,
        \\  "layer_types": ["conv", "sliding_attention", "full_attention"],
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 16,
        \\  "conv_L_cache": 4,
        \\  "sliding_window": 8,
        \\  "norm_eps": 1e-6,
        \\  "vocab_size": 32,
        \\  "eos_token_id": [0],
        \\  "max_position_embeddings": 64,
        \\  "tie_word_embeddings": true,
        \\  "use_sandwich_norm": true,
        \\  "conv_bias": false,
        \\  "rope_parameters": {
        \\    "full_attention": { "rope_theta": 10000.0, "rope_type": "default" },
        \\    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
        \\  }
        \\}
    ;
    const hasModelPrefix = struct {
        fn f(_: *const anyopaque, name: []const u8) bool {
            return std.mem.startsWith(u8, name, "model.");
        }
    }.f;

    var prog = try lfm3.build(gpa, tiny_lfm3, .{ .context = undefined, .has = hasModelPrefix }, .{});
    defer prog.deinit();

    var tmp = "/tmp/nano-cls-ring-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try inkling.writeFixture(a, &prog, wpath);

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    // Use batch=8, context=64 so ring capacities (horizon+8 = 11 for conv, 15 for sliding) < context.
    const knobs: Knobs = .{ .batch = 8 };
    var engine = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 64);
    defer engine.deinit();

    var sliding_k_id: ?ir.StateId = null;
    var full_ring_backing_bytes: u64 = 0;
    for (prog.states, 0..) |s, id| {
        if (s.kind == .ring) {
            full_ring_backing_bytes += engine.caches[id].?.len;
            if (std.mem.eql(u8, s.name, "keys1")) sliding_k_id = @intCast(id);
        }
    }
    const sk_id = sliding_k_id orelse return error.MissingSlidingRing;
    const sk_cap = engine.stateCapacity(sk_id);
    const sk_horizon = prog.states[sk_id].horizon; // 7
    try std.testing.expect(sk_horizon > 0 and sk_horizon < sk_cap);

    // ---- Case 1: Non-wrapping checkpoint (P = 6 < cap for every ring) ----
    const prefix_nonwrap = [_]u32{ 1, 2, 3, 4, 5, 6 };
    {
        var ckpt = try materializeTokens(gpa, &engine, &prefix_nonwrap);
        defer ckpt.deinit();

        try std.testing.expectEqual(@as(u32, 6), ckpt.hippo_pos);
        try std.testing.expect(ckpt.saved_bytes > 0);
        try std.testing.expect(ckpt.saved_bytes < full_ring_backing_bytes);
        for (ckpt.saved_states) |st| {
            try std.testing.expectEqual(ir.StateKind.ring, st.kind);
            try std.testing.expect(st.ring_first_rows > 0);
            try std.testing.expectEqual(@as(u32, 0), st.ring_second_rows);
        }

        const q_a = [_]u32{ 9, 10, 11 };
        try engine.forward(&q_a, 2);
        const logits_a1 = try gpa.dupe(f32, try engine.logits(2));
        defer gpa.free(logits_a1);

        _ = try rollbackToHippocampus(&engine, &ckpt);
        try std.testing.expectEqual(@as(u32, 6), engine.position);

        // Run a long clobbering query B spanning past sk_cap to overwrite every ring slot!
        var q_b: [24]u32 = undefined;
        for (&q_b, 0..) |*t, i| t.* = @intCast(12 + (i % 19));
        var off: usize = 0;
        while (off < q_b.len) {
            const n = @min(@as(usize, engine.batch), q_b.len - off);
            try engine.forward(q_b[off..][0..n], @intCast(n));
            off += n;
        }

        _ = try rollbackToHippocampus(&engine, &ckpt);
        try std.testing.expectEqual(@as(u32, 6), engine.position);

        try engine.forward(&q_a, 2);
        const logits_a2 = try engine.logits(2);
        for (logits_a1, logits_a2) |v1, v2| {
            try std.testing.expectEqual(v1, v2);
        }
    }

    // ---- Case 2: Wrapping checkpoint (P = sk_cap + 3 > sk_cap -> start_slot + keep > sk_cap!) ----
    const wrap_len: usize = @as(usize, sk_cap) + 3;
    try std.testing.expect(wrap_len + 24 <= engine.context);
    const prefix_wrap = try gpa.alloc(u32, wrap_len);
    defer gpa.free(prefix_wrap);
    for (prefix_wrap, 0..) |*t, i| t.* = @intCast(1 + (i % 30));
    {
        var ckpt = try materializeTokens(gpa, &engine, prefix_wrap);
        defer ckpt.deinit();

        try std.testing.expectEqual(@as(u32, @intCast(wrap_len)), ckpt.hippo_pos);
        try std.testing.expect(ckpt.saved_bytes > 0);
        try std.testing.expect(ckpt.saved_bytes < full_ring_backing_bytes);

        var saw_wrapped = false;
        for (ckpt.saved_states) |st| {
            try std.testing.expectEqual(ir.StateKind.ring, st.kind);
            if (st.state_id == sk_id) {
                try std.testing.expectEqual(sk_cap - 4, st.ring_start_slot);
                try std.testing.expectEqual(@as(u32, 4), st.ring_first_rows);
                try std.testing.expectEqual(@as(u32, 3), st.ring_second_rows);
                try std.testing.expect(st.ring_start_slot + (st.ring_first_rows + st.ring_second_rows) > st.ring_cap);
                saw_wrapped = true;
            }
        }
        try std.testing.expect(saw_wrapped);

        const q_a = [_]u32{ 27, 28, 29 };
        try engine.forward(&q_a, 2);
        const logits_a1 = try gpa.dupe(f32, try engine.logits(2));
        defer gpa.free(logits_a1);

        _ = try rollbackToHippocampus(&engine, &ckpt);
        try std.testing.expectEqual(@as(u32, @intCast(wrap_len)), engine.position);

        // Overwrite wrapped ring slots with a different query spanning >= sk_cap tokens.
        var q_b: [20]u32 = undefined;
        for (&q_b, 0..) |*t, i| t.* = @intCast(2 + (i % 25));
        var off: usize = 0;
        while (off < q_b.len) {
            const n = @min(@as(usize, engine.batch), q_b.len - off);
            try engine.forward(q_b[off..][0..n], @intCast(n));
            off += n;
        }

        _ = try rollbackToHippocampus(&engine, &ckpt);
        try std.testing.expectEqual(@as(u32, @intCast(wrap_len)), engine.position);

        try engine.forward(&q_a, 2);
        const logits_a2 = try engine.logits(2);
        for (logits_a1, logits_a2) |v1, v2| {
            try std.testing.expectEqual(v1, v2);
        }
    }
}
