//! Stage 3: Bounded O(1) Hippocampus Episodic Store (`PackedHippocampus`).
//!
//! Packs chronologically ordered non-overlapping high-salience episodic spans plus a
//! bounded recency tail strictly within `cfg.effectiveHippoCap()` and
//! `plan.hippBudgetBytes(cfg.budget_bytes)`, retaining full per-span metadata
//! (`RetainedSpanMeta` with BLAKE2b-128 content digests) so incremental `update_diff()`
//! never loses span boundaries, scores, or canonical lexical symbols.
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router = @import("router.zig");
const spill_mod = @import("spill.zig");

const Blake2b128 = std.crypto.hash.blake2.Blake2b128;

/// Fixed overhead in bytes for `PackedHippocampus.exactBytes()`:
/// 4 bytes (`episodic_end_pos` / `valid_len`) + 192 bytes (SpillBoundary footprint).
pub const fixed_overhead_bytes: u32 = 196;

pub const RetainedSpanMeta = struct {
    orig_tok_start: u32,
    orig_tok_end: u32,
    packed_start: u32,
    packed_end: u32,
    score: f32,
    excess_bits: f32,
    kind: router.SpanKind,
    is_critical: bool,
    symbol_count: u8,
    symbols: [2][64]u8,
    symbol_lens: [2]u8,
    digest: [16]u8,
    generation: u32,

    pub fn symbolSlice(self: *const RetainedSpanMeta, idx: usize) []const u8 {
        const count: usize = @min(@as(usize, self.symbol_count), 2);
        if (idx >= count) return &.{};
        const len: usize = @min(@as(usize, self.symbol_lens[idx]), 64);
        return self.symbols[idx][0..len];
    }
};

pub const PackedHippocampus = struct {
    tokens: []u32,
    episodic_end_pos: u32,
    spans: []RetainedSpanMeta,
    spill: spill_mod.SpillBoundary,
    total_context_tokens: u32,

    /// Exact cold-register byte footprint (`tokens.len * 4 + 4 + 192`),
    /// strictly `<= plan.hippBudgetBytes(cfg.budget_bytes)`.
    pub fn exactBytes(self: *const PackedHippocampus) u64 {
        return @as(u64, self.tokens.len) * 4 + 4 + 192;
    }

    pub fn deinit(self: *PackedHippocampus, a: std.mem.Allocator) void {
        if (self.tokens.len > 0) a.free(self.tokens);
        if (self.spans.len > 0) a.free(self.spans);
        self.tokens = &.{};
        self.spans = &.{};
    }

    pub fn clone(self: *const PackedHippocampus, a: std.mem.Allocator) !PackedHippocampus {
        const tok_copy: []u32 = if (self.tokens.len > 0) try a.dupe(u32, self.tokens) else &.{};
        errdefer if (tok_copy.len > 0) a.free(tok_copy);
        const span_copy: []RetainedSpanMeta = if (self.spans.len > 0) try a.dupe(RetainedSpanMeta, self.spans) else &.{};
        return .{
            .tokens = tok_copy,
            .episodic_end_pos = self.episodic_end_pos,
            .spans = span_copy,
            .spill = self.spill,
            .total_context_tokens = self.total_context_tokens,
        };
    }
};

/// Compute deterministic endian-independent BLAKE2b-128 content digest of a token slice.
pub fn computeTokensDigest(toks: []const u32) [16]u8 {
    var h = Blake2b128.init(.{});
    var le_buf: [4]u8 = undefined;
    for (toks) |t| {
        std.mem.writeInt(u32, &le_buf, t, .little);
        h.update(&le_buf);
    }
    var out: [16]u8 = undefined;
    h.final(&out);
    return out;
}

/// Accessor for `CandidateSpan` start token offset.
pub fn candidateStart(span: *const router.CandidateSpan) u32 {
    return span.tok_start;
}

/// Accessor for `CandidateSpan` end token offset.
pub fn candidateEnd(span: *const router.CandidateSpan) u32 {
    return span.tok_end;
}

/// Per-token Regime-3 noise predicate on `Stage1Output`.
pub fn stage1TokenIsNoise(stage1: *const router.Stage1Output, idx: usize) bool {
    return idx < stage1.is_noise.len and stage1.is_noise[idx];
}

/// Stage-1 Regime-3 noise shed ratio in `[0.0, 1.0]`.
pub fn stage1NoiseRatio(stage1: *const router.Stage1Output, total_tokens: usize) f32 {
    _ = total_tokens;
    return stage1.noise_shed_ratio;
}

/// Tightened irreducibility / information-density filter so boilerplate prose never trips SPILL:
/// - `secret_assignment | auth_guard | document_id | constraint_clause`: always true
/// - `branch_predicate | return_literal`: true iff `is_critical`
/// - `intrinsic_surprisal`: true iff `excess_bits >= 48.0` and `excess_bits / len >= 2.5`
/// - `intrinsic_violation`: true iff `violation_ratio >= 12.0` and `peak_surprisal >= 6.0`
/// - `intrinsic_fork`: true iff `fork_peak >= 0.65` and `n_forks >= 2`
/// - all other kinds: false
pub fn isIrreducible(span: *const router.CandidateSpan) bool {
    const s = candidateStart(span);
    const e = candidateEnd(span);
    const len: u32 = if (e > s) (e - s) else 1;
    return switch (span.kind) {
        .secret_assignment, .auth_guard, .document_id, .constraint_clause => true,
        .branch_predicate, .return_literal => span.is_critical,
        .intrinsic_surprisal => blk: {
            if (!std.math.isFinite(span.excess_bits)) break :blk false;
            const density = span.excess_bits / @as(f32, @floatFromInt(len));
            break :blk span.excess_bits >= 48.0 and density >= 2.5;
        },
        .intrinsic_violation => std.math.isFinite(span.violation_ratio) and
            std.math.isFinite(span.peak_surprisal) and
            span.violation_ratio >= 12.0 and
            span.peak_surprisal >= 6.0,
        .intrinsic_fork => std.math.isFinite(span.fork_peak) and
            span.fork_peak >= 0.65 and
            span.n_forks >= 2,
        else => false,
    };
}

/// Equivalent irreducibility check for an already-packed `RetainedSpanMeta` (used by `diff.zig`).
pub fn isIrreducibleMeta(meta: *const RetainedSpanMeta) bool {
    const len: u32 = if (meta.packed_end > meta.packed_start)
        (meta.packed_end - meta.packed_start)
    else if (meta.orig_tok_end > meta.orig_tok_start)
        (meta.orig_tok_end - meta.orig_tok_start)
    else
        1;
    return switch (meta.kind) {
        .secret_assignment, .auth_guard, .document_id, .constraint_clause => true,
        .branch_predicate, .return_literal => meta.is_critical,
        .intrinsic_surprisal => std.math.isFinite(meta.excess_bits) and
            meta.excess_bits >= 48.0 and
            (meta.excess_bits / @as(f32, @floatFromInt(len))) >= 2.5,
        .intrinsic_violation, .intrinsic_fork => meta.is_critical,
        else => false,
    };
}

const RankedCandidate = struct {
    cand_idx: usize,
    is_critical: bool,
    score: f32,
    start: u32,
};

fn rankCandidateDesc(_: void, a: RankedCandidate, b: RankedCandidate) bool {
    if (a.is_critical != b.is_critical) return a.is_critical;
    const sa = if (std.math.isFinite(a.score)) a.score else -std.math.inf(f32);
    const sb = if (std.math.isFinite(b.score)) b.score else -std.math.inf(f32);
    if (sa != sb) return sa > sb;
    if (a.start != b.start) return a.start < b.start;
    return a.cand_idx < b.cand_idx;
}

const SelectedSpan = struct {
    start: u32,
    end: u32,
    cand_idx: usize,
};

fn sortSelectedChrono(_: void, a: SelectedSpan, b: SelectedSpan) bool {
    if (a.start != b.start) return a.start < b.start;
    return a.end < b.end;
}

/// Pack Stage-1 candidates + recency tail into a strictly bounded O(1) `PackedHippocampus`.
pub fn pack(
    a: std.mem.Allocator,
    cfg: config.Config,
    token_ids: []const u32,
    stage1: *const router.Stage1Output,
    generation: u32,
) !PackedHippocampus {
    const plan_cap_u32 = plan.maxHippoTokenCap(cfg.budget_bytes, 4, fixed_overhead_bytes);
    const cfg_cap_u32: u32 = @intCast(cfg.effectiveHippoCap());
    const token_cap_u32: u32 = @min(cfg_cap_u32, plan_cap_u32);
    const cap: usize = @intCast(token_cap_u32);

    var spill: spill_mod.SpillBoundary = .{};
    spill.setNoiseShedRatio(stage1NoiseRatio(stage1, token_ids.len));

    const total_u32: u32 = @intCast(token_ids.len);

    // Empty context or 100% Regime-3 shed noise -> 0 retained tokens, 0 evicted symbols.
    if (token_ids.len == 0 or stage1.non_noise_tokens == 0) {
        return .{
            .tokens = &.{},
            .episodic_end_pos = 0,
            .spans = &.{},
            .spill = spill,
            .total_context_tokens = total_u32,
        };
    }

    // Zero token capacity: every candidate is evicted.
    if (cap == 0) {
        for (stage1.candidates) |*cand| {
            spill.recordEviction(cand, isIrreducible(cand));
        }
        return .{
            .tokens = &.{},
            .episodic_end_pos = 0,
            .spans = &.{},
            .spill = spill,
            .total_context_tokens = total_u32,
        };
    }

    // 1. Reserve recency_tail (<= cfg.recency_tail_tokens non-noise trailing tokens).
    const max_tail_for_cap: usize = if (stage1.candidates.len > 0 and cap >= 4)
        @max(@as(usize, 1), cap / 3)
    else
        cap;
    const tail_budget: usize = if (cfg.recency_tail_tokens == 0)
        0
    else if (@as(usize, cfg.recency_tail_tokens) <= cap / 2)
        @as(usize, cfg.recency_tail_tokens)
    else
        @min(@as(usize, cfg.recency_tail_tokens), max_tail_for_cap);

    var tail_indices: std.ArrayList(u32) = .empty;
    defer tail_indices.deinit(a);
    if (tail_budget > 0) {
        try tail_indices.ensureTotalCapacity(a, @min(tail_budget, token_ids.len));
        var i: usize = token_ids.len;
        while (i > 0 and tail_indices.items.len < tail_budget) {
            i -= 1;
            if (!stage1TokenIsNoise(stage1, i)) {
                tail_indices.appendAssumeCapacity(@intCast(i));
            }
        }
        std.mem.reverse(u32, tail_indices.items);
    }

    const tail_len: usize = tail_indices.items.len;
    const tail_start: u32 = if (tail_len > 0) tail_indices.items[0] else total_u32;
    var remaining_episodic: usize = cap - tail_len;

    // 2. Rank candidates in [0..tail_start) by (is_critical, score) descending.
    var ranked: std.ArrayList(RankedCandidate) = .empty;
    defer ranked.deinit(a);
    try ranked.ensureTotalCapacity(a, stage1.candidates.len);

    for (stage1.candidates, 0..) |*cand, idx| {
        const raw_s = @min(candidateStart(cand), total_u32);
        const raw_e = @min(candidateEnd(cand), total_u32);
        if (raw_e <= raw_s) continue;
        // Spans starting at or after tail_start are already covered by recency_tail.
        if (raw_s >= tail_start) continue;
        ranked.appendAssumeCapacity(.{
            .cand_idx = idx,
            .is_critical = cand.is_critical,
            .score = cand.score,
            .start = raw_s,
        });
    }
    std.mem.sort(RankedCandidate, ranked.items, {}, rankCandidateDesc);

    // 3. Greedily select non-overlapping spans up to max_episodic_spans and remaining episodic budget.
    const max_spans: usize = @min(@as(usize, cfg.max_episodic_spans), @as(usize, plan.max_episodic_spans));
    var selected: std.ArrayList(SelectedSpan) = .empty;
    defer selected.deinit(a);
    try selected.ensureTotalCapacity(a, @min(max_spans, ranked.items.len));

    for (ranked.items) |rk| {
        const cand = &stage1.candidates[rk.cand_idx];
        var t0: u32 = @min(candidateStart(cand), tail_start);
        var t1: u32 = @min(candidateEnd(cand), tail_start);

        // Trim leading/trailing Regime-3 noise tokens cleanly.
        while (t0 < t1 and stage1TokenIsNoise(stage1, t0)) : (t0 += 1) {}
        while (t1 > t0 and stage1TokenIsNoise(stage1, t1 - 1)) : (t1 -= 1) {}
        if (t1 <= t0) continue;

        // Resolve overlap against already-selected higher-ranked spans.
        var split_overlap = false;
        var changed = true;
        while (changed and t0 < t1) {
            changed = false;
            for (selected.items) |sel| {
                if (sel.end <= t0 or sel.start >= t1) continue;
                if (sel.start <= t0 and sel.end >= t1) {
                    // Fully covered by an already-retained higher-priority span.
                    t0 = t1;
                    break;
                } else if (sel.start <= t0 and sel.end < t1) {
                    t0 = sel.end;
                    changed = true;
                } else if (sel.start > t0 and sel.end >= t1) {
                    t1 = sel.start;
                    changed = true;
                } else {
                    // An already-selected span sits strictly inside (t0, t1).
                    split_overlap = true;
                    break;
                }
            }
            if (split_overlap) break;
        }

        if (split_overlap) {
            spill.recordEviction(cand, isIrreducible(cand));
            continue;
        }
        if (t0 >= t1) {
            // Covered by already-selected higher-priority spans -> retained, not evicted.
            continue;
        }

        const span_len: usize = @intCast(t1 - t0);
        if (selected.items.len < max_spans and span_len <= remaining_episodic) {
            selected.appendAssumeCapacity(.{
                .start = t0,
                .end = t1,
                .cand_idx = rk.cand_idx,
            });
            remaining_episodic -= span_len;
        } else {
            spill.recordEviction(cand, isIrreducible(cand));
        }
    }

    // 4. Sort selected spans chronologically and assert Lean-certified span geometry invariant!
    std.mem.sort(SelectedSpan, selected.items, {}, sortSelectedChrono);

    var starts_buf: [plan.max_episodic_spans]u32 = undefined;
    var ends_buf: [plan.max_episodic_spans]u32 = undefined;
    var episodic_tok_total: usize = 0;
    for (selected.items, 0..) |sel, idx| {
        starts_buf[idx] = sel.start;
        ends_buf[idx] = sel.end;
        episodic_tok_total += @as(usize, sel.end - sel.start);
    }

    std.debug.assert(plan.spanGeometryValid(
        starts_buf[0..selected.items.len],
        ends_buf[0..selected.items.len],
        tail_start,
        total_u32,
        0,
        @intCast(tail_len),
        token_cap_u32,
    ));

    // 5. Pack tokens `[episodic spans..., recency tail...]` and populate `RetainedSpanMeta`.
    const total_packed: usize = episodic_tok_total + tail_len;
    const out_tokens: []u32 = if (total_packed > 0) try a.alloc(u32, total_packed) else &.{};
    errdefer if (out_tokens.len > 0) a.free(out_tokens);

    const out_spans: []RetainedSpanMeta = if (selected.items.len > 0)
        try a.alloc(RetainedSpanMeta, selected.items.len)
    else
        &.{};
    errdefer if (out_spans.len > 0) a.free(out_spans);

    var cursor: u32 = 0;
    for (selected.items, 0..) |sel, idx| {
        const cand = &stage1.candidates[sel.cand_idx];
        const span_len: u32 = sel.end - sel.start;
        const packed_start = cursor;
        const packed_end = cursor + span_len;
        @memcpy(out_tokens[packed_start..packed_end], token_ids[sel.start..sel.end]);

        var syms: [2][64]u8 = .{ @splat(0), @splat(0) };
        var sym_lens: [2]u8 = .{ 0, 0 };
        const sym_count: u8 = @min(cand.symbol_count, 2);
        for (0..sym_count) |si| {
            const copy_len: usize = @min(@as(usize, cand.symbol_lens[si]), @min(cand.symbols[si].len, 64));
            @memcpy(syms[si][0..copy_len], cand.symbols[si][0..copy_len]);
            sym_lens[si] = @intCast(copy_len);
        }

        out_spans[idx] = .{
            .orig_tok_start = sel.start,
            .orig_tok_end = sel.end,
            .packed_start = packed_start,
            .packed_end = packed_end,
            .score = cand.score,
            .excess_bits = cand.excess_bits,
            .kind = cand.kind,
            .is_critical = cand.is_critical,
            .symbol_count = sym_count,
            .symbols = syms,
            .symbol_lens = sym_lens,
            .digest = computeTokensDigest(out_tokens[packed_start..packed_end]),
            .generation = generation,
        };
        cursor = packed_end;
    }

    const episodic_end_pos = cursor;
    for (tail_indices.items) |ti| {
        out_tokens[cursor] = token_ids[ti];
        cursor += 1;
    }
    std.debug.assert(cursor == total_packed);

    const packed_hippo: PackedHippocampus = .{
        .tokens = out_tokens,
        .episodic_end_pos = episodic_end_pos,
        .spans = out_spans,
        .spill = spill,
        .total_context_tokens = total_u32,
    };
    std.debug.assert(packed_hippo.exactBytes() <= plan.hippBudgetBytes(cfg.budget_bytes));
    return packed_hippo;
}

fn testCandidate(
    start: u32,
    end: u32,
    score: f32,
    excess_bits: f32,
    kind: router.SpanKind,
    is_critical: bool,
    sym: []const u8,
) router.CandidateSpan {
    var c: router.CandidateSpan = .{
        .tok_start = start,
        .tok_end = end,
        .byte_start = start * 4,
        .byte_end = end * 4,
        .score = score,
        .excess_bits = excess_bits,
        .peak_surprisal = 0.0,
        .fork_peak = 0.0,
        .n_forks = 0,
        .violation_ratio = 0.0,
        .kind = kind,
        .is_critical = is_critical,
        .symbol_count = 0,
        .symbols = .{ @splat(0), @splat(0) },
        .symbol_lens = .{ 0, 0 },
    };
    if (sym.len > 0) {
        const take = @min(sym.len, c.symbols[0].len);
        @memcpy(c.symbols[0][0..take], sym[0..take]);
        c.symbol_lens[0] = @intCast(take);
        c.symbol_count = 1;
    }
    return c;
}

fn testStage1(cands: []router.CandidateSpan, is_noise: []bool, non_noise_tokens: u32, noise_ratio: f32) router.Stage1Output {
    return .{
        .candidates = cands,
        .is_noise = is_noise,
        .noise_shed_ratio = noise_ratio,
        .non_noise_tokens = non_noise_tokens,
    };
}

test "isIrreducible tightened density filter rejects boilerplate prose and admits critical/dense spans" {
    // Always irreducible structural kinds.
    const secret = testCandidate(0, 16, 220.0, 56.0, .secret_assignment, true, "API_KEY");
    try std.testing.expect(isIrreducible(&secret));

    const guard = testCandidate(0, 12, 180.0, 20.0, .auth_guard, true, "verify_admin");
    try std.testing.expect(isIrreducible(&guard));

    const doc_id = testCandidate(0, 8, 210.0, 40.0, .document_id, true, "CTR-8841");
    try std.testing.expect(isIrreducible(&doc_id));

    const clause = testCandidate(0, 20, 190.0, 30.0, .constraint_clause, true, "Section_33::clause_L10");
    try std.testing.expect(isIrreducible(&clause));

    // branch_predicate / return_literal iff is_critical.
    const crit_branch = testCandidate(0, 8, 120.0, 12.0, .branch_predicate, true, "check_rate");
    const noncrit_branch = testCandidate(0, 8, 120.0, 12.0, .branch_predicate, false, "loop_idx");
    try std.testing.expect(isIrreducible(&crit_branch));
    try std.testing.expect(!isIrreducible(&noncrit_branch));

    const crit_ret = testCandidate(0, 6, 110.0, 10.0, .return_literal, true, "is_allowed");
    const noncrit_ret = testCandidate(0, 6, 110.0, 10.0, .return_literal, false, "noop");
    try std.testing.expect(isIrreducible(&crit_ret));
    try std.testing.expect(!isIrreducible(&noncrit_ret));

    // intrinsic_surprisal: dense UUID (64 bits / 16 tok = 4.0 >= 2.5) PASSES;
    // diffuse boilerplate prose (50 bits / 40 tok = 1.25 < 2.5) REJECTED!
    const dense_uuid = testCandidate(10, 26, 150.0, 64.0, .intrinsic_surprisal, true, "");
    try std.testing.expect(isIrreducible(&dense_uuid));

    const diffuse_prose = testCandidate(10, 50, 130.0, 50.0, .intrinsic_surprisal, true, "");
    try std.testing.expect(!isIrreducible(&diffuse_prose));

    const short_low_bits = testCandidate(10, 18, 100.0, 40.0, .intrinsic_surprisal, false, "");
    try std.testing.expect(!isIrreducible(&short_low_bits));

    // intrinsic_violation: ratio >= 12.0 and peak_surprisal >= 6.0.
    var viol_ok = testCandidate(20, 26, 160.0, 24.0, .intrinsic_violation, true, "");
    viol_ok.violation_ratio = 15.0;
    viol_ok.peak_surprisal = 7.5;
    try std.testing.expect(isIrreducible(&viol_ok));

    var viol_weak = viol_ok;
    viol_weak.peak_surprisal = 5.5;
    try std.testing.expect(!isIrreducible(&viol_weak));

    // intrinsic_fork: fork_peak >= 0.65 and n_forks >= 2.
    var fork_ok = testCandidate(30, 38, 140.0, 18.0, .intrinsic_fork, true, "");
    fork_ok.fork_peak = 0.72;
    fork_ok.n_forks = 2;
    try std.testing.expect(isIrreducible(&fork_ok));

    var fork_single = fork_ok;
    fork_single.n_forks = 1;
    try std.testing.expect(!isIrreducible(&fork_single));
}

test "hippocampus pack orders chronologically, honors budget, computes digests, and records evictions" {
    const gpa = std.testing.allocator;

    var tokens: [200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(1000 + i);

    // Budget = 4,096 B -> hippBudgetBytes = 409 B -> maxHippoTokenCap(4096, 4, 196) = 53 tokens!
    var cfg: config.Config = .{};
    cfg.budget_bytes = 4096;
    cfg.recency_tail_tokens = 16;
    cfg.max_episodic_spans = 48;

    // Available episodic budget = 53 - 16 = 37 tokens.
    // Three critical spans of 16 tokens each: top 2 fit (32 <= 37), 3rd is evicted into Bloom!
    var cands = [_]router.CandidateSpan{
        testCandidate(80, 96, 210.0, 60.0, .secret_assignment, true, "SECRET_LATE"),
        testCandidate(10, 26, 250.0, 70.0, .secret_assignment, true, "SECRET_EARLY"),
        testCandidate(40, 56, 180.0, 56.0, .secret_assignment, true, "SECRET_EVICTED"),
        // Non-irreducible boilerplate also evicted -> must NOT enter Bloom!
        testCandidate(120, 150, 90.0, 50.0, .intrinsic_surprisal, false, "BOILERPLATE_PROSE"),
    };
    var is_noise: [200]bool = @splat(false);
    const s1 = testStage1(&cands, &is_noise, @intCast(tokens.len), 0.0);

    var packed_h = try pack(gpa, cfg, &tokens, &s1, 1);
    defer packed_h.deinit(gpa);

    try std.testing.expect(packed_h.exactBytes() <= plan.hippBudgetBytes(cfg.budget_bytes));
    try std.testing.expectEqual(@as(usize, 2), packed_h.spans.len);
    // Chronological order: [10..26) before [80..96) despite score order.
    try std.testing.expectEqual(@as(u32, 10), packed_h.spans[0].orig_tok_start);
    try std.testing.expectEqual(@as(u32, 26), packed_h.spans[0].orig_tok_end);
    try std.testing.expectEqual(@as(u32, 0), packed_h.spans[0].packed_start);
    try std.testing.expectEqual(@as(u32, 16), packed_h.spans[0].packed_end);
    try std.testing.expectEqual(@as(u32, 80), packed_h.spans[1].orig_tok_start);
    try std.testing.expectEqual(@as(u32, 96), packed_h.spans[1].orig_tok_end);
    try std.testing.expectEqual(@as(u32, 16), packed_h.spans[1].packed_start);
    try std.testing.expectEqual(@as(u32, 32), packed_h.spans[1].packed_end);
    try std.testing.expectEqual(@as(u32, 32), packed_h.episodic_end_pos);
    try std.testing.expectEqual(@as(usize, 48), packed_h.tokens.len);

    // Content digest matches exact packed tokens.
    try std.testing.expectEqualSlices(u8, &computeTokensDigest(tokens[10..26]), &packed_h.spans[0].digest);
    try std.testing.expectEqualSlices(u8, &computeTokensDigest(tokens[80..96]), &packed_h.spans[1].digest);
    // Recency tail is trailing 16 tokens [184..200).
    try std.testing.expectEqualSlices(u32, tokens[184..200], packed_h.tokens[32..48]);

    // Evicted critical secret is tracked in SpillBoundary; boilerplate prose is NOT.
    try std.testing.expect(packed_h.spill.containsSymbol("SECRET_EVICTED"));
    try std.testing.expect(!packed_h.spill.containsSymbol("BOILERPLATE_PROSE"));
    try std.testing.expectEqual(@as(u32, 1), packed_h.spill.evicted_symbol_count);
    try std.testing.expectEqual(@as(u32, 1), packed_h.spill.evicted_critical_count);

    // Pure Regime-3 noise yields empty Hippocampus and clean NOISE_SHED status.
    var all_noise: [200]bool = @splat(true);
    var no_cands: [0]router.CandidateSpan = .{};
    const s1_noise = testStage1(&no_cands, &all_noise, 0, 1.0);
    var packed_noise = try pack(gpa, cfg, &tokens, &s1_noise, 1);
    defer packed_noise.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), packed_noise.tokens.len);
    try std.testing.expectEqual(@as(usize, 0), packed_noise.spans.len);
    const noise_dec = packed_noise.spill.evaluate(cfg, &.{});
    try std.testing.expectEqual(plan.SpillStatus.noise_shed, noise_dec.status);
    try std.testing.expect(!noise_dec.should_escalate_to_ol);
}
