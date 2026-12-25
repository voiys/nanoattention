//! Incremental O(|diff|) Copy-on-Write Register Update (`applyDiff`).
//!
//! Avoids full-context re-prefill on commits/amendments while preserving:
//!   - Strict O(1) cold-register budget (`coldBytes() <= cfg.budget_bytes`, Hippocampus <= 10% B)
//!   - Fail-closed HMAC authentication of `base` before any mutation/merge
//!   - Pure Regime-3 noise fast path (bit-for-bit preservation of Neocortex & Hippocampus)
//!   - Explicit span invalidation for superseded canonical lexical symbols (no stale/new fact conflicts!)
//!   - Monotonic conservative SpillBoundary merging and error-safe CoW (never mutates `base`!)
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router = @import("router.zig");
const spill_mod = @import("spill.zig");
const hippocampus_mod = @import("hippocampus.zig");
const cartridge_mod = @import("cartridge.zig");

const RetainedSpanMeta = hippocampus_mod.RetainedSpanMeta;
const ClsRegister = cartridge_mod.ClsRegister;

fn isSyntheticClauseSuffix(s: []const u8) bool {
    return std.mem.startsWith(u8, s, "clause_L");
}

/// Return true iff two normalized canonical symbols refer to the same logical entity:
///   - exact normalized match (`LIABILITY_CAP == LIABILITY_CAP`, `CTR-8841 == CTR-8841`), OR
///   - qualified `Prefix::Leaf` vs unqualified `Leaf` (excluding synthetic `clause_L...` labels).
fn canonicalSymbolsMatch(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    if (spill_mod.isSyntheticFallbackSymbol(a) or spill_mod.isSyntheticFallbackSymbol(b)) return false;
    if (std.mem.eql(u8, a, b)) return true;

    const a_sep = std.mem.lastIndexOf(u8, a, "::");
    const b_sep = std.mem.lastIndexOf(u8, b, "::");

    if (a_sep != null and b_sep == null) {
        const leaf = a[a_sep.? + 2 ..];
        if (leaf.len > 0 and !isSyntheticClauseSuffix(leaf) and std.mem.eql(u8, leaf, b)) {
            return true;
        }
    } else if (a_sep == null and b_sep != null) {
        const leaf = b[b_sep.? + 2 ..];
        if (leaf.len > 0 and !isSyntheticClauseSuffix(leaf) and std.mem.eql(u8, a, leaf)) {
            return true;
        }
    }
    return false;
}

/// Return true iff an older `base_span` shares at least one canonical lexical symbol
/// with a newer `diff_cand` (meaning `diff_cand` supersedes `base_span`).
pub fn sharesCanonicalSymbol(
    base_span: *const RetainedSpanMeta,
    diff_cand: *const router.CandidateSpan,
) bool {
    const b_count: usize = @min(@as(usize, base_span.symbol_count), 2);
    const d_count: usize = @min(@as(usize, diff_cand.symbol_count), 2);
    if (b_count == 0 or d_count == 0) return false;

    var b_buf: [spill_mod.max_normalized_symbol_bytes]u8 = undefined;
    var d_buf: [spill_mod.max_normalized_symbol_bytes]u8 = undefined;

    for (0..b_count) |bi| {
        const b_norm = spill_mod.normalizeSymbol(base_span.symbolSlice(bi), &b_buf);
        if (b_norm.len == 0) continue;
        for (0..d_count) |di| {
            const d_max = diff_cand.symbols[di].len;
            const d_len: usize = @min(@as(usize, diff_cand.symbol_lens[di]), d_max);
            const d_norm = spill_mod.normalizeSymbol(diff_cand.symbols[di][0..d_len], &d_buf);
            if (d_norm.len == 0) continue;
            if (canonicalSymbolsMatch(b_norm, d_norm)) return true;
        }
    }
    return false;
}

const RankedDiff = struct {
    cand_idx: usize,
    is_critical: bool,
    score: f32,
    start: u32,
};

fn rankDiffDesc(_: void, a: RankedDiff, b: RankedDiff) bool {
    if (a.is_critical != b.is_critical) return a.is_critical;
    const sa = if (std.math.isFinite(a.score)) a.score else -std.math.inf(f32);
    const sb = if (std.math.isFinite(b.score)) b.score else -std.math.inf(f32);
    if (sa != sb) return sa > sb;
    if (a.start != b.start) return a.start < b.start;
    return a.cand_idx < b.cand_idx;
}

const DiffSpan = struct {
    start: u32,
    end: u32,
    cand_idx: usize,
};

const MergeSource = enum {
    base,
    diff,
};

const MergeItem = struct {
    source: MergeSource,
    idx: usize,
    is_critical: bool,
    score: f32,
    generation: u32,
    orig_start: u32,
    span_len: u32,
};

fn rankMergeDesc(_: void, a: MergeItem, b: MergeItem) bool {
    if (a.is_critical != b.is_critical) return a.is_critical;
    const sa = if (std.math.isFinite(a.score)) a.score else -std.math.inf(f32);
    const sb = if (std.math.isFinite(b.score)) b.score else -std.math.inf(f32);
    if (sa != sb) return sa > sb;
    if (a.generation != b.generation) return a.generation > b.generation;
    return a.orig_start < b.orig_start;
}

fn sortMergeChrono(_: void, a: MergeItem, b: MergeItem) bool {
    if (a.generation != b.generation) return a.generation < b.generation;
    if (a.orig_start != b.orig_start) return a.orig_start < b.orig_start;
    return a.idx < b.idx;
}

/// Apply an incremental diff to an authenticated `ClsRegister` via copy-on-write merge.
///
/// Never mutates `base` (even on error or budget overflow). Verifies `base.verify(hmac_key, null, null)`
/// fail-closed first; takes a zero-eviction fast path on pure Regime-3 noise diffs; invalidates stale
/// base spans whose canonical lexical symbols are superseded by new diff spans; re-packs strictly within
/// `cfg.effectiveHippoCap()` and `cfg.budget_bytes`; and signs the returned register with `hmac_key`.
pub fn applyDiff(
    a: std.mem.Allocator,
    base: *const ClsRegister,
    diff_tokens: []const u32,
    diff_stage1: *const router.Stage1Output,
    hmac_key: [32]u8,
) !ClsRegister {
    // 1. Fail-closed HMAC authentication of `base` before any work.
    try base.verify(hmac_key, null, null);
    try base.cfg.validate();

    const cfg = base.cfg;
    const next_gen: u32 = base.generation +| 1;
    const next_diffs: u32 = base.diff_updates_applied +| 1;

    // 2. Pure-noise fast path: deep-clone base, bump generation/diff counter, re-sign, return!
    if (diff_stage1.non_noise_tokens == 0) {
        var cloned = try base.clone(a);
        errdefer cloned.deinit(a);
        cloned.generation = next_gen;
        cloned.diff_updates_applied = next_diffs;
        if (cloned.hippocampus.exactBytes() > plan.hippBudgetBytes(cfg.budget_bytes)) {
            return error.BudgetExceeded;
        }
        if (cloned.coldBytes() > cfg.budget_bytes) {
            return error.BudgetExceeded;
        }
        cloned.sign(hmac_key);
        return cloned;
    }

    const plan_cap_u32 = plan.maxHippoTokenCap(cfg.budget_bytes, 4, hippocampus_mod.fixed_overhead_bytes);
    const token_cap_u32: u32 = @min(cfg.effectiveHippoCap(), plan_cap_u32);
    const cap: usize = @intCast(token_cap_u32);
    const max_spans: usize = @min(@as(usize, cfg.max_episodic_spans), @as(usize, plan.max_episodic_spans));
    const diff_len_u32: u32 = @intCast(diff_tokens.len);

    var diff_spill: spill_mod.SpillBoundary = .{};

    // 3. Extract pairwise-disjoint diff candidate spans from `diff_stage1.candidates`.
    var ranked_diff: std.ArrayList(RankedDiff) = .empty;
    defer ranked_diff.deinit(a);
    try ranked_diff.ensureTotalCapacity(a, diff_stage1.candidates.len);

    for (diff_stage1.candidates, 0..) |*cand, idx| {
        const raw_s = @min(hippocampus_mod.candidateStart(cand), diff_len_u32);
        const raw_e = @min(hippocampus_mod.candidateEnd(cand), diff_len_u32);
        if (raw_e <= raw_s) continue;
        ranked_diff.appendAssumeCapacity(.{
            .cand_idx = idx,
            .is_critical = cand.is_critical,
            .score = cand.score,
            .start = raw_s,
        });
    }
    std.mem.sort(RankedDiff, ranked_diff.items, {}, rankDiffDesc);

    var diff_spans: std.ArrayList(DiffSpan) = .empty;
    defer diff_spans.deinit(a);
    try diff_spans.ensureTotalCapacity(a, ranked_diff.items.len);

    for (ranked_diff.items) |rk| {
        const cand = &diff_stage1.candidates[rk.cand_idx];
        var t0: u32 = @min(hippocampus_mod.candidateStart(cand), diff_len_u32);
        var t1: u32 = @min(hippocampus_mod.candidateEnd(cand), diff_len_u32);

        while (t0 < t1 and hippocampus_mod.stage1TokenIsNoise(diff_stage1, t0)) : (t0 += 1) {}
        while (t1 > t0 and hippocampus_mod.stage1TokenIsNoise(diff_stage1, t1 - 1)) : (t1 -= 1) {}
        if (t1 <= t0) continue;

        var split_overlap = false;
        var changed = true;
        while (changed and t0 < t1) {
            changed = false;
            for (diff_spans.items) |sel| {
                if (sel.end <= t0 or sel.start >= t1) continue;
                if (sel.start <= t0 and sel.end >= t1) {
                    t0 = t1;
                    break;
                } else if (sel.start <= t0 and sel.end < t1) {
                    t0 = sel.end;
                    changed = true;
                } else if (sel.start > t0 and sel.end >= t1) {
                    t1 = sel.start;
                    changed = true;
                } else {
                    split_overlap = true;
                    break;
                }
            }
            if (split_overlap) break;
        }

        if (split_overlap) {
            diff_spill.recordEviction(cand, hippocampus_mod.isIrreducible(cand));
            continue;
        }
        if (t0 >= t1) continue;

        diff_spans.appendAssumeCapacity(.{
            .start = t0,
            .end = t1,
            .cand_idx = rk.cand_idx,
        });
    }

    // 4. Build merged candidate pool with EXPLICIT invalidation of superseded base spans!
    var pool: std.ArrayList(MergeItem) = .empty;
    defer pool.deinit(a);
    try pool.ensureTotalCapacity(a, base.hippocampus.spans.len + diff_spans.items.len);

    var superseded_any = false;
    for (base.hippocampus.spans, 0..) |*b_span, bi| {
        if (b_span.packed_end <= b_span.packed_start or b_span.packed_end > base.hippocampus.tokens.len) {
            continue;
        }
        var superseded = false;
        // Check all non-noise diff candidates (not just surviving trimmed `diff_spans`) so an
        // overlapping merged intrinsic span can never drop a diff line's supersession symbol.
        for (diff_stage1.candidates) |*d_cand| {
            var dt0: u32 = @min(hippocampus_mod.candidateStart(d_cand), diff_len_u32);
            var dt1: u32 = @min(hippocampus_mod.candidateEnd(d_cand), diff_len_u32);
            while (dt0 < dt1 and hippocampus_mod.stage1TokenIsNoise(diff_stage1, dt0)) : (dt0 += 1) {}
            while (dt1 > dt0 and hippocampus_mod.stage1TokenIsNoise(diff_stage1, dt1 - 1)) : (dt1 -= 1) {}
            if (dt1 <= dt0) continue;
            if (sharesCanonicalSymbol(b_span, d_cand)) {
                superseded = true;
                superseded_any = true;
                break;
            }
        }
        // Superseded stale facts are dropped cleanly and NOT logged as accidental Bloom evictions.
        if (superseded) continue;

        pool.appendAssumeCapacity(.{
            .source = .base,
            .idx = bi,
            .is_critical = b_span.is_critical,
            .score = b_span.score,
            .generation = b_span.generation,
            .orig_start = b_span.orig_tok_start,
            .span_len = b_span.packed_end - b_span.packed_start,
        });
    }

    const base_total: u32 = base.hippocampus.total_context_tokens;
    for (diff_spans.items, 0..) |ds, di| {
        const d_cand = &diff_stage1.candidates[ds.cand_idx];
        pool.appendAssumeCapacity(.{
            .source = .diff,
            .idx = di,
            .is_critical = d_cand.is_critical,
            .score = d_cand.score,
            .generation = next_gen,
            .orig_start = base_total +| ds.start,
            .span_len = ds.end - ds.start,
        });
    }

    // 5. Build bounded recency tail (preferring trailing non-noise diff tokens not in diff spans).
    const max_tail_for_cap: usize = if (pool.items.len > 0 and cap >= 4)
        @max(@as(usize, 1), cap / 3)
    else
        cap;
    const tail_budget: usize = if (cfg.recency_tail_tokens == 0)
        0
    else if (@as(usize, cfg.recency_tail_tokens) <= cap / 2)
        @as(usize, cfg.recency_tail_tokens)
    else
        @min(@as(usize, cfg.recency_tail_tokens), max_tail_for_cap);

    var tail_tokens: std.ArrayList(u32) = .empty;
    defer tail_tokens.deinit(a);
    if (tail_budget > 0) {
        try tail_tokens.ensureTotalCapacity(a, tail_budget);

        if (diff_tokens.len > 0) {
            const in_diff_span = try a.alloc(bool, diff_tokens.len);
            defer a.free(in_diff_span);
            @memset(in_diff_span, false);
            for (diff_spans.items) |ds| {
                @memset(in_diff_span[ds.start..ds.end], true);
            }

            var ti: usize = diff_tokens.len;
            while (ti > 0 and tail_tokens.items.len < tail_budget) {
                ti -= 1;
                if (!in_diff_span[ti] and !hippocampus_mod.stage1TokenIsNoise(diff_stage1, ti)) {
                    tail_tokens.appendAssumeCapacity(diff_tokens[ti]);
                }
            }
            std.mem.reverse(u32, tail_tokens.items);
        }

        // If the diff consisted solely of episodic spans and did not supersede base spans,
        // preserve the trailing suffix of base's recency tail within tail_budget.
        if (tail_tokens.items.len == 0 and !superseded_any and base.hippocampus.episodic_end_pos < base.hippocampus.tokens.len) {
            const base_tail = base.hippocampus.tokens[base.hippocampus.episodic_end_pos..];
            const take = @min(base_tail.len, tail_budget);
            tail_tokens.appendSliceAssumeCapacity(base_tail[base_tail.len - take ..]);
        }
    }

    const tail_len: usize = tail_tokens.items.len;
    var remaining_episodic: usize = cap -| tail_len;

    // 6. Rank merged pool by (is_critical, score, generation) descending and select within budget.
    std.mem.sort(MergeItem, pool.items, {}, rankMergeDesc);

    var selected: std.ArrayList(MergeItem) = .empty;
    defer selected.deinit(a);
    try selected.ensureTotalCapacity(a, @min(max_spans, pool.items.len));

    for (pool.items) |item| {
        const span_len: usize = @intCast(item.span_len);
        if (selected.items.len < max_spans and span_len <= remaining_episodic) {
            selected.appendAssumeCapacity(item);
            remaining_episodic -= span_len;
        } else {
            switch (item.source) {
                .diff => {
                    const ds = diff_spans.items[item.idx];
                    const cand = &diff_stage1.candidates[ds.cand_idx];
                    diff_spill.recordEviction(cand, hippocampus_mod.isIrreducible(cand));
                },
                .base => {
                    const b_span = &base.hippocampus.spans[item.idx];
                    const count: usize = @min(@as(usize, b_span.symbol_count), 2);
                    var syms: [2][]const u8 = .{ &.{}, &.{} };
                    for (0..count) |si| syms[si] = b_span.symbolSlice(si);
                    diff_spill.recordRawEviction(
                        syms[0..count],
                        b_span.excess_bits,
                        b_span.is_critical,
                        hippocampus_mod.isIrreducibleMeta(b_span),
                    );
                },
            }
        }
    }

    // 7. Sort selected spans chronologically by (generation, orig_start) and assemble tokens!
    std.mem.sort(MergeItem, selected.items, {}, sortMergeChrono);

    var episodic_tok_total: usize = 0;
    for (selected.items) |item| episodic_tok_total += @as(usize, item.span_len);
    const total_packed: usize = episodic_tok_total + tail_len;
    std.debug.assert(total_packed <= cap);

    const out_tokens: []u32 = if (total_packed > 0) try a.alloc(u32, total_packed) else &.{};
    errdefer if (out_tokens.len > 0) a.free(out_tokens);

    const out_spans: []RetainedSpanMeta = if (selected.items.len > 0)
        try a.alloc(RetainedSpanMeta, selected.items.len)
    else
        &.{};
    errdefer if (out_spans.len > 0) a.free(out_spans);

    var packed_starts: [plan.max_episodic_spans]u32 = undefined;
    var packed_ends: [plan.max_episodic_spans]u32 = undefined;

    var cursor: u32 = 0;
    for (selected.items, 0..) |item, out_idx| {
        const packed_start = cursor;
        const packed_end = cursor + item.span_len;
        packed_starts[out_idx] = packed_start;
        packed_ends[out_idx] = packed_end;

        switch (item.source) {
            .base => {
                const b_span = &base.hippocampus.spans[item.idx];
                @memcpy(
                    out_tokens[packed_start..packed_end],
                    base.hippocampus.tokens[b_span.packed_start..b_span.packed_end],
                );
                var updated_meta = b_span.*;
                updated_meta.packed_start = packed_start;
                updated_meta.packed_end = packed_end;
                out_spans[out_idx] = updated_meta;
            },
            .diff => {
                const ds = diff_spans.items[item.idx];
                const cand = &diff_stage1.candidates[ds.cand_idx];
                @memcpy(out_tokens[packed_start..packed_end], diff_tokens[ds.start..ds.end]);

                var syms: [2][64]u8 = .{ @splat(0), @splat(0) };
                var sym_lens: [2]u8 = .{ 0, 0 };
                const sym_count: u8 = @min(cand.symbol_count, 2);
                for (0..sym_count) |si| {
                    const copy_len: usize = @min(@as(usize, cand.symbol_lens[si]), @min(cand.symbols[si].len, 64));
                    @memcpy(syms[si][0..copy_len], cand.symbols[si][0..copy_len]);
                    sym_lens[si] = @intCast(copy_len);
                }

                out_spans[out_idx] = .{
                    .orig_tok_start = base_total +| ds.start,
                    .orig_tok_end = base_total +| ds.end,
                    .packed_start = packed_start,
                    .packed_end = packed_end,
                    .score = cand.score,
                    .excess_bits = cand.excess_bits,
                    .kind = cand.kind,
                    .is_critical = cand.is_critical,
                    .symbol_count = sym_count,
                    .symbols = syms,
                    .symbol_lens = sym_lens,
                    .digest = hippocampus_mod.computeTokensDigest(out_tokens[packed_start..packed_end]),
                    .generation = next_gen,
                };
            },
        }
        cursor = packed_end;
    }

    const episodic_end_pos = cursor;
    std.debug.assert(plan.spanGeometryValid(
        packed_starts[0..selected.items.len],
        packed_ends[0..selected.items.len],
        episodic_end_pos,
        @intCast(total_packed),
        0,
        @intCast(tail_len),
        token_cap_u32,
    ));

    if (tail_len > 0) {
        @memcpy(out_tokens[cursor..][0..tail_len], tail_tokens.items);
        cursor += @intCast(tail_len);
    }
    std.debug.assert(cursor == total_packed);

    // 8. Merge SpillBoundary conservatively, clone Neocortex & repo_id, check budgets, sign!
    var merged_spill = base.hippocampus.spill;
    merged_spill.mergeFrom(&diff_spill);
    const diff_noise_ratio = hippocampus_mod.stage1NoiseRatio(diff_stage1, diff_tokens.len);
    if (base.hippocampus.tokens.len == 0 and base.hippocampus.spill.evicted_symbol_count == 0) {
        merged_spill.setNoiseShedRatio(diff_noise_ratio);
    } else {
        merged_spill.setNoiseShedRatio(@min(base.hippocampus.spill.noise_shed_ratio, diff_noise_ratio));
    }

    const repo_copy: []u8 = if (base.repo_id.len > 0) try a.dupe(u8, base.repo_id) else &.{};
    errdefer if (repo_copy.len > 0) a.free(repo_copy);

    var neo_copy = try base.neocortex.clone(a);
    errdefer neo_copy.deinit(a);

    var out: ClsRegister = .{
        .cfg = cfg,
        .model_cfg_hash = base.model_cfg_hash,
        .vocab_size = base.vocab_size,
        .generation = next_gen,
        .diff_updates_applied = next_diffs,
        .repo_id = repo_copy,
        .repo_hmac_salt = base.repo_hmac_salt,
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = neo_copy,
        .hippocampus = .{
            .tokens = out_tokens,
            .episodic_end_pos = episodic_end_pos,
            .spans = out_spans,
            .spill = merged_spill,
            .total_context_tokens = base_total +| diff_len_u32,
        },
    };

    if (out.hippocampus.exactBytes() > plan.hippBudgetBytes(cfg.budget_bytes)) {
        return error.BudgetExceeded;
    }
    if (out.coldBytes() > cfg.budget_bytes) {
        return error.BudgetExceeded;
    }

    out.sign(hmac_key);
    return out;
}

fn testCand(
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

fn makeBaseReg(a: std.mem.Allocator, hmac_key: [32]u8) !ClsRegister {
    var cfg: config.Config = .{};
    cfg.budget_bytes = 64 * 1024;
    cfg.recency_tail_tokens = 16;

    var base_tokens: [120]u32 = undefined;
    for (&base_tokens, 0..) |*t, i| t.* = @intCast(100 + i);
    // Distinct marker tokens for old LIABILITY_CAP ($250k) at [10..20) and CTR-8841 at [40..50).
    for (10..20) |i| base_tokens[i] = @intCast(25000 + i);
    for (40..50) |i| base_tokens[i] = @intCast(88410 + i);

    var base_cands = [_]router.CandidateSpan{
        testCand(10, 20, 210.0, 60.0, .constraint_clause, true, "LIABILITY_CAP"),
        testCand(40, 50, 230.0, 64.0, .document_id, true, "CTR-8841"),
    };
    var base_noise: [120]bool = @splat(false);
    const s1 = testStage1(&base_cands, &base_noise, @intCast(base_tokens.len), 0.0);

    var hippo = try hippocampus_mod.pack(a, cfg, &base_tokens, &s1, 1);
    errdefer hippo.deinit(a);

    const repo_owned = try a.dupe(u8, "legal/msa-2026");
    errdefer a.free(repo_owned);
    const neo_payload = try a.dupe(u8, "neo-base-weights-v1");
    errdefer a.free(neo_payload);

    var reg: ClsRegister = .{
        .cfg = cfg,
        .model_cfg_hash = 0x1122_3344_5566_7788,
        .vocab_size = 151936,
        .generation = 1,
        .diff_updates_applied = 0,
        .repo_id = repo_owned,
        .repo_hmac_salt = @splat(0x33),
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = .{
            .rank = 8,
            .alpha = 1.0,
            .target_count = 7,
            .payload = neo_payload,
        },
        .hippocampus = hippo,
    };
    reg.sign(hmac_key);
    return reg;
}

test "applyDiff pure-noise fast path preserves hippocampus & neocortex bit-for-bit" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x55);

    var base = try makeBaseReg(gpa, key);
    defer base.deinit(gpa);

    var noise_toks: [64]u32 = undefined;
    for (&noise_toks, 0..) |*t, i| t.* = @intCast(9000 + i);
    var empty_cands: [0]router.CandidateSpan = .{};
    var all_noise: [64]bool = @splat(true);
    const noise_s1 = testStage1(&empty_cands, &all_noise, 0, 1.0);

    var updated = try applyDiff(gpa, &base, &noise_toks, &noise_s1, key);
    defer updated.deinit(gpa);

    try updated.verify(key, "legal/msa-2026", base.model_cfg_hash);
    try std.testing.expectEqual(@as(u32, 2), updated.generation);
    try std.testing.expectEqual(@as(u32, 1), updated.diff_updates_applied);
    try std.testing.expectEqualSlices(u32, base.hippocampus.tokens, updated.hippocampus.tokens);
    try std.testing.expectEqualSlices(u8, base.neocortex.payload, updated.neocortex.payload);
    try std.testing.expectEqual(base.hippocampus.spans.len, updated.hippocampus.spans.len);
}

test "applyDiff invalidates superseded facts without leaving stale conflicting spans or false Bloom hits" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x66);

    var base = try makeBaseReg(gpa, key);
    defer base.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), base.hippocampus.spans.len);

    // Amendment updates LIABILITY_CAP from $250k (tokens 25010..25019) -> $400k (tokens 40000..40009)!
    var diff_toks: [30]u32 = undefined;
    for (0..10) |i| diff_toks[i] = @intCast(40000 + i);
    for (10..30) |i| diff_toks[i] = @intCast(700 + i);

    var diff_cands = [_]router.CandidateSpan{
        testCand(0, 10, 215.0, 62.0, .constraint_clause, true, "LIABILITY_CAP"),
    };
    var diff_noise: [30]bool = @splat(false);
    const diff_s1 = testStage1(&diff_cands, &diff_noise, @intCast(diff_toks.len), 0.0);

    var updated = try applyDiff(gpa, &base, &diff_toks, &diff_s1, key);
    defer updated.deinit(gpa);

    try updated.verify(key, "legal/msa-2026", base.model_cfg_hash);
    try std.testing.expectEqual(@as(u32, 2), updated.generation);
    try std.testing.expectEqual(@as(u32, 1), updated.diff_updates_applied);
    try std.testing.expect(updated.coldBytes() <= updated.cfg.budget_bytes);

    // Exactly 2 episodic spans remain: surviving CTR-8841 (gen 1) + NEW LIABILITY_CAP (gen 2)!
    // The stale $250k LIABILITY_CAP span MUST be gone!
    try std.testing.expectEqual(@as(usize, 2), updated.hippocampus.spans.len);
    try std.testing.expectEqualStrings("CTR-8841", updated.hippocampus.spans[0].symbolSlice(0));
    try std.testing.expectEqual(@as(u32, 1), updated.hippocampus.spans[0].generation);

    try std.testing.expectEqualStrings("LIABILITY_CAP", updated.hippocampus.spans[1].symbolSlice(0));
    try std.testing.expectEqual(@as(u32, 2), updated.hippocampus.spans[1].generation);
    const new_cap_slice = updated.hippocampus.tokens[updated.hippocampus.spans[1].packed_start..updated.hippocampus.spans[1].packed_end];
    try std.testing.expectEqualSlices(u32, diff_toks[0..10], new_cap_slice);

    // Confirm NO stale $250k token remains anywhere in the packed episodic tokens!
    for (updated.hippocampus.tokens[0..updated.hippocampus.episodic_end_pos]) |tok| {
        try std.testing.expect(tok < 25000 or tok >= 25020);
    }

    // Intentionally superseded fact must NOT trigger a false Bloom eviction hit!
    try std.testing.expect(!updated.hippocampus.spill.containsSymbol("LIABILITY_CAP"));
    const dec = updated.hippocampus.spill.evaluate(updated.cfg, &.{"LIABILITY_CAP"});
    try std.testing.expectEqual(plan.SpillStatus.within_capacity, dec.status);
    try std.testing.expect(!dec.should_escalate_to_ol);

    // Base register was NEVER mutated (still gen 1, still holds old $250k tokens).
    try std.testing.expectEqual(@as(u32, 1), base.generation);
    try std.testing.expectEqual(@as(u32, 25010), base.hippocampus.tokens[base.hippocampus.spans[0].packed_start]);
}

test "applyDiff fails closed on tampered base and budget overflow without mutating base or leaking" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x77);
    const wrong_key: [32]u8 = @splat(0x88);

    var base = try makeBaseReg(gpa, key);
    defer base.deinit(gpa);

    const diff_toks = [_]u32{ 1, 2, 3, 4 };
    var empty_cands: [0]router.CandidateSpan = .{};
    var diff_noise: [4]bool = @splat(false);
    const s1 = testStage1(&empty_cands, &diff_noise, 4, 0.0);

    // 1. Wrong key fails closed immediately.
    try std.testing.expectError(
        error.InvalidRepoMac,
        applyDiff(gpa, &base, &diff_toks, &s1, wrong_key),
    );
    // Base remains intact & valid under original key.
    try base.verify(key, "legal/msa-2026", base.model_cfg_hash);
    try std.testing.expectEqual(@as(u32, 1), base.generation);

    // 2. Budget overflow on oversized neocortex rolls back cleanly with zero leaks and base untouched.
    var over_base = try base.clone(gpa);
    defer over_base.deinit(gpa);
    gpa.free(over_base.neocortex.payload);
    over_base.neocortex.payload = try gpa.alloc(u8, @intCast(over_base.cfg.budget_bytes));
    @memset(over_base.neocortex.payload, 0xAA);
    over_base.sign(key);

    try std.testing.expectError(
        error.BudgetExceeded,
        applyDiff(gpa, &over_base, &diff_toks, &s1, key),
    );
    try over_base.verify(key, "legal/msa-2026", over_base.model_cfg_hash);
    try std.testing.expectEqual(@as(u32, 1), over_base.generation);
}
