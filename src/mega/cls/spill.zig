//! Stage 4: Calibrated O(1) Whole-Symbol Spill Boundary (`SpillBoundary`).
//!
//! Fixed 128-byte (1,024-bit) whole-symbol Bloom filter using bit-exact BLAKE2b-128
//! Kirsch-Mitzenmacher double hashing (`plan.bloomProbeBit`), paired with a monotonic
//! 1-bit saturation fuse (`plan.bloomIsSaturated`) and the calibrated 5-branch
//! fail-closed cascade (`plan.spillDecide`).
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router = @import("router.zig");

const Blake2b128 = std.crypto.hash.blake2.Blake2b128;

pub const max_normalized_symbol_bytes: usize = 256;

/// Canonicalize a whole symbol / identifier / binding key for Bloom hashing:
/// trims leading & trailing ASCII whitespace and collapses internal runs of
/// ASCII whitespace to a single 0x20 space (matching Python `re.sub(r"\s+", " ", s.strip())`).
pub fn normalizeSymbol(raw: []const u8, buf: []u8) []const u8 {
    var start: usize = 0;
    while (start < raw.len and std.ascii.isWhitespace(raw[start])) : (start += 1) {}
    var end: usize = raw.len;
    while (end > start and std.ascii.isWhitespace(raw[end - 1])) : (end -= 1) {}
    if (start >= end or buf.len == 0) return buf[0..0];

    var out_len: usize = 0;
    var in_ws = false;
    for (raw[start..end]) |b| {
        if (std.ascii.isWhitespace(b)) {
            if (!in_ws) {
                if (out_len >= buf.len) break;
                buf[out_len] = ' ';
                out_len += 1;
                in_ws = true;
            }
        } else {
            if (out_len >= buf.len) break;
            buf[out_len] = b;
            out_len += 1;
            in_ws = false;
        }
    }
    while (out_len > 0 and buf[out_len - 1] == ' ') : (out_len -= 1) {}
    return buf[0..out_len];
}

/// Return true iff `s` is a synthetic hash-fallback symbol emitted by Stage 1 when no
/// real lexical symbol was found (`surp:<12hex>`, `fork:<12hex>`, `viol:<12hex>`, `site:<12hex>`).
/// User queries never generate these keys, so they must count as unindexed for SPILL fail-closed.
pub fn isSyntheticFallbackSymbol(s: []const u8) bool {
    const prefixes = [_][]const u8{ "surp:", "fork:", "viol:", "site:" };
    for (prefixes) |p| {
        if (s.len == p.len + 12 and std.mem.startsWith(u8, s, p)) {
            var all_hex = true;
            for (s[p.len..]) |c| {
                if (!std.ascii.isHex(c)) {
                    all_hex = false;
                    break;
                }
            }
            if (all_hex) return true;
        }
    }
    return false;
}

/// Bit-exact BLAKE2b-128 Kirsch-Mitzenmacher double-hash probe positions for a normalized symbol.
pub fn probeBitsForNormalized(norm: []const u8) [plan.bloom_k]u32 {
    var digest: [16]u8 = undefined;
    Blake2b128.hash(norm, &digest, .{});
    const h1 = std.mem.readInt(u64, digest[0..8], .little);
    const h2 = std.mem.readInt(u64, digest[8..16], .little);
    var bits: [plan.bloom_k]u32 = undefined;
    for (0..plan.bloom_k) |i| {
        bits[i] = plan.bloomProbeBit(h1, h2, @intCast(i));
    }
    return bits;
}

pub const SpillBoundary = struct {
    bloom: [plan.bloom_bytes]u8 = @splat(0),
    evicted_symbol_count: u32 = 0,
    evicted_critical_count: u32 = 0,
    excess_dropped_bits: f32 = 0.0,
    unindexed_evicted_bits: f32 = 0.0,
    noise_shed_ratio: f32 = 0.0,
    bloom_saturated_fuse: u8 = 0,
    popcount: u32 = 0,

    /// Recompute exact Bloom popcount and monotonically latch the saturation fuse.
    pub fn recomputePopcount(self: *SpillBoundary) u32 {
        var pop: u32 = 0;
        for (self.bloom) |b| {
            pop += @popCount(b);
        }
        self.popcount = pop;
        if (plan.bloomIsSaturated(pop)) {
            self.bloom_saturated_fuse = 1;
        }
        return pop;
    }

    pub fn setNoiseShedRatio(self: *SpillBoundary, ratio: f32) void {
        if (!std.math.isFinite(ratio) or ratio <= 0.0) {
            self.noise_shed_ratio = 0.0;
        } else if (ratio >= 1.0) {
            self.noise_shed_ratio = 1.0;
        } else {
            self.noise_shed_ratio = ratio;
        }
    }

    /// Insert one normalized whole symbol into the 1,024-bit Bloom filter (k=4 probes),
    /// maintaining exact `popcount` and monotonically latching `bloom_saturated_fuse = 1`
    /// once `plan.bloomIsSaturated(self.popcount)` trips.
    pub fn insertSymbol(self: *SpillBoundary, sym: []const u8) void {
        var norm_buf: [max_normalized_symbol_bytes]u8 = undefined;
        const norm = normalizeSymbol(sym, &norm_buf);
        if (norm.len == 0) return;

        const bits = probeBitsForNormalized(norm);
        for (bits) |bit| {
            const byte_idx: usize = @intCast(bit >> 3);
            const mask: u8 = @as(u8, 1) << @as(u3, @intCast(bit & 7));
            if ((self.bloom[byte_idx] & mask) == 0) {
                self.bloom[byte_idx] |= mask;
                self.popcount += 1;
            }
        }
        if (plan.bloomIsSaturated(self.popcount)) {
            self.bloom_saturated_fuse = 1;
        }
    }

    /// Return true iff all k=4 Bloom bit positions for the normalized whole symbol are set.
    pub fn containsSymbol(self: *const SpillBoundary, sym: []const u8) bool {
        if (self.popcount == 0) return false;
        var norm_buf: [max_normalized_symbol_bytes]u8 = undefined;
        const norm = normalizeSymbol(sym, &norm_buf);
        if (norm.len == 0) return false;

        const bits = probeBitsForNormalized(norm);
        for (bits) |bit| {
            const byte_idx: usize = @intCast(bit >> 3);
            const mask: u8 = @as(u8, 1) << @as(u3, @intCast(bit & 7));
            if ((self.bloom[byte_idx] & mask) == 0) return false;
        }
        return true;
    }

    /// Record an eviction from raw symbol slices (shared by `recordEviction` and CoW diff eviction).
    pub fn recordRawEviction(
        self: *SpillBoundary,
        raw_symbols: []const []const u8,
        excess_bits: f32,
        is_critical: bool,
        irreducible: bool,
    ) void {
        if (!irreducible) return;

        const clean_excess: f32 = if (std.math.isFinite(excess_bits) and excess_bits > 0.0) excess_bits else 0.0;
        const limit: usize = @min(raw_symbols.len, 2);

        var norm_bufs: [2][max_normalized_symbol_bytes]u8 = undefined;
        var norm_lens: [2]usize = .{ 0, 0 };
        var extracted: u32 = 0;

        for (0..limit) |i| {
            const norm = normalizeSymbol(raw_symbols[i], &norm_bufs[i]);
            if (norm.len == 0 or isSyntheticFallbackSymbol(norm)) continue;

            // Avoid double-counting identical normalized symbols on the same span.
            if (i == 1 and norm_lens[0] > 0 and std.mem.eql(u8, norm_bufs[0][0..norm_lens[0]], norm)) {
                continue;
            }
            norm_lens[i] = norm.len;
            self.insertSymbol(norm);
            extracted += 1;

            // Also index enclosing prefix before `::` if present (e.g. `AuthService::verify_access` -> `AuthService`).
            if (std.mem.indexOf(u8, norm, "::")) |sep_idx| {
                if (sep_idx > 0) {
                    var prefix_buf: [max_normalized_symbol_bytes]u8 = undefined;
                    const prefix = normalizeSymbol(norm[0..sep_idx], &prefix_buf);
                    if (prefix.len > 0) {
                        self.insertSymbol(prefix);
                    }
                }
            }
        }

        if (extracted == 0) {
            if (is_critical) self.unindexed_evicted_bits += clean_excess;
        } else {
            self.evicted_symbol_count +|= extracted;
        }

        if (is_critical) {
            self.evicted_critical_count +|= 1;
        }
        self.excess_dropped_bits += clean_excess;
    }

    /// Record an evicted Stage-1 `CandidateSpan` into the O(1) SpillBoundary.
    /// Non-irreducible boilerplate spans are ignored so clean prose/boilerplate never pollutes Bloom.
    pub fn recordEviction(self: *SpillBoundary, span: *const router.CandidateSpan, irreducible: bool) void {
        if (!irreducible) return;
        const count: usize = @min(@as(usize, span.symbol_count), 2);
        var syms: [2][]const u8 = .{ &.{}, &.{} };
        for (0..count) |i| {
            const max_len = span.symbols[i].len;
            const len: usize = @min(@as(usize, span.symbol_lens[i]), max_len);
            syms[i] = span.symbols[i][0..len];
        }
        self.recordRawEviction(syms[0..count], span.excess_bits, span.is_critical, irreducible);
    }

    /// Conservatively merge another SpillBoundary into `self`:
    /// bitwise OR of Bloom bits, exact popcount recomputation, monotonic saturation latch, and summed counters.
    pub fn mergeFrom(self: *SpillBoundary, other: *const SpillBoundary) void {
        var pop: u32 = 0;
        for (&self.bloom, other.bloom) |*dst, src| {
            dst.* |= src;
            pop += @popCount(dst.*);
        }
        self.popcount = pop;
        if (other.bloom_saturated_fuse != 0 or plan.bloomIsSaturated(pop)) {
            self.bloom_saturated_fuse = 1;
        }
        self.evicted_symbol_count +|= other.evicted_symbol_count;
        self.evicted_critical_count +|= other.evicted_critical_count;
        self.excess_dropped_bits += other.excess_dropped_bits;
        self.unindexed_evicted_bits += other.unindexed_evicted_bits;
    }

    /// Fraction of Bloom filter bits currently set (`popcount / 1024`).
    pub fn fillRatio(self: *const SpillBoundary) f32 {
        return @as(f32, @floatFromInt(self.popcount)) / @as(f32, @floatFromInt(plan.bloom_bits));
    }

    /// Evaluate the calibrated 5-branch fail-closed SPILL cascade via `plan.spillDecide`.
    /// Never blindly escalates on `excess_dropped_bits >= 48` when `query_symbols.len > 0`,
    /// the Bloom filter is unsaturated, and `evicted_hit == false`.
    pub fn evaluate(
        self: *const SpillBoundary,
        cfg: config.Config,
        query_symbols: []const []const u8,
    ) plan.SpillDecision {
        const saturated = (self.bloom_saturated_fuse != 0) or plan.bloomIsSaturated(self.popcount);

        var evicted_hit = false;
        if (query_symbols.len > 0) {
            for (query_symbols) |sym| {
                if (self.containsSymbol(sym)) {
                    evicted_hit = true;
                    break;
                }
            }
        }

        const catastrophic =
            (self.excess_dropped_bits >= cfg.global_overflow_bits) or
            (self.evicted_critical_count >= cfg.evicted_critical_cap);

        const untargeted_or_unindexed =
            (query_symbols.len == 0 and self.evicted_critical_count > 0 and self.excess_dropped_bits >= cfg.untargeted_bits_threshold) or
            (self.unindexed_evicted_bits >= cfg.unindexed_bits_threshold);

        const noise_clean =
            (self.noise_shed_ratio >= cfg.noise_shed_ratio_threshold) and
            (self.evicted_symbol_count == 0) and
            (self.evicted_critical_count == 0);

        return plan.spillDecide(
            saturated,
            evicted_hit,
            catastrophic,
            untargeted_or_unindexed,
            noise_clean,
        );
    }
};

fn testMakeSpan(
    syms: []const []const u8,
    excess_bits: f32,
    is_critical: bool,
) router.CandidateSpan {
    var span: router.CandidateSpan = .{
        .tok_start = 0,
        .tok_end = 16,
        .byte_start = 0,
        .byte_end = 64,
        .score = 100.0,
        .excess_bits = excess_bits,
        .peak_surprisal = 0.0,
        .fork_peak = 0.0,
        .n_forks = 0,
        .violation_ratio = 0.0,
        .kind = .secret_assignment,
        .is_critical = is_critical,
        .symbol_count = 0,
        .symbols = .{ @splat(0), @splat(0) },
        .symbol_lens = .{ 0, 0 },
    };
    const n: usize = @min(syms.len, 2);
    span.symbol_count = @intCast(n);
    for (0..n) |i| {
        const take: usize = @min(syms[i].len, span.symbols[i].len);
        @memcpy(span.symbols[i][0..take], syms[i][0..take]);
        span.symbol_lens[i] = @intCast(take);
    }
    return span;
}

test "spill blake2b-128 KAT matches python WholeSymbolSpillBoundary bit-for-bit" {
    // Verified against Python `hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()`
    // + `struct.unpack("<QQ", d)` + `(h1 + i * ((h2 | 1) % 1024)) % 1024`:
    //   "VAULT_SECRET_KEY_01"       -> [306, 997, 664, 331]
    //   "  CTR-8841-992B \t\n"      -> [483, 372, 261, 150]
    //   "AuthService::verify_access"-> [536, 223, 934, 621]
    var buf: [max_normalized_symbol_bytes]u8 = undefined;

    const bits_vault = probeBitsForNormalized(normalizeSymbol("VAULT_SECRET_KEY_01", &buf));
    try std.testing.expectEqual([plan.bloom_k]u32{ 306, 997, 664, 331 }, bits_vault);

    const norm_ctr = normalizeSymbol("  CTR-8841-992B \t\n", &buf);
    try std.testing.expectEqualStrings("CTR-8841-992B", norm_ctr);
    const bits_ctr = probeBitsForNormalized(norm_ctr);
    try std.testing.expectEqual([plan.bloom_k]u32{ 483, 372, 261, 150 }, bits_ctr);

    const bits_auth = probeBitsForNormalized(normalizeSymbol("AuthService::verify_access", &buf));
    try std.testing.expectEqual([plan.bloom_k]u32{ 536, 223, 934, 621 }, bits_auth);

    // Internal whitespace normalization collapses runs to single space.
    const norm_ws = normalizeSymbol("  foo\t\n  bar   baz  ", &buf);
    try std.testing.expectEqualStrings("foo bar baz", norm_ws);
}

test "spill bloom low decoy FPR, prefix :: indexing, merge monotonicity, and saturation fuse" {
    var sb: SpillBoundary = .{};

    // Insert 40 distinct evicted symbols -> 100% recall, < 1% decoy FPR across 200 unseen decoys.
    var name_buf: [64]u8 = undefined;
    for (0..40) |i| {
        const sym = std.fmt.bufPrint(&name_buf, "EVICTED_SECRET_{d:0>3}", .{i}) catch unreachable;
        sb.insertSymbol(sym);
    }
    try std.testing.expectEqual(@as(u8, 0), sb.bloom_saturated_fuse);
    try std.testing.expect(!plan.bloomIsSaturated(sb.popcount));
    try std.testing.expect(sb.fillRatio() < 0.25);

    for (0..40) |i| {
        const sym = std.fmt.bufPrint(&name_buf, "EVICTED_SECRET_{d:0>3}", .{i}) catch unreachable;
        try std.testing.expect(sb.containsSymbol(sym));
    }

    var false_positives: usize = 0;
    for (0..200) |i| {
        const decoy = std.fmt.bufPrint(&name_buf, "NONEXISTENT_DECOY_SYMBOL_{d:0>4}", .{i}) catch unreachable;
        if (sb.containsSymbol(decoy)) false_positives += 1;
    }
    try std.testing.expect(false_positives <= 1); // < 1% FPR

    // Enclosing prefix before `::` is indexed automatically by recordEviction.
    var sb_prefix: SpillBoundary = .{};
    const span_scoped = testMakeSpan(&.{"AuthService::verify_access"}, 32.0, true);
    sb_prefix.recordEviction(&span_scoped, true);
    try std.testing.expect(sb_prefix.containsSymbol("AuthService::verify_access"));
    try std.testing.expect(sb_prefix.containsSymbol("AuthService"));
    try std.testing.expectEqual(@as(u32, 1), sb_prefix.evicted_symbol_count);
    try std.testing.expectEqual(@as(u32, 1), sb_prefix.evicted_critical_count);

    // Non-irreducible boilerplate must NOT pollute Bloom or counters.
    const boilerplate = testMakeSpan(&.{"helper_boilerplate_fn"}, 40.0, false);
    sb_prefix.recordEviction(&boilerplate, false);
    try std.testing.expect(!sb_prefix.containsSymbol("helper_boilerplate_fn"));
    try std.testing.expectEqual(@as(u32, 1), sb_prefix.evicted_symbol_count);

    // Overload past 512 bits -> saturation fuse latches monotonically even across mergeFrom.
    var sb_overload: SpillBoundary = .{};
    for (0..320) |i| {
        const sym = std.fmt.bufPrint(&name_buf, "OVERLOAD_SYMBOL_{d:0>4}", .{i}) catch unreachable;
        sb_overload.insertSymbol(sym);
    }
    try std.testing.expectEqual(@as(u8, 1), sb_overload.bloom_saturated_fuse);
    try std.testing.expect(sb_overload.popcount > plan.bloom_sat_max_popcount);

    var sb_merged: SpillBoundary = .{};
    sb_merged.mergeFrom(&sb_prefix);
    try std.testing.expectEqual(@as(u8, 0), sb_merged.bloom_saturated_fuse);
    sb_merged.mergeFrom(&sb_overload);
    try std.testing.expectEqual(@as(u8, 1), sb_merged.bloom_saturated_fuse);
    try std.testing.expect(sb_merged.containsSymbol("AuthService::verify_access"));
}

test "spill calibrated 5-branch fail-closed evaluation matrix" {
    var cfg: config.Config = .{};
    cfg.global_overflow_bits = 512.0;
    cfg.evicted_critical_cap = 16;
    cfg.untargeted_bits_threshold = 48.0;
    cfg.unindexed_bits_threshold = 48.0;
    cfg.noise_shed_ratio_threshold = 0.80;

    // 0. Clean within capacity.
    {
        const sb: SpillBoundary = .{};
        const dec = sb.evaluate(cfg, &.{"RETAINED_SYMBOL"});
        try std.testing.expectEqual(plan.SpillStatus.within_capacity, dec.status);
        try std.testing.expectEqual(plan.SpillReason.none, dec.reason);
        try std.testing.expect(!dec.should_escalate_to_ol);
    }

    // 5. Noise-dominated clean (high noise_shed_ratio and 0 evicted symbols).
    {
        var sb: SpillBoundary = .{};
        sb.setNoiseShedRatio(0.95);
        const dec = sb.evaluate(cfg, &.{});
        try std.testing.expectEqual(plan.SpillStatus.noise_shed, dec.status);
        try std.testing.expectEqual(plan.SpillReason.noise_dominated_clean, dec.reason);
        try std.testing.expect(!dec.should_escalate_to_ol);
    }

    // Targeted miss with dropped_bits >= 48 (but below global overflow cap) MUST NOT blindly trip!
    {
        var sb: SpillBoundary = .{};
        const ev = testMakeSpan(&.{"EVICTED_SECRET_A"}, 96.0, true);
        sb.recordEviction(&ev, true);

        const targeted_miss = sb.evaluate(cfg, &.{"RETAINED_UNRELATED_KEY"});
        try std.testing.expectEqual(plan.SpillStatus.within_capacity, targeted_miss.status);
        try std.testing.expect(!targeted_miss.should_escalate_to_ol);

        // 2. Targeted hit on evicted symbol MUST escalate!
        const targeted_hit = sb.evaluate(cfg, &.{"EVICTED_SECRET_A"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, targeted_hit.status);
        try std.testing.expectEqual(plan.SpillReason.evicted_symbol_bloom_hit, targeted_hit.reason);
        try std.testing.expect(targeted_hit.should_escalate_to_ol);

        // 4a. Untargeted query (query_symbols.len == 0) with evicted critical + >= untargeted_bits_threshold MUST escalate!
        const untargeted = sb.evaluate(cfg, &.{});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, untargeted.status);
        try std.testing.expectEqual(plan.SpillReason.unindexed_or_untargeted_eviction, untargeted.reason);
        try std.testing.expect(untargeted.should_escalate_to_ol);
    }

    // 4b. Unindexed irreducible eviction (0 symbols or synthetic hash fallback) MUST escalate even on targeted query!
    {
        var sb: SpillBoundary = .{};
        const unindexed = testMakeSpan(&.{}, 64.0, true);
        sb.recordEviction(&unindexed, true);
        try std.testing.expectEqual(@as(f32, 64.0), sb.unindexed_evicted_bits);

        const dec = sb.evaluate(cfg, &.{"SOME_QUERY_SYMBOL"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, dec.status);
        try std.testing.expectEqual(plan.SpillReason.unindexed_or_untargeted_eviction, dec.reason);
        try std.testing.expect(dec.should_escalate_to_ol);
    }
    {
        var sb: SpillBoundary = .{};
        const synth = testMakeSpan(&.{"surp:a1b2c3d4e5f6"}, 64.0, true);
        sb.recordEviction(&synth, true);
        try std.testing.expectEqual(@as(f32, 64.0), sb.unindexed_evicted_bits);
        try std.testing.expectEqual(@as(u32, 0), sb.evicted_symbol_count);

        const dec = sb.evaluate(cfg, &.{"SOME_QUERY_SYMBOL"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, dec.status);
        try std.testing.expectEqual(plan.SpillReason.unindexed_or_untargeted_eviction, dec.reason);
        try std.testing.expect(dec.should_escalate_to_ol);
    }

    // 3. Catastrophic overflow (excess_dropped_bits >= global_overflow_bits OR evicted_critical_count >= cap).
    {
        var sb: SpillBoundary = .{};
        const big = testMakeSpan(&.{"MASSIVE_SECRET"}, 600.0, true);
        sb.recordEviction(&big, true);
        const dec = sb.evaluate(cfg, &.{"UNRELATED_KEY"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, dec.status);
        try std.testing.expectEqual(plan.SpillReason.catastrophic_overflow_fuse, dec.reason);
        try std.testing.expect(dec.should_escalate_to_ol);
    }
    {
        var sb: SpillBoundary = .{};
        var name_buf: [32]u8 = undefined;
        for (0..16) |i| {
            const s = std.fmt.bufPrint(&name_buf, "CRIT_{d:0>2}", .{i}) catch unreachable;
            const sp = testMakeSpan(&.{s}, 10.0, true);
            sb.recordEviction(&sp, true);
        }
        const dec = sb.evaluate(cfg, &.{"UNRELATED_KEY"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, dec.status);
        try std.testing.expectEqual(plan.SpillReason.catastrophic_overflow_fuse, dec.reason);
        try std.testing.expect(dec.should_escalate_to_ol);
    }

    // 1. Saturated Bloom fuse MUST fail closed globally even on unseen query.
    {
        var sb: SpillBoundary = .{};
        sb.bloom_saturated_fuse = 1;
        const dec = sb.evaluate(cfg, &.{"CLEAN_QUERY"});
        try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, dec.status);
        try std.testing.expectEqual(plan.SpillReason.bloom_saturated_global, dec.reason);
        try std.testing.expect(dec.should_escalate_to_ol);
    }
}

test "spill noise_clean rejects sub-threshold unindexed critical eviction and accepts structured doc keys" {
    const cfg: config.Config = .{}; // unindexed_bits_threshold = 64.0, noise_shed_ratio_threshold = 0.80

    // Unindexed critical eviction (< 64 bits) with high noise_shed_ratio MUST NOT return .noise_shed!
    {
        var sb: SpillBoundary = .{};
        sb.setNoiseShedRatio(0.95);
        const unindexed_crit = testMakeSpan(&.{}, 32.0, true);
        sb.recordEviction(&unindexed_crit, true);
        try std.testing.expectEqual(@as(u32, 0), sb.evicted_symbol_count);
        try std.testing.expectEqual(@as(u32, 1), sb.evicted_critical_count);
        try std.testing.expectEqual(@as(f32, 32.0), sb.unindexed_evicted_bits);

        const dec_untargeted = sb.evaluate(cfg, &.{});
        try std.testing.expect(dec_untargeted.status != .noise_shed);
        try std.testing.expectEqual(plan.SpillStatus.within_capacity, dec_untargeted.status);

        const dec_targeted = sb.evaluate(cfg, &.{"SOME_QUERY_SYMBOL"});
        try std.testing.expect(dec_targeted.status != .noise_shed);
        try std.testing.expectEqual(plan.SpillStatus.within_capacity, dec_targeted.status);
    }

    // Synthetic fallback symbol (`surp:...`) below 64 bits MUST also never return .noise_shed!
    {
        var sb: SpillBoundary = .{};
        sb.setNoiseShedRatio(0.95);
        const synth_crit = testMakeSpan(&.{"surp:a1b2c3d4e5f6"}, 48.0, true);
        sb.recordEviction(&synth_crit, true);
        try std.testing.expectEqual(@as(u32, 0), sb.evicted_symbol_count);
        try std.testing.expectEqual(@as(u32, 1), sb.evicted_critical_count);

        const dec = sb.evaluate(cfg, &.{});
        try std.testing.expect(dec.status != .noise_shed);
        try std.testing.expectEqual(plan.SpillStatus.within_capacity, dec.status);
    }

    // Structured legal/document designators are NOT synthetic fallback symbols and index into Bloom cleanly.
    try std.testing.expect(!isSyntheticFallbackSymbol("article:14.2"));
    try std.testing.expect(!isSyntheticFallbackSymbol("clause:33.4"));
    try std.testing.expect(!isSyntheticFallbackSymbol("section:2.1.3"));
    try std.testing.expect(!isSyntheticFallbackSymbol("amendment:1"));
    {
        var sb: SpillBoundary = .{};
        const doc_span = testMakeSpan(&.{ "article:14.2", "clause:33.4" }, 32.0, true);
        sb.recordEviction(&doc_span, true);
        try std.testing.expectEqual(@as(u32, 2), sb.evicted_symbol_count);
        try std.testing.expectEqual(@as(f32, 0.0), sb.unindexed_evicted_bits);
        try std.testing.expect(sb.containsSymbol("article:14.2"));
        try std.testing.expect(sb.containsSymbol("clause:33.4"));
    }
}
