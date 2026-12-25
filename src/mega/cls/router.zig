//! Stage 1: O(L) 3-Regime Ambient Noise Gate, Zero-Regex 3-Channel Intrinsic
//! Semantic Salience, Single-Pass Lexical Plugins, and Unified Bloom Symbols.
const std = @import("std");
const config = @import("config.zig");
const plan = @import("plan.zig");
const tokenizer = @import("../tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const Config = config.Config;
pub const SalienceMode = config.SalienceMode;
pub const ByteSpan = tokenizer.ByteSpan;

pub const TelemetryRow = extern struct {
    nll_bits: f32,
    entropy_bits: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
};

pub const SpanKind = enum(u8) {
    intrinsic_surprisal = 0,
    intrinsic_fork = 1,
    intrinsic_violation = 2,
    secret_assignment = 3,
    auth_guard = 4,
    branch_predicate = 5,
    return_literal = 6,
    document_id = 7,
    constraint_clause = 8,
    constant = 9,
    signature = 10,
    section_heading = 11,
};

pub const CandidateSpan = struct {
    tok_start: u32,
    tok_end: u32,
    byte_start: u32,
    byte_end: u32,
    score: f32,
    excess_bits: f32,
    peak_surprisal: f32,
    fork_peak: f32,
    n_forks: u16,
    violation_ratio: f32,
    kind: SpanKind,
    is_critical: bool,
    symbol_count: u8,
    symbols: [2][64]u8,
    symbol_lens: [2]u8,

    pub fn symbolSlice(self: *const CandidateSpan, idx: usize) []const u8 {
        return self.symbols[idx][0..self.symbol_lens[idx]];
    }
};

pub const Stage1Output = struct {
    candidates: []CandidateSpan,
    is_noise: []bool,
    noise_shed_ratio: f32,
    non_noise_tokens: u32,

    pub fn deinit(self: *Stage1Output, a: Allocator) void {
        a.free(self.candidates);
        a.free(self.is_noise);
    }
};

pub const NoiseMaskResult = struct {
    is_noise: []bool,
    ambient_bpb: []f32,
    emp_bpb: []f32,
    noise_shed_ratio: f32,
    non_noise_tokens: u32,
    is_calibrated: bool,

    pub fn deinit(self: *NoiseMaskResult, a: Allocator) void {
        a.free(self.is_noise);
        a.free(self.ambient_bpb);
        a.free(self.emp_bpb);
    }
};

const max_final_candidates: usize = 256;
const emp_block_size: usize = 128;
const flank_inner: usize = 8;
const flank_outer: usize = 32;

// ---------------------------------------------------------------------------
// 1. Stack-only 2 KiB LZ77 + literal-H0 Empirical Bits-Per-Byte Estimator
// ---------------------------------------------------------------------------

inline fn hash3(b0: u8, b1: u8, b2: u8) usize {
    const v: u32 = (@as(u32, b0) << 16) | (@as(u32, b1) << 8) | @as(u32, b2);
    return @intCast(((v *% 2654435761) >> 24) & 0xFF);
}

fn h0FromCounts(counts: *const [256]u16, n: usize) f32 {
    if (n <= 1) return 0.0;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n));
    var h: f64 = 0.0;
    for (counts.*) |c| {
        if (c == 0) continue;
        const p: f64 = @as(f64, @floatFromInt(c)) * inv_n;
        h -= p * @log2(p);
    }
    return @floatCast(@max(0.0, h));
}

inline fn binaryEntropyF64(p_in: f64) f64 {
    if (p_in <= 1e-9 or p_in >= 1.0 - 1e-9) return 0.0;
    return -(p_in * @log2(p_in) + (1.0 - p_in) * @log2(1.0 - p_in));
}

/// Strictly stack-only (2 KiB tables: counts[256]u16 + head[256]u16 + prev[512]u16)
/// LZ77 + literal-H0 estimator for a `<= 512` byte block, clamped by `H0(block)`.
fn estimateEmpiricalBpbBlock(block: []const u8) f32 {
    const n = block.len;
    if (n <= 1) return 0.0;
    std.debug.assert(n <= emp_block_size);

    // Exact 2 KiB stack footprint: 512 B + 512 B + 1024 B = 2048 B.
    var counts: [256]u16 = @splat(0);
    var head: [256]u16 = @splat(0xFFFF);
    var prev: [emp_block_size]u16 = @splat(0xFFFF);

    for (block) |b| counts[b] += 1;
    const h0_all = h0FromCounts(&counts, n);
    if (n < 16 or h0_all <= 1e-4) return std.math.clamp(h0_all, 0.0, 8.0);

    // Reuse `counts` to accumulate literal byte frequencies during LZ77 parsing.
    @memset(&counts, 0);

    var n_lit: usize = 0;
    var n_match: usize = 0;
    var match_bits: f64 = 0.0;

    var i: usize = 0;
    while (i < n) {
        if (i + 3 <= n) {
            const h = hash3(block[i], block[i + 1], block[i + 2]);
            var cand: u16 = head[h];
            var best_len: usize = 0;
            var best_dist: usize = 0;
            var steps: usize = 0;
            const max_m = @min(@as(usize, 64), n - i);

            while (cand != 0xFFFF and steps < 8) : (steps += 1) {
                const pos: usize = cand;
                if (pos >= i) break;
                const dist = i - pos;
                if (block[pos] == block[i] and block[pos + 1] == block[i + 1] and block[pos + 2] == block[i + 2]) {
                    var mlen: usize = 3;
                    while (mlen < max_m and block[pos + mlen] == block[i + mlen]) : (mlen += 1) {}
                    if (mlen > best_len) {
                        best_len = mlen;
                        best_dist = dist;
                        if (best_len == max_m) break;
                    }
                }
                cand = prev[pos];
            }

            if (best_len >= 4 or (best_len == 3 and best_dist <= 128)) {
                const ins_end = @min(i + best_len, n - 2);
                var p = i;
                while (p < ins_end) : (p += 1) {
                    const hp = hash3(block[p], block[p + 1], block[p + 2]);
                    prev[p] = head[hp];
                    head[hp] = @intCast(p);
                }
                n_match += 1;
                const d_bits = @log2(@as(f64, @floatFromInt(best_dist))) + 1.5;
                const l_bits = @log2(@as(f64, @floatFromInt(best_len - 2))) + 2.0;
                match_bits += d_bits + l_bits;
                i += best_len;
                continue;
            }

            prev[i] = head[h];
            head[h] = @intCast(i);
        }

        counts[block[i]] += 1;
        n_lit += 1;
        i += 1;
    }

    const lit_h0: f64 = @as(f64, h0FromCounts(&counts, n_lit));
    const lit_bits: f64 = @as(f64, @floatFromInt(n_lit)) * lit_h0;
    const n_tok = n_lit + n_match;
    const flag_bits: f64 = if (n_lit > 0 and n_match > 0)
        @as(f64, @floatFromInt(n_tok)) * binaryEntropyF64(@as(f64, @floatFromInt(n_match)) / @as(f64, @floatFromInt(n_tok)))
    else
        0.0;
    const lz_bpb: f32 = @floatCast((flag_bits + lit_bits + match_bits) / @as(f64, @floatFromInt(n)));
    return std.math.clamp(@min(lz_bpb, h0_all), 0.0, 8.0);
}

/// Zero-allocation stack-only empirical bits-per-byte estimator (`<= 2 KiB` stack).
/// Evaluates `<= 512 B` blocks directly; for larger slices computes length-weighted
/// 512 B block average (using full trailing window for short tails).
pub fn estimateEmpiricalBpb(block: []const u8) f32 {
    if (block.len <= emp_block_size) return estimateEmpiricalBpbBlock(block);
    var weighted: f64 = 0.0;
    var offset: usize = 0;
    while (offset < block.len) {
        const end = @min(block.len, offset + emp_block_size);
        const len = end - offset;
        const win = if (len < emp_block_size) block[block.len - emp_block_size ..] else block[offset..end];
        weighted += @as(f64, estimateEmpiricalBpbBlock(win)) * @as(f64, @floatFromInt(len));
        offset = end;
    }
    return std.math.clamp(@as(f32, @floatCast(weighted / @as(f64, @floatFromInt(block.len)))), 0.0, 8.0);
}

// ---------------------------------------------------------------------------
// 2. Structural Noise Flood Scanner (Minified JS + Lockfile Hash Floods)
// ---------------------------------------------------------------------------

inline fn isAsciiSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

inline fn isHexChar(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

inline fn isBase64Char(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '+' or c == '/';
}

inline fn isIdentByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

inline fn asciiLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn containsIgnoreCase(haystack: []const u8, needle_lower: []const u8) bool {
    if (needle_lower.len == 0 or haystack.len < needle_lower.len) return false;
    const limit = haystack.len - needle_lower.len;
    var i: usize = 0;
    outer: while (i <= limit) : (i += 1) {
        for (needle_lower, 0..) |nc, j| {
            if (asciiLower(haystack[i + j]) != nc) continue :outer;
        }
        return true;
    }
    return false;
}

fn containsWordIgnoreCase(haystack: []const u8, word_lower: []const u8) bool {
    if (word_lower.len == 0 or haystack.len < word_lower.len) return false;
    const limit = haystack.len - word_lower.len;
    var i: usize = 0;
    outer: while (i <= limit) : (i += 1) {
        if (i > 0 and isIdentByte(haystack[i - 1])) continue;
        const after = i + word_lower.len;
        if (after < haystack.len and isIdentByte(haystack[after])) continue;
        for (word_lower, 0..) |nc, j| {
            if (asciiLower(haystack[i + j]) != nc) continue :outer;
        }
        return true;
    }
    return false;
}

fn containsWordExact(haystack: []const u8, word: []const u8) bool {
    if (word.len == 0 or haystack.len < word.len) return false;
    const limit = haystack.len - word.len;
    var i: usize = 0;
    while (i <= limit) : (i += 1) {
        if (i > 0 and isIdentByte(haystack[i - 1])) continue;
        const after = i + word.len;
        if (after < haystack.len and isIdentByte(haystack[after])) continue;
        if (std.mem.eql(u8, haystack[i..after], word)) return true;
    }
    return false;
}

fn isMinifiedLine(raw_line: []const u8) bool {
    if (raw_line.len < 300) return false;
    var ws: usize = 0;
    for (raw_line) |b| {
        if (b == ' ' or b == '\t') ws += 1;
    }
    return ws * 25 < raw_line.len;
}

fn hasLongHexOrBase64Run(s: []const u8) bool {
    var hex_run: usize = 0;
    var b64_run: usize = 0;
    for (s) |c| {
        if (isHexChar(c)) {
            hex_run += 1;
            if (hex_run >= 48) return true;
        } else {
            hex_run = 0;
        }
        if (isBase64Char(c)) {
            b64_run += 1;
            if (b64_run >= 64) return true;
        } else {
            b64_run = 0;
        }
    }
    return false;
}

fn isLockfileHashLine(stripped: []const u8) bool {
    if (stripped.len == 0) return false;
    const has_hash_kw = blk: {
        const kws = [_][]const u8{ "sha256", "sha512", "sha384", "integrity", "checksum", "resolved" };
        for (kws) |kw| {
            if (containsIgnoreCase(stripped, kw)) {
                if (std.mem.indexOfAny(u8, stripped, ":=") != null) break :blk true;
            }
        }
        break :blk false;
    };
    const is_hash_sig = has_hash_kw or hasLongHexOrBase64Run(stripped);
    if (!is_hash_sig) return false;
    // Never classify a short clean secret assignment line (without "sha") as lockfile noise.
    if (stripped.len < 90 and !containsIgnoreCase(stripped, "sha")) {
        if (parseSecretAssignment(stripped) != null) return false;
    }
    return true;
}

const LineNoiseInfo = struct {
    start: usize,
    end: usize,
    is_minified: bool,
    is_hash: bool,
};

fn detectStructuralNoiseMask(a: Allocator, source_bytes: []const u8) ![]u8 {
    const n = source_bytes.len;
    const mask = try a.alloc(u8, n);
    @memset(mask, 0);
    if (n == 0) return mask;

    var lines: std.ArrayList(LineNoiseInfo) = .empty;
    defer lines.deinit(a);

    var pos: usize = 0;
    while (pos < n) {
        const start = pos;
        const nl = std.mem.indexOfScalarPos(u8, source_bytes, pos, '\n');
        const end = if (nl) |p| p + 1 else n;
        pos = end;
        const raw = source_bytes[start..end];
        const stripped = std.mem.trim(u8, raw, " \t\r\n");
        try lines.append(a, .{
            .start = start,
            .end = end,
            .is_minified = isMinifiedLine(raw),
            .is_hash = isLockfileHashLine(stripped),
        });
    }

    for (lines.items) |ln| {
        if (ln.is_minified) @memset(mask[ln.start..ln.end], 1);
    }

    // Mark lockfile hash floods only when sustained (>= 2 hash lines within <= 2 gap, >= 120 B).
    var i: usize = 0;
    while (i < lines.items.len) {
        if (!lines.items[i].is_hash) {
            i += 1;
            continue;
        }
        const run_start = i;
        var last_hash = i;
        var hash_count: usize = 0;
        var gap: usize = 0;
        var j = i;
        while (j < lines.items.len) : (j += 1) {
            if (lines.items[j].is_hash) {
                hash_count += 1;
                last_hash = j;
                gap = 0;
            } else {
                gap += 1;
                if (gap > 2) break;
            }
        }
        const run_end = last_hash + 1;
        const total_span = lines.items[last_hash].end - lines.items[run_start].start;
        if (hash_count >= 2 and total_span >= 120) {
            for (lines.items[run_start..run_end]) |ln| {
                if (ln.is_hash) @memset(mask[ln.start..ln.end], 1);
            }
        }
        i = @max(run_end, i + 1);
    }
    return mask;
}

// ---------------------------------------------------------------------------
// 3. Stage-1 Precheck & 3-Regime Ambient Noise Gate
// ---------------------------------------------------------------------------

inline fn sanitizeNonNeg(v: f32) f32 {
    return if (std.math.isFinite(v) and v > 0.0) v else 0.0;
}

inline fn clamp01(v: f32) f32 {
    return if (std.math.isFinite(v)) std.math.clamp(v, 0.0, 1.0) else 0.0;
}

inline fn clampedSpanBounds(sp: ByteSpan, src_len: usize) struct { s: usize, e: usize } {
    const s = @min(@as(usize, sp.start), src_len);
    const e = @min(@max(@as(usize, sp.end), s), src_len);
    return .{ .s = s, .e = e };
}

inline fn spanLen(sp: ByteSpan, src_len: usize) u32 {
    const b = clampedSpanBounds(sp, src_len);
    return @intCast(@min(b.e - b.s, std.math.maxInt(u32)));
}

/// Precheck which Stage-1 prefill chunks (`cfg.chunk_size`) are guaranteed interior
/// sustained noise so Stage 1 can skip `lm_head` telemetry on pure-noise chunks.
pub fn precheckNoiseChunks(
    a: Allocator,
    cfg: Config,
    spans: []const ByteSpan,
    source_bytes: []const u8,
) ![]bool {
    const n = spans.len;
    if (n == 0) return a.alloc(bool, 0);

    const cs: usize = @max(@as(usize, 1), @as(usize, cfg.chunk_size));
    const n_chunks = (n + cs - 1) / cs;
    const out = try a.alloc(bool, n_chunks);
    @memset(out, false);
    if (source_bytes.len < 256) return out;

    const use_struct = cfg.salience_mode != .intrinsic;
    const struct_mask: ?[]u8 = if (use_struct) try detectStructuralNoiseMask(a, source_bytes) else null;
    defer if (struct_mask) |sm| a.free(sm);

    var struct_pref: ?[]u32 = null;
    defer if (struct_pref) |sp| a.free(sp);
    if (struct_mask) |sm| {
        const pref = try a.alloc(u32, source_bytes.len + 1);
        pref[0] = 0;
        for (sm, 0..) |v, idx| pref[idx + 1] = pref[idx] + v;
        struct_pref = pref;
    }

    const safe_thr = cfg.tau_noise_bpb + 0.25;
    const margin: usize = 256;

    for (0..n_chunks) |ci| {
        const t0 = ci * cs;
        const t1 = @min(n, t0 + cs);
        var b0: usize = source_bytes.len;
        var b1: usize = 0;
        for (spans[t0..t1]) |sp| {
            const b = clampedSpanBounds(sp, source_bytes.len);
            if (b.e > b.s) {
                if (b.s < b0) b0 = b.s;
                if (b.e > b1) b1 = b.e;
            }
        }
        if (b1 <= b0 or b1 - b0 < 256) continue;

        const check_lo = b0 -| margin;
        const check_hi = @min(source_bytes.len, b1 + margin);

        var all_struct = false;
        if (struct_pref) |pref| {
            const ones = pref[check_hi] - pref[check_lo];
            if (ones == check_hi - check_lo) all_struct = true;
        }
        if (all_struct) {
            out[ci] = true;
            continue;
        }

        // Verify every 512 B block across chunk + flanking margins exceeds safe empirical threshold.
        var all_noisy = true;
        var cur = check_lo;
        while (cur < check_hi) {
            const blk_end = @min(check_hi, cur + emp_block_size);
            const win = if (blk_end - cur < emp_block_size and check_hi - check_lo >= emp_block_size)
                source_bytes[check_hi - emp_block_size .. check_hi]
            else
                source_bytes[cur..blk_end];
            if (estimateEmpiricalBpbBlock(win) <= safe_thr) {
                all_noisy = false;
                break;
            }
            cur = blk_end;
        }
        out[ci] = all_noisy;
    }

    return out;
}

/// 3-Regime Ambient Noise Gate:
/// - Exact flanking-window `sum(surp) / sum(bytes)` with `f64` prefix sums & exact `spans` byte lengths.
/// - `eff_bpb = min(model_flank_bpb, emp_bpb)`.
/// - Forward+backward boundary snap (`eff_tok_bpb >= tau_noise_bpb`) eliminating fringe leakage.
/// - Unit-consistent calibration guard: `mean(nll_bits)` vs `0.72 * log2(vocab_size)`.
pub fn computeNoiseMask(
    a: Allocator,
    cfg: Config,
    telemetry: []const TelemetryRow,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    vocab_size: u32,
) !NoiseMaskResult {
    const n = telemetry.len;
    if (spans.len != n) return error.LengthMismatch;

    const is_noise = try a.alloc(bool, n);
    errdefer a.free(is_noise);
    const ambient_bpb = try a.alloc(f32, n);
    errdefer a.free(ambient_bpb);
    const emp_bpb = try a.alloc(f32, n);
    errdefer a.free(emp_bpb);

    if (n == 0) {
        return .{
            .is_noise = is_noise,
            .ambient_bpb = ambient_bpb,
            .emp_bpb = emp_bpb,
            .noise_shed_ratio = 0.0,
            .non_noise_tokens = 0,
            .is_calibrated = false,
        };
    }

    // 1. Block-level empirical bpb on raw source_bytes (<= 512 B blocks, zero-heap LZ77+H0).
    const src_len = source_bytes.len;
    const n_blocks: usize = if (src_len > 0) (src_len + emp_block_size - 1) / emp_block_size else 0;
    const blk_rates = try a.alloc(f32, n_blocks);
    defer a.free(blk_rates);

    for (0..n_blocks) |bi| {
        const b0 = bi * emp_block_size;
        const b1 = @min(src_len, b0 + emp_block_size);
        const c_len = b1 - b0;
        const win = if (c_len < emp_block_size and src_len >= emp_block_size)
            source_bytes[src_len - emp_block_size .. src_len]
        else
            source_bytes[b0..b1];
        if (win.len < 16) {
            blk_rates[bi] = @min(estimateEmpiricalBpbBlock(win), 3.0);
        } else {
            blk_rates[bi] = estimateEmpiricalBpbBlock(win);
        }
    }

    const tok_bytes = try a.alloc(u32, n);
    defer a.free(tok_bytes);
    const tok_block = try a.alloc(usize, n);
    defer a.free(tok_block);

    for (0..n) |t| {
        const b = clampedSpanBounds(spans[t], src_len);
        tok_bytes[t] = @intCast(@min(b.e - b.s, std.math.maxInt(u32)));
        if (n_blocks > 0) {
            const mid = @min(src_len - 1, b.s + (b.e - b.s) / 2);
            const bi = mid / emp_block_size;
            tok_block[t] = bi;
            emp_bpb[t] = blk_rates[bi];
        } else {
            tok_block[t] = 0;
            emp_bpb[t] = 3.0;
        }
    }

    // 2. f64 prefix sums of surprisal (bits) and exact token byte widths (zero f32 drift at 128k).
    const pref_surp = try a.alloc(f64, n + 1);
    defer a.free(pref_surp);
    const pref_bytes = try a.alloc(f64, n + 1);
    defer a.free(pref_bytes);

    pref_surp[0] = 0.0;
    pref_bytes[0] = 0.0;
    for (0..n) |t| {
        const s_t: f64 = if (t == 0) 0.0 else @as(f64, sanitizeNonNeg(telemetry[t].nll_bits));
        const b_t: f64 = if (t == 0) 0.0 else @as(f64, @floatFromInt(tok_bytes[t]));
        pref_surp[t + 1] = pref_surp[t] + s_t;
        pref_bytes[t + 1] = pref_bytes[t] + b_t;
    }

    // Unit-consistent calibration guard: mean(nll_bits) per token vs 0.72 * log2(vocab_size).
    const max_ent_bits: f64 = @log2(@as(f64, @floatFromInt(@max(vocab_size, 2))));
    const mean_nll_tok: f64 = if (n > 1) pref_surp[n] / @as(f64, @floatFromInt(n - 1)) else 0.0;
    const is_calibrated: bool = (n > 1) and (max_ent_bits > 0.0) and (mean_nll_tok < 0.72 * max_ent_bits);
    const global_model_bpb: f64 = if (pref_bytes[n] > 0.0) pref_surp[n] / pref_bytes[n] else 0.0;

    // 3. Flanking-window model rate `sum(surp) / sum(bytes)` & `eff_bpb = min(model_flank_bpb, emp_bpb)`.
    var any_noise = false;
    for (0..n) |t| {
        const l_lo = t -| flank_outer;
        const l_hi = t -| flank_inner;
        const l_cnt = l_hi - l_lo;
        const l_b = pref_bytes[l_hi] - pref_bytes[l_lo];
        const l_rate: f64 = if (l_cnt >= 8 and l_b >= 8.0)
            (pref_surp[l_hi] - pref_surp[l_lo]) / l_b
        else
            std.math.inf(f64);

        const r_lo = @min(n, t + flank_inner + 1);
        const r_hi = @min(n, t + flank_outer + 1);
        const r_cnt = r_hi - r_lo;
        const r_b = pref_bytes[r_hi] - pref_bytes[r_lo];
        const r_rate: f64 = if (r_cnt >= 8 and r_b >= 8.0)
            (pref_surp[r_hi] - pref_surp[r_lo]) / r_b
        else
            std.math.inf(f64);

        const min_flank = @min(l_rate, r_rate);
        const model_flank_bpb: f32 = if (n >= 2 * flank_inner and std.math.isFinite(min_flank))
            @floatCast(min_flank)
        else
            @floatCast(global_model_bpb);

        const eff = @min(model_flank_bpb, emp_bpb[t]);
        ambient_bpb[t] = eff;
        const noisy = eff > cfg.tau_noise_bpb;
        is_noise[t] = noisy;
        if (noisy) any_noise = true;
    }

    // 4. Optional structural sustained noise mask (minified JS + lockfile hash floods) in hybrid/plugins modes.
    if (cfg.salience_mode != .intrinsic and src_len > 0) {
        const smask = try detectStructuralNoiseMask(a, source_bytes);
        defer a.free(smask);
        const spref = try a.alloc(u32, src_len + 1);
        defer a.free(spref);
        spref[0] = 0;
        for (smask, 0..) |v, idx| spref[idx + 1] = spref[idx] + v;
        for (0..n) |t| {
            const b = clampedSpanBounds(spans[t], src_len);
            if (b.e > b.s) {
                const ones = spref[b.e] - spref[b.s];
                if (ones * 2 >= (b.e - b.s)) {
                    ambient_bpb[t] = @max(ambient_bpb[t], cfg.tau_noise_bpb + 2.0);
                    is_noise[t] = true;
                    any_noise = true;
                }
            }
        }
    }

    // 5. Forward + backward boundary snap (`eff_tok_bpb >= tau_noise_bpb`) so 48-token noise fringes never leak!
    if (any_noise and n > 1) {
        const tau = cfg.tau_noise_bpb;
        const dip_floor = tau * 0.70;

        // Forward snap from noise cores across trailing noise fringe.
        var i: usize = 1;
        while (i < n) : (i += 1) {
            if (!is_noise[i] and is_noise[i - 1] and tok_bytes[i] > 0) {
                const eff_fwd = snapTokBpb(telemetry, emp_bpb, blk_rates, tok_bytes, tok_block, i, is_calibrated, .forward);
                if (eff_fwd >= tau) {
                    is_noise[i] = true;
                    ambient_bpb[i] = @max(ambient_bpb[i], tau + 0.1);
                } else if (eff_fwd >= dip_floor and i + 1 < n and tok_bytes[i + 1] > 0) {
                    const eff_next = snapTokBpb(telemetry, emp_bpb, blk_rates, tok_bytes, tok_block, i + 1, is_calibrated, .forward);
                    if (eff_next >= tau) {
                        is_noise[i] = true;
                        ambient_bpb[i] = @max(ambient_bpb[i], tau + 0.1);
                    }
                }
            }
        }

        // Backward snap from noise cores across leading noise fringe.
        var j: usize = n - 1;
        while (j > 0) {
            j -= 1;
            if (!is_noise[j] and is_noise[j + 1] and tok_bytes[j] > 0) {
                const eff_bwd = if (j == 0)
                    emp_bpb[0]
                else
                    snapTokBpb(telemetry, emp_bpb, blk_rates, tok_bytes, tok_block, j, is_calibrated, .backward);
                if (eff_bwd >= tau) {
                    is_noise[j] = true;
                    ambient_bpb[j] = @max(ambient_bpb[j], tau + 0.1);
                } else if (j > 0 and eff_bwd >= dip_floor and tok_bytes[j - 1] > 0) {
                    const eff_prev = if (j - 1 == 0)
                        emp_bpb[0]
                    else
                        snapTokBpb(telemetry, emp_bpb, blk_rates, tok_bytes, tok_block, j - 1, is_calibrated, .backward);
                    if (eff_prev >= tau) {
                        is_noise[j] = true;
                        ambient_bpb[j] = @max(ambient_bpb[j], tau + 0.1);
                    }
                }
            }
        }
    }

    var non_noise_count: u32 = 0;
    for (is_noise) |noisy| {
        if (!noisy) non_noise_count += 1;
    }
    const noise_shed_ratio: f32 = @as(f32, @floatFromInt(n - @as(usize, non_noise_count))) / @as(f32, @floatFromInt(n));

    return .{
        .is_noise = is_noise,
        .ambient_bpb = ambient_bpb,
        .emp_bpb = emp_bpb,
        .noise_shed_ratio = noise_shed_ratio,
        .non_noise_tokens = non_noise_count,
        .is_calibrated = is_calibrated,
    };
}

const SnapDir = enum { forward, backward };

inline fn snapTokBpb(
    telemetry: []const TelemetryRow,
    emp_bpb: []const f32,
    blk_rates: []const f32,
    tok_bytes: []const u32,
    tok_block: []const usize,
    idx: usize,
    is_calibrated: bool,
    dir: SnapDir,
) f32 {
    if (!is_calibrated) return emp_bpb[idx];
    const tb: f32 = @floatFromInt(@max(@as(u32, 1), tok_bytes[idx]));
    const tok_model = sanitizeNonNeg(telemetry[idx].nll_bits) / tb;
    if (blk_rates.len == 0) return tok_model;
    const bi = tok_block[idx];
    const adj = switch (dir) {
        .forward => if (bi > 0) @max(emp_bpb[idx], blk_rates[bi - 1]) else emp_bpb[idx],
        .backward => if (bi + 1 < blk_rates.len) @max(emp_bpb[idx], blk_rates[bi + 1]) else emp_bpb[idx],
    };
    return @min(tok_model, adj);
}

// ---------------------------------------------------------------------------
// 4. Unified Zero-Regex Lexical Symbol Extractor (shared with Stage 3 & Stage 4)
// ---------------------------------------------------------------------------

inline fn isLexSymChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '-';
}

const LexSymQual = struct {
    qualifies: bool,
    priority: u8,
};

fn classifyLexicalSymbol(tok: []const u8, before_double_colon: bool) LexSymQual {
    if (tok.len < 4) return .{ .qualifies = false, .priority = 0 };
    var has_lower = false;
    var has_upper = false;
    var has_upper_after_first = false;
    var has_digit = false;
    var has_underscore = false;
    var has_hyphen = false;

    for (tok, 0..) |c, idx| {
        if (c >= 'a' and c <= 'z') {
            has_lower = true;
        } else if (c >= 'A' and c <= 'Z') {
            has_upper = true;
            if (idx > 0) has_upper_after_first = true;
        } else if (c >= '0' and c <= '9') {
            has_digit = true;
        } else if (c == '_') {
            has_underscore = true;
        } else if (c == '-') {
            has_hyphen = true;
        }
    }

    const has_alpha = has_lower or has_upper;
    if (!has_alpha and !has_digit) return .{ .qualifies = false, .priority = 0 };

    // True mixed CamelCase requires an uppercase letter after index 0 (ignores plain Title Case prose).
    const is_mixed_camel = has_lower and has_upper_after_first;
    const qualifies = has_digit or has_underscore or has_hyphen or is_mixed_camel or (before_double_colon and has_alpha);
    if (!qualifies) return .{ .qualifies = false, .priority = 0 };

    const prio: u8 = if (has_alpha and has_digit and (has_hyphen or has_underscore or tok.len >= 12))
        4
    else if (has_alpha and has_digit)
        3
    else if (has_underscore or has_hyphen or is_mixed_camel)
        2
    else
        1;
    return .{ .qualifies = true, .priority = prio };
}

fn copySymbolBuf(dst: *[64]u8, src: []const u8) u8 {
    const len: usize = @min(src.len, 64);
    @memcpy(dst[0..len], src[0..len]);
    if (len < 64) @memset(dst[len..], 0);
    return @intCast(len);
}

fn spanAddSymbol(cand: *CandidateSpan, sym: []const u8) void {
    const clean = std.mem.trim(u8, sym, " \t\r\n");
    if (clean.len == 0) return;
    const clamped = clean[0..@min(clean.len, 64)];
    for (0..cand.symbol_count) |idx| {
        if (std.mem.eql(u8, cand.symbolSlice(idx), clamped)) return;
    }
    if (cand.symbol_count < 2) {
        const slot = cand.symbol_count;
        cand.symbol_lens[slot] = copySymbolBuf(&cand.symbols[slot], clamped);
        cand.symbol_count += 1;
    }
}

const doc_designator_keywords = [_][]const u8{
    "article",
    "clause",
    "section",
    "schedule",
    "exhibit",
    "appendix",
    "amendment",
};

const DocDesignatorMatch = struct {
    len: u8,
    next_pos: usize,
};

inline fn isDocDesignatorNumChar(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '.';
}

/// Zero-regex byte scanner matching a structured legal/document designator at `text[pos]`:
/// case-insensitive keyword (`Article`, `Clause`, `Section`, `Schedule`, `Exhibit`,
/// `Appendix`, `Amendment`) followed by horizontal whitespace (` ` / `\t`) and a dotted
/// alphanumeric number `[0-9]+[0-9A-Za-z.]*` (stripping trailing `.` if any).
/// Formats canonical lowercase `<keyword>:<number>` (`<= 64` bytes), e.g. `"article:14.2"`.
fn parseDocDesignatorAt(text: []const u8, pos: usize, out_buf: *[64]u8) ?DocDesignatorMatch {
    if (pos > 0 and isIdentByte(text[pos - 1])) return null;

    var matched_kw: []const u8 = "";
    for (doc_designator_keywords) |kw| {
        if (kw.len >= text.len - pos) continue;
        const after = text[pos + kw.len];
        if (after != ' ' and after != '\t') continue;

        var ok = true;
        for (kw, 0..) |kc, j| {
            if (asciiLower(text[pos + j]) != kc) {
                ok = false;
                break;
            }
        }
        if (ok) {
            matched_kw = kw;
            break;
        }
    }
    if (matched_kw.len == 0) return null;

    var cur = pos + matched_kw.len;
    while (cur < text.len and (text[cur] == ' ' or text[cur] == '\t')) : (cur += 1) {}
    if (cur >= text.len) return null;
    if (text[cur] < '0' or text[cur] > '9') return null;

    const num_start = cur;
    while (cur < text.len and isDocDesignatorNumChar(text[cur])) : (cur += 1) {}
    const scan_end = cur;

    var num_end = scan_end;
    while (num_end > num_start and text[num_end - 1] == '.') : (num_end -= 1) {}
    if (num_end <= num_start) return null;

    const max_num_len: usize = 64 - matched_kw.len - 1;
    var take_len: usize = @min(num_end - num_start, max_num_len);
    while (take_len > 0 and text[num_start + take_len - 1] == '.') : (take_len -= 1) {}
    if (take_len == 0) return null;

    @memcpy(out_buf[0..matched_kw.len], matched_kw);
    out_buf[matched_kw.len] = ':';
    for (0..take_len) |j| {
        out_buf[matched_kw.len + 1 + j] = asciiLower(text[num_start + j]);
    }
    const total_len: usize = matched_kw.len + 1 + take_len;
    if (total_len < 64) @memset(out_buf[total_len..], 0);
    return .{
        .len = @intCast(total_len),
        .next_pos = scan_end,
    };
}

fn considerLexSym(
    out_syms: *[2][64]u8,
    out_lens: *[2]u8,
    best_prios: *[2]u8,
    count: *u8,
    sym: []const u8,
    prio: u8,
) void {
    const clamped = sym[0..@min(sym.len, 64)];
    if (clamped.len == 0) return;

    // Deduplicate against currently selected slots (upgrading priority if higher).
    for (0..count.*) |k| {
        if (std.mem.eql(u8, out_syms[k][0..out_lens[k]], clamped)) {
            if (prio > best_prios[k]) {
                best_prios[k] = prio;
                if (k == 1 and best_prios[1] > best_prios[0]) {
                    std.mem.swap([64]u8, &out_syms[0], &out_syms[1]);
                    std.mem.swap(u8, &out_lens[0], &out_lens[1]);
                    std.mem.swap(u8, &best_prios[0], &best_prios[1]);
                }
            }
            return;
        }
    }

    if (count.* < 2) {
        const slot = count.*;
        out_lens[slot] = copySymbolBuf(&out_syms[slot], clamped);
        best_prios[slot] = prio;
        count.* += 1;
        if (count.* == 2 and best_prios[1] > best_prios[0]) {
            std.mem.swap([64]u8, &out_syms[0], &out_syms[1]);
            std.mem.swap(u8, &out_lens[0], &out_lens[1]);
            std.mem.swap(u8, &best_prios[0], &best_prios[1]);
        }
    } else if (prio > best_prios[1]) {
        out_lens[1] = copySymbolBuf(&out_syms[1], clamped);
        best_prios[1] = prio;
        if (best_prios[1] > best_prios[0]) {
            std.mem.swap([64]u8, &out_syms[0], &out_syms[1]);
            std.mem.swap(u8, &out_lens[0], &out_lens[1]);
            std.mem.swap(u8, &best_prios[0], &best_prios[1]);
        }
    }
}

/// Zero-regex byte scanner extracting up to 2 canonical Bloom identifiers:
/// high-priority structured legal/document designators (`article:14.2`, `clause:33.4`,
/// `section:2.1.3`, `schedule:*`, `exhibit:*`, `appendix:*`, `amendment:*`) plus
/// `[A-Za-z0-9_-]` identifiers (`len >= 4`, containing a digit, `_`, `-`, or mixed
/// CamelCase, plus enclosing identifiers immediately before `::`).
pub fn extractLexicalSymbols(
    text: []const u8,
    out_syms: *[2][64]u8,
    out_lens: *[2]u8,
) u8 {
    out_lens.* = .{ 0, 0 };
    @memset(&out_syms[0], 0);
    @memset(&out_syms[1], 0);

    var best_prios: [2]u8 = .{ 0, 0 };
    var count: u8 = 0;

    // Pass 1: High-priority structured document designators (priority 5 > max lexical priority 4).
    {
        var i: usize = 0;
        while (i < text.len) {
            const c = asciiLower(text[i]);
            if (c == 'a' or c == 'c' or c == 's' or c == 'e') {
                var sym_buf: [64]u8 = undefined;
                if (parseDocDesignatorAt(text, i, &sym_buf)) |m| {
                    considerLexSym(out_syms, out_lens, &best_prios, &count, sym_buf[0..m.len], 5);
                    i = m.next_pos;
                    continue;
                }
            }
            i += 1;
        }
    }

    if (count == 2 and best_prios[1] >= 5) return count;

    // Pass 2: General canonical lexical identifiers (priorities 1..4).
    var i: usize = 0;
    while (i < text.len) {
        if (!isLexSymChar(text[i])) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < text.len and isLexSymChar(text[i])) : (i += 1) {}
        const before_dc = i + 1 < text.len and text[i] == ':' and text[i + 1] == ':';
        const trimmed = std.mem.trim(u8, text[start..i], "-");
        const q = classifyLexicalSymbol(trimmed, before_dc);
        if (!q.qualifies) continue;

        considerLexSym(out_syms, out_lens, &best_prios, &count, trimmed, q.priority);
    }

    return count;
}

/// Multi-symbol variant of `extractLexicalSymbols` for query-side Bloom lookups.
/// Extracts up to 64 distinct canonical identifiers (structured legal/document
/// designators such as `article:14.2` / `clause:33.4`, plus `lhs::rhs` scoped pairs
/// and their enclosing `lhs` identifier). Free with `freeQuerySymbols`.
pub fn extractQuerySymbols(a: Allocator, text: []const u8) ![][]u8 {
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |s| a.free(s);
        list.deinit(a);
    }

    const pushUnique = struct {
        fn f(alloc: Allocator, dst: *std.ArrayList([]u8), sym: []const u8) !void {
            if (dst.items.len >= 64) return;
            const clamped = sym[0..@min(sym.len, 64)];
            if (clamped.len == 0) return;
            for (dst.items) |ex| {
                if (std.mem.eql(u8, ex, clamped)) return;
            }
            const copy = try alloc.dupe(u8, clamped);
            errdefer alloc.free(copy);
            try dst.append(alloc, copy);
        }
    }.f;

    // Pass 1: Structured legal/document designators (emitted first with high priority).
    {
        var i: usize = 0;
        while (i < text.len and list.items.len < 64) {
            const c = asciiLower(text[i]);
            if (c == 'a' or c == 'c' or c == 's' or c == 'e') {
                var sym_buf: [64]u8 = undefined;
                if (parseDocDesignatorAt(text, i, &sym_buf)) |m| {
                    try pushUnique(a, &list, sym_buf[0..m.len]);
                    i = m.next_pos;
                    continue;
                }
            }
            i += 1;
        }
    }

    // Pass 2: General canonical lexical identifiers and `lhs::rhs` scoped pairs.
    var i: usize = 0;
    while (i < text.len and list.items.len < 64) {
        if (!isLexSymChar(text[i])) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < text.len and isLexSymChar(text[i])) : (i += 1) {}
        const before_dc = i + 1 < text.len and text[i] == ':' and text[i + 1] == ':';
        const trimmed = std.mem.trim(u8, text[start..i], "-");
        const q = classifyLexicalSymbol(trimmed, before_dc);
        if (q.qualifies) {
            try pushUnique(a, &list, trimmed);
        }
        // Also capture exact scoped `lhs::rhs` symbol when present in queries.
        if (before_dc and trimmed.len >= 4) {
            const rhs_start = i + 2;
            var rhs_end = rhs_start;
            while (rhs_end < text.len and isLexSymChar(text[rhs_end])) : (rhs_end += 1) {}
            const rhs = std.mem.trim(u8, text[rhs_start..rhs_end], "-");
            if (rhs.len >= 2 and trimmed.len + 2 + rhs.len <= 64) {
                var scoped_buf: [64]u8 = undefined;
                const scoped = std.fmt.bufPrint(&scoped_buf, "{s}::{s}", .{ trimmed, rhs }) catch "";
                if (scoped.len > 0) try pushUnique(a, &list, scoped);
            }
        }
    }

    return list.toOwnedSlice(a);
}

pub fn freeQuerySymbols(a: Allocator, syms: [][]u8) void {
    for (syms) |s| a.free(s);
    a.free(syms);
}

fn writeHashFallbackSymbol(out: *[64]u8, prefix: []const u8, token_ids: []const u32) u8 {
    var h: u64 = 0xcbf29ce484222325;
    for (token_ids) |tid| {
        const bytes = std.mem.asBytes(&tid);
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
    }
    h ^= h >> 30;
    h *%= 0xbf58476d1ce4e5b9;
    h ^= h >> 27;
    h *%= 0x94d049bb133111eb;
    h ^= h >> 31;
    @memset(out, 0);
    const s = std.fmt.bufPrint(out, "{s}:{x:0>12}", .{ prefix, h & 0xFFFF_FFFF_FFFF }) catch "";
    return @intCast(s.len);
}

// ---------------------------------------------------------------------------
// 5. Zero-Regex 3-Channel MinimalSemanticSalience + 64-Token Block-Max Index
// ---------------------------------------------------------------------------

const BlockMaxIndex = struct {
    const block_size: usize = 64;

    scores: []f32,
    block_max: []f32,
    block_arg: []u32,

    fn init(a: Allocator, src: []const f32, is_noise: []const bool) !BlockMaxIndex {
        const n = src.len;
        const scores = try a.alloc(f32, n);
        errdefer a.free(scores);
        const nb = (n + block_size - 1) / block_size;
        const block_max = try a.alloc(f32, nb);
        errdefer a.free(block_max);
        const block_arg = try a.alloc(u32, nb);
        errdefer a.free(block_arg);

        for (0..nb) |b| {
            const lo = b * block_size;
            const hi = @min(n, lo + block_size);
            var best_v: f32 = 0.0;
            var best_i: u32 = @intCast(lo);
            for (lo..hi) |idx| {
                const v = if (is_noise[idx]) 0.0 else sanitizeNonNeg(src[idx]);
                scores[idx] = v;
                if (v > best_v) {
                    best_v = v;
                    best_i = @intCast(idx);
                }
            }
            block_max[b] = best_v;
            block_arg[b] = best_i;
        }
        return .{ .scores = scores, .block_max = block_max, .block_arg = block_arg };
    }

    fn deinit(self: *BlockMaxIndex, a: Allocator) void {
        a.free(self.scores);
        a.free(self.block_max);
        a.free(self.block_arg);
    }

    fn findMax(self: *const BlockMaxIndex) struct { val: f32, pos: usize } {
        var best_v: f32 = 0.0;
        var best_p: usize = 0;
        for (self.block_max, self.block_arg) |mv, mp| {
            if (mv > best_v) {
                best_v = mv;
                best_p = mp;
            }
        }
        return .{ .val = best_v, .pos = best_p };
    }

    fn suppressRange(self: *BlockMaxIndex, lo_in: usize, hi_in: usize) void {
        const n = self.scores.len;
        const lo = @min(lo_in, n);
        const hi = @min(hi_in, n);
        if (lo >= hi) return;
        @memset(self.scores[lo..hi], 0.0);

        const b_lo = lo / block_size;
        const b_hi = (hi - 1) / block_size;
        for (b_lo..b_hi + 1) |b| {
            const blo = b * block_size;
            const bhi = @min(n, blo + block_size);
            if (lo <= blo and hi >= bhi) {
                self.block_max[b] = 0.0;
                self.block_arg[b] = @intCast(blo);
            } else {
                var best_v: f32 = 0.0;
                var best_i: u32 = @intCast(blo);
                for (blo..bhi) |idx| {
                    const v = self.scores[idx];
                    if (v > best_v) {
                        best_v = v;
                        best_i = @intCast(idx);
                    }
                }
                self.block_max[b] = best_v;
                self.block_arg[b] = best_i;
            }
        }
    }
};

/// O(L) sliding window integral using f64 prefix sums with filled boundary ramps
/// (no edge-zero blind spots at document start/end).
fn slidingWindowSum(a: Allocator, vals: []const f32, window: usize) ![]f32 {
    const n = vals.len;
    const out = try a.alloc(f32, n);
    if (n == 0) return out;
    const w = @max(@as(usize, 1), @min(window, n));
    const half_w = w / 2;
    const pref = try a.alloc(f64, n + 1);
    defer a.free(pref);

    pref[0] = 0.0;
    for (vals, 0..) |v, idx| pref[idx + 1] = pref[idx] + @as(f64, sanitizeNonNeg(v));

    for (0..n) |i| {
        const lo = i -| half_w;
        const hi = @min(n, i + (w - half_w));
        out[i] = @floatCast(@max(0.0, pref[hi] - pref[lo]));
    }
    return out;
}

/// Strictly O(L) zero-heap histogram quantile on non-noise entries in `[0, max_val]`.
fn nonNoiseQuantile(vals: []const f32, is_noise: []const bool, skip_first: bool, max_val: f32, q: f32) f32 {
    var hist: [512]u32 = @splat(0);
    var total: u32 = 0;
    const scale: f32 = 511.0 / max_val;
    const start_idx: usize = if (skip_first and vals.len > 1) 1 else 0;
    for (start_idx..vals.len) |i| {
        if (is_noise[i]) continue;
        const v = std.math.clamp(sanitizeNonNeg(vals[i]), 0.0, max_val);
        const bin: usize = @intFromFloat(@round(v * scale));
        hist[@min(bin, 511)] += 1;
        total += 1;
    }
    if (total == 0) return 0.0;
    const target: u32 = @intFromFloat(@floor(@as(f32, @floatFromInt(total - 1)) * std.math.clamp(q, 0.0, 1.0)));
    var acc: u32 = 0;
    for (hist, 0..) |c, bin| {
        acc += c;
        if (acc > target) return (@as(f32, @floatFromInt(bin)) / 511.0) * max_val;
    }
    return max_val;
}

fn computeForkScore(row: TelemetryRow) f32 {
    const ent = sanitizeNonNeg(row.entropy_bits);
    const p1 = clamp01(row.p1);
    const p2 = clamp01(row.p2);
    const p3 = clamp01(row.p3);
    const p4 = clamp01(row.p4);

    if (ent > 3.8 or p2 < 0.10) return 0.0;

    const m2: f64 = @min(1.0, @as(f64, p1) + @as(f64, p2));
    var f_bi: f64 = 0.0;
    if (p2 > 1e-6 and m2 > 1e-9) {
        const q2 = std.math.clamp(@as(f64, p2) / m2, 1e-7, 1.0 - 1e-7);
        f_bi = (m2 * m2) * binaryEntropyF64(q2);
    }

    // 3/4-way oligomodal closed-set fork bonus: M_4^3 * H(top4 / M_4) / log2(4).
    const top4 = [_]f64{ p1, p2, p3, p4 };
    const m4: f64 = @min(1.0, top4[0] + top4[1] + top4[2] + top4[3]);
    var f_oligo: f64 = 0.0;
    if (m4 > 1e-9) {
        var h4: f64 = 0.0;
        for (top4) |pj| {
            if (pj <= 1e-9) continue;
            const qj = std.math.clamp(pj / m4, 1e-9, 1.0);
            h4 -= qj * @log2(qj);
        }
        const h4_norm = @max(0.0, h4) / 2.0; // log2(4) = 2.0
        f_oligo = (m4 * m4 * m4) * h4_norm;
    }

    return @floatCast(@max(f_bi, f_oligo));
}

fn computeViolationRatio(row: TelemetryRow) f32 {
    const p1 = clamp01(row.p1);
    const nll = sanitizeNonNeg(row.nll_bits);
    const ent = sanitizeNonNeg(row.entropy_bits);
    if (p1 < 0.25 or nll < 3.0 or ent > 4.5) return 0.0;
    const p_target: f64 = @max(@as(f64, 1e-9), @exp2(-@min(@as(f64, nll), 30.0)));
    return @floatCast(@min(@as(f64, 1e6), @as(f64, p1) / p_target));
}

fn adaptiveExpandSpan(
    center: usize,
    core_half: usize,
    active: []const bool,
    is_noise: []const bool,
) struct { t0: usize, t1: usize } {
    const n = is_noise.len;
    const max_w: usize = 28;
    const bridge: usize = 3;
    const pad: usize = 3;

    var t0 = center -| core_half;
    var t1 = @min(n, center + core_half + 1);

    // Expand left while salient tokens continue (bridging gaps <= 4).
    var gap: usize = 0;
    var best_left = t0;
    var cur = t0;
    while (cur > 0 and (t1 - (cur - 1)) <= max_w) {
        cur -= 1;
        if (is_noise[cur]) break;
        if (active[cur]) {
            best_left = cur;
            gap = 0;
        } else {
            gap += 1;
            if (gap > bridge) break;
        }
    }
    t0 = best_left;

    // Expand right similarly.
    gap = 0;
    var best_right = t1;
    cur = t1;
    while (cur < n and (cur - t0) < max_w) : (cur += 1) {
        if (is_noise[cur]) break;
        if (active[cur]) {
            best_right = cur + 1;
            gap = 0;
        } else {
            gap += 1;
            if (gap > bridge) break;
        }
    }
    t1 = best_right;

    // Compact context padding on both sides within max_w.
    const avail = max_w -| (t1 - t0);
    const pad_left = @min(pad, avail / 2);
    const pad_right = @min(pad, avail -| pad_left);
    t0 = t0 -| pad_left;
    t1 = @min(n, t1 + pad_right);

    // Trim any Regime-3 noise tokens from edges.
    while (t0 < t1 and is_noise[t0]) : (t0 += 1) {}
    while (t1 > t0 and is_noise[t1 - 1]) : (t1 -= 1) {}

    return .{ .t0 = t0, .t1 = t1 };
}

const IntrinsicSignals = struct {
    surp: []f32,
    excess_spike: []f32,
    macro_excess: []f32,
    micro_excess: []f32,
    fork_score: []f32,
    viol_ratio: []f32,
    eff_fork_thr: f32,
    is_calibrated: bool,

    fn deinit(self: *IntrinsicSignals, a: Allocator) void {
        a.free(self.surp);
        a.free(self.excess_spike);
        a.free(self.macro_excess);
        a.free(self.micro_excess);
        a.free(self.fork_score);
        a.free(self.viol_ratio);
    }
};

fn buildIntrinsicSignals(
    a: Allocator,
    telemetry: []const TelemetryRow,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    noise: *const NoiseMaskResult,
    vocab_size: u32,
) !IntrinsicSignals {
    const n = telemetry.len;
    const surp = try a.alloc(f32, n);
    errdefer a.free(surp);
    const excess_spike = try a.alloc(f32, n);
    errdefer a.free(excess_spike);
    const fork_score = try a.alloc(f32, n);
    errdefer a.free(fork_score);
    const viol_ratio = try a.alloc(f32, n);
    errdefer a.free(viol_ratio);

    // Token 0 has no causal left context -> surprisal[0] = 0.0 (no duplication bug).
    var nn_surp_sum: f64 = 0.0;
    var nn_surp_cnt: usize = 0;
    for (0..n) |t| {
        const s: f32 = if (t == 0) 0.0 else sanitizeNonNeg(telemetry[t].nll_bits);
        surp[t] = s;
        if (t > 0 and !noise.is_noise[t]) {
            nn_surp_sum += @as(f64, s);
            nn_surp_cnt += 1;
        }
    }

    // Calibration guard evaluated on non-noise tokens in bits/token vs 0.72 * log2(vocab_size).
    const max_ent_bits: f64 = @log2(@as(f64, @floatFromInt(@max(vocab_size, 2))));
    const is_calibrated: bool = if (nn_surp_cnt > 0 and max_ent_bits > 0.0)
        (nn_surp_sum / @as(f64, @floatFromInt(nn_surp_cnt))) < 0.72 * max_ent_bits
    else
        noise.is_calibrated;

    // Cold-start-safe baseline cap from global non-noise median surprisal (bits/token).
    const global_med = nonNoiseQuantile(surp, noise.is_noise, true, 32.0, 0.50);
    const baseline_cap: f32 = @max(@as(f32, 2.0), 1.5 * global_med + 0.5);

    const src_len = source_bytes.len;
    for (0..n) |t| {
        if (t == 0 or noise.is_noise[t]) {
            excess_spike[t] = 0.0;
            fork_score[t] = 0.0;
            viol_ratio[t] = 0.0;
            continue;
        }
        const tb: f32 = @floatFromInt(@max(@as(u32, 1), spanLen(spans[t], src_len)));
        const baseline = @min(noise.ambient_bpb[t] * tb, baseline_cap);
        excess_spike[t] = @max(0.0, surp[t] - baseline);
        if (is_calibrated) {
            fork_score[t] = computeForkScore(telemetry[t]);
            viol_ratio[t] = computeViolationRatio(telemetry[t]);
        } else {
            fork_score[t] = 0.0;
            viol_ratio[t] = 0.0;
        }
    }

    const fork_p75 = if (noise.non_noise_tokens >= 4)
        nonNoiseQuantile(fork_score, noise.is_noise, true, 1.0, 0.75)
    else
        0.0;
    const eff_fork_thr = @max(@as(f32, 0.42), fork_p75 + 0.18);

    const macro_excess = try slidingWindowSum(a, excess_spike, 24);
    errdefer a.free(macro_excess);
    const micro_excess = try slidingWindowSum(a, excess_spike, 6);
    errdefer a.free(micro_excess);

    return .{
        .surp = surp,
        .excess_spike = excess_spike,
        .macro_excess = macro_excess,
        .micro_excess = micro_excess,
        .fork_score = fork_score,
        .viol_ratio = viol_ratio,
        .eff_fork_thr = eff_fork_thr,
        .is_calibrated = is_calibrated,
    };
}

const SpanStats = struct {
    excess_bits: f32,
    peak_surprisal: f32,
    fork_peak: f32,
    n_forks: u16,
    violation_ratio: f32,
    byte_start: u32,
    byte_end: u32,
};

fn computeSpanStats(
    t0: usize,
    t1: usize,
    sig: *const IntrinsicSignals,
    spans: []const ByteSpan,
    is_noise: []const bool,
    src_len: usize,
) SpanStats {
    var exc: f64 = 0.0;
    var peak_s: f32 = 0.0;
    var f_peak: f32 = 0.0;
    var nf: u16 = 0;
    var v_peak: f32 = 0.0;
    var b_start: u32 = @intCast(@min(src_len, std.math.maxInt(u32)));
    var b_end: u32 = 0;
    var any_byte = false;

    for (t0..t1) |t| {
        const b = clampedSpanBounds(spans[t], src_len);
        if (b.e > b.s) {
            const bs: u32 = @intCast(@min(b.s, std.math.maxInt(u32)));
            const be: u32 = @intCast(@min(b.e, std.math.maxInt(u32)));
            if (!any_byte or bs < b_start) b_start = bs;
            if (!any_byte or be > b_end) b_end = be;
            any_byte = true;
        }
        if (is_noise[t]) continue;
        exc += @as(f64, sig.excess_spike[t]);
        if (sig.surp[t] > peak_s) peak_s = sig.surp[t];
        if (sig.fork_score[t] > f_peak) f_peak = sig.fork_score[t];
        if (sig.fork_score[t] >= sig.eff_fork_thr and nf < std.math.maxInt(u16)) nf += 1;
        if (sig.viol_ratio[t] > v_peak) v_peak = sig.viol_ratio[t];
    }
    if (!any_byte) {
        const fallback = if (t0 < spans.len) @min(spans[t0].start, @as(u32, @intCast(@min(src_len, std.math.maxInt(u32))))) else 0;
        b_start = fallback;
        b_end = fallback;
    }
    return .{
        .excess_bits = @floatCast(exc),
        .peak_surprisal = peak_s,
        .fork_peak = f_peak,
        .n_forks = nf,
        .violation_ratio = v_peak,
        .byte_start = b_start,
        .byte_end = b_end,
    };
}

fn populateIntrinsicSymbols(
    cand: *CandidateSpan,
    token_ids: []const u32,
    source_bytes: []const u8,
) void {
    cand.symbol_count = 0;
    cand.symbol_lens = .{ 0, 0 };
    @memset(&cand.symbols[0], 0);
    @memset(&cand.symbols[1], 0);

    const b0 = @min(@as(usize, cand.byte_start), source_bytes.len);
    const b1 = @min(@max(@as(usize, cand.byte_end), b0), source_bytes.len);
    if (b1 > b0) {
        cand.symbol_count = extractLexicalSymbols(source_bytes[b0..b1], &cand.symbols, &cand.symbol_lens);
    }
    if (cand.symbol_count == 0) {
        const prefix: []const u8 = switch (cand.kind) {
            .intrinsic_fork => "fork",
            .intrinsic_violation => "viol",
            else => "surp",
        };
        const t0 = @min(@as(usize, cand.tok_start), token_ids.len);
        const t1 = @min(@max(@as(usize, cand.tok_end), t0), token_ids.len);
        cand.symbol_lens[0] = writeHashFallbackSymbol(&cand.symbols[0], prefix, token_ids[t0..t1]);
        cand.symbol_count = 1;
    }
}

fn hasRealLexicalSymbol(cand: *const CandidateSpan) bool {
    const cnt: usize = @min(@as(usize, cand.symbol_count), 2);
    for (0..cnt) |i| {
        const s = cand.symbolSlice(i);
        if (s.len == 0) continue;
        if (std.mem.startsWith(u8, s, "surp:") or
            std.mem.startsWith(u8, s, "fork:") or
            std.mem.startsWith(u8, s, "viol:") or
            std.mem.startsWith(u8, s, "site:"))
        {
            continue;
        }
        return true;
    }
    return false;
}

fn candidateScoreDesc(_: void, a_item: CandidateSpan, b_item: CandidateSpan) bool {
    if (a_item.score != b_item.score) return a_item.score > b_item.score;
    return a_item.tok_start < b_item.tok_start;
}

fn extractIntrinsicCandidates(
    a: Allocator,
    token_ids: []const u32,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    sig: *const IntrinsicSignals,
    is_noise: []const bool,
) !std.ArrayList(CandidateSpan) {
    var raw: std.ArrayList(CandidateSpan) = .empty;
    errdefer raw.deinit(a);
    const n = token_ids.len;
    if (n == 0 or !sig.is_calibrated) return raw;

    const min_span_toks: usize = @min(@as(usize, 3), n);
    const active = try a.alloc(bool, n);
    defer a.free(active);
    const expand_fork = @max(@as(f32, 0.38), sig.eff_fork_thr * 0.90);
    for (0..n) |t| {
        active[t] = !is_noise[t] and (sig.excess_spike[t] >= 1.50 or sig.fork_score[t] >= expand_fork or sig.viol_ratio[t] >= 6.0);
    }

    const scale_peaks: usize = @min(@as(usize, 64), 20 + n / 1024);

    // Channel A1: Macro sliding-window excess surprisal (w=24).
    {
        var idx = try BlockMaxIndex.init(a, sig.macro_excess, is_noise);
        defer idx.deinit(a);
        for (0..scale_peaks) |_| {
            const pk = idx.findMax();
            if (pk.val < 18.0) break;
            const rng = adaptiveExpandSpan(pk.pos, 6, active, is_noise);
            idx.suppressRange(rng.t0, rng.t1);
            if (rng.t1 - rng.t0 < min_span_toks) {
                idx.suppressRange(pk.pos, pk.pos + 1);
                continue;
            }
            const st = computeSpanStats(rng.t0, rng.t1, sig, spans, is_noise, source_bytes.len);
            const exc = @max(pk.val, st.excess_bits);
            const density = st.excess_bits / @as(f32, @floatFromInt(@max(@as(usize, 1), rng.t1 - rng.t0)));
            const cold_factor: f32 = if (rng.t0 < 16 and density < 3.0) 0.72 else 1.0;
            var cand: CandidateSpan = .{
                .tok_start = @intCast(rng.t0),
                .tok_end = @intCast(rng.t1),
                .byte_start = st.byte_start,
                .byte_end = st.byte_end,
                .score = (70.0 + @min(exc, 120.0)) * cold_factor,
                .excess_bits = exc,
                .peak_surprisal = st.peak_surprisal,
                .fork_peak = st.fork_peak,
                .n_forks = st.n_forks,
                .violation_ratio = st.violation_ratio,
                .kind = .intrinsic_surprisal,
                .is_critical = false,
                .symbol_count = 0,
                .symbols = undefined,
                .symbol_lens = .{ 0, 0 },
            };
            populateIntrinsicSymbols(&cand, token_ids, source_bytes);
            cand.is_critical = hasRealLexicalSymbol(&cand) and exc >= 120.0 and density >= 4.5;
            try raw.append(a, cand);
        }
    }

    // Channel C: Violated-expectation flips (`R_t = p1 / p_target`).
    // Cap `viol_ratio` cleanly at 64.0 so unbounded single-token probability spikes (1e6+)
    // never bulldoze high-density secrets, document IDs, or multi-token surprisal spans.
    {
        var idx = try BlockMaxIndex.init(a, sig.viol_ratio, is_noise);
        defer idx.deinit(a);
        const viol_peaks: usize = @min(@as(usize, 24), 12 + n / 2048);
        for (0..viol_peaks) |_| {
            const pk = idx.findMax();
            if (pk.val < 12.0) break;
            const rng = adaptiveExpandSpan(pk.pos, 2, active, is_noise);
            idx.suppressRange(rng.t0, rng.t1);
            if (rng.t1 - rng.t0 < min_span_toks) {
                idx.suppressRange(pk.pos, pk.pos + 1);
                continue;
            }
            const st = computeSpanStats(rng.t0, rng.t1, sig, spans, is_noise, source_bytes.len);
            const v_clamped = @min(pk.val, @as(f32, 64.0));
            const score = 60.0 + 10.0 * @log2(1.0 + v_clamped) + 0.50 * @min(st.excess_bits, 80.0);
            var cand: CandidateSpan = .{
                .tok_start = @intCast(rng.t0),
                .tok_end = @intCast(rng.t1),
                .byte_start = st.byte_start,
                .byte_end = st.byte_end,
                .score = score,
                .excess_bits = @max(st.excess_bits, sig.surp[pk.pos] * 2.0),
                .peak_surprisal = st.peak_surprisal,
                .fork_peak = st.fork_peak,
                .n_forks = st.n_forks,
                .violation_ratio = @max(st.violation_ratio, pk.val),
                .kind = .intrinsic_violation,
                .is_critical = false,
                .symbol_count = 0,
                .symbols = undefined,
                .symbol_lens = .{ 0, 0 },
            };
            populateIntrinsicSymbols(&cand, token_ids, source_bytes);
            try raw.append(a, cand);
        }
    }

    // Channel A2: Micro sliding-window excess surprisal (w=6) — primary zero-regex detector for
    // high-entropy passkeys, UUIDs, and rare identifiers.
    {
        var idx = try BlockMaxIndex.init(a, sig.micro_excess, is_noise);
        defer idx.deinit(a);
        for (0..scale_peaks) |_| {
            const pk = idx.findMax();
            if (pk.val < 12.0) break;
            const rng = adaptiveExpandSpan(pk.pos, 3, active, is_noise);
            idx.suppressRange(rng.t0, rng.t1);
            if (rng.t1 - rng.t0 < min_span_toks) {
                idx.suppressRange(pk.pos, pk.pos + 1);
                continue;
            }
            const st = computeSpanStats(rng.t0, rng.t1, sig, spans, is_noise, source_bytes.len);
            const score = 95.0 + 2.5 * @min(pk.val, 60.0) + 0.65 * @min(st.excess_bits, 100.0);
            var cand: CandidateSpan = .{
                .tok_start = @intCast(rng.t0),
                .tok_end = @intCast(rng.t1),
                .byte_start = st.byte_start,
                .byte_end = st.byte_end,
                .score = score,
                .excess_bits = @max(pk.val, st.excess_bits),
                .peak_surprisal = st.peak_surprisal,
                .fork_peak = st.fork_peak,
                .n_forks = st.n_forks,
                .violation_ratio = st.violation_ratio,
                .kind = .intrinsic_surprisal,
                .is_critical = false,
                .symbol_count = 0,
                .symbols = undefined,
                .symbol_lens = .{ 0, 0 },
            };
            populateIntrinsicSymbols(&cand, token_ids, source_bytes);
            cand.is_critical = hasRealLexicalSymbol(&cand) and pk.val >= 30.0;
            try raw.append(a, cand);
        }
    }

    // Channel B: Bimodal / oligomodal closed-set decision forks.
    {
        const fork_excess = try a.alloc(f32, n);
        defer a.free(fork_excess);
        for (0..n) |t| fork_excess[t] = @max(0.0, sig.fork_score[t] - sig.eff_fork_thr);

        const fork_win = try slidingWindowSum(a, fork_excess, 8);
        defer a.free(fork_win);

        const fork_rank = try a.alloc(f32, n);
        defer a.free(fork_rank);
        for (0..n) |t| {
            if (!is_noise[t] and sig.fork_score[t] >= sig.eff_fork_thr) {
                fork_rank[t] = sig.fork_score[t] + 0.50 * fork_win[t] + 0.04 * @min(sig.micro_excess[t], 24.0);
            } else {
                fork_rank[t] = 0.0;
            }
        }

        var idx = try BlockMaxIndex.init(a, fork_rank, is_noise);
        defer idx.deinit(a);
        const fork_peaks: usize = @min(@as(usize, 32), 16 + n / 2048);
        for (0..fork_peaks) |_| {
            const pk = idx.findMax();
            if (pk.val <= 0.0) break;
            const f_peak = sig.fork_score[pk.pos];
            if (f_peak < sig.eff_fork_thr) {
                idx.suppressRange(pk.pos, pk.pos + 1);
                continue;
            }
            const rng = adaptiveExpandSpan(pk.pos, 2, active, is_noise);
            idx.suppressRange(rng.t0, rng.t1);
            if (rng.t1 - rng.t0 < min_span_toks) {
                idx.suppressRange(pk.pos, pk.pos + 1);
                continue;
            }
            const st = computeSpanStats(rng.t0, rng.t1, sig, spans, is_noise, source_bytes.len);
            const score = 82.0 + 42.0 * f_peak + 10.0 * @as(f32, @floatFromInt(@min(st.n_forks, 5))) + 0.65 * @min(st.excess_bits, 80.0);
            var cand: CandidateSpan = .{
                .tok_start = @intCast(rng.t0),
                .tok_end = @intCast(rng.t1),
                .byte_start = st.byte_start,
                .byte_end = st.byte_end,
                .score = score,
                .excess_bits = @max(st.excess_bits, 12.0 * f_peak),
                .peak_surprisal = st.peak_surprisal,
                .fork_peak = @max(st.fork_peak, f_peak),
                .n_forks = @max(st.n_forks, 1),
                .violation_ratio = st.violation_ratio,
                .kind = .intrinsic_fork,
                .is_critical = false,
                .symbol_count = 0,
                .symbols = undefined,
                .symbol_lens = .{ 0, 0 },
            };
            populateIntrinsicSymbols(&cand, token_ids, source_bytes);
            cand.is_critical = hasRealLexicalSymbol(&cand) and f_peak >= 0.72 and st.n_forks >= 3 and st.excess_bits >= 12.0;
            try raw.append(a, cand);
        }
    }

    // Merge adjacent (gap <= 3) and deduplicate overlapping (>= 45%) spans, highest score wins.
    const merged = try mergeAndDedupIntrinsic(a, raw.items, token_ids, spans, source_bytes, sig, is_noise);
    raw.deinit(a);
    return merged;
}

fn mergeAndDedupIntrinsic(
    a: Allocator,
    items: []CandidateSpan,
    token_ids: []const u32,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    sig: *const IntrinsicSignals,
    is_noise: []const bool,
) !std.ArrayList(CandidateSpan) {
    var kept: std.ArrayList(CandidateSpan) = .empty;
    errdefer kept.deinit(a);
    if (items.len == 0) return kept;

    std.mem.sort(CandidateSpan, items, {}, candidateScoreDesc);

    const gap_lim: u32 = 3;
    const max_merge_w: u32 = 40;

    for (items) |cur| {
        var absorbed = false;
        for (kept.items) |*ex| {
            const inter_hi = @min(cur.tok_end, ex.tok_end);
            const inter_lo = @max(cur.tok_start, ex.tok_start);
            const inter: u32 = if (inter_hi > inter_lo) inter_hi - inter_lo else 0;
            const min_len: u32 = @max(@as(u32, 1), @min(cur.tok_end - cur.tok_start, ex.tok_end - ex.tok_start));
            const is_heavy_ovl = inter > 0 and (@as(f32, @floatFromInt(inter)) / @as(f32, @floatFromInt(min_len))) >= 0.45;
            const is_adj = cur.tok_start <= ex.tok_end + gap_lim and ex.tok_start <= cur.tok_end + gap_lim;

            if (is_heavy_ovl or is_adj) {
                const ns = @min(ex.tok_start, cur.tok_start);
                const ne = @max(ex.tok_end, cur.tok_end);
                const multi_bonus: f32 = if (cur.kind != ex.kind) 14.0 else 0.0;
                if (ne - ns <= max_merge_w) {
                    ex.tok_start = ns;
                    ex.tok_end = ne;
                    const st = computeSpanStats(ns, ne, sig, spans, is_noise, source_bytes.len);
                    ex.byte_start = st.byte_start;
                    ex.byte_end = st.byte_end;
                    ex.score += multi_bonus;
                    ex.excess_bits = @max(@max(ex.excess_bits, cur.excess_bits), st.excess_bits);
                    ex.peak_surprisal = @max(@max(ex.peak_surprisal, cur.peak_surprisal), st.peak_surprisal);
                    ex.fork_peak = @max(@max(ex.fork_peak, cur.fork_peak), st.fork_peak);
                    ex.n_forks = @max(@max(ex.n_forks, cur.n_forks), st.n_forks);
                    ex.violation_ratio = @max(@max(ex.violation_ratio, cur.violation_ratio), st.violation_ratio);
                    ex.is_critical = ex.is_critical or cur.is_critical;
                    populateIntrinsicSymbols(ex, token_ids, source_bytes);
                    absorbed = true;
                    break;
                } else if (is_heavy_ovl) {
                    ex.score += multi_bonus;
                    ex.excess_bits = @max(ex.excess_bits, cur.excess_bits);
                    ex.peak_surprisal = @max(ex.peak_surprisal, cur.peak_surprisal);
                    ex.fork_peak = @max(ex.fork_peak, cur.fork_peak);
                    ex.n_forks = @max(ex.n_forks, cur.n_forks);
                    ex.violation_ratio = @max(ex.violation_ratio, cur.violation_ratio);
                    ex.is_critical = ex.is_critical or cur.is_critical;
                    absorbed = true;
                    break;
                }
            }
        }
        if (!absorbed) try kept.append(a, cur);
    }

    std.mem.sort(CandidateSpan, kept.items, {}, candidateScoreDesc);
    if (kept.items.len > 64) kept.shrinkRetainingCapacity(64);
    return kept;
}

// ---------------------------------------------------------------------------
// 6. Zero-Regex Single-Pass Lexical Plugins (Code SiteTable + DocumentSalience)
// ---------------------------------------------------------------------------

const RawSite = struct {
    byte_start: u32,
    byte_end: u32,
    priority: f32,
    kind: SpanKind,
    is_critical: bool,
    sym_count: u8,
    syms: [2][64]u8,
    sym_lens: [2]u8,

    fn addSym(self: *RawSite, s: []const u8) void {
        const clean = std.mem.trim(u8, s, " \t\r\n");
        if (clean.len == 0 or self.sym_count >= 2) return;
        const clamped = clean[0..@min(clean.len, 64)];
        for (0..self.sym_count) |k| {
            if (std.mem.eql(u8, self.syms[k][0..self.sym_lens[k]], clamped)) return;
        }
        self.sym_lens[self.sym_count] = copySymbolBuf(&self.syms[self.sym_count], clamped);
        self.sym_count += 1;
    }
};

fn isUuid36(s: []const u8) bool {
    if (s.len != 36) return false;
    if (s[8] != '-' or s[13] != '-' or s[18] != '-' or s[23] != '-') return false;
    for (s, 0..) |c, idx| {
        if (idx == 8 or idx == 13 or idx == 18 or idx == 23) continue;
        if (!isHexChar(c)) return false;
    }
    return true;
}

fn countUniqueCaseFold(s: []const u8) usize {
    var seen: [256]bool = @splat(false);
    var count: usize = 0;
    for (s) |c| {
        const lo = asciiLower(c);
        if (!seen[lo]) {
            seen[lo] = true;
            count += 1;
        }
    }
    return count;
}

fn looksLikeHighEntropyLiteral(val: []const u8) bool {
    if (val.len < 12) return false;
    if (isUuid36(val)) return true;

    // 16..64 contiguous hex chars with non-trivial entropy.
    if (val.len >= 16 and val.len <= 64) {
        var all_hex = true;
        for (val) |c| {
            if (!isHexChar(c)) {
                all_hex = false;
                break;
            }
        }
        if (all_hex) {
            const uniq = countUniqueCaseFold(val);
            return uniq >= 4 and (uniq * 5 >= val.len);
        }
    }

    // Prefixed / underscored / hyphenated tokens containing a high-entropy segment.
    if (std.mem.indexOfAny(u8, val, "_-") != null) {
        var it = std.mem.tokenizeAny(u8, val, "_-");
        while (it.next()) |seg| {
            if (seg.len >= 8 and seg.len <= 64) {
                var all_h = true;
                for (seg) |c| {
                    if (!isHexChar(c)) {
                        all_h = false;
                        break;
                    }
                }
                if (all_h and countUniqueCaseFold(seg) >= 3) return true;
            }
            if (seg.len >= 14) {
                var has_d = false;
                var has_a = false;
                var seen: [256]bool = @splat(false);
                var uniq: usize = 0;
                for (seg) |c| {
                    if (c >= '0' and c <= '9') has_d = true;
                    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z')) has_a = true;
                    if (!seen[c]) {
                        seen[c] = true;
                        uniq += 1;
                    }
                }
                if (has_d and has_a and uniq >= 8) return true;
            }
        }
        return false;
    }

    // 16+ char mixed-case + digit high-entropy token.
    if (val.len >= 16) {
        var has_lo = false;
        var has_hi = false;
        var has_d = false;
        var seen: [256]bool = @splat(false);
        var uniq: usize = 0;
        for (val) |c| {
            if (c >= 'a' and c <= 'z') has_lo = true;
            if (c >= 'A' and c <= 'Z') has_hi = true;
            if (c >= '0' and c <= '9') has_d = true;
            if (!seen[c]) {
                seen[c] = true;
                uniq += 1;
            }
        }
        return has_lo and has_hi and has_d and uniq >= 10;
    }
    return false;
}

fn hasSecretNameHint(name: []const u8) bool {
    const hints = [_][]const u8{
        "secret", "token",   "uuid",     "apikey", "api_key", "key",      "salt",
        "nonce",  "canary",  "digest",   "hmac",   "seed",    "password", "passwd",
        "auth",   "credential", "signature",
    };
    for (hints) |h| {
        if (containsIgnoreCase(name, h)) return true;
    }
    return false;
}

fn hasAuthGuardKeyword(s: []const u8) bool {
    const prefixes = [_][]const u8{
        "auth", "is_admin", "permission", "verify_", "check_", "require_",
    };
    for (prefixes) |kw| {
        if (containsPrefixTokenIgnoreCase(s, kw)) return true;
    }
    const words = [_][]const u8{
        "rbac", "jwt", "csrf", "oauth", "hmac", "encrypt", "decrypt", "cipher", "tls", "ssl",
    };
    for (words) |w| {
        if (containsWordIgnoreCase(s, w)) return true;
    }
    if (containsIgnoreCase(s, "forbid") and containsIgnoreCase(s, "unsafe_code")) return true;
    return false;
}

fn containsPrefixTokenIgnoreCase(haystack: []const u8, prefix_lower: []const u8) bool {
    if (haystack.len < prefix_lower.len) return false;
    const limit = haystack.len - prefix_lower.len;
    var i: usize = 0;
    outer: while (i <= limit) : (i += 1) {
        if (i > 0 and isIdentByte(haystack[i - 1])) continue;
        for (prefix_lower, 0..) |nc, j| {
            if (asciiLower(haystack[i + j]) != nc) continue :outer;
        }
        return true;
    }
    return false;
}

fn parseIdentAt(s: []const u8, pos: usize) ?struct { ident: []const u8, end: usize } {
    if (pos >= s.len) return null;
    const c0 = s[pos];
    if (!((c0 >= 'a' and c0 <= 'z') or (c0 >= 'A' and c0 <= 'Z') or c0 == '_')) return null;
    var i = pos + 1;
    while (i < s.len and isIdentByte(s[i])) : (i += 1) {}
    return .{ .ident = s[pos..i], .end = i };
}

fn skipWs(s: []const u8, pos: usize) usize {
    var i = pos;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t')) : (i += 1) {}
    return i;
}

fn matchKwSpace(s: []const u8, pos: usize, kw: []const u8) ?usize {
    if (pos + kw.len > s.len) return null;
    if (!std.mem.eql(u8, s[pos .. pos + kw.len], kw)) return null;
    const after = pos + kw.len;
    if (after < s.len and isIdentByte(s[after])) return null;
    return after;
}

/// Match `fn`/`def`/`pub fn`/`class`/`struct`/`function`/`func` signature and return identifier name.
fn parseSignatureName(stripped: []const u8) ?[]const u8 {
    var pos: usize = 0;
    // Strip optional visibility/qualifier modifiers (`pub`, `pub(...)`, `export`, `async`, `inline`, `static`).
    while (pos < stripped.len) {
        if (matchKwSpace(stripped, pos, "pub")) |after| {
            var p = skipWs(stripped, after);
            if (p < stripped.len and stripped[p] == '(') {
                if (std.mem.indexOfScalarPos(u8, stripped, p, ')')) |rp| {
                    p = skipWs(stripped, rp + 1);
                } else return null;
            }
            pos = p;
            continue;
        }
        var advanced = false;
        for ([_][]const u8{ "export", "async", "inline", "static", "extern" }) |mod| {
            if (matchKwSpace(stripped, pos, mod)) |after| {
                pos = skipWs(stripped, after);
                advanced = true;
                break;
            }
        }
        if (!advanced) break;
    }

    for ([_][]const u8{ "def", "class", "fn", "struct", "function", "func" }) |kw| {
        if (matchKwSpace(stripped, pos, kw)) |after| {
            const name_pos = skipWs(stripped, after);
            if (name_pos == after) continue;
            if (parseIdentAt(stripped, name_pos)) |id| return id.ident;
        }
    }
    return null;
}

const SecretAssign = struct {
    var_name: []const u8,
    value: []const u8,
};

fn parseSecretAssignment(stripped: []const u8) ?SecretAssign {
    var pos: usize = 0;
    while (pos < stripped.len) {
        var advanced = false;
        for ([_][]const u8{ "export", "pub", "const", "let", "var", "static", "final" }) |mod| {
            if (matchKwSpace(stripped, pos, mod)) |after| {
                const nxt = skipWs(stripped, after);
                if (nxt > after) {
                    pos = nxt;
                    advanced = true;
                    break;
                }
            }
        }
        if (!advanced) break;
    }

    const id = parseIdentAt(stripped, pos) orelse return null;
    var cur = skipWs(stripped, id.end);
    if (cur >= stripped.len) return null;

    // Optional type annotation `: Type` before `=`, or Go `:=`.
    if (stripped[cur] == ':') {
        if (cur + 1 < stripped.len and stripped[cur + 1] == '=') {
            cur += 2;
        } else {
            const eq_pos = std.mem.indexOfScalarPos(u8, stripped, cur + 1, '=') orelse return null;
            if (eq_pos + 1 < stripped.len and stripped[eq_pos + 1] == '=') return null;
            cur = eq_pos + 1;
        }
    } else if (stripped[cur] == '=') {
        if (cur + 1 < stripped.len and (stripped[cur + 1] == '=' or stripped[cur + 1] == '>')) return null;
        cur += 1;
    } else {
        return null;
    }

    cur = skipWs(stripped, cur);
    if (cur >= stripped.len) return null;
    if (stripped[cur] == '"' or stripped[cur] == '\'' or stripped[cur] == '`') cur += 1;
    const val_start = cur;
    while (cur < stripped.len and isLexSymChar(stripped[cur])) : (cur += 1) {}
    const val = stripped[val_start..cur];
    if (val.len < 12 or val.len > 64) return null;
    return .{ .var_name = id.ident, .value = val };
}

fn parseConstantName(stripped: []const u8) ?[]const u8 {
    var pos: usize = 0;
    while (pos < stripped.len) {
        var advanced = false;
        for ([_][]const u8{ "pub", "export", "const", "static" }) |mod| {
            if (matchKwSpace(stripped, pos, mod)) |after| {
                const nxt = skipWs(stripped, after);
                if (nxt > after) {
                    pos = nxt;
                    advanced = true;
                    break;
                }
            }
        }
        if (!advanced) break;
    }
    const id = parseIdentAt(stripped, pos) orelse return null;
    if (id.ident.len < 3) return null;
    if (id.ident[0] < 'A' or id.ident[0] > 'Z') return null;
    for (id.ident) |c| {
        if (!((c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_')) return null;
    }
    var cur = skipWs(stripped, id.end);
    if (cur < stripped.len and stripped[cur] == ':') {
        const eq = std.mem.indexOfScalarPos(u8, stripped, cur + 1, '=') orelse return null;
        cur = eq;
    }
    if (cur >= stripped.len or stripped[cur] != '=') return null;
    if (cur + 1 < stripped.len and stripped[cur + 1] == '=') return null;
    const rhs = std.mem.trim(u8, stripped[cur + 1 ..], " \t;");
    if (rhs.len == 0) return null;
    return id.ident;
}

fn hasReturnLiteral(stripped: []const u8) bool {
    var i: usize = 0;
    while (i + 7 <= stripped.len) : (i += 1) {
        if (i > 0 and isIdentByte(stripped[i - 1])) continue;
        if (!std.mem.eql(u8, stripped[i .. i + 6], "return")) continue;
        if (i + 6 < stripped.len and isIdentByte(stripped[i + 6])) continue;
        const p = skipWs(stripped, i + 6);
        if (p == i + 6 or p >= stripped.len) continue;
        for ([_][]const u8{ "True", "False", "true", "false", "None", "null", "nil" }) |lit| {
            if (matchKwSpace(stripped, p, lit) != null) return true;
        }
        for ([_][]const u8{ "Ok", "Err" }) |res_kw| {
            if (matchKwSpace(stripped, p, res_kw)) |after| {
                const q = skipWs(stripped, after);
                if (q < stripped.len and stripped[q] == '(') return true;
            }
        }
    }
    return false;
}

fn hasBranchPredicate(stripped: []const u8) bool {
    // Strip trailing `#` or `//` comment before checking comparison operators.
    var code_end = stripped.len;
    for (0..stripped.len) |idx| {
        if (stripped[idx] == '#') {
            code_end = idx;
            break;
        }
        if (stripped[idx] == '/' and idx + 1 < stripped.len and stripped[idx + 1] == '/') {
            code_end = idx;
            break;
        }
    }
    const code = stripped[0..code_end];
    var kw_end: ?usize = null;
    for ([_][]const u8{ "if", "elif", "while", "assert", "ensure", "require", "match" }) |kw| {
        if (findWordPos(code, kw)) |pos| {
            const after = pos + kw.len;
            if (kw_end == null or after < kw_end.?) kw_end = after;
        }
    }
    const start = kw_end orelse return false;
    var i = start;
    while (i < code.len) : (i += 1) {
        const c = code[i];
        if (c == '>' or c == '<') {
            // Skip `->`, `=>`, `<<`, `>>`.
            if (c == '>' and i > 0 and (code[i - 1] == '-' or code[i - 1] == '=')) continue;
            if (i + 1 < code.len and code[i + 1] == c) {
                i += 1;
                continue;
            }
            return true;
        }
        if ((c == '=' or c == '!') and i + 1 < code.len and code[i + 1] == '=') {
            return true;
        }
    }
    return false;
}

fn findWordPos(haystack: []const u8, word: []const u8) ?usize {
    if (haystack.len < word.len) return null;
    const limit = haystack.len - word.len;
    var i: usize = 0;
    while (i <= limit) : (i += 1) {
        if (i > 0 and isIdentByte(haystack[i - 1])) continue;
        const after = i + word.len;
        if (after < haystack.len and isIdentByte(haystack[after])) continue;
        if (std.mem.eql(u8, haystack[i..after], word)) return i;
    }
    return null;
}

/// Find structured document IDs like `CTR-8841-992B`, `FR-9184-42K`, or UUIDs.
fn findDocumentId(s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len) {
        if (!isLexSymChar(s[i])) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < s.len and isLexSymChar(s[i])) : (i += 1) {}
        const tok = std.mem.trim(u8, s[start..i], "-");
        if (isUuid36(tok)) return tok;

        // Pattern: `[A-Z]{2,8}-[A-Z0-9]{2,8}(?:-[A-Z0-9]{2,8}){1,3}` with at least one digit.
        if (tok.len >= 8 and tok.len <= 36 and std.mem.indexOfScalar(u8, tok, '-') != null) {
            var seg_idx: usize = 0;
            var valid = true;
            var has_digit = false;
            var it = std.mem.splitScalar(u8, tok, '-');
            while (it.next()) |seg| {
                if (seg.len < 2 or seg.len > 8) {
                    valid = false;
                    break;
                }
                if (seg_idx == 0) {
                    for (seg) |c| {
                        if (c < 'A' or c > 'Z') {
                            valid = false;
                            break;
                        }
                    }
                } else {
                    for (seg) |c| {
                        if (c >= '0' and c <= '9') {
                            has_digit = true;
                        } else if (c < 'A' or c > 'Z') {
                            valid = false;
                            break;
                        }
                    }
                }
                if (!valid) break;
                seg_idx += 1;
            }
            if (valid and seg_idx >= 3 and seg_idx <= 5 and has_digit) return tok;
        }
    }
    return null;
}

fn hasConstraintPhrase(stripped: []const u8) bool {
    const strong_phrases = [_][]const u8{
        "shall not",     "must not",          "may not",        "not liable",
        "not exceed",    "prohibited",        "forbidden",      "strictly required",
        "capped at",     "void if",           "revoked",        "superseded",
        "supersedes",    "replaced with",     "amended to",     "amended",
        "no longer",     "overrides",
    };
    for (strong_phrases) |p| {
        if (containsWordIgnoreCase(stripped, p)) return true;
    }
    if (containsWordExact(stripped, "DENY") or containsWordExact(stripped, "ALLOW")) return true;

    // Softer constraint phrases require a numeric/monetary fact or structured doc designator
    // so ordinary prose ("at least 2 warps", "unless head_trim is false") doesn't flood critical slots.
    const soft_phrases = [_][]const u8{
        "except where", "except when", "except as", "except for",
        "unless",       "subject to",  "at least",  "no more than",
        "maximum of",   "minimum of",  "does not apply",
    };
    var has_soft = false;
    for (soft_phrases) |p| {
        if (containsWordIgnoreCase(stripped, p)) {
            has_soft = true;
            break;
        }
    }
    if (!has_soft) return false;
    if (hasNumericFact(stripped)) return true;
    var di: usize = 0;
    while (di < stripped.len) : (di += 1) {
        var tmp: [64]u8 = undefined;
        if (parseDocDesignatorAt(stripped, di, &tmp) != null) return true;
    }
    return false;
}

fn hasIsoDate(s: []const u8) bool {
    if (s.len < 10) return false;
    var i: usize = 0;
    while (i + 10 <= s.len) : (i += 1) {
        if (i > 0 and isIdentByte(s[i - 1])) continue;
        if (i + 10 < s.len and isIdentByte(s[i + 10])) continue;
        if (s[i + 4] != '-' or s[i + 7] != '-') continue;
        const d_idx = [_]usize{ 0, 1, 2, 3, 5, 6, 8, 9 };
        var ok = true;
        for (d_idx) |o| {
            if (s[i + o] < '0' or s[i + o] > '9') {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        const month = (s[i + 5] - '0') * 10 + (s[i + 6] - '0');
        const day = (s[i + 8] - '0') * 10 + (s[i + 9] - '0');
        if (month >= 1 and month <= 12 and day >= 1 and day <= 31) return true;
    }
    return false;
}

fn hasCurrencyFact(s: []const u8) bool {
    for (s, 0..) |c, i| {
        if (c == '$') {
            var j = i + 1;
            if (j < s.len and s[j] == ' ') j += 1;
            if (j < s.len and s[j] >= '0' and s[j] <= '9') return true;
        }
        // UTF-8 Euro (€ = E2 82 AC) or Pound (£ = C2 A3).
        if (c == 0xE2 and i + 3 < s.len and s[i + 1] == 0x82 and s[i + 2] == 0xAC) {
            var j = i + 3;
            if (j < s.len and s[j] == ' ') j += 1;
            if (j < s.len and s[j] >= '0' and s[j] <= '9') return true;
        }
        if (c == 0xC2 and i + 2 < s.len and s[i + 1] == 0xA3) {
            var j = i + 2;
            if (j < s.len and s[j] == ' ') j += 1;
            if (j < s.len and s[j] >= '0' and s[j] <= '9') return true;
        }
    }
    for ([_][]const u8{ "USD", "EUR", "GBP", "AUD", "CAD" }) |cur| {
        if (findWordPos(s, cur)) |pos| {
            var j = pos + cur.len;
            if (j < s.len and s[j] == ' ') j += 1;
            if (j < s.len and s[j] >= '0' and s[j] <= '9') return true;
        }
    }
    return false;
}

fn hasPercentFact(s: []const u8) bool {
    for (s, 0..) |c, i| {
        if (c == '%' and i > 0 and s[i - 1] >= '0' and s[i - 1] <= '9') return true;
    }
    return false;
}

fn hasNumericFact(s: []const u8) bool {
    return hasCurrencyFact(s) or hasIsoDate(s) or hasPercentFact(s);
}

fn isSectionHeading(raw_line: []const u8, stripped: []const u8, is_code: bool) bool {
    if (stripped.len < 3) return false;
    // Markdown headings (`## ...` always; `# ...` only in non-code prose).
    if (stripped[0] == '#') {
        var hashes: usize = 0;
        while (hashes < stripped.len and hashes < 5 and stripped[hashes] == '#') : (hashes += 1) {}
        if (hashes >= 1 and hashes <= 4 and hashes < stripped.len and stripped[hashes] == ' ') {
            if (!is_code or hashes >= 2) return true;
        }
    }
    _ = raw_line;
    for ([_][]const u8{ "Section ", "Article ", "Clause ", "Chapter ", "Schedule ", "Exhibit ", "Appendix " }) |kw| {
        if (std.mem.startsWith(u8, stripped, kw) and stripped.len > kw.len) {
            const c = stripped[kw.len];
            if ((c >= '0' and c <= '9') or c == 'I' or c == 'V' or c == 'X' or (c >= 'A' and c <= 'Z')) return true;
        }
    }
    return false;
}

fn looksLikeCode(source_bytes: []const u8) bool {
    const sample = source_bytes[0..@min(source_bytes.len, 16384)];
    var hits: usize = 0;
    var pos: usize = 0;
    while (pos < sample.len) {
        const nl = std.mem.indexOfScalarPos(u8, sample, pos, '\n');
        const end = if (nl) |p| p + 1 else sample.len;
        const stripped = std.mem.trimStart(u8, sample[pos..end], " \t");
        pos = end;
        for ([_][]const u8{
            "def ",    "class ",  "import ", "from ",  "fn ",       "pub ",
            "struct ", "impl ",   "func ",   "export ", "const ",   "let ",
            "var ",    "#include", "package ", "function ",
        }) |prefix| {
            if (std.mem.startsWith(u8, stripped, prefix)) {
                hits += 1;
                if (hits >= 2) return true;
                break;
            }
        }
    }
    return false;
}

fn byteRangeToTokenRange(spans: []const ByteSpan, byte_start: usize, byte_end: usize) struct { t0: usize, t1: usize } {
    const n = spans.len;
    if (n == 0) return .{ .t0 = 0, .t1 = 0 };
    const bs: u32 = @intCast(@min(byte_start, std.math.maxInt(u32)));
    const be: u32 = @intCast(@min(byte_end, std.math.maxInt(u32)));

    // Lower bound: first token whose `end > byte_start` (skips zero-width BOS at index 0).
    var lo: usize = 0;
    var hi: usize = n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (spans[mid].end <= bs) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    var t0 = if (lo < n) lo else n - 1;

    // Upper bound: first token whose `start >= byte_end`.
    lo = t0;
    hi = n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (spans[mid].start < be) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    var t1 = if (lo <= t0) @min(n, t0 + 1) else lo;

    // Include 1 token of surrounding context when within bounds.
    if (t0 > 0 and spans[t0 - 1].end > 0) t0 -= 1;
    if (t1 < n) t1 += 1;
    return .{ .t0 = t0, .t1 = t1 };
}

fn scanLexicalSites(a: Allocator, source_bytes: []const u8) !std.ArrayList(RawSite) {
    var sites: std.ArrayList(RawSite) = .empty;
    errdefer sites.deinit(a);
    if (source_bytes.len == 0) return sites;

    const is_code = looksLikeCode(source_bytes);
    var enclosing_fn: []const u8 = "module";
    var scoped_buf: [64]u8 = undefined;

    var pos: usize = 0;
    while (pos < source_bytes.len) {
        const start = pos;
        const nl = std.mem.indexOfScalarPos(u8, source_bytes, pos, '\n');
        const end = if (nl) |p| p + 1 else source_bytes.len;
        pos = end;

        const raw_line = source_bytes[start..end];
        if (isMinifiedLine(raw_line)) continue;
        const stripped = std.mem.trim(u8, raw_line, " \t\r\n");
        if (stripped.len == 0) continue;
        if (std.mem.startsWith(u8, stripped, "//") or std.mem.startsWith(u8, stripped, "/*") or std.mem.startsWith(u8, stripped, "*")) continue;
        if (std.mem.startsWith(u8, stripped, "#!") and !std.mem.startsWith(u8, stripped, "#![")) continue;
        if (isLockfileHashLine(stripped)) continue;

        var site: RawSite = .{
            .byte_start = @intCast(@min(start, std.math.maxInt(u32))),
            .byte_end = @intCast(@min(end, std.math.maxInt(u32))),
            .priority = 0.0,
            .kind = .constant,
            .is_critical = false,
            .sym_count = 0,
            .syms = undefined,
            .sym_lens = .{ 0, 0 },
        };
        @memset(&site.syms[0], 0);
        @memset(&site.syms[1], 0);

        // 1. Code signature (`fn`/`def`/`pub fn`/`class`/`struct`/`function`/`func`) + enclosing tracker.
        if (parseSignatureName(stripped)) |fn_name| {
            enclosing_fn = fn_name;
            const is_sec = hasAuthGuardKeyword(fn_name) or hasAuthGuardKeyword(stripped);
            site.kind = if (is_sec) .auth_guard else .signature;
            site.priority = if (is_sec) 88.0 else 52.0;
            site.is_critical = is_sec;
            site.addSym(fn_name);
            try sites.append(a, site);
            continue;
        }

        // 2. Secret / UUID / high-entropy variable assignment.
        if (parseSecretAssignment(stripped)) |sa| {
            if (looksLikeHighEntropyLiteral(sa.value) or hasSecretNameHint(sa.var_name)) {
                site.kind = .secret_assignment;
                site.priority = 105.0;
                site.is_critical = true;
                site.addSym(sa.var_name);
                site.addSym(sa.value);
                try sites.append(a, site);
                continue;
            }
        }

        // 3. Structured document ID (`CTR-8841-992B`, `FR-9184-42K`, UUID).
        if (findDocumentId(stripped)) |doc_id| {
            site.kind = .document_id;
            site.priority = 105.0;
            site.is_critical = true;
            site.addSym(doc_id);
            try sites.append(a, site);
            continue;
        }

        // 4. Constraint / negation / policy clauses (`shall not`, `unless`, `DENY`/`ALLOW`).
        const has_constraint = hasConstraintPhrase(stripped);
        const has_num = hasNumericFact(stripped);
        if (has_constraint) {
            site.kind = .constraint_clause;
            site.priority = if (has_num) 94.0 else 88.0;
            site.is_critical = true;
            site.sym_count = extractLexicalSymbols(stripped, &site.syms, &site.sym_lens);
            try sites.append(a, site);
            continue;
        }

        // 5. Branch predicate (`>=`, `<=`, `==`, `!=`, `>`, `<`) with `fn_name::pred`.
        // Checked before `return_literal` so single-line guards like `if (x > 10) return true;`
        // keep their branch predicate classification & `fn_name::pred` symbol.
        if (hasBranchPredicate(stripped)) {
            const is_sec = hasAuthGuardKeyword(enclosing_fn) or hasAuthGuardKeyword(stripped);
            site.kind = if (is_sec) .auth_guard else .branch_predicate;
            site.priority = if (is_sec) 92.0 else if (hasReturnLiteral(stripped)) 72.0 else 66.0;
            site.is_critical = is_sec;
            const sc = std.fmt.bufPrint(&scoped_buf, "{s}::pred", .{enclosing_fn}) catch enclosing_fn;
            site.addSym(sc);
            if (!std.mem.eql(u8, enclosing_fn, "module")) site.addSym(enclosing_fn);
            try sites.append(a, site);
            continue;
        }

        // 6. Return boolean/null/Result literal (`return true/false/None/Ok/Err`).
        if (hasReturnLiteral(stripped)) {
            const is_sec = hasAuthGuardKeyword(enclosing_fn) or hasAuthGuardKeyword(stripped);
            site.kind = .return_literal;
            site.priority = if (is_sec) 90.0 else 68.0;
            site.is_critical = is_sec;
            const sc = std.fmt.bufPrint(&scoped_buf, "{s}::return", .{enclosing_fn}) catch enclosing_fn;
            site.addSym(sc);
            if (!std.mem.eql(u8, enclosing_fn, "module")) site.addSym(enclosing_fn);
            try sites.append(a, site);
            continue;
        }

        // 7. Auth / security guard line (non-critical unless part of signature/branch/return above).
        if (hasAuthGuardKeyword(stripped)) {
            site.kind = .auth_guard;
            site.priority = 64.0;
            site.is_critical = false;
            const sc = std.fmt.bufPrint(&scoped_buf, "{s}::auth", .{enclosing_fn}) catch enclosing_fn;
            site.addSym(sc);
            if (!std.mem.eql(u8, enclosing_fn, "module")) site.addSym(enclosing_fn);
            try sites.append(a, site);
            continue;
        }

        // 8. Section / document heading.
        if (isSectionHeading(raw_line, stripped, is_code)) {
            site.kind = .section_heading;
            site.priority = 54.0;
            site.is_critical = false;
            site.sym_count = extractLexicalSymbols(stripped, &site.syms, &site.sym_lens);
            try sites.append(a, site);
            continue;
        }

        // 9. Uppercase constant definition or monetary / ISO-date fact.
        if (parseConstantName(stripped)) |cname| {
            site.kind = .constant;
            site.priority = 46.0;
            site.is_critical = false;
            site.addSym(cname);
            try sites.append(a, site);
            continue;
        }
        if (has_num and !is_code) {
            site.kind = .constant;
            site.priority = 76.0;
            site.is_critical = false;
            site.sym_count = extractLexicalSymbols(stripped, &site.syms, &site.sym_lens);
            try sites.append(a, site);
            continue;
        }
    }

    if (sites.items.len > 4096) {
        const rawPrioDesc = struct {
            fn f(_: void, x: RawSite, y: RawSite) bool {
                if (x.priority != y.priority) return x.priority > y.priority;
                return x.byte_start < y.byte_start;
            }
        }.f;
        std.mem.sort(RawSite, sites.items, {}, rawPrioDesc);
        sites.shrinkRetainingCapacity(4096);
    }
    return sites;
}

fn extractPluginCandidates(
    a: Allocator,
    token_ids: []const u32,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    sig: *const IntrinsicSignals,
    is_noise: []const bool,
    include_surprisal_peaks: bool,
) !std.ArrayList(CandidateSpan) {
    var out: std.ArrayList(CandidateSpan) = .empty;
    errdefer out.deinit(a);
    const n = token_ids.len;
    if (n == 0) return out;

    var raw_sites = try scanLexicalSites(a, source_bytes);
    defer raw_sites.deinit(a);

    for (raw_sites.items) |rs| {
        const rng = byteRangeToTokenRange(spans, rs.byte_start, rs.byte_end);
        var t0 = rng.t0;
        var t1 = rng.t1;
        const max_w: usize = switch (rs.kind) {
            .secret_assignment, .document_id => 48,
            .constraint_clause => 64,
            .auth_guard, .signature => 48,
            else => 64,
        };
        if (t1 - t0 > max_w) t1 = t0 + max_w;

        // Skip if > 50% of tokens in span are Regime-3 shed noise.
        var noisy_cnt: usize = 0;
        for (t0..t1) |t| {
            if (is_noise[t]) noisy_cnt += 1;
        }
        if (t1 > t0 and noisy_cnt * 2 > (t1 - t0)) continue;

        while (t0 < t1 and is_noise[t0]) : (t0 += 1) {}
        while (t1 > t0 and is_noise[t1 - 1]) : (t1 -= 1) {}
        if (t1 <= t0) continue;

        const st = computeSpanStats(t0, t1, sig, spans, is_noise, source_bytes.len);
        var span_exc = st.excess_bits;
        if (rs.kind == .secret_assignment or rs.kind == .document_id) {
            span_exc = @max(span_exc, 56.0);
        } else if (rs.kind == .auth_guard or rs.kind == .constraint_clause or rs.is_critical) {
            span_exc = @max(span_exc, 24.0);
        }

        var score = rs.priority + 1.5 * span_exc;
        if (rs.kind == .secret_assignment or rs.kind == .document_id) {
            score = @max(score, 320.0 + span_exc);
        } else if (rs.kind == .constraint_clause) {
            const base_c: f32 = if (rs.priority >= 94.0) 240.0 else 200.0;
            score = @max(score, base_c + span_exc);
        } else if (rs.is_critical) {
            score = @max(score, 150.0 + span_exc);
        }

        var cand: CandidateSpan = .{
            .tok_start = @intCast(t0),
            .tok_end = @intCast(t1),
            .byte_start = st.byte_start,
            .byte_end = st.byte_end,
            .score = score,
            .excess_bits = span_exc,
            .peak_surprisal = st.peak_surprisal,
            .fork_peak = st.fork_peak,
            .n_forks = st.n_forks,
            .violation_ratio = st.violation_ratio,
            .kind = rs.kind,
            .is_critical = rs.is_critical,
            .symbol_count = rs.sym_count,
            .symbols = rs.syms,
            .symbol_lens = rs.sym_lens,
        };

        // Fill remaining symbol slot(s) via unified lexical extractor on the exact matched site slice.
        if (cand.symbol_count < 2) {
            const b0 = @min(@as(usize, rs.byte_start), source_bytes.len);
            const b1 = @min(@max(@as(usize, rs.byte_end), b0), source_bytes.len);
            if (b1 > b0) {
                var extra_syms: [2][64]u8 = undefined;
                var extra_lens: [2]u8 = .{ 0, 0 };
                const extra_n = extractLexicalSymbols(source_bytes[b0..b1], &extra_syms, &extra_lens);
                for (0..extra_n) |k| {
                    spanAddSymbol(&cand, extra_syms[k][0..extra_lens[k]]);
                }
            }
        }
        if (cand.symbol_count == 0) {
            cand.symbol_lens[0] = writeHashFallbackSymbol(&cand.symbols[0], "site", token_ids[t0..t1]);
            cand.symbol_count = 1;
        }
        try out.append(a, cand);
    }

    // In `plugins` mode (or uncalibrated fallback), also pick macro window-integral surprisal peaks via BlockMaxIndex.
    if (include_surprisal_peaks) {
        var idx = try BlockMaxIndex.init(a, sig.macro_excess, is_noise);
        defer idx.deinit(a);
        for (out.items) |c| {
            if (c.kind == .secret_assignment or c.kind == .document_id) {
                idx.suppressRange(c.tok_start, c.tok_end);
            }
        }
        const half_w: usize = 12;
        for (0..32) |_| {
            const pk = idx.findMax();
            if (pk.val < 13.5) break;
            var t0 = pk.pos -| half_w;
            var t1 = @min(n, pk.pos + half_w);
            while (t0 < t1 and is_noise[t0]) : (t0 += 1) {}
            while (t1 > t0 and is_noise[t1 - 1]) : (t1 -= 1) {}
            idx.suppressRange(t0 -| half_w, @min(n, t1 + half_w));
            if (t1 - t0 < @min(@as(usize, 4), n)) continue;
            const st = computeSpanStats(t0, t1, sig, spans, is_noise, source_bytes.len);
            var cand: CandidateSpan = .{
                .tok_start = @intCast(t0),
                .tok_end = @intCast(t1),
                .byte_start = st.byte_start,
                .byte_end = st.byte_end,
                .score = @min(@as(f32, 155.0), 75.0 + 1.2 * pk.val),
                .excess_bits = @max(pk.val, st.excess_bits),
                .peak_surprisal = st.peak_surprisal,
                .fork_peak = st.fork_peak,
                .n_forks = st.n_forks,
                .violation_ratio = st.violation_ratio,
                .kind = .intrinsic_surprisal,
                .is_critical = pk.val >= 52.0,
                .symbol_count = 0,
                .symbols = undefined,
                .symbol_lens = .{ 0, 0 },
            };
            populateIntrinsicSymbols(&cand, token_ids, source_bytes);
            try out.append(a, cand);
        }
    }

    std.mem.sort(CandidateSpan, out.items, {}, candidateScoreDesc);
    return out;
}

fn composeHybridCandidates(
    a: Allocator,
    plugin_items: []const CandidateSpan,
    intrinsic_items: []const CandidateSpan,
    spans: []const ByteSpan,
    source_bytes: []const u8,
) ![]CandidateSpan {
    var combined: std.ArrayList(CandidateSpan) = .empty;
    errdefer combined.deinit(a);
    try combined.appendSlice(a, plugin_items);

    for (intrinsic_items) |intr| {
        var matched_idx: ?usize = null;
        for (combined.items, 0..) |ex, idx| {
            const inter_hi = @min(intr.tok_end, ex.tok_end);
            const inter_lo = @max(intr.tok_start, ex.tok_start);
            if (inter_hi > inter_lo) {
                const inter = inter_hi - inter_lo;
                const min_len = @max(@as(u32, 1), @min(intr.tok_end - intr.tok_start, ex.tok_end - ex.tok_start));
                if (@as(f32, @floatFromInt(inter)) / @as(f32, @floatFromInt(min_len)) >= 0.45) {
                    matched_idx = idx;
                    break;
                }
            }
        }
        if (matched_idx) |idx| {
            var ex = &combined.items[idx];
            const cand_t0 = @min(ex.tok_start, intr.tok_start);
            const cand_t1 = @max(ex.tok_end, intr.tok_end);
            const merge_cap: u32 = switch (ex.kind) {
                .secret_assignment, .document_id => 48,
                .constraint_clause => 64,
                else => 80,
            };
            if (cand_t1 - cand_t0 <= merge_cap) {
                ex.tok_start = cand_t0;
                ex.tok_end = cand_t1;
                const b0 = clampedSpanBounds(spans[ex.tok_start], source_bytes.len).s;
                const b1 = clampedSpanBounds(spans[ex.tok_end - 1], source_bytes.len).e;
                ex.byte_start = @intCast(@min(@min(@as(usize, ex.byte_start), b0), source_bytes.len));
                ex.byte_end = @intCast(@min(@max(@as(usize, ex.byte_end), b1), source_bytes.len));
            }
            ex.score = @max(ex.score, intr.score) + 12.0;
            ex.excess_bits = @max(ex.excess_bits, intr.excess_bits);
            ex.peak_surprisal = @max(ex.peak_surprisal, intr.peak_surprisal);
            ex.fork_peak = @max(ex.fork_peak, intr.fork_peak);
            ex.n_forks = @max(ex.n_forks, intr.n_forks);
            ex.violation_ratio = @max(ex.violation_ratio, intr.violation_ratio);
            if (ex.kind != .section_heading) {
                ex.is_critical = ex.is_critical or intr.is_critical;
            }
            for (0..intr.symbol_count) |k| {
                spanAddSymbol(ex, intr.symbolSlice(k));
            }
        } else {
            try combined.append(a, intr);
        }
    }

    std.mem.sort(CandidateSpan, combined.items, {}, candidateScoreDesc);
    if (combined.items.len > max_final_candidates) {
        combined.shrinkRetainingCapacity(max_final_candidates);
    }
    return combined.toOwnedSlice(a);
}

// ---------------------------------------------------------------------------
// 7. Main Stage-1 Entry Point
// ---------------------------------------------------------------------------

pub fn runStage1(
    a: Allocator,
    cfg: Config,
    token_ids: []const u32,
    telemetry: []const TelemetryRow,
    spans: []const ByteSpan,
    source_bytes: []const u8,
    vocab_size: u32,
) !Stage1Output {
    const n = token_ids.len;
    if (telemetry.len != n or spans.len != n) return error.LengthMismatch;

    if (n == 0) {
        const empty_cands = try a.alloc(CandidateSpan, 0);
        errdefer a.free(empty_cands);
        const empty_noise = try a.alloc(bool, 0);
        return .{
            .candidates = empty_cands,
            .is_noise = empty_noise,
            .noise_shed_ratio = 0.0,
            .non_noise_tokens = 0,
        };
    }

    var noise = try computeNoiseMask(a, cfg, telemetry, spans, source_bytes, vocab_size);
    // Free scratch arrays unconditionally; transfer `noise.is_noise` to Stage1Output on success.
    defer a.free(noise.ambient_bpb);
    defer a.free(noise.emp_bpb);
    errdefer a.free(noise.is_noise);

    if (noise.non_noise_tokens == 0) {
        const empty_cands = try a.alloc(CandidateSpan, 0);
        return .{
            .candidates = empty_cands,
            .is_noise = noise.is_noise,
            .noise_shed_ratio = noise.noise_shed_ratio,
            .non_noise_tokens = 0,
        };
    }

    var sig = try buildIntrinsicSignals(a, telemetry, spans, source_bytes, &noise, vocab_size);
    defer sig.deinit(a);

    const use_intrinsic = cfg.salience_mode == .intrinsic or cfg.salience_mode == .hybrid;
    const use_plugins = cfg.salience_mode == .plugins or cfg.salience_mode == .hybrid;

    var intrinsic_cands: std.ArrayList(CandidateSpan) = .empty;
    defer intrinsic_cands.deinit(a);
    if (use_intrinsic) {
        intrinsic_cands = try extractIntrinsicCandidates(a, token_ids, spans, source_bytes, &sig, noise.is_noise);
    }

    var plugin_cands: std.ArrayList(CandidateSpan) = .empty;
    defer plugin_cands.deinit(a);
    if (use_plugins) {
        const need_peaks = cfg.salience_mode == .plugins or intrinsic_cands.items.len == 0;
        plugin_cands = try extractPluginCandidates(a, token_ids, spans, source_bytes, &sig, noise.is_noise, need_peaks);
    }

    const final_cands: []CandidateSpan = switch (cfg.salience_mode) {
        .intrinsic => blk: {
            if (intrinsic_cands.items.len > max_final_candidates) {
                intrinsic_cands.shrinkRetainingCapacity(max_final_candidates);
            }
            break :blk try intrinsic_cands.toOwnedSlice(a);
        },
        .plugins => blk: {
            if (plugin_cands.items.len > max_final_candidates) {
                plugin_cands.shrinkRetainingCapacity(max_final_candidates);
            }
            break :blk try plugin_cands.toOwnedSlice(a);
        },
        .hybrid => try composeHybridCandidates(a, plugin_cands.items, intrinsic_cands.items, spans, source_bytes),
    };

    return .{
        .candidates = final_cands,
        .is_noise = noise.is_noise,
        .noise_shed_ratio = noise.noise_shed_ratio,
        .non_noise_tokens = noise.non_noise_tokens,
    };
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

test "estimateEmpiricalBpb separates random noise from clean code and CJK UTF-8" {
    // 1. Deterministic PRNG random bytes (incompressible -> > 5.5 bpb).
    var rng = std.Random.DefaultPrng.init(0xC150_2026);
    var rand_bytes: [512]u8 = undefined;
    rng.fill(&rand_bytes);
    const rand_bpb = estimateEmpiricalBpb(&rand_bytes);
    try std.testing.expect(rand_bpb > 6.5);

    // 2. Random printable ASCII (94-char alphabet -> > 5.5 bpb).
    var rand_ascii: [512]u8 = undefined;
    for (&rand_ascii) |*b| b.* = @intCast(33 + rng.random().uintLessThan(u8, 94));
    const ascii_bpb = estimateEmpiricalBpb(&rand_ascii);
    try std.testing.expect(ascii_bpb > 5.5);

    // 3. Clean Zig/Python source code (< 4.5 bpb).
    const clean_code =
        \\pub fn verify_access_token(user_id: u64, score: i32) bool {
        \\    if (user_id == 0) return false;
        \\    if (score >= 80) {
        \\        return true;
        \\    }
        \\    return false;
        \\}
        \\pub fn check_session_quota(user_id: u64, limit: i32) bool {
        \\    if (user_id == 0) return false;
        \\    if (limit >= 100) {
        \\        return true;
        \\    }
        \\    return false;
        \\}
        \\pub fn check_admin_policy(user_id: u64, score: i32) bool {
        \\    if (user_id == 0) return false;
        \\    if (score >= 90) return true;
        \\    return false;
        \\}
    ;
    const code_bpb = estimateEmpiricalBpb(clean_code);
    try std.testing.expect(code_bpb < 4.2);

    // 4. Natural CJK UTF-8 prose (< 5.5 bpb, must never falsely shed!).
    const cjk_prose =
        "第一条：本合同适用于甲方与乙方之间的技术服务协议。甲方应当按照本合同约定支付服务费用，" ++
        "乙方应当按照本合同约定提供技术支持与系统维护服务。未经甲方书面同意，乙方不得将本合同项下的" ++
        "任何权利或义务转让给第三方。如因不可抗力导致本合同无法履行，双方应当及时书面通知对方并协商解决。" ++
        "第二条：保密条款要求双方对本合同内容及相关技术资料严格保密，保密期限为本合同终止后三年。";
    const cjk_bpb = estimateEmpiricalBpb(cjk_prose);
    try std.testing.expect(cjk_bpb < 5.0);
}

test "spliced BPE random-noise shedding with zero fringe leakage and intact clean code" {
    const gpa = std.testing.allocator;
    var cfg: Config = .{ .salience_mode = .intrinsic };
    try cfg.validate();

    // Build spliced prompt: 1024 B clean code (~4 B/tok = 256 tokens)
    // + 1024 B random bytes (~1 B/tok = 1024 tokens)
    // + 1024 B clean code (~4 B/tok = 256 tokens).
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    var spans: std.ArrayList(ByteSpan) = .empty;
    defer spans.deinit(gpa);
    var telem: std.ArrayList(TelemetryRow) = .empty;
    defer telem.deinit(gpa);

    const code_piece = "def check(x):\n    return x >= 10\n";
    var clean_a_toks: usize = 0;
    while (src.items.len < 1024) {
        const rem = @min(code_piece.len, 1024 - src.items.len);
        var p: usize = 0;
        while (p < rem) {
            const w = @min(@as(usize, 4), rem - p);
            const s: u32 = @intCast(src.items.len);
            try src.appendSlice(gpa, code_piece[p .. p + w]);
            const e: u32 = @intCast(src.items.len);
            try tokens.append(gpa, 100);
            try spans.append(gpa, .{ .start = s, .end = e });
            // Clean code: ~1.5 bpb * 4 B/tok = 6.0 bits/tok (realistic BPE!).
            try telem.append(gpa, .{ .nll_bits = 1.5 * @as(f32, @floatFromInt(w)), .entropy_bits = 2.0, .p1 = 0.65, .p2 = 0.15, .p3 = 0.05, .p4 = 0.02 });
            clean_a_toks += 1;
            p += w;
        }
    }

    const noise_start_tok = tokens.items.len;
    var rng = std.Random.DefaultPrng.init(0xBEEF_1234);
    for (0..1024) |_| {
        const s: u32 = @intCast(src.items.len);
        const rb = rng.random().int(u8);
        try src.append(gpa, rb);
        try tokens.append(gpa, 2000 + @as(u32, rb));
        try spans.append(gpa, .{ .start = s, .end = s + 1 });
        // Random single-byte BPE tokens: ~7.8 bpb * 1 B/tok = 7.8 bits/tok.
        try telem.append(gpa, .{ .nll_bits = 7.8, .entropy_bits = 7.9, .p1 = 0.01, .p2 = 0.01, .p3 = 0.01, .p4 = 0.01 });
    }
    const noise_end_tok = tokens.items.len;

    while (src.items.len < 3072) {
        const rem = @min(code_piece.len, 3072 - src.items.len);
        var p: usize = 0;
        while (p < rem) {
            const w = @min(@as(usize, 4), rem - p);
            const s: u32 = @intCast(src.items.len);
            try src.appendSlice(gpa, code_piece[p .. p + w]);
            const e: u32 = @intCast(src.items.len);
            try tokens.append(gpa, 100);
            try spans.append(gpa, .{ .start = s, .end = e });
            try telem.append(gpa, .{ .nll_bits = 1.5 * @as(f32, @floatFromInt(w)), .entropy_bits = 2.0, .p1 = 0.65, .p2 = 0.15, .p3 = 0.05, .p4 = 0.02 });
            p += w;
        }
    }

    var out = try runStage1(gpa, cfg, tokens.items, telem.items, spans.items, src.items, 32000);
    defer out.deinit(gpa);

    // Zero clean code shed before or after the noise splice!
    for (0..clean_a_toks) |t| try std.testing.expect(!out.is_noise[t]);
    for (noise_end_tok..tokens.items.len) |t| try std.testing.expect(!out.is_noise[t]);

    // 100% of spliced random noise shed (zero 48-token fringe leakage!).
    for (noise_start_tok..noise_end_tok) |t| try std.testing.expect(out.is_noise[t]);

    // Also verify precheckNoiseChunks flags an interior noise chunk and never flags clean chunks.
    var small_chunk_cfg = cfg;
    small_chunk_cfg.chunk_size = 256;
    const skip = try precheckNoiseChunks(gpa, small_chunk_cfg, spans.items, src.items);
    defer gpa.free(skip);
    try std.testing.expect(!skip[0]); // Clean prefix chunk never skipped
    try std.testing.expect(!skip[skip.len - 1]); // Clean suffix chunk never skipped
    try std.testing.expect(skip[2]); // Interior random noise chunk skipped!
}

test "3-channel intrinsic peak detection catches buried UUID, decision fork, and violated expectation" {
    const gpa = std.testing.allocator;
    const cfg: Config = .{ .salience_mode = .intrinsic };
    try cfg.validate();

    // 256 tokens of clean 4-byte code tokens with 3 buried events:
    //  - tok 40..48: high-surprisal buried UUID/secret (`CTR-8841-992B`)
    //  - tok 120: low-surprisal bimodal decision fork (`>=` vs `>`)
    //  - tok 200: violated expectation (`p1=0.92`, `nll=6.5` -> `R_t ~ 83`)
    const n: usize = 256;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    var tokens: [n]u32 = undefined;
    var spans: [n]ByteSpan = undefined;
    var telem: [n]TelemetryRow = undefined;

    for (0..n) |i| {
        const s: u32 = @intCast(src.items.len);
        if (i == 40) {
            try src.appendSlice(gpa, "CTR-");
        } else if (i == 41) {
            try src.appendSlice(gpa, "8841");
        } else if (i == 42) {
            try src.appendSlice(gpa, "-992");
        } else if (i == 43) {
            try src.appendSlice(gpa, "B   ");
        } else if (i == 120) {
            try src.appendSlice(gpa, " >= ");
        } else if (i == 200) {
            try src.appendSlice(gpa, "DENY");
        } else {
            try src.appendSlice(gpa, "abc ");
        }
        const e: u32 = @intCast(src.items.len);
        tokens[i] = @intCast(10 + (i % 50));
        spans[i] = .{ .start = s, .end = e };
        telem[i] = .{ .nll_bits = 1.2, .entropy_bits = 1.4, .p1 = 0.72, .p2 = 0.08, .p3 = 0.05, .p4 = 0.03 };
    }

    // Event 1: Buried UUID high surprisal over tokens 40..44 (4 * 8.5 = 34 excess bits).
    for (40..44) |i| {
        telem[i] = .{ .nll_bits = 9.5, .entropy_bits = 6.0, .p1 = 0.05, .p2 = 0.04, .p3 = 0.03, .p4 = 0.02 };
    }
    // Event 2: Low-surprisal bimodal decision fork at token 120 (`M2=0.96, h2~0.99 -> F~0.91`).
    telem[120] = .{ .nll_bits = 1.15, .entropy_bits = 1.2, .p1 = 0.52, .p2 = 0.44, .p3 = 0.02, .p4 = 0.01 };
    // Event 3: Violated expectation at token 200 (`p1=0.92, p_target=2^-6.5=0.011 -> R_t ~ 83`).
    telem[200] = .{ .nll_bits = 6.5, .entropy_bits = 0.5, .p1 = 0.92, .p2 = 0.04, .p3 = 0.02, .p4 = 0.01 };

    var out = try runStage1(gpa, cfg, &tokens, &telem, &spans, src.items, 32000);
    defer out.deinit(gpa);

    var found_uuid = false;
    var found_uuid_sym = false;
    var found_fork = false;
    var found_viol = false;

    for (out.candidates) |c| {
        if (c.tok_start <= 41 and c.tok_end >= 43) {
            found_uuid = true;
            for (0..c.symbol_count) |k| {
                if (std.mem.eql(u8, c.symbolSlice(k), "CTR-8841-992B")) found_uuid_sym = true;
            }
        }
        if (c.tok_start <= 120 and c.tok_end > 120 and c.kind == .intrinsic_fork) {
            found_fork = true;
        }
        if (c.tok_start <= 200 and c.tok_end > 200 and c.kind == .intrinsic_violation) {
            found_viol = true;
            try std.testing.expect(c.violation_ratio > 50.0);
        }
    }

    try std.testing.expect(found_uuid);
    try std.testing.expect(found_uuid_sym);
    try std.testing.expect(found_fork);
    try std.testing.expect(found_viol);
}

test "extractLexicalSymbols and extractQuerySymbols speak unified Bloom symbol language" {
    const gpa = std.testing.allocator;
    var syms: [2][64]u8 = undefined;
    var lens: [2]u8 = undefined;

    const n1 = extractLexicalSymbols("Section One: Contract CTR-8841-992B for AuthGuard verify_user::pred", &syms, &lens);
    try std.testing.expectEqual(@as(u8, 2), n1);
    // Highest specificity symbol CTR-8841-992B is guaranteed in slot 0.
    try std.testing.expectEqualStrings("CTR-8841-992B", syms[0][0..lens[0]]);

    // Plain Title Case prose words ("What", "Contract", "Section") must NOT be extracted.
    const n2 = extractLexicalSymbols("What is the Section Contract limit?", &syms, &lens);
    try std.testing.expectEqual(@as(u8, 0), n2);

    // Enclosing identifier before `::` + CamelCase + underscore + hyphenated codes in query.
    const qsyms = try extractQuerySymbols(gpa, "Check auth::pred for FR-9184-42K and checkAdmin_v2");
    defer freeQuerySymbols(gpa, qsyms);
    var has_auth = false;
    var has_scoped = false;
    var has_fr = false;
    var has_camel = false;
    for (qsyms) |s| {
        if (std.mem.eql(u8, s, "auth")) has_auth = true;
        if (std.mem.eql(u8, s, "auth::pred")) has_scoped = true;
        if (std.mem.eql(u8, s, "FR-9184-42K")) has_fr = true;
        if (std.mem.eql(u8, s, "checkAdmin_v2")) has_camel = true;
    }
    try std.testing.expect(has_auth);
    try std.testing.expect(has_scoped);
    try std.testing.expect(has_fr);
    try std.testing.expect(has_camel);
}

test "hybrid lexical plugins extract code SiteTable and document constraints" {
    const gpa = std.testing.allocator;
    const cfg: Config = .{ .salience_mode = .hybrid };
    try cfg.validate();

    const doc =
        \\## Section 2: Access Policy
        \\const MAX_RETRIES: u32 = 5;
        \\pub fn verify_session(score: u32) bool {
        \\    const API_KEY = "sk_live_00019919abcdef";
        \\    if (score >= 80) {
        \\        return true;
        \\    }
        \\    return false;
        \\}
        \\pub fn helper_calc(x: u32) bool {
        \\    if (x > 10) return true;
        \\    return false;
        \\}
        \\Clause 33.4: Reference ID CTR-8841-992B expires on 2026-03-15.
        \\Provider shall not exceed $250,000 unless expressly approved; default action is DENY.
        \\
    ;
    // Byte-level 1:1 spans for deterministic test.
    const n = doc.len;
    const tokens = try gpa.alloc(u32, n);
    defer gpa.free(tokens);
    const spans = try gpa.alloc(ByteSpan, n);
    defer gpa.free(spans);
    const telem = try gpa.alloc(TelemetryRow, n);
    defer gpa.free(telem);

    for (0..n) |i| {
        tokens[i] = doc[i];
        spans[i] = .{ .start = @intCast(i), .end = @intCast(i + 1) };
        telem[i] = .{ .nll_bits = 1.5, .entropy_bits = 1.8, .p1 = 0.70, .p2 = 0.10, .p3 = 0.05, .p4 = 0.02 };
    }

    var out = try runStage1(gpa, cfg, tokens, telem, spans, doc, 256);
    defer out.deinit(gpa);

    var saw_secret = false;
    var saw_auth_pred_sym = false;
    var saw_branch_pred = false;
    var saw_ret = false;
    var saw_doc_id = false;
    var saw_constraint = false;
    var saw_const = false;
    var saw_sig = false;
    var saw_heading = false;
    for (out.candidates) |c| {
        switch (c.kind) {
            .secret_assignment => saw_secret = true,
            .branch_predicate => saw_branch_pred = true,
            .return_literal => saw_ret = true,
            .document_id => saw_doc_id = true,
            .constraint_clause => saw_constraint = true,
            .constant => saw_const = true,
            .signature => saw_sig = true,
            .section_heading => saw_heading = true,
            else => {},
        }
        for (0..c.symbol_count) |k| {
            if (std.mem.eql(u8, c.symbolSlice(k), "verify_session::pred")) saw_auth_pred_sym = true;
        }
    }
    try std.testing.expect(saw_secret);
    try std.testing.expect(saw_auth_pred_sym);
    try std.testing.expect(saw_branch_pred);
    try std.testing.expect(saw_ret);
    try std.testing.expect(saw_doc_id);
    try std.testing.expect(saw_constraint);
    try std.testing.expect(saw_const);
    try std.testing.expect(saw_sig);
    try std.testing.expect(saw_heading);
}

test "calibration guard suppresses uncalibrated BPE model while filled boundary ramps catch edge spikes" {
    const gpa = std.testing.allocator;
    const cfg: Config = .{ .salience_mode = .intrinsic };
    try cfg.validate();

    // 1. Uncalibrated BPE model (vocab=128000, log2=16.97, 0.72*log2=12.22):
    //    4-byte tokens with nll_bits = 15.0/tok (3.75 bpb < 12.22 if mistakenly compared in bpb!).
    //    Must be flagged UNCALIBRATED and emit zero false intrinsic fork/violation candidates!
    const n_uncal: usize = 128;
    var src_u: [n_uncal * 4]u8 = undefined;
    var toks_u: [n_uncal]u32 = undefined;
    var spans_u: [n_uncal]ByteSpan = undefined;
    var telem_u: [n_uncal]TelemetryRow = undefined;
    for (0..n_uncal) |i| {
        @memcpy(src_u[i * 4 ..][0..4], "abc ");
        toks_u[i] = 42;
        spans_u[i] = .{ .start = @intCast(i * 4), .end = @intCast((i + 1) * 4) };
        telem_u[i] = .{ .nll_bits = 15.0, .entropy_bits = 1.0, .p1 = 0.55, .p2 = 0.43, .p3 = 0.01, .p4 = 0.01 };
    }
    var nm_u = try computeNoiseMask(gpa, cfg, &telem_u, &spans_u, &src_u, 128000);
    defer nm_u.deinit(gpa);
    try std.testing.expect(!nm_u.is_calibrated);

    var out_u = try runStage1(gpa, cfg, &toks_u, &telem_u, &spans_u, &src_u, 128000);
    defer out_u.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), out_u.candidates.len);

    // 2. Filled boundary ramps detect a buried spike right near token 2..5 (edge of document!).
    var telem_edge = telem_u;
    for (0..n_uncal) |i| {
        telem_edge[i] = .{ .nll_bits = 1.1, .entropy_bits = 1.3, .p1 = 0.75, .p2 = 0.08, .p3 = 0.04, .p4 = 0.02 };
    }
    for (2..6) |i| {
        telem_edge[i] = .{ .nll_bits = 10.5, .entropy_bits = 6.0, .p1 = 0.04, .p2 = 0.03, .p3 = 0.02, .p4 = 0.02 };
    }
    var out_edge = try runStage1(gpa, cfg, &toks_u, &telem_edge, &spans_u, &src_u, 32000);
    defer out_edge.deinit(gpa);
    var hit_edge = false;
    for (out_edge.candidates) |c| {
        if (c.tok_start <= 3 and c.tok_end >= 5) hit_edge = true;
    }
    try std.testing.expect(hit_edge);
}

test "structured legal/doc designators extracted consistently for W3 base, amendment, and query" {
    const gpa = std.testing.allocator;
    var syms: [2][64]u8 = undefined;
    var lens: [2]u8 = undefined;

    // 1. W3 base French Article 14.2 line extracts "article:14.2".
    const w3_base_art =
        "Article 14.2 (Plafond de Responsabilité Financière) : Sous réserve d'un avenant écrit, " ++
        "la responsabilité globale cumulée du prestataire au titre du présent contrat " ++
        "ne doit pas dépasser $250,000 pour l'ensemble des réclamations.";
    const n_art = extractLexicalSymbols(w3_base_art, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 1), n_art);
    try std.testing.expectEqualStrings("article:14.2", syms[0][0..lens[0]]);

    // 2. W3 base English Clause 33.4 line extracts "clause:33.4".
    const w3_base_clause =
        "Clause 33.4 (Aggregate Liability Cap) : Provider shall not be liable for aggregate " ++
        "claims exceeding $250,000 unless expressly superseded by a signed written Amendment.";
    const n_clause = extractLexicalSymbols(w3_base_clause, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 1), n_clause);
    try std.testing.expectEqualStrings("clause:33.4", syms[0][0..lens[0]]);

    // 3. W3 amendment line extracts BOTH "article:14.2" and "clause:33.4" even with other tokens present.
    const w3_amend_line =
        "1. Amended Liability Cap (Article 14.2 / Clause 33.4): The prior liability cap is hereby revoked " ++
        "and replaced with a binding aggregate liability cap of $400,000 (USD).";
    const n_amend = extractLexicalSymbols(w3_amend_line, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 2), n_amend);
    try std.testing.expectEqualStrings("article:14.2", syms[0][0..lens[0]]);
    try std.testing.expectEqualStrings("clause:33.4", syms[1][0..lens[1]]);

    // Priority dominance: designators win the 2-slot budget over priority-4 lexical identifiers.
    const crowded = "Ref CTR-8841-992B MasterServiceAgreement_v2_2026: Clause 33.4: and Article 14.2.";
    const n_crowded = extractLexicalSymbols(crowded, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 2), n_crowded);
    try std.testing.expectEqualStrings("clause:33.4", syms[0][0..lens[0]]);
    try std.testing.expectEqualStrings("article:14.2", syms[1][0..lens[1]]);

    // Trailing period stripping, tabs, case folding, and all 7 designator keywords.
    const multi_kw = "See SECTION\t2.1.3. and Schedule 4B, Exhibit 9.1, Appendix 2, Amendment 1";
    const n_sec = extractLexicalSymbols(multi_kw, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 2), n_sec);
    try std.testing.expectEqualStrings("section:2.1.3", syms[0][0..lens[0]]);
    try std.testing.expectEqualStrings("schedule:4b", syms[1][0..lens[1]]);

    const all_q = try extractQuerySymbols(gpa, multi_kw);
    defer freeQuerySymbols(gpa, all_q);
    try std.testing.expectEqual(@as(usize, 5), all_q.len);
    try std.testing.expectEqualStrings("section:2.1.3", all_q[0]);
    try std.testing.expectEqualStrings("schedule:4b", all_q[1]);
    try std.testing.expectEqualStrings("exhibit:9.1", all_q[2]);
    try std.testing.expectEqualStrings("appendix:2", all_q[3]);
    try std.testing.expectEqualStrings("amendment:1", all_q[4]);

    // Overlong designator number clamps strictly to <= 64 bytes and strips any trailing `.`.
    const long_desig = "Amendment 1.2.3.4.5.6.7.8.9.0.1.2.3.4.5.6.7.8.9.0.1.2.3.4.5.6.7.8.9.0";
    const n_long = extractLexicalSymbols(long_desig, &syms, &lens);
    try std.testing.expectEqual(@as(u8, 1), n_long);
    try std.testing.expect(lens[0] <= 64 and lens[0] > 10);
    try std.testing.expect(syms[0][lens[0] - 1] != '.');
    try std.testing.expect(std.mem.startsWith(u8, syms[0][0..lens[0]], "amendment:1.2.3."));

    // Non-horizontal whitespace (`\n`) and mid-word prefix (`subclause`) must not match.
    const n_reject = extractLexicalSymbols("Article\n14.2 and subclause 33.4", &syms, &lens);
    try std.testing.expectEqual(@as(u8, 0), n_reject);

    // 4. Query-side extraction matches the exact same canonical designators.
    const qsyms = try extractQuerySymbols(gpa, "Under Clause 33.4 (Article 14.2), what is the liability cap?");
    defer freeQuerySymbols(gpa, qsyms);
    var q_has_clause = false;
    var q_has_article = false;
    for (qsyms) |s| {
        if (std.mem.eql(u8, s, "clause:33.4")) q_has_clause = true;
        if (std.mem.eql(u8, s, "article:14.2")) q_has_article = true;
    }
    try std.testing.expect(q_has_clause);
    try std.testing.expect(q_has_article);
}

test "supersession amendment line classifies as critical constraint_clause with score >= 94.0" {
    const gpa = std.testing.allocator;

    // Supersession phrase coverage in hasConstraintPhrase.
    try std.testing.expect(hasConstraintPhrase("The prior liability cap is hereby revoked and replaced with $400,000."));
    try std.testing.expect(hasConstraintPhrase("Clause 33.4 is superseded by this addendum."));
    try std.testing.expect(hasConstraintPhrase("Article 14.2 is amended to $400,000."));
    try std.testing.expect(hasConstraintPhrase("Old terms are no longer in effect."));
    try std.testing.expect(hasConstraintPhrase("This schedule overrides prior limits."));

    const amend_doc =
        "1. Amended Liability Cap (Article 14.2 / Clause 33.4): The prior liability cap is hereby revoked " ++
        "and replaced with $400,000.\n";

    // Direct lexical site classification: constraint_clause, critical, priority >= 94.0, both designators.
    var raw_sites = try scanLexicalSites(gpa, amend_doc);
    defer raw_sites.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), raw_sites.items.len);
    const rs = raw_sites.items[0];
    try std.testing.expectEqual(SpanKind.constraint_clause, rs.kind);
    try std.testing.expect(rs.is_critical);
    try std.testing.expect(rs.priority >= 94.0);
    try std.testing.expectEqual(@as(u8, 2), rs.sym_count);
    try std.testing.expectEqualStrings("article:14.2", rs.syms[0][0..rs.sym_lens[0]]);
    try std.testing.expectEqualStrings("clause:33.4", rs.syms[1][0..rs.sym_lens[1]]);

    // End-to-end Stage-1 hybrid pipeline classification & scoring (`score >= 94.0`).
    const cfg: Config = .{ .salience_mode = .hybrid };
    try cfg.validate();

    const n = amend_doc.len;
    const tokens = try gpa.alloc(u32, n);
    defer gpa.free(tokens);
    const spans = try gpa.alloc(ByteSpan, n);
    defer gpa.free(spans);
    const telem = try gpa.alloc(TelemetryRow, n);
    defer gpa.free(telem);

    for (0..n) |i| {
        tokens[i] = amend_doc[i];
        spans[i] = .{ .start = @intCast(i), .end = @intCast(i + 1) };
        telem[i] = .{ .nll_bits = 1.5, .entropy_bits = 1.8, .p1 = 0.70, .p2 = 0.10, .p3 = 0.05, .p4 = 0.02 };
    }

    var out = try runStage1(gpa, cfg, tokens, telem, spans, amend_doc, 256);
    defer out.deinit(gpa);

    var matched = false;
    for (out.candidates) |c| {
        if (c.kind == .constraint_clause and c.is_critical and c.score >= 94.0) {
            var has_art = false;
            var has_cl = false;
            for (0..c.symbol_count) |k| {
                if (std.mem.eql(u8, c.symbolSlice(k), "article:14.2")) has_art = true;
                if (std.mem.eql(u8, c.symbolSlice(k), "clause:33.4")) has_cl = true;
            }
            if (has_art and has_cl) matched = true;
        }
    }
    try std.testing.expect(matched);
}
