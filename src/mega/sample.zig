//! Host sampler over the logits read back from the GPU, in the order Hugging
//! Face's generate applies them: repetition penalty (over every token in the
//! sequence so far, prompt included), then temperature, top-k, top-p, then a
//! draw from the softmax with a seeded generator. Temperature 0 with no
//! penalty is greedy, which the CLI serves from the engine's GPU argmax and
//! never through this file.
const std = @import("std");
const fire_sampling = @import("fire_sampling");
const Allocator = std.mem.Allocator;

pub const Params = struct {
    temperature: f32 = 0,
    /// 0 = off.
    top_k: u32 = 0,
    /// 1 = off.
    top_p: f32 = 1,
    /// 0 = off. Drops tokens with prob < min_p * max_prob after softmax.
    min_p: f32 = 0,
    /// 0 = off. OpenAI-style flat subtraction from logits of tokens generated in this turn.
    presence_penalty: f32 = 0,
    /// 0 = off. OpenAI-style count-scaled subtraction (`frequency_penalty * gen_count[id]`).
    frequency_penalty: f32 = 0,
    /// 1 = off. Logits of seen tokens: positive divided by it, negative multiplied.
    repetition_penalty: f32 = 1,
    /// 0 = off. Exponential penalty multiplier for repeated n-gram continuations (DRY).
    dry_multiplier: f32 = 0,
    /// Base of the DRY exponential penalty (`dry_multiplier * dry_base^(match_len - dry_allowed_length)`).
    dry_base: f32 = 1.75,
    /// Minimum matched suffix length before DRY applies (>= 1 when `dry_multiplier > 0`).
    dry_allowed_length: u32 = 2,
    /// Tail window scanned by DRY; 0 = full ring up to 4096 tokens.
    dry_penalty_last_n: u32 = 512,
    /// Token IDs that break DRY n-gram matching and are never DRY-penalized.
    dry_breakers: []const u32 = &.{},
    /// 0 = off; >= 3 bans the token starting repeat #N of a generated periodic cycle (period <= 64).
    loop_breaker_repeats: u32 = 0,
    seed: u64 = 0,

    pub fn hasPenalties(self: Params) bool {
        return self.repetition_penalty != 1 or self.presence_penalty != 0 or self.frequency_penalty != 0 or self.dry_multiplier > 0 or self.loop_breaker_repeats >= 3;
    }

    pub fn greedy(self: Params) bool {
        return self.temperature == 0 and !self.hasPenalties();
    }

    pub fn validate(self: Params) !void {
        if (!(self.temperature >= 0) or !std.math.isFinite(self.temperature)) return error.InvalidTemperature;
        if (!(self.top_p > 0 and self.top_p <= 1)) return error.InvalidTopP;
        if (!(self.min_p >= 0 and self.min_p <= 1) or !std.math.isFinite(self.min_p)) return error.InvalidMinP;
        if (!std.math.isFinite(self.presence_penalty)) return error.InvalidPresencePenalty;
        if (!std.math.isFinite(self.frequency_penalty)) return error.InvalidFrequencyPenalty;
        if (!(self.repetition_penalty > 0) or !std.math.isFinite(self.repetition_penalty)) return error.InvalidRepetitionPenalty;
        if (!(self.dry_multiplier >= 0) or !std.math.isFinite(self.dry_multiplier)) return error.InvalidDryMultiplier;
        if (!(self.dry_base >= 1.0) or !std.math.isFinite(self.dry_base)) return error.InvalidDryBase;
        if (self.dry_multiplier > 0 and self.dry_allowed_length < 1) return error.InvalidDryAllowedLength;
        if (self.loop_breaker_repeats == 1 or self.loop_breaker_repeats == 2) return error.InvalidLoopBreakerRepeats;
    }

    /// Fields of a generation_config.json (do_sample false means greedy).
    pub fn fromGenerationConfig(a: Allocator, bytes: []const u8) !Params {
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
        if (v != .object) return error.InvalidGenerationConfig;
        const o = v.object;
        var p: Params = .{};
        const do_sample = if (o.get("do_sample")) |d| d == .bool and d.bool else false;
        if (do_sample) {
            p.temperature = if (o.get("temperature")) |t| try number(t) else 1;
            if (o.get("top_k")) |t| p.top_k = @intFromFloat(try number(t));
            if (o.get("top_p")) |t| p.top_p = try number(t);
        }
        if (o.get("repetition_penalty")) |t| p.repetition_penalty = try number(t);
        try p.validate();
        return p;
    }
};

fn number(v: std.json.Value) !f32 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| @floatCast(f),
        else => error.InvalidGenerationConfig,
    };
}

const Candidate = struct { id: u32, logit: f32 };

const max_history: usize = 4096;

pub const Sampler = struct {
    params: Params,
    rng: std.Random.DefaultPrng,
    seen: std.DynamicBitSetUnmanaged,
    gen_seen: std.DynamicBitSetUnmanaged,
    gen_counts: []u16,
    history: []u32,
    history_head: usize = 0,
    history_len: usize = 0,
    gen_len: usize = 0,
    dry_breaker_set: std.DynamicBitSetUnmanaged,
    scratch: []f32,
    heap_scratch: std.ArrayList(f32) = .empty,
    filter_idx: std.ArrayList(u32) = .empty,
    candidates: std.ArrayList(Candidate) = .empty,

    pub fn init(gpa: Allocator, params: Params, vocab: u32) !Sampler {
        try params.validate();
        const scratch = try gpa.alloc(f32, vocab);
        errdefer gpa.free(scratch);
        var seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, vocab);
        errdefer seen.deinit(gpa);
        var gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, vocab);
        errdefer gen_seen.deinit(gpa);
        const gen_counts = try gpa.alloc(u16, vocab);
        errdefer gpa.free(gen_counts);
        @memset(gen_counts, 0);
        const history = try gpa.alloc(u32, max_history);
        errdefer gpa.free(history);
        var dry_breaker_set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, if (params.dry_breakers.len > 0) vocab else 0);
        errdefer dry_breaker_set.deinit(gpa);
        for (params.dry_breakers) |id| if (id < dry_breaker_set.bit_length) dry_breaker_set.set(id);
        return .{
            .params = params,
            .rng = .init(params.seed),
            .seen = seen,
            .gen_seen = gen_seen,
            .gen_counts = gen_counts,
            .history = history,
            .dry_breaker_set = dry_breaker_set,
            .scratch = scratch,
        };
    }
    pub fn deinit(self: *Sampler, gpa: Allocator) void {
        self.seen.deinit(gpa);
        self.gen_seen.deinit(gpa);
        gpa.free(self.gen_counts);
        gpa.free(self.history);
        self.dry_breaker_set.deinit(gpa);
        gpa.free(self.scratch);
        self.heap_scratch.deinit(gpa);
        self.filter_idx.deinit(gpa);
        self.candidates.deinit(gpa);
    }
    inline fn historyAt(self: *const Sampler, idx: usize) u32 {
        return self.history[(self.history_head + idx) % max_history];
    }
    inline fn isDryBreaker(self: *const Sampler, id: u32) bool {
        return id < self.dry_breaker_set.bit_length and self.dry_breaker_set.isSet(id);
    }
    fn appendHistory(self: *Sampler, id: u32, generated: bool) void {
        if (self.history_len < max_history) {
            self.history[(self.history_head + self.history_len) % max_history] = id;
            self.history_len += 1;
        } else {
            self.history[self.history_head] = id;
            self.history_head = (self.history_head + 1) % max_history;
        }
        if (generated) {
            self.gen_len = @min(self.gen_len + 1, max_history);
        } else {
            self.gen_len = 0;
        }
    }
    /// Tokens entering the sequence (prompt and generated), for repetition_penalty and DRY.
    pub fn observe(self: *Sampler, ids: []const u32) void {
        for (ids) |id| if (id < self.seen.bit_length) {
            self.seen.set(id);
            self.appendHistory(id, false);
        };
    }
    /// Tokens generated in the current completion turn (updates repetition, presence, frequency, DRY, and loop-breaker state).
    pub fn observeGenerated(self: *Sampler, ids: []const u32) void {
        for (ids) |id| if (id < self.seen.bit_length) {
            self.seen.set(id);
            self.gen_seen.set(id);
            self.gen_counts[id] +|= 1;
            self.appendHistory(id, true);
        };
    }
    pub fn reset(self: *Sampler) void {
        self.seen.unsetAll();
        self.gen_seen.unsetAll();
        @memset(self.gen_counts, 0);
        self.history_head = 0;
        self.history_len = 0;
        self.gen_len = 0;
    }

    pub fn applyPenalties(self: *Sampler, logits: []const f32, out: []f32) !void {
        std.debug.assert(out.len == logits.len);
        if (fire_sampling.enabled()) {
            _ = try fire_sampling.greedy(logits);
            @memcpy(out, logits);
        } else {
            for (logits, 0..) |v, i| {
                if (!std.math.isFinite(v)) return error.NonFiniteLogits;
                out[i] = v;
            }
        }
        const p = self.params;
        if (p.repetition_penalty != 1) {
            var it = self.seen.iterator(.{});
            while (it.next()) |id| {
                if (id >= out.len) break;
                out[id] = if (out[id] < 0) out[id] * p.repetition_penalty else out[id] / p.repetition_penalty;
            }
        }
        if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
            var it = self.gen_seen.iterator(.{});
            while (it.next()) |id| {
                if (id >= out.len) break;
                if (p.presence_penalty != 0) out[id] -= p.presence_penalty;
                if (p.frequency_penalty != 0) out[id] -= p.frequency_penalty * @as(f32, @floatFromInt(self.gen_counts[id]));
            }
        }
        if (p.dry_multiplier > 0 and self.history_len >= 2 and self.history_len > p.dry_allowed_length) {
            const last_tok = self.historyAt(self.history_len - 1);
            if (!self.isDryBreaker(last_tok)) {
                const window: usize = @min(self.history_len, if (p.dry_penalty_last_n == 0) max_history else @min(@as(usize, p.dry_penalty_last_n), max_history));
                const start: usize = self.history_len - window;
                const max_match: usize = @as(usize, p.dry_allowed_length) +| 20;
                var dry_ids: [64]u32 = undefined;
                var dry_lens: [64]usize = undefined;
                var dry_n: usize = 0;
                var i: usize = self.history_len - 1;
                while (i > start) {
                    i -= 1;
                    if (self.historyAt(i) != last_tok) continue;
                    const next_tok = self.historyAt(i + 1);
                    if (next_tok >= out.len or self.isDryBreaker(next_tok)) continue;
                    var match_len: usize = 1;
                    while (match_len <= i and match_len < self.history_len - 1 and match_len < max_match) {
                        const prev_hist = self.historyAt(i - match_len);
                        const prev_tail = self.historyAt(self.history_len - 1 - match_len);
                        if (prev_hist != prev_tail or self.isDryBreaker(prev_hist)) break;
                        match_len += 1;
                    }
                    if (match_len >= p.dry_allowed_length) {
                        var found: ?usize = null;
                        var min_idx: usize = 0;
                        for (0..dry_n) |k| {
                            if (dry_ids[k] == next_tok) {
                                found = k;
                                break;
                            }
                            if (dry_lens[k] < dry_lens[min_idx]) min_idx = k;
                        }
                        if (found) |k| {
                            if (match_len > dry_lens[k]) dry_lens[k] = match_len;
                        } else if (dry_n < dry_ids.len) {
                            dry_ids[dry_n] = next_tok;
                            dry_lens[dry_n] = match_len;
                            dry_n += 1;
                        } else if (match_len > dry_lens[min_idx]) {
                            dry_ids[min_idx] = next_tok;
                            dry_lens[min_idx] = match_len;
                        }
                    }
                }
                for (0..dry_n) |k| {
                    const exp_u = @min(dry_lens[k] - p.dry_allowed_length, 20);
                    const pen_f64 = @as(f64, p.dry_multiplier) * std.math.pow(f64, @as(f64, p.dry_base), @as(f64, @floatFromInt(exp_u)));
                    const pen: f32 = if (std.math.isFinite(pen_f64)) @floatCast(@min(pen_f64, 1e6)) else 1e6;
                    out[dry_ids[k]] -= pen;
                }
            }
        }
        if (p.loop_breaker_repeats >= 3) {
            const r: usize = p.loop_breaker_repeats;
            if (self.gen_len >= r - 1) {
                const max_period = @min(@as(usize, 64), self.gen_len / (r - 1));
                var banned: [64]u32 = undefined;
                var banned_n: usize = 0;
                for (1..max_period + 1) |period| {
                    const pat_start = self.history_len - period;
                    var matched = true;
                    // `r - 1` consecutive completed copies ban the token starting copy #`r`.
                    var rep: usize = 1;
                    while (rep < r - 1 and matched) : (rep += 1) {
                        const rep_start = self.history_len - (rep + 1) * period;
                        for (0..period) |j| {
                            if (self.historyAt(rep_start + j) != self.historyAt(pat_start + j)) {
                                matched = false;
                                break;
                            }
                        }
                    }
                    if (matched) {
                        const ban_tok = self.historyAt(pat_start);
                        if (ban_tok < out.len and std.mem.indexOfScalar(u32, banned[0..banned_n], ban_tok) == null) {
                            out[ban_tok] -= 50.0;
                            banned[banned_n] = ban_tok;
                            banned_n += 1;
                        }
                    }
                }
            }
        }
    }

    pub fn sample(self: *Sampler, gpa: Allocator, logits: []const f32) !u32 {
        if (logits.len == 0) return 0;
        const p = self.params;
        const has_penalty = p.hasPenalties();
        var max_raw: f32 = -std.math.inf(f32);
        var best_idx: u32 = 0;
        const x: []const f32 = if (!has_penalty) blk: {
            if (fire_sampling.enabled()) {
                best_idx = try fire_sampling.greedy(logits);
                if (p.temperature == 0) return best_idx;
                max_raw = logits[best_idx];
            } else {
                for (logits, 0..) |v, i| {
                    if (!std.math.isFinite(v)) return error.NonFiniteLogits;
                    if (v > max_raw) {
                        max_raw = v;
                        best_idx = @intCast(i);
                    }
                }
                if (p.temperature == 0) return best_idx;
            }
            break :blk logits;
        } else blk: {
            const xm = self.scratch[0..logits.len];
            try self.applyPenalties(logits, xm);
            if (fire_sampling.enabled()) {
                if (fire_sampling.greedyRaw(xm)) |idx| {
                    best_idx = idx;
                    max_raw = xm[idx];
                } else {
                    max_raw = -std.math.inf(f32);
                    best_idx = 0;
                    for (xm, 0..) |v, i| {
                        if (v > max_raw) {
                            max_raw = v;
                            best_idx = @intCast(i);
                        }
                    }
                }
            } else {
                max_raw = -std.math.inf(f32);
                best_idx = 0;
                for (xm, 0..) |v, i| {
                    if (v > max_raw) {
                        max_raw = v;
                        best_idx = @intCast(i);
                    }
                }
            }
            if (p.temperature == 0) return best_idx;
            break :blk xm;
        };
        // Pre-filter logits on raw scores before dividing/exponentiating, avoiding full-vocab scaling + exp.
        const min_p_cut: f32 = if (p.min_p > 0)
            @floatCast(@as(f64, max_raw) + @as(f64, p.temperature) * (@log(@as(f64, p.min_p)) - 1e-3))
        else
            -std.math.inf(f32);
        const c = &self.candidates;
        c.clearRetainingCapacity();
        var total: f64 = 0;
        const thresh: f32 = if (p.top_k > 0 and p.top_k < x.len)
            @max(try kthLargest(&self.heap_scratch, gpa, x, p.top_k), min_p_cut)
        else blk: {
            const base_cut: f32 = @floatCast(@as(f64, max_raw) - 30.0 * @as(f64, p.temperature));
            break :blk @max(base_cut, min_p_cut);
        };
        const fire_filter_cap: usize = @min(x.len, 2048);
        var tail_start: usize = 0;
        if (fire_sampling.filterEnabled() and std.math.isFinite(thresh) and fire_filter_cap > 0) {
            try self.filter_idx.ensureTotalCapacity(gpa, fire_filter_cap);
            const fslice = self.filter_idx.allocatedSlice()[0..fire_filter_cap];
            if (fire_sampling.filterGePrefix(x, thresh, fslice)) |res| {
                try c.ensureUnusedCapacity(gpa, res.count);
                for (fslice[0..res.count]) |id| {
                    const w: f32 = @exp((x[id] - max_raw) / p.temperature);
                    c.appendAssumeCapacity(.{ .id = id, .logit = w });
                    total += w;
                }
                tail_start = if (res.overflow) fslice[res.count - 1] + 1 else x.len;
            }
        }
        for (x[tail_start..], tail_start..) |v, i| if (v >= thresh) {
            const w: f32 = @exp((v - max_raw) / p.temperature);
            try c.append(gpa, .{ .id = @intCast(i), .logit = w });
            total += w;
        };
        if (p.min_p > 0) {
            // After exp(logit - max), max element has e.logit == 1.0, so p_i >= min_p * p_max <=> e.logit >= min_p.
            var n_keep: usize = 0;
            var new_total: f64 = 0;
            for (c.items) |e| if (e.logit >= p.min_p) {
                c.items[n_keep] = e;
                new_total += e.logit;
                n_keep += 1;
            };
            if (n_keep > 0) {
                c.items.len = n_keep;
                total = new_total;
            }
        }
        if (p.top_p < 1) {
            // HF: in ascending order, drop tokens while the cumulative probability is <= 1 - top_p; keep at least one.
            // Tokens below a cutoff whose total mass is itself <= 1 - top_p come first in that order and are all
            // dropped, so only the rest is sorted (the whole vocabulary otherwise: ~10 ms a token).
            var below: f64 = 0;
            var cutoff: f32 = 1.0 / 1024.0;
            while (cutoff > 1e-30) : (cutoff /= 1024.0) {
                below = 0;
                for (c.items) |e| if (e.logit < cutoff) {
                    below += e.logit;
                };
                if (below / total <= 1 - p.top_p) break;
            } else {
                cutoff = 0;
                below = 0;
            }
            if (cutoff > 0) {
                var n: usize = 0;
                for (c.items) |e| if (e.logit >= cutoff) {
                    c.items[n] = e;
                    n += 1;
                };
                c.items.len = n;
            }
            std.sort.pdq(Candidate, c.items, {}, struct {
                fn lt(_: void, l: Candidate, r: Candidate) bool {
                    return l.logit < r.logit or (l.logit == r.logit and l.id > r.id);
                }
            }.lt);
            var cum: f64 = below / total;
            var drop: usize = 0;
            while (drop + 1 < c.items.len) : (drop += 1) {
                cum += c.items[drop].logit / total;
                if (cum > 1 - p.top_p) break;
            }
            var kept: f64 = 0;
            for (c.items[drop..]) |e| kept += e.logit;
            std.mem.copyForwards(Candidate, c.items[0 .. c.items.len - drop], c.items[drop..]);
            c.items.len -= drop;
            total = kept;
        }
        var r = self.rng.random().float(f64) * total;
        for (c.items) |e| {
            r -= e.logit;
            if (r < 0) return e.id;
        }
        return c.items[c.items.len - 1].id;
    }
};

/// Lowest index of the maximum.
pub fn argmax(x: []const f32) u32 {
    if (fire_sampling.enabled() and x.len > 0) {
        if (fire_sampling.greedyRaw(x)) |idx| return idx;
    }
    var best: u32 = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = @intCast(i);
    };
    return best;
}

inline fn siftDownMinHeap(items: []f32, v: f32) void {
    items[0] = v;
    const k = items.len;
    var i: usize = 0;
    while (true) {
        const l = 2 * i + 1;
        if (l >= k) break;
        var m = l;
        if (l + 1 < k and items[l + 1] < items[l]) m = l + 1;
        if (items[i] <= items[m]) break;
        std.mem.swap(f32, &items[i], &items[m]);
        i = m;
    }
}

/// The k-th largest value, through a reusable size-k min-heap accelerated by Fire NEON `nextGt`.
fn kthLargest(h: *std.ArrayList(f32), gpa: Allocator, x: []const f32, k: u32) !f32 {
    h.clearRetainingCapacity();
    try h.ensureTotalCapacity(gpa, k);
    for (x[0..k]) |v| {
        h.appendAssumeCapacity(v);
        var idx = h.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (h.items[parent] <= h.items[idx]) break;
            std.mem.swap(f32, &h.items[parent], &h.items[idx]);
            idx = parent;
        }
    }
    if (fire_sampling.filterEnabled()) {
        var pos: usize = k;
        while (pos < x.len) {
            pos = fire_sampling.nextGt(x, pos, h.items[0]);
            if (pos >= x.len) break;
            const v = x[pos];
            pos += 1;
            if (v > h.items[0]) siftDownMinHeap(h.items, v);
        }
    } else {
        for (x[k..]) |v| {
            if (v > h.items[0]) siftDownMinHeap(h.items, v);
        }
    }
    return h.items[0];
}

test "sampler: penalty, top-k, top-p, seeded determinism" {
    const gpa = std.testing.allocator;
    var s = try Sampler.init(gpa, .{ .temperature = 0, .repetition_penalty = 2 }, 4);
    defer s.deinit(gpa);
    s.observe(&.{0});
    // 3.0 / 2 = 1.5 < 2.0: the penalty moves the argmax.
    try std.testing.expectEqual(@as(u32, 1), try s.sample(gpa, &.{ 3.0, 2.0, -1.0, 0.0 }));
    var k1 = try Sampler.init(gpa, .{ .temperature = 1, .top_k = 1, .seed = 7 }, 5);
    defer k1.deinit(gpa);
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 3), try k1.sample(gpa, &.{ 0, 1, 2, 9, 3 }));
    var p = try Sampler.init(gpa, .{ .temperature = 1, .top_p = 0.5, .seed = 1 }, 3);
    defer p.deinit(gpa);
    // Probabilities about 0.84 / 0.11 / 0.04: top-p 0.5 keeps only the first.
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 0), try p.sample(gpa, &.{ 4, 2, 1 }));
    // Many tiny tokens below the cutoff: still only the first survives top-p 0.5.
    var wide = try Sampler.init(gpa, .{ .temperature = 1, .top_p = 0.5, .seed = 2 }, 3000);
    defer wide.deinit(gpa);
    var many: [3000]f32 = @splat(-20);
    many[1234] = 10;
    many[7] = 9;
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 1234), try wide.sample(gpa, &many));
    var a = try Sampler.init(gpa, .{ .temperature = 1, .seed = 42 }, 8);
    defer a.deinit(gpa);
    var b = try Sampler.init(gpa, .{ .temperature = 1, .seed = 42 }, 8);
    defer b.deinit(gpa);
    const logits = [_]f32{ 0.1, 0.5, 0.2, 0.9, 0.3, 0.0, 0.4, 0.8 };
    for (0..50) |_| try std.testing.expectEqual(try a.sample(gpa, &logits), try b.sample(gpa, &logits));
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const g = try Params.fromGenerationConfig(arena.allocator(), "{\"do_sample\":true,\"temperature\":0.1,\"top_k\":50,\"repetition_penalty\":1.1}");
    try std.testing.expectEqual(@as(u32, 50), g.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), g.temperature, 1e-7);
    try std.testing.expect(!g.greedy());
    try std.testing.expect((try Params.fromGenerationConfig(arena.allocator(), "{\"do_sample\":false}")).greedy());
}

fn bruteForceSampleRef(gpa: Allocator, p: Params, rng: *std.Random.DefaultPrng, seen: *std.DynamicBitSetUnmanaged, gen_seen: *std.DynamicBitSetUnmanaged, gen_counts: []const u16, logits: []const f32) !u32 {
    const x = try gpa.alloc(f32, logits.len);
    defer gpa.free(x);
    @memcpy(x, logits);
    for (x) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
    if (p.repetition_penalty != 1) {
        var it = seen.iterator(.{});
        while (it.next()) |id| {
            if (id >= x.len) break;
            x[id] = if (x[id] < 0) x[id] * p.repetition_penalty else x[id] / p.repetition_penalty;
        }
    }
    if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
        var it = gen_seen.iterator(.{});
        while (it.next()) |id| {
            if (id >= x.len) break;
            if (p.presence_penalty != 0) x[id] -= p.presence_penalty;
            if (p.frequency_penalty != 0) x[id] -= p.frequency_penalty * @as(f32, @floatFromInt(gen_counts[id]));
        }
    }
    if (p.temperature == 0) return argmax(x);
    for (x) |*v| v.* /= p.temperature;
    var c: std.ArrayList(Candidate) = .empty;
    defer c.deinit(gpa);
    if (p.top_k > 0 and p.top_k < x.len) {
        var ref_heap: std.ArrayList(f32) = .empty;
        defer ref_heap.deinit(gpa);
        const kth = try kthLargest(&ref_heap, gpa, x, p.top_k);
        for (x, 0..) |v, i| if (v >= kth) try c.append(gpa, .{ .id = @intCast(i), .logit = v });
    } else {
        try c.ensureTotalCapacity(gpa, x.len);
        for (x, 0..) |v, i| c.appendAssumeCapacity(.{ .id = @intCast(i), .logit = v });
    }
    var max: f32 = -std.math.inf(f32);
    for (c.items) |e| max = @max(max, e.logit);
    var total: f64 = 0;
    for (c.items) |*e| {
        e.logit = @exp(e.logit - max);
        total += e.logit;
    }
    if (p.min_p > 0) {
        var n_keep: usize = 0;
        var new_total: f64 = 0;
        for (c.items) |e| if (e.logit >= p.min_p) {
            c.items[n_keep] = e;
            new_total += e.logit;
            n_keep += 1;
        };
        if (n_keep > 0) {
            c.items.len = n_keep;
            total = new_total;
        }
    }
    if (p.top_p < 1) {
        var below: f64 = 0;
        var cutoff: f32 = 1.0 / 1024.0;
        while (cutoff > 1e-30) : (cutoff /= 1024.0) {
            below = 0;
            for (c.items) |e| if (e.logit < cutoff) {
                below += e.logit;
            };
            if (below / total <= 1 - p.top_p) break;
        } else {
            cutoff = 0;
            below = 0;
        }
        if (cutoff > 0) {
            var n: usize = 0;
            for (c.items) |e| if (e.logit >= cutoff) {
                c.items[n] = e;
                n += 1;
            };
            c.items.len = n;
        }
        std.sort.pdq(Candidate, c.items, {}, struct {
            fn lt(_: void, l: Candidate, r: Candidate) bool {
                return l.logit < r.logit or (l.logit == r.logit and l.id > r.id);
            }
        }.lt);
        var cum: f64 = below / total;
        var drop: usize = 0;
        while (drop + 1 < c.items.len) : (drop += 1) {
            cum += c.items[drop].logit / total;
            if (cum > 1 - p.top_p) break;
        }
        var kept: f64 = 0;
        for (c.items[drop..]) |e| kept += e.logit;
        std.mem.copyForwards(Candidate, c.items[0 .. c.items.len - drop], c.items[drop..]);
        c.items.len -= drop;
        total = kept;
    }
    var r = rng.random().float(f64) * total;
    for (c.items) |e| {
        r -= e.logit;
        if (r < 0) return e.id;
    }
    return c.items[c.items.len - 1].id;
}

test "sampler: logit-cutoff pre-filter matches brute-force reference across regimes" {
    const gpa = std.testing.allocator;
    const V = 4096;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);
    var gen_rng = std.Random.DefaultPrng.init(123456);
    for (logits, 0..) |*v, i| {
        // Long tail of low logits + realistic multi-modal top logits.
        v.* = -25.0 + 30.0 * gen_rng.random().float(f32);
        if (i % 97 == 0) v.* += 10.0;
    }
    logits[77] = 16.5;
    logits[512] = 16.5; // tie test
    logits[1234] = 15.8;
    logits[3999] = 14.9;

    const configs = [_]Params{
        .{ .temperature = 0.8, .top_p = 0.95, .seed = 11 },
        .{ .temperature = 0.8, .min_p = 0.05, .seed = 22 },
        .{ .temperature = 0.7, .top_k = 20, .top_p = 0.9, .min_p = 0.02, .seed = 33 },
        .{ .temperature = 0.7, .top_k = 0, .top_p = 1.0, .seed = 44 },
        .{ .temperature = 1e-5, .top_p = 0.95, .min_p = 0.05, .seed = 55 },
        .{ .temperature = 0.8, .top_p = 0.95, .repetition_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.4, .seed = 66 },
    };

    for (configs) |cfg| {
        var s = try Sampler.init(gpa, cfg, V);
        defer s.deinit(gpa);
        var ref_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_seen.deinit(gpa);
        var ref_gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_gen_seen.deinit(gpa);
        const ref_gen_counts = try gpa.alloc(u16, V);
        defer gpa.free(ref_gen_counts);
        @memset(ref_gen_counts, 0);
        var ref_rng = std.Random.DefaultPrng.init(cfg.seed);

        if (cfg.repetition_penalty != 1) {
            const prompt_ids = [_]u32{ 77, 512, 1234 };
            s.observe(&prompt_ids);
            for (prompt_ids) |id| ref_seen.set(id);
            const gen_ids = [_]u32{ 77, 77, 3999 };
            s.observeGenerated(&gen_ids);
            for (gen_ids) |id| {
                ref_seen.set(id);
                ref_gen_seen.set(id);
                ref_gen_counts[id] +|= 1;
            }
        }

        for (0..32) |_| {
            const got = try s.sample(gpa, logits);
            const want = try bruteForceSampleRef(gpa, cfg, &ref_rng, &ref_seen, &ref_gen_seen, ref_gen_counts, logits);
            try std.testing.expectEqual(want, got);
        }
    }

    // Tiny T near 0 never produces NaN/Inf even with very negative tail (tied max draws 77 or 512).
    var s_tiny = try Sampler.init(gpa, .{ .temperature = 1e-5, .top_k = 5, .min_p = 1.0, .seed = 99 }, V);
    defer s_tiny.deinit(gpa);
    for (0..8) |_| {
        const id = try s_tiny.sample(gpa, logits);
        try std.testing.expect(id == 77 or id == 512);
    }
    logits[77] = 17.5;
    for (0..8) |_| {
        try std.testing.expectEqual(@as(u32, 77), try s_tiny.sample(gpa, logits));
    }
    logits[77] = 16.5;

    // Penalties shift argmax / max_raw at T=0 and T>0.
    var s_pen = try Sampler.init(gpa, .{ .temperature = 0, .repetition_penalty = 2.0, .presence_penalty = 5.0 }, V);
    defer s_pen.deinit(gpa);
    s_pen.observeGenerated(&.{77});
    try std.testing.expectEqual(@as(u32, 512), try s_pen.sample(gpa, logits));
}

test "Sampler matches bruteForceSampleRef with Fire NEON enabled across vocab ties, penalties, and NaNs" {
    const gpa = std.testing.allocator;
    const V = 151_936;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);
    var gen_rng = std.Random.DefaultPrng.init(987654);
    for (logits, 0..) |*v, i| {
        v.* = -30.0 + 35.0 * gen_rng.random().float(f32);
        if (i % 257 == 0) v.* += 10.0;
    }
    logits[131_071] = 18.25;
    logits[131_072] = 18.25; // cross-32-block tie test (earliest wins)
    logits[V - 17] = 17.5;

    const cfgs = [_]Params{
        .{ .temperature = 0 },
        .{ .temperature = 0, .repetition_penalty = 1.4, .presence_penalty = 2.0, .frequency_penalty = 1.0 },
        .{ .temperature = 0.6, .top_p = 0.95, .seed = 101 },
        .{ .temperature = 0.6, .top_k = 10, .top_p = 0.95, .seed = 102 },
        .{ .temperature = 0.7, .top_k = 50, .top_p = 0.9, .min_p = 0.05, .seed = 123 },
        .{ .temperature = 0.8, .top_k = 200, .top_p = 1.0, .seed = 124 },
        .{ .temperature = 0.6, .top_p = 0.95, .min_p = 0.1, .seed = 125 },
        .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05, .repetition_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.4, .seed = 456 },
    };
    for (cfgs) |cfg| {
        var s = try Sampler.init(gpa, cfg, V);
        defer s.deinit(gpa);
        var ref_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_seen.deinit(gpa);
        var ref_gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_gen_seen.deinit(gpa);
        const ref_gen_counts = try gpa.alloc(u16, V);
        defer gpa.free(ref_gen_counts);
        @memset(ref_gen_counts, 0);
        var ref_rng = std.Random.DefaultPrng.init(cfg.seed);

        if (cfg.repetition_penalty != 1) {
            const prompt_ids = [_]u32{ 131_071, 131_072 };
            s.observe(&prompt_ids);
            for (prompt_ids) |id| ref_seen.set(id);
            const gen_ids = [_]u32{ 131_071, 131_071, V - 17 };
            s.observeGenerated(&gen_ids);
            for (gen_ids) |id| {
                ref_seen.set(id);
                ref_gen_seen.set(id);
                ref_gen_counts[id] +|= 1;
            }
        }
        const steps: usize = if (cfg.temperature == 0) 1 else 8;
        for (0..steps) |_| {
            const got = try s.sample(gpa, logits);
            const want = try bruteForceSampleRef(gpa, cfg, &ref_rng, &ref_seen, &ref_gen_seen, ref_gen_counts, logits);
            try std.testing.expectEqual(want, got);
        }
        if (cfg.temperature == 0 and cfg.repetition_penalty == 1) {
            try std.testing.expectEqual(@as(u32, 131_071), argmax(logits));
        }
    }

    var bad_logits: [65]f32 = @splat(1.0);
    var s_nan = try Sampler.init(gpa, .{ .temperature = 0 }, bad_logits.len);
    defer s_nan.deinit(gpa);
    for ([_]f32{ std.math.nan(f32), -std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        bad_logits[33] = bad;
        try std.testing.expectError(error.NonFiniteLogits, s_nan.sample(gpa, &bad_logits));
    }

    // Overflow growth path when more than initial filter_idx capacity (1024) survive cutoff.
    var wide_s = try Sampler.init(gpa, .{ .temperature = 0.6, .top_p = 0.95, .seed = 777 }, V);
    defer wide_s.deinit(gpa);
    const flat_logits = try gpa.alloc(f32, V);
    defer gpa.free(flat_logits);
    @memset(flat_logits, -5.0);
    for (0..3500) |k| flat_logits[k * 41] = 1.0;
    flat_logits[0] = -0.0;
    flat_logits[16384] = 0.0;
    var ref_s = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
    defer ref_s.deinit(gpa);
    var ref_gs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
    defer ref_gs.deinit(gpa);
    const ref_gc = try gpa.alloc(u16, V);
    defer gpa.free(ref_gc);
    @memset(ref_gc, 0);
    var ref_prng = std.Random.DefaultPrng.init(777);
    const zero_counts: []const u16 = ref_gc;
    for (0..4) |_| {
        try std.testing.expectEqual(
            try bruteForceSampleRef(gpa, .{ .temperature = 0.6, .top_p = 0.95, .seed = 777 }, &ref_prng, &ref_s, &ref_gs, zero_counts, flat_logits),
            try wide_s.sample(gpa, flat_logits),
        );
    }
}

test "DRY leaves non-repeating logits untouched" {
    const gpa = std.testing.allocator;
    const p: Params = .{ .temperature = 0, .dry_multiplier = 0.8, .dry_base = 1.75, .dry_allowed_length = 2 };
    try std.testing.expect(p.hasPenalties());
    try std.testing.expect(!p.greedy());
    try p.validate();
    try std.testing.expectError(error.InvalidDryMultiplier, (Params{ .dry_multiplier = -0.1 }).validate());
    try std.testing.expectError(error.InvalidDryBase, (Params{ .dry_base = 0.99 }).validate());
    try std.testing.expectError(error.InvalidDryAllowedLength, (Params{ .dry_multiplier = 0.5, .dry_allowed_length = 0 }).validate());
    try std.testing.expectError(error.InvalidLoopBreakerRepeats, (Params{ .loop_breaker_repeats = 1 }).validate());
    try std.testing.expectError(error.InvalidLoopBreakerRepeats, (Params{ .loop_breaker_repeats = 2 }).validate());

    var s = try Sampler.init(gpa, p, 32);
    defer s.deinit(gpa);
    s.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 13 });
    var logits: [32]f32 = @splat(0.5);
    logits[20] = 4.0;
    logits[21] = 2.0;
    var out: [32]f32 = undefined;
    try s.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);
}

test "DRY exponentially penalizes repeated suffix and respects breakers" {
    const gpa = std.testing.allocator;
    var logits: [32]f32 = @splat(0.5);
    logits[20] = 4.0;
    logits[21] = 3.0;
    var out: [32]f32 = undefined;

    // Repeated 3-token suffix [10, 11, 12] followed earlier by token 20.
    var s = try Sampler.init(gpa, .{
        .temperature = 0,
        .dry_multiplier = 0.8,
        .dry_base = 1.75,
        .dry_allowed_length = 2,
        .dry_penalty_last_n = 512,
    }, 32);
    defer s.deinit(gpa);
    s.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 12 });
    try s.applyPenalties(&logits, &out);
    // match_len = 3, dry_allowed_length = 2 => 0.8 * 1.75^(3 - 2) = 1.4.
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 - 1.4), out[20], 1e-5);
    try std.testing.expectEqual(@as(f32, 3.0), out[21]);
    // 4.0 - 1.4 = 2.6 < 3.0 => greedy argmax moves from 20 to 21.
    try std.testing.expectEqual(@as(u32, 21), try s.sample(gpa, &logits));

    // Breaker inside the suffix cuts match_len from 3 to 1 (< 2).
    var sb_mid = try Sampler.init(gpa, .{
        .temperature = 0,
        .dry_multiplier = 0.8,
        .dry_base = 1.75,
        .dry_allowed_length = 2,
        .dry_breakers = &.{11},
    }, 32);
    defer sb_mid.deinit(gpa);
    sb_mid.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 12 });
    try sb_mid.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);

    // reset() clears history while preserving dry_breaker_set.
    sb_mid.reset();
    sb_mid.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 12 });
    try sb_mid.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);

    // Breaker on last_tok skips DRY entirely.
    var sb_last = try Sampler.init(gpa, .{
        .temperature = 0,
        .dry_multiplier = 0.8,
        .dry_base = 1.75,
        .dry_allowed_length = 2,
        .dry_breakers = &.{12},
    }, 32);
    defer sb_last.deinit(gpa);
    sb_last.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 12 });
    try sb_last.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);

    // Breaker on next_tok skips penalizing that continuation.
    var sb_next = try Sampler.init(gpa, .{
        .temperature = 0,
        .dry_multiplier = 0.8,
        .dry_base = 1.75,
        .dry_allowed_length = 2,
        .dry_breakers = &.{20},
    }, 32);
    defer sb_next.deinit(gpa);
    sb_next.observe(&.{ 1, 2, 10, 11, 12, 20, 3, 10, 11, 12 });
    try sb_next.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);
}

test "loop_breaker_repeats crushes copy #4 of a 5-token period and leaves copy #3 untouched" {
    const gpa = std.testing.allocator;
    const p: Params = .{ .temperature = 0, .loop_breaker_repeats = 4 };
    try std.testing.expect(p.hasPenalties());
    try std.testing.expect(!p.greedy());
    var s = try Sampler.init(gpa, p, 32);
    defer s.deinit(gpa);

    const period = [_]u32{ 10, 11, 12, 13, 14 };
    var logits: [32]f32 = @splat(0.0);
    logits[10] = 5.0;
    logits[22] = 1.0;
    var out: [32]f32 = undefined;

    // 2 completed copies: copy #3 is untouched.
    s.observeGenerated(&period);
    s.observeGenerated(&period);
    try s.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);
    try std.testing.expectEqual(@as(u32, 10), try s.sample(gpa, &logits));

    // 3 completed copies: token 10 starting copy #4 is crushed by -50.0.
    s.observeGenerated(&period);
    try s.applyPenalties(&logits, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0 - 50.0), out[10], 1e-5);
    try std.testing.expectEqual(@as(f32, 1.0), out[22]);
    try std.testing.expectEqual(@as(u32, 22), try s.sample(gpa, &logits));

    // loop_breaker_repeats = 3 leaves non-repeating tokens untouched and crushes copy #3.
    const p3: Params = .{ .temperature = 0, .loop_breaker_repeats = 3 };
    try std.testing.expect(p3.hasPenalties());
    try p3.validate();
    var s3 = try Sampler.init(gpa, p3, 32);
    defer s3.deinit(gpa);
    s3.observeGenerated(&.{ 10, 11, 12 });
    try s3.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);
    s3.reset();
    s3.observeGenerated(&period);
    try s3.applyPenalties(&logits, &out);
    try std.testing.expectEqualSlices(f32, &logits, &out);
    s3.observeGenerated(&period);
    try s3.applyPenalties(&logits, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0 - 50.0), out[10], 1e-5);
    try std.testing.expectEqual(@as(f32, 1.0), out[22]);
}

test "DRY clamps huge exponential penalties to finite 1e6" {
    const gpa = std.testing.allocator;
    var suffix: [22]u32 = undefined;
    for (&suffix, 0..) |*t, idx| t.* = @intCast(idx + 1);

    var s = try Sampler.init(gpa, .{
        .temperature = 0,
        .dry_multiplier = 1.0,
        .dry_base = 100.0,
        .dry_allowed_length = 2,
    }, 32);
    defer s.deinit(gpa);
    s.observe(&suffix);
    s.observe(&.{ 25, 30 });
    s.observe(&suffix);

    var logits: [32]f32 = @splat(0.5);
    logits[25] = 4.0;
    var out: [32]f32 = undefined;
    try s.applyPenalties(&logits, &out);
    try std.testing.expect(std.math.isFinite(out[25]));
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 - 1e6), out[25], 1.0);
    try std.testing.expectEqual(@as(f32, 0.5), out[26]);
}
