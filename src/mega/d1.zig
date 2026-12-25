//! LiquidAI d1-2B System One decision engine and `nano decide` CLI.
//! Mirrors the authoritative reference implementation on disk
//! (prompt.py, api.py, box.py, pointer.py, calibration.py, attention.py,
//! grid.py, json_spans.py, parsing.py, runner.py, lfm3.py).
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const exec = @import("exec.zig");
const loader = @import("loader.zig");
const frontend = @import("frontend.zig");
const tokenizer_mod = @import("tokenizer.zig");
const lfm3_vision = @import("lfm3_vision.zig");
const vision_mod = @import("vision.zig");
const io = @import("io.zig");
const presets = @import("presets.zig");
const Knobs = @import("knobs.zig").Knobs;
const weights = @import("weights");
const metal = weights.metal;
const Allocator = std.mem.Allocator;

pub const IM_START = "<|im_start|>";
pub const IM_END = "<|im_end|>";
pub const BREAK = "\u{200b}";
pub const DEFAULT_SYSTEM = "none";
pub const DEFAULT_STATE_STYLE = "json_only";
pub const DEFAULT_VISION_MAX_PIXELS: u64 = 1024 * 1024;
pub const DEFAULT_SET_SIZE: u32 = 4;
pub const TRAINED_SET_SIZE: u32 = 128;

pub const YES_FORMS = [_][]const u8{ "yes", "Yes", "YES" };
pub const NO_FORMS = [_][]const u8{ "no", "No", "NO" };
pub const BOX_EDGES = [_][]const u8{ "top", "bottom", "left", "right" };
pub const BOX_DRAWS: usize = 512;
pub const BOX_INSTANCES: usize = 16;
pub const BOX_MAX_INSTANCES: usize = 64;
pub const SPAN_CAP_TEXT: usize = 512;
pub const SPAN_CAP_NUMBER: usize = 32;
pub const SPAN_CAP_DATE: usize = 32;

pub const IDK_TEXTS = [_][]const u8{
    "i don't know",
    "i do not know",
    "i don't know the answer",
    "i do not know the answer",
};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

pub const D1Attention = enum { causal, state, prompt, set };
pub const BoxEdgeRead = enum { median, interp };
pub const ScoreReadout = enum { median, mean, argmax };

pub const D1Config = struct {
    model_type: []const u8 = "lfm3_vl",
    d1_attention: D1Attention = .causal,
    d1_codes: u32 = 1,
    d1_numbers: bool = false,
    d1_set_size: u32 = DEFAULT_SET_SIZE,
    d1_prompt: u32 = 1,
    d1_box_edges: BoxEdgeRead = .median,
    d1_vision_max_pixels: u64 = DEFAULT_VISION_MAX_PIXELS,
    bos_token_id: u32 = 124894,
    pad_token_id: u32 = 124893,
    image_token_id: u32 = 125030,
    vision_start_token_id: u32 = 125009,
    vision_end_token_id: u32 = 125010,

    pub fn parseJson(a: Allocator, bytes: []const u8) !D1Config {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
        const root = switch (parsed) {
            .object => |o| o,
            else => return error.InvalidD1Config,
        };
        var cfg: D1Config = .{};
        if (root.get("model_type")) |v| {
            if (v != .null) {
                if (v != .string) return error.InvalidD1Config;
                cfg.model_type = try a.dupe(u8, v.string);
            }
        }
        if (root.get("d1_attention")) |v| {
            if (v != .null) {
                if (v != .string) return error.InvalidD1Config;
                cfg.d1_attention = std.meta.stringToEnum(D1Attention, v.string) orelse return error.InvalidD1Attention;
            }
        }
        if (root.get("d1_codes")) |v| {
            if (v != .null) {
                const n = try jsonU32(v);
                if (n != 1 and n != 2) return error.InvalidD1Codes;
                cfg.d1_codes = n;
            }
        }
        if (root.get("d1_numbers")) |v| {
            if (v != .null) {
                if (v != .bool) return error.InvalidD1Config;
                cfg.d1_numbers = v.bool;
            }
        }
        if (root.get("d1_set_size")) |v| {
            if (v != .null) {
                const n = try jsonU32(v);
                if (n < 2 or n > TRAINED_SET_SIZE) return error.InvalidD1SetSize;
                cfg.d1_set_size = n;
            }
        }
        if (root.get("d1_prompt")) |v| {
            if (v != .null) {
                const n = try jsonU32(v);
                if (n != 1 and n != 2) return error.InvalidD1Prompt;
                cfg.d1_prompt = n;
            }
        }
        if (root.get("d1_box_edges")) |v| {
            if (v != .null) {
                if (v != .string) return error.InvalidD1Config;
                cfg.d1_box_edges = std.meta.stringToEnum(BoxEdgeRead, v.string) orelse return error.InvalidD1BoxEdges;
            }
        }
        if (root.get("d1_vision_max_pixels")) |v| {
            if (v != .null) {
                cfg.d1_vision_max_pixels = try jsonU64(v);
            }
        }
        if (root.get("bos_token_id")) |v| {
            if (v != .null) cfg.bos_token_id = try jsonU32(v);
        }
        if (root.get("pad_token_id")) |v| {
            if (v != .null) cfg.pad_token_id = try jsonU32(v);
        }
        if (root.get("image_token_id")) |v| {
            if (v != .null) cfg.image_token_id = try jsonU32(v);
        }
        if (root.get("vision_start_token_id")) |v| {
            if (v != .null) cfg.vision_start_token_id = try jsonU32(v);
        }
        if (root.get("vision_end_token_id")) |v| {
            if (v != .null) cfg.vision_end_token_id = try jsonU32(v);
        }
        return cfg;
    }

    pub fn mostBlocks(self: D1Config) usize {
        return if (self.d1_prompt == 1) BOX_INSTANCES else BOX_MAX_INSTANCES;
    }

    pub fn defaultLead(self: D1Config) []const u8 {
        if (std.mem.eql(u8, self.model_type, "lfm3") or
            std.mem.eql(u8, self.model_type, "lfm3_vl") or
            std.mem.eql(u8, self.model_type, "lfm3_omni"))
        {
            return "<think></think>";
        }
        return "";
    }
};

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidD1Config,
        else => error.InvalidD1Config,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidD1Config,
        else => error.InvalidD1Config,
    };
}

fn jsonF64(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => error.InvalidD1Config,
    };
}

// ---------------------------------------------------------------------------
// Calibration (calibration.py)
// ---------------------------------------------------------------------------

pub const Knot = struct {
    x: f64,
    y: f64,
};

pub const Calibration = struct {
    default_temp: f64 = 1.0,
    temperatures: std.StringHashMapUnmanaged(f64) = .empty,
    tables: std.StringHashMapUnmanaged([]const Knot) = .empty,

    pub fn parseJson(a: Allocator, bytes: []const u8) !Calibration {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
        const root = switch (parsed) {
            .object => |o| o,
            else => return error.InvalidCalibration,
        };
        var cal: Calibration = .{};
        if (root.get("default")) |v| {
            const t = try jsonF64(v);
            if (!std.math.isFinite(t) or !(t > 0.0)) return error.InvalidCalibration;
            cal.default_temp = t;
        }
        if (root.get("temperatures")) |tv| {
            if (tv != .object) return error.InvalidCalibration;
            var it = tv.object.iterator();
            while (it.next()) |e| {
                const t = try jsonF64(e.value_ptr.*);
                if (!std.math.isFinite(t) or !(t > 0.0)) return error.InvalidCalibration;
                const k = try a.dupe(u8, e.key_ptr.*);
                try cal.temperatures.put(a, k, t);
            }
        }
        if (root.get("tables")) |tb| {
            if (tb != .object) return error.InvalidCalibration;
            var it = tb.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .array) return error.InvalidCalibration;
                const knots = try a.alloc(Knot, e.value_ptr.array.items.len);
                for (e.value_ptr.array.items, knots) |item, *dst| {
                    if (item != .array or item.array.items.len != 2) return error.InvalidCalibration;
                    const x = try jsonF64(item.array.items[0]);
                    const y = try jsonF64(item.array.items[1]);
                    if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.InvalidCalibration;
                    dst.* = .{ .x = x, .y = y };
                }
                const k = try a.dupe(u8, e.key_ptr.*);
                try cal.tables.put(a, k, knots);
            }
        }
        return cal;
    }

    pub fn temperatureForBucket(self: *const Calibration, b: []const u8) f64 {
        return self.temperatures.get(b) orelse self.default_temp;
    }

    pub fn temperature(self: *const Calibration, kind: SlotKind, k: usize) f64 {
        var buf: [32]u8 = undefined;
        const b = bucketName(kind, k, &buf);
        return self.temperatureForBucket(b);
    }

    pub fn through(self: *const Calibration, name: []const u8, value: f64) f64 {
        const knots = self.tables.get(name) orelse return value;
        return interpKnots(value, knots, false);
    }

    /// Reverse lookup on increasing (raw, calibrated) knots.
    pub fn level(self: *const Calibration, name: []const u8, share: f64) f64 {
        const knots = self.tables.get(name) orelse return share;
        return interpKnots(share, knots, true);
    }
};

pub fn bucketName(kind: SlotKind, k: usize, buf: *[32]u8) []const u8 {
    return switch (kind) {
        .noul => "noul",
        .score => std.fmt.bufPrint(buf, "score:{d}", .{k}) catch "score",
        .choice, .number => if (k <= 3)
            "choice:small"
        else if (k <= 8)
            "choice:mid"
        else if (k <= 26)
            "choice:large"
        else
            "choice:inventory",
    };
}

pub fn interpKnots(value: f64, knots: []const Knot, reverse: bool) f64 {
    if (knots.len == 0) return value;
    // bisect_left on the domain column.
    var lo: usize = 0;
    var hi: usize = knots.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const x = if (reverse) knots[mid].y else knots[mid].x;
        if (x < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return if (reverse) knots[0].x else knots[0].y;
    if (lo == knots.len) {
        const last = knots[knots.len - 1];
        return if (reverse) last.x else last.y;
    }
    const ka = knots[lo - 1];
    const kb = knots[lo];
    const a = if (reverse) ka.y else ka.x;
    const pa = if (reverse) ka.x else ka.y;
    const b = if (reverse) kb.y else kb.x;
    const pb = if (reverse) kb.x else kb.y;
    if (b == a) return pa;
    return pa + (value - a) * (pb - pa) / (b - a);
}

// ---------------------------------------------------------------------------
// Grid (grid.py)
// ---------------------------------------------------------------------------

pub const Grid = struct {
    low: f64,
    high: f64,
    size: usize,

    pub fn init(low: f64, high: f64, size: usize) !Grid {
        if (size < 2 or !(low < high)) return error.InvalidGrid;
        return .{ .low = low, .high = high, .size = size };
    }

    pub fn step(self: Grid) f64 {
        return (self.high - self.low) / @as(f64, @floatFromInt(self.size - 1));
    }

    pub fn valueAt(self: Grid, i: usize) f64 {
        if (i + 1 >= self.size) return self.high;
        return self.low + @as(f64, @floatFromInt(i)) * self.step();
    }

    pub const Summary = struct {
        mean: f64,
        p10: f64,
        median: f64,
        p90: f64,
    };

    pub fn read(self: Grid, probs: []const f64, cal: ?*const Calibration, cal_table: ?[]const u8) Summary {
        var total: f64 = 0.0;
        for (probs) |p| total += p;
        const denom = if (total == 0.0) 1.0 else total;

        var mean: f64 = 0.0;
        for (probs, 0..) |p, i| mean += self.valueAt(i) * (p / denom);

        const q10 = if (cal != null and cal_table != null) cal.?.level(cal_table.?, 0.1) else 0.1;
        const q50 = if (cal != null and cal_table != null) cal.?.level(cal_table.?, 0.5) else 0.5;
        const q90 = if (cal != null and cal_table != null) cal.?.level(cal_table.?, 0.9) else 0.9;

        var p10: ?f64 = null;
        var median: ?f64 = null;
        var p90: ?f64 = null;
        var mass: f64 = 0.0;
        for (probs, 0..) |p, i| {
            mass += p / denom;
            const v = self.valueAt(i);
            if (p10 == null and mass >= q10) p10 = v;
            if (median == null and mass >= q50) median = v;
            if (p90 == null and mass >= q90) p90 = v;
        }
        return .{
            .mean = mean,
            .p10 = p10 orelse self.high,
            .median = median orelse self.high,
            .p90 = p90 orelse self.high,
        };
    }
};

pub const BOX_CODE_GRID: Grid = .{ .low = 0.0, .high = 1.0, .size = 128 };
pub const BOX_THOUSANDTHS_GRID: Grid = .{ .low = 0.0, .high = 0.999, .size = 1000 };

// ---------------------------------------------------------------------------
// Box math (box.py)
// ---------------------------------------------------------------------------

pub const Rect = struct {
    top: f64,
    bottom: f64,
    left: f64,
    right: f64,
};

pub fn boxReadAs(dist_len: usize) Grid {
    return if (dist_len == BOX_THOUSANDTHS_GRID.size) BOX_THOUSANDTHS_GRID else BOX_CODE_GRID;
}

pub fn boxOrdered(a: f64, b: f64, grid: Grid) struct { f64, f64 } {
    if (a < b) return .{ a, b };
    const half = grid.step() / 2.0;
    const middle = @min(1.0 - half, @max(half, (a + b) / 2.0));
    return .{ middle - half, middle + half };
}

pub fn boxRectangle(edges: [4]f64, grid: Grid) Rect {
    const tb = boxOrdered(edges[0], edges[1], grid);
    const lr = boxOrdered(edges[2], edges[3], grid);
    return .{ .top = tb[0], .bottom = tb[1], .left = lr[0], .right = lr[1] };
}

pub fn boxArea(b: Rect) f64 {
    return (b.bottom - b.top) * (b.right - b.left);
}

pub fn boxIou(a: Rect, b: Rect) f64 {
    const h = @max(0.0, @min(a.bottom, b.bottom) - @max(a.top, b.top));
    const w = @max(0.0, @min(a.right, b.right) - @max(a.left, b.left));
    const overlap = h * w;
    return overlap / (boxArea(a) + boxArea(b) - overlap);
}

pub fn radicalInverse(index: usize, base: usize) f64 {
    var i = index;
    var value: f64 = 0.0;
    var scale: f64 = 1.0;
    const bf: f64 = @floatFromInt(base);
    while (i > 0) {
        const digit = i % base;
        i /= base;
        scale /= bf;
        value += @as(f64, @floatFromInt(digit)) * scale;
    }
    return value;
}

pub fn haltonPoint(draw_idx: usize) [4]f64 {
    const i = draw_idx + 1;
    return .{
        radicalInverse(i, 2),
        radicalInverse(i, 3),
        radicalInverse(i, 5),
        radicalInverse(i, 7),
    };
}

fn bisectLeft(slice: []const f64, x: f64) usize {
    var lo: usize = 0;
    var hi: usize = slice.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (slice[mid] < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

pub fn boxConfidence(a: Allocator, edges: [4][]const f64, rect: Rect) !f64 {
    const grid = boxReadAs(edges[0].len);
    var cdfs: [4][]f64 = undefined;
    for (0..4) |e| {
        const row = edges[e];
        const cdf = try a.alloc(f64, row.len);
        var total: f64 = 0.0;
        for (row) |p| total += p;
        const denom = if (total == 0.0) 1.0 else total;
        var acc: f64 = 0.0;
        for (row, cdf) |p, *c| {
            acc += p / denom;
            c.* = acc;
        }
        cdfs[e] = cdf;
    }
    defer for (0..4) |e| a.free(cdfs[e]);

    var hits: usize = 0;
    for (0..BOX_DRAWS) |d| {
        const pt = haltonPoint(d);
        var vals: [4]f64 = undefined;
        for (0..4) |e| {
            const idx = @min(grid.size - 1, bisectLeft(cdfs[e], pt[e]));
            vals[e] = grid.valueAt(idx);
        }
        if (boxIou(boxRectangle(vals, grid), rect) >= 0.5) hits += 1;
    }
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(BOX_DRAWS));
}

pub fn boxCrossing(probs: []const f64, grid: Grid) f64 {
    var total: f64 = 0.0;
    for (probs) |p| total += p;
    const denom = if (total == 0.0) 1.0 else total;
    const step_val = grid.step();
    var mass: f64 = 0.0;
    for (probs, 0..) |p, i| {
        const share = p / denom;
        if (share > 0.0 and mass + share >= 0.5) {
            const val = grid.valueAt(i);
            const x = val - step_val / 2.0 + (0.5 - mass) / share * step_val;
            return @min(grid.high, @max(grid.low, x));
        }
        mass += share;
    }
    return grid.high;
}

pub fn boxMedians(edges: [4][]const f64, read_mode: BoxEdgeRead) Rect {
    const grid = boxReadAs(edges[0].len);
    var vals: [4]f64 = undefined;
    for (0..4) |e| {
        vals[e] = switch (read_mode) {
            .interp => boxCrossing(edges[e], grid),
            .median => grid.read(edges[e], null, null).median,
        };
    }
    return boxRectangle(vals, grid);
}

pub const BoxAnswer = struct {
    found: f64,
    confidence: f64,
    box: ?Rect,
};

pub fn boxAnswer(a: Allocator, probs: []const []const f64, cal: ?*const Calibration, read_mode: BoxEdgeRead) !BoxAnswer {
    const raw_found = probs[0][0];
    const found = if (cal) |c| c.through("found:box", raw_found) else raw_found;
    if (found < 0.5) return .{ .found = found, .confidence = 0.0, .box = null };
    const edges: [4][]const f64 = .{ probs[1], probs[2], probs[3], probs[4] };
    const rect = boxMedians(edges, read_mode);
    const raw_conf = try boxConfidence(a, edges, rect);
    const conf = if (cal) |c| c.through("box", raw_conf) else raw_conf;
    return .{ .found = found, .confidence = conf, .box = rect };
}

pub const BoxInstance = struct {
    box: Rect,
    found: f64,
    confidence: f64,
};

pub const BoxesAnswer = struct {
    boxes: []BoxInstance,
    count: usize,
    at_least: bool,
    presence: []f64,
};

pub fn boxesAnswer(a: Allocator, probs: []const []const f64, cal: ?*const Calibration, read_mode: BoxEdgeRead) !BoxesAnswer {
    const blocks = probs.len / 5;
    const presence = try a.alloc(f64, blocks);
    var below: f64 = 1.0;
    for (0..blocks) |k| {
        const raw_p = probs[5 * k][0];
        const cal_p = if (cal) |c| c.through("found:boxes", raw_p) else raw_p;
        below = @min(below, cal_p);
        presence[k] = below;
    }
    var list: std.ArrayList(BoxInstance) = .empty;
    for (0..blocks) |k| {
        const found = presence[k];
        if (found < 0.5) break;
        const edges: [4][]const f64 = .{
            probs[5 * k + 1],
            probs[5 * k + 2],
            probs[5 * k + 3],
            probs[5 * k + 4],
        };
        const rect = boxMedians(edges, read_mode);
        const raw_conf = try boxConfidence(a, edges, rect);
        const conf = if (cal) |c| c.through("boxes", raw_conf) else raw_conf;
        try list.append(a, .{ .box = rect, .found = found, .confidence = conf });
    }
    const items = try list.toOwnedSlice(a);
    std.mem.sort(BoxInstance, items, {}, struct {
        fn less(_: void, lhs: BoxInstance, rhs: BoxInstance) bool {
            if (lhs.box.left != rhs.box.left) return lhs.box.left < rhs.box.left;
            return lhs.box.top < rhs.box.top;
        }
    }.less);
    return .{
        .boxes = items,
        .count = items.len,
        .at_least = items.len > 0 and items.len == blocks,
        .presence = presence,
    };
}

// ---------------------------------------------------------------------------
// Choice / Score helpers (api.py)
// ---------------------------------------------------------------------------

pub fn isIdkText(a: Allocator, text: []const u8) !bool {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < trimmed.len) {
        // Normalize U+2019 (E2 80 99) -> '\''
        if (i + 3 <= trimmed.len and trimmed[i] == 0xE2 and trimmed[i + 1] == 0x80 and trimmed[i + 2] == 0x99) {
            try buf.append(a, '\'');
            i += 3;
        } else {
            try buf.append(a, std.ascii.toLower(trimmed[i]));
            i += 1;
        }
    }
    var end = buf.items.len;
    while (end > 0 and (buf.items[end - 1] == '.' or buf.items[end - 1] == '!')) end -= 1;
    const norm = buf.items[0..end];
    for (IDK_TEXTS) |cand| {
        if (std.mem.eql(u8, norm, cand)) return true;
    }
    return false;
}

pub fn abstainOptionIndex(a: Allocator, names: []const []const u8, descs: []const ?[]const u8) !?usize {
    for (names, descs, 0..) |name, desc, i| {
        const text = if (desc) |d| (if (d.len > 0) d else name) else name;
        if (try isIdkText(a, text)) return i;
    }
    return null;
}

pub fn choiceIndex(probs: []const f64, abstain: ?usize, abstain_below: ?f64) usize {
    var best: usize = 0;
    for (probs, 0..) |p, i| {
        if (p > probs[best]) best = i;
    }
    const ab = abstain orelse return best;
    const thr = abstain_below orelse return best;
    var max_other: f64 = -std.math.inf(f64);
    var total_other: f64 = 0.0;
    for (probs, 0..) |p, i| {
        if (i == ab) continue;
        total_other += p;
        if (p > max_other) max_other = p;
    }
    if (total_other <= 0.0 or max_other < thr * total_other) return ab;
    return best;
}

pub fn scoreLevel(probs: []const f64, readout: ScoreReadout) usize {
    var total: f64 = 0.0;
    for (probs) |p| total += p;
    const denom = if (total == 0.0) 1.0 else total;
    switch (readout) {
        .mean => {
            var acc: f64 = 0.0;
            for (probs, 0..) |p, i| acc += @as(f64, @floatFromInt(i)) * (p / denom);
            const r: isize = @intFromFloat(@round(acc));
            const max_idx: isize = @intCast(if (probs.len > 0) probs.len - 1 else 0);
            return @intCast(@max(@as(isize, 0), @min(max_idx, r)));
        },
        .median => {
            var mass: f64 = 0.0;
            for (probs, 0..) |p, i| {
                mass += p / denom;
                if (mass >= 0.5) return i;
            }
            return if (probs.len > 0) probs.len - 1 else 0;
        },
        .argmax => {
            var best: usize = 0;
            for (probs, 0..) |p, i| {
                if (p > probs[best]) best = i;
            }
            return best;
        },
    }
}

pub fn scoreExpected(probs: []const f64) f64 {
    var acc: f64 = 0.0;
    for (probs, 0..) |p, i| acc += @as(f64, @floatFromInt(i)) * p;
    return acc;
}

// ---------------------------------------------------------------------------
// Questions & Request parsing
// ---------------------------------------------------------------------------

pub const CriterionEntry = struct {
    key: []const u8,
    desc: ?[]const u8,
};

pub const QuestionType = enum {
    noul,
    choice,
    score,
    text,
    number_read,
    date,
    estimate,
    box,
    boxes,
};

pub const Question = struct {
    name: []const u8,
    qtype: QuestionType,
    instructions: []const u8,
    // noul criteria
    noul_true: ?[]const u8 = null,
    noul_false: ?[]const u8 = null,
    noul_has_criteria: bool = false,
    // choice
    criteria: []const CriterionEntry = &.{},
    multiple: bool = false,
    // score
    score_criteria: []const []const u8 = &.{},
    // read / estimate
    unit: ?[]const u8 = null,
    low: f64 = 0.0,
    high: f64 = 0.0,
    step: ?f64 = null,
    // boxes
    max_boxes: ?usize = null,

    pub fn isTyped(self: Question) bool {
        return switch (self.qtype) {
            .text, .number_read, .date, .estimate, .box, .boxes => true,
            .choice => self.multiple,
            .noul, .score => false,
        };
    }

    pub fn estimateGrid(self: Question) !Grid {
        const size: usize = if (self.step) |st| blk: {
            const diff = self.high - self.low;
            if (!std.math.isFinite(self.low) or !std.math.isFinite(self.high) or
                !std.math.isFinite(diff) or !std.math.isFinite(st) or !(st > 0.0))
            {
                return error.InvalidEstimateStep;
            }
            const raw = @round(diff / st);
            if (!std.math.isFinite(raw) or raw < 0.0) return error.InvalidEstimateStep;
            const steps: usize = if (raw >= 127.0) 127 else @intFromFloat(raw);
            break :blk steps + 1;
        } else 128;
        return Grid.init(self.low, self.high, size);
    }

    pub fn boxesBlocks(self: Question) usize {
        return self.max_boxes orelse BOX_INSTANCES;
    }

    pub fn readKindName(self: Question) []const u8 {
        return switch (self.qtype) {
            .text => "text",
            .number_read => "number",
            .date => "date",
            else => unreachable,
        };
    }

    pub fn readSpanCap(self: Question) usize {
        return switch (self.qtype) {
            .text => SPAN_CAP_TEXT,
            .number_read => SPAN_CAP_NUMBER,
            .date => SPAN_CAP_DATE,
            else => SPAN_CAP_TEXT,
        };
    }
};

pub const Request = struct {
    state: ?std.json.Value = null,
    questions: []Question,
    media_paths: [][]const u8 = &.{},
    score_readout: ?ScoreReadout = null,
    abstain_below: ?f64 = null,
    set_size: ?u32 = null,
};

pub fn parseRequestJson(a: Allocator, bytes: []const u8, cfg: D1Config) !Request {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    const root = switch (parsed) {
        .object => |o| o,
        else => return error.InvalidRequest,
    };

    const state: ?std.json.Value = if (root.get("state")) |sv| switch (sv) {
        .null => null,
        else => sv,
    } else null;

    const q_obj = switch (root.get("questions") orelse return error.MissingQuestions) {
        .object => |o| o,
        else => return error.InvalidQuestions,
    };

    var questions: std.ArrayList(Question) = .empty;
    var qit = q_obj.iterator();
    while (qit.next()) |entry| {
        const name = try a.dupe(u8, entry.key_ptr.*);
        const q = try parseQuestion(a, name, entry.value_ptr.*, cfg);
        try questions.append(a, q);
    }

    var media_paths: std.ArrayList([]const u8) = .empty;
    if (root.get("media")) |mv| {
        if (mv != .null) {
            if (mv != .array) return error.InvalidMedia;
            for (mv.array.items) |item| {
                switch (item) {
                    .string => |s| try media_paths.append(a, try a.dupe(u8, s)),
                    .object => |mo| {
                        const ty = mo.get("type") orelse return error.InvalidMedia;
                        if (ty != .string or !std.mem.eql(u8, ty.string, "image")) return error.UnsupportedMediaType;
                        const p = mo.get("path") orelse return error.InvalidMedia;
                        if (p != .string) return error.InvalidMedia;
                        try media_paths.append(a, try a.dupe(u8, p.string));
                    },
                    else => return error.InvalidMedia,
                }
            }
        }
    }

    var req: Request = .{
        .state = state,
        .questions = try questions.toOwnedSlice(a),
        .media_paths = try media_paths.toOwnedSlice(a),
    };
    if (root.get("score_readout")) |v| {
        if (v != .null) {
            if (v != .string) return error.InvalidScoreReadout;
            req.score_readout = std.meta.stringToEnum(ScoreReadout, v.string) orelse return error.InvalidScoreReadout;
        }
    }
    if (root.get("abstain_below")) |v| {
        if (v != .null) {
            const f = try jsonF64(v);
            if (!(f > 0.0 and f <= 1.0)) return error.InvalidAbstainBelow;
            req.abstain_below = f;
        }
    }
    if (root.get("set_size")) |v| {
        if (v != .null) {
            const n = try jsonU32(v);
            if (n < 1) return error.InvalidSetSize;
            req.set_size = n;
        }
    }
    return req;
}

fn parseQuestion(a: Allocator, name: []const u8, val: std.json.Value, cfg: D1Config) !Question {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidQuestion,
    };
    const type_val = obj.get("type") orelse return error.MissingQuestionType;
    if (type_val != .string) return error.InvalidQuestionType;
    const kind = type_val.string;

    const instr_val = obj.get("instructions") orelse return error.MissingInstructions;
    if (instr_val != .string) return error.InvalidInstructions;
    if (std.mem.trim(u8, instr_val.string, " \t\r\n").len == 0) return error.EmptyInstructions;
    const instructions = try a.dupe(u8, instr_val.string);

    if (obj.get("multiple")) |mv| {
        if (mv != .null) {
            if (mv != .bool) return error.InvalidQuestionMultiple;
            if (mv.bool and !std.mem.eql(u8, kind, "choice")) {
                return error.InvalidQuestionMultiple;
            }
        }
    }
    if (obj.get("max") != null and !std.mem.eql(u8, kind, "boxes")) {
        return error.InvalidQuestionMax;
    }
    if (obj.get("step") != null and obj.get("range") == null) {
        return error.InvalidQuestionStep;
    }

    if (std.mem.eql(u8, kind, "noul")) {
        var q: Question = .{ .name = name, .qtype = .noul, .instructions = instructions };
        if (obj.get("criteria")) |cv| {
            if (cv != .null) {
                if (cv != .object) return error.InvalidNoulCriteria;
                const tv = cv.object.get("true");
                const fv = cv.object.get("false");
                q.noul_has_criteria = tv != null or fv != null;
                if (tv) |v| {
                    q.noul_true = try jsonValueAsPyStr(a, v);
                }
                if (fv) |v| {
                    q.noul_false = try jsonValueAsPyStr(a, v);
                }
            }
        }
        return q;
    }
    if (std.mem.eql(u8, kind, "choice")) {
        const cv = obj.get("criteria") orelse return error.MissingChoiceCriteria;
        if (cv != .object or cv.object.count() == 0) return error.InvalidChoiceCriteria;
        const multiple = if (obj.get("multiple")) |mv| (if (mv == .null) false else mv.bool) else false;
        const entries = try a.alloc(CriterionEntry, cv.object.count());
        var it = cv.object.iterator();
        var i: usize = 0;
        while (it.next()) |e| : (i += 1) {
            const desc: ?[]const u8 = switch (e.value_ptr.*) {
                .null => null,
                .string => |s| try a.dupe(u8, s),
                else => return error.InvalidChoiceCriteria,
            };
            entries[i] = .{ .key = try a.dupe(u8, e.key_ptr.*), .desc = desc };
        }
        return .{
            .name = name,
            .qtype = .choice,
            .instructions = instructions,
            .criteria = entries,
            .multiple = multiple,
        };
    }
    if (std.mem.eql(u8, kind, "score")) {
        const cv = obj.get("criteria") orelse return error.MissingScoreCriteria;
        if (cv != .array or cv.array.items.len < 2 or cv.array.items.len > 10) return error.InvalidScoreCriteria;
        const levels = try a.alloc([]const u8, cv.array.items.len);
        for (cv.array.items, levels) |item, *dst| {
            if (item != .string) return error.InvalidScoreCriteria;
            dst.* = try a.dupe(u8, item.string);
        }
        return .{
            .name = name,
            .qtype = .score,
            .instructions = instructions,
            .score_criteria = levels,
        };
    }
    if (std.mem.eql(u8, kind, "text") or std.mem.eql(u8, kind, "date")) {
        const unit = if (obj.get("unit")) |u| blk: {
            if (u == .null) break :blk null;
            if (u != .string) return error.InvalidQuestionUnit;
            break :blk try a.dupe(u8, u.string);
        } else null;
        return .{
            .name = name,
            .qtype = if (std.mem.eql(u8, kind, "text")) .text else .date,
            .instructions = instructions,
            .unit = unit,
        };
    }
    if (std.mem.eql(u8, kind, "number")) {
        const unit = if (obj.get("unit")) |u| blk: {
            if (u == .null) break :blk null;
            if (u != .string) return error.InvalidQuestionUnit;
            break :blk try a.dupe(u8, u.string);
        } else null;
        if (obj.get("range")) |rv| {
            if (rv != .array or rv.array.items.len != 2) return error.InvalidEstimateRange;
            const low = try jsonF64(rv.array.items[0]);
            const high = try jsonF64(rv.array.items[1]);
            const diff = high - low;
            if (!std.math.isFinite(low) or !std.math.isFinite(high) or !std.math.isFinite(diff) or !(low < high)) {
                return error.InvalidEstimateRange;
            }
            const step_val: ?f64 = if (obj.get("step")) |sv| blk: {
                if (sv == .null) break :blk null;
                const s = try jsonF64(sv);
                if (!std.math.isFinite(s) or !(s > 0.0)) return error.InvalidEstimateStep;
                const ratio = diff / s;
                if (!std.math.isFinite(ratio)) return error.InvalidEstimateStep;
                if (@abs(ratio - @round(ratio)) > 1e-9 * @max(1.0, @abs(ratio))) return error.InvalidEstimateStep;
                break :blk s;
            } else null;
            return .{
                .name = name,
                .qtype = .estimate,
                .instructions = instructions,
                .unit = unit,
                .low = low,
                .high = high,
                .step = step_val,
            };
        }
        return .{
            .name = name,
            .qtype = .number_read,
            .instructions = instructions,
            .unit = unit,
        };
    }
    if (std.mem.eql(u8, kind, "box")) {
        return .{ .name = name, .qtype = .box, .instructions = instructions };
    }
    if (std.mem.eql(u8, kind, "boxes")) {
        var max_b: ?usize = null;
        if (obj.get("max")) |mv| {
            if (mv == .null) return error.InvalidBoxesMax;
            const n = try jsonU32(mv);
            if (n < 1 or n > cfg.mostBlocks()) return error.InvalidBoxesMax;
            max_b = n;
        }
        return .{ .name = name, .qtype = .boxes, .instructions = instructions, .max_boxes = max_b };
    }
    return error.InvalidQuestionType;
}

fn jsonValueAsPyStr(a: Allocator, v: std.json.Value) ![]const u8 {
    return switch (v) {
        .null => "None",
        .bool => |b| if (b) "True" else "False",
        .string => |s| try a.dupe(u8, s),
        else => try std.json.Stringify.valueAlloc(a, v, .{}),
    };
}

// ---------------------------------------------------------------------------
// JSON rendering (matching json.dumps(state, ensure_ascii=False, indent=2))
// and RFC6901 string_paths (json_spans.py)
// ---------------------------------------------------------------------------

pub fn renderJsonPretty(a: Allocator, value: std.json.Value, out: *std.ArrayList(u8), depth: usize) !void {
    switch (value) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |n| try out.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{n})),
        .number_string => |s| try out.appendSlice(a, s),
        .float => |f| try appendPyFloat(a, out, f),
        .string => |s| try appendJsonStringUtf8(a, out, s),
        .array => |arr| {
            if (arr.items.len == 0) {
                try out.appendSlice(a, "[]");
                return;
            }
            try out.appendSlice(a, "[\n");
            for (arr.items, 0..) |item, i| {
                try appendIndent(a, out, depth + 1);
                try renderJsonPretty(a, item, out, depth + 1);
                if (i + 1 < arr.items.len) try out.append(a, ',');
                try out.append(a, '\n');
            }
            try appendIndent(a, out, depth);
            try out.append(a, ']');
        },
        .object => |obj| {
            if (obj.count() == 0) {
                try out.appendSlice(a, "{}");
                return;
            }
            try out.appendSlice(a, "{\n");
            var it = obj.iterator();
            var i: usize = 0;
            const n = obj.count();
            while (it.next()) |e| : (i += 1) {
                try appendIndent(a, out, depth + 1);
                try appendJsonStringUtf8(a, out, e.key_ptr.*);
                try out.appendSlice(a, ": ");
                try renderJsonPretty(a, e.value_ptr.*, out, depth + 1);
                if (i + 1 < n) try out.append(a, ',');
                try out.append(a, '\n');
            }
            try appendIndent(a, out, depth);
            try out.append(a, '}');
        },
    }
}

fn appendIndent(a: Allocator, out: *std.ArrayList(u8), depth: usize) !void {
    for (0..depth) |_| try out.appendSlice(a, "  ");
}

fn appendPyFloat(a: Allocator, out: *std.ArrayList(u8), f: f64) !void {
    if (std.math.isNan(f)) return out.appendSlice(a, "NaN");
    if (std.math.isInf(f)) return out.appendSlice(a, if (f < 0) "-Infinity" else "Infinity");
    var buf: [64]u8 = undefined;
    const abs_v = @abs(f);
    if (abs_v != 0.0 and (abs_v < 1e-4 or abs_v >= 1e16)) {
        const es = try std.fmt.bufPrint(&buf, "{e}", .{f});
        const e_idx = std.mem.indexOfScalar(u8, es, 'e').?;
        const mant = es[0..e_idx];
        const exp_val = std.fmt.parseInt(i32, es[e_idx + 1 ..], 10) catch unreachable;
        try out.appendSlice(a, mant);
        const sign_ch: u8 = if (exp_val < 0) '-' else '+';
        const ebuf = try std.fmt.bufPrint(&buf, "e{c}{d:0>2}", .{ sign_ch, @abs(exp_val) });
        return out.appendSlice(a, ebuf);
    }
    const s = try std.fmt.bufPrint(&buf, "{d}", .{f});
    try out.appendSlice(a, s);
    // Match Python json.dumps float representation (keep .0 for integral floats).
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try out.appendSlice(a, ".0");
    }
}

pub fn appendJsonStringUtf8(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\x08' => try out.appendSlice(a, "\\b"),
            '\x0c' => try out.appendSlice(a, "\\f"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                var buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, c),
        }
    }
    try out.append(a, '"');
}

pub fn fmtG(a: Allocator, value: f64) ![]const u8 {
    // Match Python's `{v:g}` (6 significant digits, strip trailing zeros, 2-digit min exponent).
    if (std.math.isNan(value)) return a.dupe(u8, "nan");
    if (std.math.isInf(value)) return a.dupe(u8, if (value < 0) "-inf" else "inf");
    if (value == 0.0) return a.dupe(u8, if (std.math.signbit(value)) "-0" else "0");

    var buf: [64]u8 = undefined;
    const es = try std.fmt.bufPrint(&buf, "{e:.5}", .{value});
    const e_idx = std.mem.indexOfScalar(u8, es, 'e').?;
    var mant = es[0..e_idx];
    const exp_val = std.fmt.parseInt(i32, es[e_idx + 1 ..], 10) catch unreachable;
    if (exp_val >= -4 and exp_val < 6) {
        const prec: usize = @intCast(5 - exp_val);
        var fbuf: [64]u8 = undefined;
        const fs = switch (prec) {
            0 => try std.fmt.bufPrint(&fbuf, "{d:.0}", .{value}),
            1 => try std.fmt.bufPrint(&fbuf, "{d:.1}", .{value}),
            2 => try std.fmt.bufPrint(&fbuf, "{d:.2}", .{value}),
            3 => try std.fmt.bufPrint(&fbuf, "{d:.3}", .{value}),
            4 => try std.fmt.bufPrint(&fbuf, "{d:.4}", .{value}),
            5 => try std.fmt.bufPrint(&fbuf, "{d:.5}", .{value}),
            6 => try std.fmt.bufPrint(&fbuf, "{d:.6}", .{value}),
            7 => try std.fmt.bufPrint(&fbuf, "{d:.7}", .{value}),
            8 => try std.fmt.bufPrint(&fbuf, "{d:.8}", .{value}),
            9 => try std.fmt.bufPrint(&fbuf, "{d:.9}", .{value}),
            else => unreachable,
        };
        var end = fs.len;
        if (std.mem.indexOfScalar(u8, fs, '.') != null) {
            while (end > 0 and fs[end - 1] == '0') end -= 1;
            if (end > 0 and fs[end - 1] == '.') end -= 1;
        }
        return a.dupe(u8, fs[0..end]);
    }
    var mend = mant.len;
    if (std.mem.indexOfScalar(u8, mant, '.') != null) {
        while (mend > 0 and mant[mend - 1] == '0') mend -= 1;
        if (mend > 0 and mant[mend - 1] == '.') mend -= 1;
    }
    mant = mant[0..mend];
    const sign_ch: u8 = if (exp_val < 0) '-' else '+';
    return std.fmt.allocPrint(a, "{s}e{c}{d:0>2}", .{ mant, sign_ch, @abs(exp_val) });
}

pub fn stateBlock(a: Allocator, state: ?std.json.Value) ![]const u8 {
    const sv = state orelse return "";
    var out: std.ArrayList(u8) = .empty;
    switch (sv) {
        .string => |s| try out.appendSlice(a, s),
        else => try renderJsonPretty(a, sv, &out, 0),
    }
    try out.appendSlice(a, "\n\n");
    return out.toOwnedSlice(a);
}

pub fn stateText(a: Allocator, state: ?std.json.Value) ![]const u8 {
    if (state == null) return "";
    const blk = try stateBlock(a, state);
    return blk[0 .. blk.len - 2];
}

pub const JsonStringPath = struct {
    start: usize,
    end: usize,
    path: []const u8,
};

pub fn stringPaths(a: Allocator, text: []const u8) ![]JsonStringPath {
    var ranges: std.ArrayList(JsonStringPath) = .empty;
    var p: usize = 0;
    p = try parseJsonSpanValue(a, text, p, "", &ranges);
    p = skipWs(text, p);
    if (p != text.len) return error.InvalidJsonState;
    return ranges.toOwnedSlice(a);
}

fn skipWs(text: []const u8, start: usize) usize {
    var i = start;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\n' or text[i] == '\r')) i += 1;
    return i;
}

fn scanJsonStringEnd(text: []const u8, start: usize) !usize {
    if (start >= text.len or text[start] != '"') return error.InvalidJsonState;
    var i = start + 1;
    while (i < text.len) {
        if (text[i] == '\\') {
            i += 2;
            continue;
        }
        if (text[i] == '"') return i + 1;
        i += 1;
    }
    return error.InvalidJsonState;
}

fn jsonPointerEscape(a: Allocator, key: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (key) |c| {
        if (c == '~') {
            try out.appendSlice(a, "~0");
        } else if (c == '/') {
            try out.appendSlice(a, "~1");
        } else {
            try out.append(a, c);
        }
    }
    return out.toOwnedSlice(a);
}

pub fn jsonTextUnescape(a: Allocator, escaped: []const u8) ![]const u8 {
    const wrapped = try std.fmt.allocPrint(a, "\"{s}\"", .{escaped});
    defer a.free(wrapped);
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, wrapped, .{}) catch return escaped;
    return switch (parsed) {
        .string => |s| s,
        else => escaped,
    };
}

fn parseJsonSpanValue(a: Allocator, text: []const u8, start: usize, path: []const u8, ranges: *std.ArrayList(JsonStringPath)) !usize {
    var at = skipWs(text, start);
    if (at >= text.len) return error.InvalidJsonState;
    if (text[at] == '{') {
        at = skipWs(text, at + 1);
        while (at < text.len and text[at] != '}') {
            const k_end = try scanJsonStringEnd(text, at);
            const raw_key = try jsonTextUnescape(a, text[at + 1 .. k_end - 1]);
            const colon = skipWs(text, k_end);
            if (colon >= text.len or text[colon] != ':') return error.InvalidJsonState;
            const esc_key = try jsonPointerEscape(a, raw_key);
            const child_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ path, esc_key });
            at = skipWs(text, try parseJsonSpanValue(a, text, colon + 1, child_path, ranges));
            if (at < text.len and text[at] == ',') {
                at = skipWs(text, at + 1);
            } else if (at >= text.len or text[at] != '}') {
                return error.InvalidJsonState;
            }
        }
        if (at >= text.len) return error.InvalidJsonState;
        return at + 1;
    }
    if (text[at] == '[') {
        at = skipWs(text, at + 1);
        var idx: usize = 0;
        while (at < text.len and text[at] != ']') {
            const child_path = try std.fmt.allocPrint(a, "{s}/{d}", .{ path, idx });
            at = skipWs(text, try parseJsonSpanValue(a, text, at, child_path, ranges));
            idx += 1;
            if (at < text.len and text[at] == ',') {
                at = skipWs(text, at + 1);
            } else if (at >= text.len or text[at] != ']') {
                return error.InvalidJsonState;
            }
        }
        if (at >= text.len) return error.InvalidJsonState;
        return at + 1;
    }
    if (text[at] == '"') {
        const end = try scanJsonStringEnd(text, at);
        try ranges.append(a, .{ .start = at + 1, .end = end - 1, .path = path });
        return end;
    }
    // primitive (number, true, false, null)
    var end = at;
    while (end < text.len) {
        const c = text[end];
        if (c == ',' or c == '}' or c == ']' or c == ' ' or c == '\t' or c == '\n' or c == '\r') break;
        end += 1;
    }
    return end;
}

// ---------------------------------------------------------------------------
// Special-token escaping: plain / plain_offsets (prompt.py)
// ---------------------------------------------------------------------------

fn collectSpecialTokens(a: Allocator, tok: *const tokenizer_mod.Tokenizer) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    for (tok.added) |t| {
        if (!t.special) continue;
        if (t.content.len <= 1) continue;
        if (std.mem.indexOf(u8, t.content, BREAK) != null) continue;
        var dup = false;
        for (list.items) |existing| {
            if (std.mem.eql(u8, existing, t.content)) {
                dup = true;
                break;
            }
        }
        if (!dup) try list.append(a, t.content);
    }
    const items = try list.toOwnedSlice(a);
    std.mem.sort([]const u8, items, {}, struct {
        fn less(_: void, lhs: []const u8, rhs: []const u8) bool {
            if (lhs.len != rhs.len) return lhs.len > rhs.len;
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.less);
    return items;
}

fn firstUtf8CharLen(s: []const u8) usize {
    if (s.len == 0) return 0;
    const n = std.unicode.utf8ByteSequenceLength(s[0]) catch 1;
    return @min(n, s.len);
}

pub const PlainResult = struct {
    text: []const u8,
    /// Maps byte boundary `i` in `text` (0..text.len) to byte boundary in original input.
    boundaries: []const usize,
};

pub fn plainEscape(a: Allocator, specials: []const []const u8, input: []const u8, need_offsets: bool) !PlainResult {
    var cur: []const u8 = input;
    var boundaries: std.ArrayList(usize) = .empty;
    if (need_offsets) {
        try boundaries.ensureTotalCapacity(a, input.len + 1);
        for (0..input.len + 1) |i| boundaries.appendAssumeCapacity(i);
    }
    if (specials.len == 0) {
        return .{ .text = cur, .boundaries = boundaries.items };
    }
    while (true) {
        var next: std.ArrayList(u8) = .empty;
        var insertions: std.ArrayList(usize) = .empty;
        var changed = false;
        var i: usize = 0;
        while (i < cur.len) {
            var matched: ?[]const u8 = null;
            for (specials) |sp| {
                if (std.mem.startsWith(u8, cur[i..], sp)) {
                    matched = sp;
                    break;
                }
            }
            if (matched) |sp| {
                changed = true;
                const first_len = firstUtf8CharLen(sp);
                try next.appendSlice(a, sp[0..first_len]);
                try next.appendSlice(a, BREAK);
                try next.appendSlice(a, sp[first_len..]);
                if (need_offsets) try insertions.append(a, i + first_len);
                i += sp.len;
            } else {
                try next.append(a, cur[i]);
                i += 1;
            }
        }
        if (!changed) break;
        if (need_offsets) {
            var k = insertions.items.len;
            while (k > 0) {
                k -= 1;
                const at = insertions.items[k];
                const orig_b = boundaries.items[at];
                // BREAK is 3 UTF-8 bytes; repeat the boundary for each inserted byte.
                for (0..BREAK.len) |_| {
                    try boundaries.insert(a, at, orig_b);
                }
            }
        }
        cur = try next.toOwnedSlice(a);
    }
    return .{ .text = cur, .boundaries = boundaries.items };
}

// ---------------------------------------------------------------------------
// Verbalizer, option codes & aliases (prompt.py)
// ---------------------------------------------------------------------------

pub const AliasPair = struct {
    code: []const u8,
    id: u32,
};

pub fn encodeSingle(a: Allocator, tok: *const tokenizer_mod.Tokenizer, text: []const u8) !?u32 {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try tok.encode(a, text, &ids);
    if (ids.items.len == 1) return ids.items[0];
    return null;
}

pub fn encodeIds(a: Allocator, tok: *const tokenizer_mod.Tokenizer, text: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    try tok.encode(a, text, &ids);
    return ids.toOwnedSlice(a);
}

pub fn optionCodes(a: Allocator, labels: []const []const u8, scheme: u32) ![][]const u8 {
    if (labels.len > 0) {
        var all_single_alpha = true;
        for (labels) |lab| {
            const t = std.mem.trim(u8, lab, " \t\r\n");
            if (t.len != 1 or !std.ascii.isAlphabetic(t[0])) {
                all_single_alpha = false;
                break;
            }
        }
        if (all_single_alpha) {
            const out = try a.alloc([]const u8, labels.len);
            for (labels, out) |lab, *dst| {
                dst.* = try a.dupe(u8, std.mem.trim(u8, lab, " \t\r\n"));
            }
            return out;
        }
    }
    const out = try a.alloc([]const u8, labels.len);
    if (labels.len <= 26) {
        for (0..labels.len) |i| {
            const c = try a.alloc(u8, 1);
            c[0] = @intCast('A' + i);
            out[i] = c;
        }
        return out;
    }
    if (scheme == 2) {
        if (labels.len > 702) return error.TooManyOptions;
        for (0..labels.len) |i| {
            if (i < 26) {
                const c = try a.alloc(u8, 1);
                c[0] = @intCast('A' + i);
                out[i] = c;
            } else {
                const j = i - 26;
                const c = try a.alloc(u8, 2);
                c[0] = @intCast('A' + j / 26);
                c[1] = @intCast('A' + j % 26);
                out[i] = c;
            }
        }
        return out;
    }
    for (0..labels.len) |i| {
        out[i] = try std.fmt.allocPrint(a, "{d:0>2}", .{i});
    }
    return out;
}

pub fn aliases(a: Allocator, tok: *const tokenizer_mod.Tokenizer, labels: []const []const u8, scheme: u32) ![]AliasPair {
    const codes = try optionCodes(a, labels, scheme);
    var used: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer used.deinit(a);
    const out = try a.alloc(AliasPair, codes.len);

    for (codes, out) |code, *dst| {
        if (try encodeSingle(a, tok, code)) |tid| {
            if (!used.contains(tid)) {
                try used.put(a, tid, {});
                dst.* = .{ .code = code, .id = tid };
                continue;
            }
        }
        // Fallback pool matching prompt.py verbatim.
        if (try takeFallbackAlias(a, tok, &used)) |pair| {
            dst.* = pair;
            continue;
        }
        return error.NoSingleTokenAlias;
    }
    return out;
}

fn takeFallbackAlias(a: Allocator, tok: *const tokenizer_mod.Tokenizer, used: *std.AutoHashMapUnmanaged(u32, void)) !?AliasPair {
    var buf: [16]u8 = undefined;
    for ('A'..'Z' + 1) |c| {
        const s = &[_]u8{@intCast(c)};
        if (try tryAlias(a, tok, used, s)) |p| return p;
    }
    for (0..100) |i| {
        const s = std.fmt.bufPrint(&buf, "{d:0>2}", .{i}) catch unreachable;
        if (try tryAlias(a, tok, used, s)) |p| return p;
    }
    for ('a'..'z' + 1) |c| {
        const s = &[_]u8{@intCast(c)};
        if (try tryAlias(a, tok, used, s)) |p| return p;
    }
    for (0..200) |i| {
        const s = std.fmt.bufPrint(&buf, "#{d}", .{i}) catch unreachable;
        if (try tryAlias(a, tok, used, s)) |p| return p;
    }
    for ('A'..'Z' + 1) |c1| {
        for ('A'..'Z' + 1) |c2| {
            const s = &[_]u8{ @intCast(c1), @intCast(c2) };
            if (try tryAlias(a, tok, used, s)) |p| return p;
        }
    }
    return null;
}

fn tryAlias(a: Allocator, tok: *const tokenizer_mod.Tokenizer, used: *std.AutoHashMapUnmanaged(u32, void), raw: []const u8) !?AliasPair {
    if (try encodeSingle(a, tok, raw)) |tid| {
        if (!used.contains(tid)) {
            try used.put(a, tid, {});
            return .{ .code = try a.dupe(u8, raw), .id = tid };
        }
    }
    return null;
}

fn singleIdsDedup(a: Allocator, tok: *const tokenizer_mod.Tokenizer, texts: []const []const u8) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    for (texts) |t| {
        if (try encodeSingle(a, tok, t)) |tid| {
            if (std.mem.indexOfScalar(u32, out.items, tid) == null) {
                try out.append(a, tid);
            }
        }
    }
    return out.toOwnedSlice(a);
}

pub fn numberIds(a: Allocator, tok: *const tokenizer_mod.Tokenizer, grid: Grid, scale: i64) !?[]const []const u32 {
    const groups = try a.alloc([]const u32, grid.size);
    var buf1: [32]u8 = undefined;
    var buf2: [32]u8 = undefined;
    for (0..grid.size) |i| {
        const scaled = grid.valueAt(i) * @as(f64, @floatFromInt(scale));
        const n: i64 = @intFromFloat(@round(scaled));
        if (@abs(@as(f64, @floatFromInt(n)) - scaled) > 1e-6) return null;
        const s1 = std.fmt.bufPrint(&buf1, "{d}", .{n}) catch return null;
        const s2 = std.fmt.bufPrint(&buf2, " {d}", .{n}) catch return null;
        const plain_id = (try encodeSingle(a, tok, s1)) orelse return null;
        var g: std.ArrayList(u32) = .empty;
        try g.append(a, plain_id);
        if (try encodeSingle(a, tok, s2)) |sp_id| {
            if (sp_id != plain_id) try g.append(a, sp_id);
        }
        groups[i] = try g.toOwnedSlice(a);
    }
    return groups;
}

pub const EdgeGridInfo = struct {
    grid: Grid,
    scale: i64,
    is_number: bool,
    number_groups: ?[]const []const u32,
};

pub fn edgeGrid(a: Allocator, tok: *const tokenizer_mod.Tokenizer, cfg: D1Config) !EdgeGridInfo {
    if (cfg.d1_numbers) {
        if (try numberIds(a, tok, BOX_THOUSANDTHS_GRID, 1000)) |groups| {
            return .{
                .grid = BOX_THOUSANDTHS_GRID,
                .scale = 1000,
                .is_number = true,
                .number_groups = groups,
            };
        }
    }
    return .{
        .grid = BOX_CODE_GRID,
        .scale = 1,
        .is_number = false,
        .number_groups = null,
    };
}

pub const SlotKind = enum { noul, choice, score, number };

pub const OptionGroup = struct {
    start: usize,
    len: usize,
};

pub const SlotReadout = struct {
    kind: SlotKind,
    tempered: bool,
    /// Flat token IDs for this slot (passed to forwardD1).
    opt_ids: []u32,
    /// Each option's range within `opt_ids` (max-pooled across forms).
    groups: []OptionGroup,
    /// Grid for `number` slots / estimate / box edges.
    num_opts: usize,
};

fn buildSlotFromGroups(a: Allocator, kind: SlotKind, tempered: bool, groups_ids: []const []const u32) !SlotReadout {
    var flat: std.ArrayList(u32) = .empty;
    const groups = try a.alloc(OptionGroup, groups_ids.len);
    for (groups_ids, groups) |g, *dst| {
        const start = flat.items.len;
        try flat.appendSlice(a, g);
        dst.* = .{ .start = start, .len = g.len };
    }
    return .{
        .kind = kind,
        .tempered = tempered,
        .opt_ids = try flat.toOwnedSlice(a),
        .groups = groups,
        .num_opts = groups_ids.len,
    };
}

fn buildNoulSlot(a: Allocator, tok: *const tokenizer_mod.Tokenizer, tempered: bool) !SlotReadout {
    const yes = try singleIdsDedup(a, tok, &YES_FORMS);
    const no = try singleIdsDedup(a, tok, &NO_FORMS);
    if (yes.len == 0 or no.len == 0) return error.MissingYesNoTokens;
    const both = [_][]const u32{ yes, no };
    return buildSlotFromGroups(a, .noul, tempered, &both);
}

fn buildScoreSlot(a: Allocator, tok: *const tokenizer_mod.Tokenizer, count: usize, tempered: bool) !SlotReadout {
    const groups = try a.alloc([]const u32, count);
    var buf: [16]u8 = undefined;
    for (0..count) |i| {
        const s = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable;
        const tid = (try encodeSingle(a, tok, s)) orelse return error.MissingScoreDigitToken;
        const g = try a.alloc(u32, 1);
        g[0] = tid;
        groups[i] = g;
    }
    return buildSlotFromGroups(a, .score, tempered, groups);
}

fn buildChoiceSlot(a: Allocator, tok: *const tokenizer_mod.Tokenizer, labels: []const []const u8, scheme: u32, tempered: bool) !SlotReadout {
    if (labels.len == 0) return error.EmptyChoiceOptions;
    const pair_list = try aliases(a, tok, labels, scheme);
    const groups = try a.alloc([]const u32, pair_list.len);
    for (pair_list, groups) |pair, *dst| {
        var g: std.ArrayList(u32) = .empty;
        try g.append(a, pair.id);
        const spaced = try std.fmt.allocPrint(a, " {s}", .{pair.code});
        if (try encodeSingle(a, tok, spaced)) |sp_id| {
            if (sp_id != pair.id) try g.append(a, sp_id);
        }
        dst.* = try g.toOwnedSlice(a);
    }
    return buildSlotFromGroups(a, .choice, tempered, groups);
}

fn buildGridSlot(a: Allocator, tok: *const tokenizer_mod.Tokenizer, cfg: D1Config, grid: Grid, scale: i64, precomputed_nums: ?[]const []const u32) !SlotReadout {
    if (precomputed_nums) |groups| {
        return buildSlotFromGroups(a, .number, false, groups);
    }
    if (cfg.d1_numbers) {
        if (try numberIds(a, tok, grid, scale)) |groups| {
            return buildSlotFromGroups(a, .number, false, groups);
        }
    }
    if (grid.size <= 10) {
        return buildScoreSlot(a, tok, grid.size, false);
    }
    const labels = try a.alloc([]const u8, grid.size);
    for (0..grid.size) |i| {
        labels[i] = try std.fmt.allocPrint(a, "{d}", .{i});
    }
    return buildChoiceSlot(a, tok, labels, cfg.d1_codes, false);
}

fn gridLabels(a: Allocator, grid: Grid) ![][]const u8 {
    const out = try a.alloc([]const u8, grid.size);
    for (0..grid.size) |i| out[i] = try fmtG(a, grid.valueAt(i));
    return out;
}

fn edgeLegend(a: Allocator, tok: *const tokenizer_mod.Tokenizer, cfg: D1Config, eg: EdgeGridInfo) ![]const u8 {
    if (eg.scale > 1) {
        return "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge.";
    }
    const labs = try gridLabels(a, eg.grid);
    const al = try aliases(a, tok, labs, cfg.d1_codes);
    return std.fmt.allocPrint(a, "Each edge is a code on a {d}-value scale: {s} is 0 (top or left), {s} is 1 (bottom or right). Values are equally spaced.", .{
        eg.grid.size,
        al[0].code,
        al[al.len - 1].code,
    });
}

pub fn questionBlock(a: Allocator, tok: *const tokenizer_mod.Tokenizer, cfg: D1Config, q: Question, eg: EdgeGridInfo) ![]const u8 {
    switch (q.qtype) {
        .box => {
            const one: []const u8 = if (eg.is_number) "one number" else "one code";
            const legend = try edgeLegend(a, tok, cfg, eg);
            return std.fmt.allocPrint(a, "{s}\n\nPresence is yes or no. {s} Reply with yes or no at present, then {s} at top, bottom, left and right.", .{
                q.instructions,
                legend,
                one,
            });
        },
        .boxes => {
            const most: []const u8 = if (cfg.d1_prompt == 1)
                std.fmt.comptimePrint("{d} at most, ", .{BOX_INSTANCES})
            else
                "";
            const legend = try edgeLegend(a, tok, cfg, eg);
            return std.fmt.allocPrint(a, "{s}\n\nEvery one of them, {s}in reading order (left edge, then top). Present k is yes when there are at least k. {s} Reply with yes or no at each present, then its top, bottom, left and right.", .{
                q.instructions,
                most,
                legend,
            });
        },
        .estimate => {
            const grid = try q.estimateGrid();
            const is_num = cfg.d1_numbers and (try numberIds(a, tok, grid, 1)) != null;
            const unit_str = if (q.unit) |u| try std.fmt.allocPrint(a, " {s}", .{u}) else "";
            const low_s = try fmtG(a, grid.low);
            const high_s = try fmtG(a, grid.high);
            const step_s = try fmtG(a, grid.step());
            if (is_num) {
                return std.fmt.allocPrint(a, "{s}\n\nEstimate from {s} to {s}{s}, in steps of {s}. Reply with the number only.", .{
                    q.instructions,
                    low_s,
                    high_s,
                    unit_str,
                    step_s,
                });
            }
            const first_code: []const u8, const last_code: []const u8 = if (grid.size <= 10)
                .{ "0", try std.fmt.allocPrint(a, "{d}", .{grid.size - 1}) }
            else blk: {
                const labs = try a.alloc([]const u8, grid.size);
                for (0..grid.size) |i| labs[i] = try std.fmt.allocPrint(a, "{d}", .{i});
                const al = try aliases(a, tok, labs, cfg.d1_codes);
                break :blk .{ al[0].code, al[al.len - 1].code };
            };
            return std.fmt.allocPrint(a, "{s}\n\nEstimate from {s} to {s}{s} on {d} equally spaced values, step {s}: {s} is {s}, {s} is {s}. Reply with the code only.", .{
                q.instructions,
                low_s,
                high_s,
                unit_str,
                grid.size,
                step_s,
                first_code,
                low_s,
                last_code,
                high_s,
            });
        },
        .text, .number_read, .date => {
            const unit_str = if (q.qtype == .number_read and q.unit != null and q.unit.?.len > 0)
                try std.fmt.allocPrint(a, " (unit: {s})", .{q.unit.?})
            else
                "";
            return std.fmt.allocPrint(a, "{s}\n\nRead the {s}{s} from the state, or nothing if it is absent.", .{
                q.instructions,
                q.readKindName(),
                unit_str,
            });
        },
        .choice => {
            if (q.multiple) {
                var lines: std.ArrayList(u8) = .empty;
                for (q.criteria, 0..) |c, i| {
                    if (i > 0) try lines.append(a, '\n');
                    try appendJsonStringUtf8(a, &lines, c.key);
                    try lines.appendSlice(a, ": ");
                    const txt = c.desc orelse c.key;
                    try lines.appendSlice(a, if (txt.len > 0) txt else c.key);
                }
                return std.fmt.allocPrint(a, "{s}\n\nOptions:\n{s}\n\nReply with yes or no for each option.", .{
                    q.instructions,
                    lines.items,
                });
            }
            const labs = try a.alloc([]const u8, q.criteria.len);
            for (q.criteria, labs) |c, *dst| dst.* = c.key;
            const al = try aliases(a, tok, labs, cfg.d1_codes);
            var lines: std.ArrayList(u8) = .empty;
            for (al, q.criteria, 0..) |pair, c, i| {
                if (i > 0) try lines.append(a, '\n');
                const text = if (c.desc) |d| (if (d.len > 0) d else try replaceUnderscore(a, c.key)) else try replaceUnderscore(a, c.key);
                try lines.appendSlice(a, pair.code);
                try lines.append(a, ' ');
                try lines.appendSlice(a, text);
            }
            return std.fmt.allocPrint(a, "{s}\n\nOptions:\n{s}\n\nReply with the option code only.", .{
                q.instructions,
                lines.items,
            });
        },
        .noul => {
            const extra = if (q.noul_has_criteria)
                try std.fmt.allocPrint(a, "\nYes: {s}\nNo: {s}", .{
                    q.noul_true orelse "None",
                    q.noul_false orelse "None",
                })
            else
                "";
            return std.fmt.allocPrint(a, "{s}{s}\n\nReply with yes or no only.", .{ q.instructions, extra });
        },
        .score => {
            var legend: std.ArrayList(u8) = .empty;
            for (q.score_criteria, 0..) |name, i| {
                if (i > 0) try legend.append(a, '\n');
                try legend.appendSlice(a, try std.fmt.allocPrint(a, "{d} {s}", .{ i, name }));
            }
            return std.fmt.allocPrint(a, "{s}\n\n{s}\n\nReply with a single digit 0-{d} only.", .{
                q.instructions,
                legend.items,
                q.score_criteria.len - 1,
            });
        },
    }
}

fn replaceUnderscore(a: Allocator, s: []const u8) ![]const u8 {
    const out = try a.dupe(u8, s);
    for (out) |*c| {
        if (c.* == '_') c.* = ' ';
    }
    return out;
}

pub const TokenSpan = struct {
    start: usize,
    end: usize,
};

fn computeTokenSpans(a: Allocator, tok: *const tokenizer_mod.Tokenizer, ids: []const u32, text: []const u8) ![]TokenSpan {
    const spans = try a.alloc(TokenSpan, ids.len);
    var pos: usize = 0;
    for (ids, spans) |id, *sp| {
        const piece = tok.piece(id) orelse return error.OffsetAlignmentMismatch;
        if (pos + piece.len > text.len or !std.mem.eql(u8, text[pos..][0..piece.len], piece)) {
            return error.OffsetAlignmentMismatch;
        }
        sp.* = .{ .start = pos, .end = pos + piece.len };
        pos += piece.len;
    }
    if (pos != text.len) return error.OffsetAlignmentMismatch;
    return spans;
}

pub const SuffixLayout = struct {
    text: []const u8,
    /// Relative to last token of suffix (0). Length == number of slots.
    offsets: []const i32,
};

pub fn markedSuffix(
    a: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    specials: []const []const u8,
    body: []const u8,
    names: []const []const u8,
    lead: []const u8,
    after: []const u8,
) !SuffixLayout {
    if (names.len == 0) return error.InvalidSlotNames;
    const esc_body = (try plainEscape(a, specials, body, false)).text;
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, esc_body);
    try text.appendSlice(a, IM_END ++ "\n" ++ IM_START ++ "assistant\n");
    try text.appendSlice(a, lead);

    const ends = try a.alloc(usize, names.len);
    for (names, ends, 0..) |name, *end_pos, i| {
        if (name.len == 0 or std.mem.indexOfScalar(u8, name, '\n') != null) return error.InvalidSlotNames;
        for (names[0..i]) |prev| {
            if (std.mem.eql(u8, prev, name)) return error.InvalidSlotNames;
        }
        if (i > 0) try text.append(a, '\n');
        const esc_name = (try plainEscape(a, specials, name, false)).text;
        try text.appendSlice(a, esc_name);
        try text.append(a, ':');
        end_pos.* = text.items.len;
    }

    if (after.len > 0) {
        const with_after = try std.fmt.allocPrint(a, "{s}{s}", .{ text.items, after });
        const after_ids = try encodeIds(a, tok, with_after);
        if (after_ids.len > 0) {
            var dec: std.ArrayList(u8) = .empty;
            defer dec.deinit(a);
            try tok.decode(a, after_ids[after_ids.len - 1 ..], false, &dec);
            const rtrimmed = std.mem.trimEnd(u8, dec.items, " \t\r\n");
            if (std.mem.endsWith(u8, rtrimmed, ":")) {
                try text.appendSlice(a, after);
            }
        }
    }

    const final_text = try text.toOwnedSlice(a);
    const ids = try encodeIds(a, tok, final_text);
    const tok_spans = try computeTokenSpans(a, tok, ids, final_text);
    const offsets = try a.alloc(i32, names.len);

    for (ends, offsets) |chars, *off| {
        var found_idx: ?usize = null;
        var found_stop: usize = 0;
        for (tok_spans, 0..) |sp, idx| {
            if (sp.start <= chars - 1 and chars - 1 < sp.end) {
                if (found_idx != null) return error.AmbiguousSlotMarker;
                found_idx = idx;
                found_stop = sp.end;
            }
        }
        const idx = found_idx orelse return error.MissingSlotMarker;
        const tail = std.mem.trim(u8, final_text[chars..found_stop], " \t\r\n");
        const piece = tok.piece(ids[idx]) orelse return error.InvalidSlotMarker;
        const piece_r = std.mem.trimEnd(u8, piece, " \t\r\n");
        if (tail.len != 0 or !std.mem.endsWith(u8, piece_r, ":")) {
            return error.InvalidSlotMarker;
        }
        off.* = @as(i32, @intCast(idx)) - @as(i32, @intCast(ids.len)) + 1;
    }

    return .{ .text = final_text, .offsets = offsets };
}

pub fn suffixLayout(
    a: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    specials: []const []const u8,
    cfg: D1Config,
    q: Question,
    lead: []const u8,
    eg: EdgeGridInfo,
) !SuffixLayout {
    const body = try questionBlock(a, tok, cfg, q, eg);
    switch (q.qtype) {
        .text, .number_read, .date => {
            const names = [_][]const u8{ "start", "end" };
            return markedSuffix(a, tok, specials, body, &names, lead, "");
        },
        .box => {
            const names = [_][]const u8{ "present", "top", "bottom", "left", "right" };
            return markedSuffix(a, tok, specials, body, &names, lead, "");
        },
        .boxes => {
            const blocks = q.boxesBlocks();
            const names = try a.alloc([]const u8, blocks * 5);
            const slot_labels = [_][]const u8{ "present", "top", "bottom", "left", "right" };
            for (0..blocks) |k| {
                for (slot_labels, 0..) |sl, j| {
                    names[k * 5 + j] = try std.fmt.allocPrint(a, "{s} {d}", .{ sl, k + 1 });
                }
            }
            const after: []const u8 = if (blocks < BOX_INSTANCES or cfg.d1_prompt > 1) "\n" else "";
            return markedSuffix(a, tok, specials, body, names, lead, after);
        },
        .choice => {
            if (q.multiple) {
                const names = try a.alloc([]const u8, q.criteria.len);
                for (q.criteria, names) |c, *dst| {
                    var buf: std.ArrayList(u8) = .empty;
                    try appendJsonStringUtf8(a, &buf, c.key);
                    dst.* = try buf.toOwnedSlice(a);
                }
                return markedSuffix(a, tok, specials, body, names, lead, "");
            }
        },
        else => {},
    }
    const esc_body = (try plainEscape(a, specials, body, false)).text;
    const text = try std.fmt.allocPrint(a, "{s}" ++ IM_END ++ "\n" ++ IM_START ++ "assistant\n{s}", .{ esc_body, lead });
    const offsets = try a.alloc(i32, 1);
    offsets[0] = 0;
    return .{ .text = text, .offsets = offsets };
}

pub fn buildMediaMarkup(a: Allocator, image_counts: []const u32) ![]const u8 {
    if (image_counts.len == 0) return "";
    var out: std.ArrayList(u8) = .empty;
    for (image_counts) |cnt| {
        try out.appendSlice(a, "<|vision_start|>");
        for (0..cnt) |_| try out.appendSlice(a, "<|image|>");
        try out.appendSlice(a, "<|vision_end|>");
    }
    return out.toOwnedSlice(a);
}

pub fn prefixText(
    a: Allocator,
    specials: []const []const u8,
    state: ?std.json.Value,
    bos: []const u8,
    media_markup: []const u8,
) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, bos);
    try out.appendSlice(a, IM_START ++ "user\n");
    try out.appendSlice(a, media_markup);
    if (state != null) {
        const blk = try stateBlock(a, state);
        const esc = (try plainEscape(a, specials, blk, false)).text;
        try out.appendSlice(a, esc);
        try out.appendSlice(a, "\nQUESTION:\n");
    }
    return out.toOwnedSlice(a);
}

// ---------------------------------------------------------------------------
// pack_set (attention.py)
// ---------------------------------------------------------------------------

pub const PackedSet = struct {
    ids: []u32,
    state_len: u32,
    question_ids: []i32,
    /// Per-question absolute token positions of its answer slots.
    slot_positions: [][]u32,
    /// First question's concatenated text (for state_positions alignment).
    first_text: []const u8,
    first_ids: []const u32,
};

pub fn packSet(
    a: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    prefix: []const u8,
    suffixes: []const []const u8,
    header: []const u8,
    slot_offsets: []const []const i32,
) !PackedSet {
    if (suffixes.len == 0) return error.EmptyQuestionSet;
    if (slot_offsets.len != suffixes.len) return error.SlotLayoutMismatch;

    const first_text = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, suffixes[0] });
    const first_ids = try encodeIds(a, tok, first_text);
    const suf0_ids = try encodeIds(a, tok, suffixes[0]);
    if (suf0_ids.len > first_ids.len) return error.InvalidStateLength;
    const state_len_usize = first_ids.len - suf0_ids.len;

    var ids: std.ArrayList(u32) = .empty;
    var qids: std.ArrayList(i32) = .empty;
    try ids.appendSlice(a, first_ids);
    for (0..state_len_usize) |_| try qids.append(a, -1);
    for (0..suf0_ids.len) |_| try qids.append(a, 1);

    const slot_positions = try a.alloc([]u32, suffixes.len);
    slot_positions[0] = try resolveSlotPositions(a, slot_offsets[0], suf0_ids.len, ids.items.len - 1);

    for (1..suffixes.len) |k| {
        const chunk_text = try std.fmt.allocPrint(a, "{s}{s}", .{ header, suffixes[k] });
        const own = try encodeIds(a, tok, chunk_text);
        try ids.appendSlice(a, own);
        const qnum: i32 = @intCast(k + 1);
        for (0..own.len) |_| try qids.append(a, qnum);
        slot_positions[k] = try resolveSlotPositions(a, slot_offsets[k], own.len, ids.items.len - 1);
    }

    return .{
        .ids = try ids.toOwnedSlice(a),
        .state_len = @intCast(state_len_usize),
        .question_ids = try qids.toOwnedSlice(a),
        .slot_positions = slot_positions,
        .first_text = first_text,
        .first_ids = first_ids,
    };
}

fn resolveSlotPositions(a: Allocator, offsets: []const i32, length: usize, end_pos: usize) ![]u32 {
    if (offsets.len == 0 or offsets[offsets.len - 1] != 0) return error.InvalidSlotOffsets;
    const out = try a.alloc(u32, offsets.len);
    const len_i: i64 = @intCast(length);
    const end_i: i64 = @intCast(end_pos);
    for (offsets, out, 0..) |o, *dst, i| {
        if (i > 0 and o <= offsets[i - 1]) return error.InvalidSlotOffsets;
        if (o > 0 or o <= -len_i) return error.InvalidSlotOffsets;
        dst.* = @intCast(end_i + o);
    }
    return out;
}

// ---------------------------------------------------------------------------
// State positions & pointer span readout (pointer.py)
// ---------------------------------------------------------------------------

pub const OptByteSpan = ?TokenSpan;

pub const StatePositions = struct {
    text: []const u8,
    offsets: []const OptByteSpan,
    paths: []const JsonStringPath,
    valid: []const bool,
    ptr_state_len: u32,

    pub const ReadResult = struct {
        text: ?[]const u8,
        span: ?[2]usize,
        path: ?[]const u8,
    };

    pub fn read(self: *const StatePositions, a: Allocator, first: usize, last: usize, max_tokens: usize) !ReadResult {
        if (first == 0 and last == 0) return .{ .text = null, .span = null, .path = null };
        if (first == 0 or last < first or last >= self.offsets.len or last - first >= max_tokens) {
            return error.InvalidPointerEndpoints;
        }
        const sa = self.offsets[first] orelse return error.PointerLeavesState;
        const sb = self.offsets[last] orelse return error.PointerLeavesState;
        var s0 = sa.start;
        var s1 = sb.end;
        while (s0 < s1 and isWsByte(self.text[s0])) s0 += 1;
        while (s1 > s0 and isWsByte(self.text[s1 - 1])) s1 -= 1;

        var held_count: usize = 0;
        var held_path: JsonStringPath = undefined;
        for (self.paths) |p| {
            if (p.start < s1 and s0 < p.end) {
                held_count += 1;
                held_path = p;
            }
        }
        if (held_count == 1) {
            s0 = @max(s0, held_path.start);
            s1 = @min(s1, held_path.end);
            return .{
                .text = try jsonTextUnescape(a, self.text[s0..s1]),
                .span = .{ s0, s1 },
                .path = held_path.path,
            };
        }
        return .{
            .text = self.text[s0..s1],
            .span = .{ s0, s1 },
            .path = null,
        };
    }
};

fn isWsByte(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0b or b == 0x0c;
}

fn bisectRightUsize(slice: []const usize, x: usize) usize {
    var lo: usize = 0;
    var hi: usize = slice.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (slice[mid] <= x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

pub fn buildStatePositions(
    a: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    specials: []const []const u8,
    state: ?std.json.Value,
    prefix: []const u8,
    full_text: []const u8,
    first_ids: []const u32,
) !StatePositions {
    if (!std.mem.startsWith(u8, full_text, prefix)) return error.InvalidStatePrefix;
    const text = try stateText(a, state);
    var start: usize = prefix.len;
    var boundaries: []const usize = &.{0};
    if (state != null) {
        const body = try stateBlock(a, state);
        const plain = try plainEscape(a, specials, body, true);
        boundaries = plain.boundaries;
        const tail = try std.fmt.allocPrint(a, "{s}\nQUESTION:\n", .{plain.text});
        if (!std.mem.endsWith(u8, prefix, tail)) return error.StateRenderMismatch;
        start = prefix.len - tail.len;
    }

    const tok_spans = try computeTokenSpans(a, tok, first_ids, full_text);
    const stop = start + bisectRightUsize(boundaries, text.len) - 1;
    const offsets = try a.alloc(OptByteSpan, tok_spans.len);
    const valid = try a.alloc(bool, tok_spans.len);
    var last_valid: usize = 0;

    for (tok_spans, offsets, valid, 0..) |sp, *dst, *v, idx| {
        var opt: OptByteSpan = null;
        const lo = @max(sp.start, start);
        const hi = @min(sp.end, stop);
        if (lo < hi and
            std.mem.trim(u8, full_text[sp.start..lo], " \t\n\r\x0b\x0c").len == 0 and
            std.mem.trim(u8, full_text[hi..sp.end], " \t\n\r\x0b\x0c").len == 0)
        {
            const left = boundaries[lo - start];
            const right = boundaries[hi - start];
            if (left < right and right <= text.len and
                std.mem.trim(u8, text[left..right], " \t\n\r\x0b\x0c").len > 0)
            {
                opt = .{ .start = left, .end = right };
            }
        }
        dst.* = opt;
        const is_v = idx == 0 or opt != null;
        v.* = is_v;
        if (is_v) last_valid = idx;
    }
    if (offsets.len == 0 or offsets[0] != null) return error.InvalidBosPosition;

    const paths: []const JsonStringPath = if (state != null and state.? != .string)
        try stringPaths(a, text)
    else
        &.{};

    return .{
        .text = text,
        .offsets = offsets,
        .paths = paths,
        .valid = valid[0 .. last_valid + 1],
        .ptr_state_len = @intCast(last_valid + 1),
    };
}

pub const SpanChoice = struct {
    first: usize,
    last: usize,
    found: f64,
};

pub fn selectPointerSpan(
    a: Allocator,
    start_logits_raw: []const f32,
    end_logits_raw: []const f32,
    valid: []const bool,
    max_tokens: usize,
) !SpanChoice {
    const tlen = valid.len;
    const start_lp = try a.alloc(f64, tlen);
    const end_lp = try a.alloc(f64, tlen);
    defer a.free(start_lp);
    defer a.free(end_lp);

    logSoftmaxMasked(start_logits_raw[0..tlen], valid, start_lp);
    logSoftmaxMasked(end_logits_raw[0..tlen], valid, end_lp);

    const found = -std.math.expm1(start_lp[0]);
    if (tlen <= 1 or found < 0.5) return .{ .first = 0, .last = 0, .found = found };

    const cap = @min(max_tokens, tlen - 1);
    var best_score: f64 = -std.math.inf(f64);
    var best_first: usize = 1;
    var best_last: usize = 1;
    for (1..tlen) |first| {
        const win_end = @min(tlen, first + cap);
        var max_end_val: f64 = -std.math.inf(f64);
        var max_end_idx: usize = first;
        for (first..win_end) |last| {
            if (end_lp[last] > max_end_val) {
                max_end_val = end_lp[last];
                max_end_idx = last;
            }
        }
        const score = start_lp[first] + max_end_val;
        if (score > best_score) {
            best_score = score;
            best_first = first;
            best_last = max_end_idx;
        }
    }
    return .{ .first = best_first, .last = best_last, .found = found };
}

fn logSoftmaxMasked(logits: []const f32, valid: []const bool, out: []f64) void {
    var m: f64 = -std.math.inf(f64);
    for (logits, valid) |v, ok| {
        if (!ok) continue;
        const vf: f64 = v;
        if (vf > m) m = vf;
    }
    var sum_exp: f64 = 0.0;
    for (logits, valid) |v, ok| {
        if (!ok) continue;
        sum_exp += @exp(@as(f64, v) - m);
    }
    const log_norm = m + @log(sum_exp);
    for (logits, valid, out) |v, ok, *dst| {
        dst.* = if (ok) @as(f64, v) - log_norm else -std.math.inf(f64);
    }
}

fn softmaxF64(a: Allocator, scores: []const f64, temp: f64) ![]f64 {
    const out = try a.alloc(f64, scores.len);
    const inv_t = if (temp == 1.0) 1.0 else 1.0 / temp;
    var m: f64 = -std.math.inf(f64);
    for (scores) |s| {
        const sc = s * inv_t;
        if (sc > m) m = sc;
    }
    var total: f64 = 0.0;
    for (scores, out) |s, *dst| {
        const e = @exp(s * inv_t - m);
        dst.* = e;
        total += e;
    }
    for (out) |*dst| dst.* /= total;
    return out;
}

// ---------------------------------------------------------------------------
// Strict written unit / number / date parsers (parsing.py)
// ---------------------------------------------------------------------------

const CurrencySpec = struct {
    /// Canonical casing (longest byte length first for matching precedence).
    name: []const u8,
    /// Decimal mark: "." | "," | "" (whole units) | null (both in use).
    mark: ?[]const u8,
    /// True when name[0] is ASCII alphabetic (requires \b...(?![a-z]) boundaries).
    alpha_start: bool,
};

// Ordered by byte length descending so "Rs." beats "Rs", "Rp." beats "Rp", "R$" beats "$".
const CURRENCIES = [_]CurrencySpec{
    .{ .name = "USD", .mark = ".", .alpha_start = true },
    .{ .name = "GBP", .mark = ".", .alpha_start = true },
    .{ .name = "CAD", .mark = ".", .alpha_start = true },
    .{ .name = "AUD", .mark = ".", .alpha_start = true },
    .{ .name = "NZD", .mark = ".", .alpha_start = true },
    .{ .name = "INR", .mark = ".", .alpha_start = true },
    .{ .name = "Rs.", .mark = ".", .alpha_start = true },
    .{ .name = "MXN", .mark = ".", .alpha_start = true },
    .{ .name = "CNY", .mark = ".", .alpha_start = true },
    .{ .name = "RMB", .mark = ".", .alpha_start = true },
    .{ .name = "HKD", .mark = ".", .alpha_start = true },
    .{ .name = "SGD", .mark = ".", .alpha_start = true },
    .{ .name = "BRL", .mark = ",", .alpha_start = true },
    .{ .name = "RUB", .mark = ",", .alpha_start = true },
    .{ .name = "PLN", .mark = ",", .alpha_start = true },
    .{ .name = "SEK", .mark = ",", .alpha_start = true },
    .{ .name = "NOK", .mark = ",", .alpha_start = true },
    .{ .name = "DKK", .mark = ",", .alpha_start = true },
    .{ .name = "TRY", .mark = ",", .alpha_start = true },
    .{ .name = "Rp.", .mark = "", .alpha_start = true },
    .{ .name = "IDR", .mark = "", .alpha_start = true },
    .{ .name = "JPY", .mark = "", .alpha_start = true },
    .{ .name = "KRW", .mark = "", .alpha_start = true },
    .{ .name = "VND", .mark = "", .alpha_start = true },
    .{ .name = "CLP", .mark = "", .alpha_start = true },
    .{ .name = "EUR", .mark = null, .alpha_start = true },
    .{ .name = "CHF", .mark = null, .alpha_start = true },
    .{ .name = "zł", .mark = ",", .alpha_start = true },
    .{ .name = "₹", .mark = ".", .alpha_start = false },
    .{ .name = "元", .mark = ".", .alpha_start = false },
    .{ .name = "₽", .mark = ",", .alpha_start = false },
    .{ .name = "₺", .mark = ",", .alpha_start = false },
    .{ .name = "￥", .mark = "", .alpha_start = false },
    .{ .name = "円", .mark = "", .alpha_start = false },
    .{ .name = "₩", .mark = "", .alpha_start = false },
    .{ .name = "₫", .mark = "", .alpha_start = false },
    .{ .name = "£", .mark = ".", .alpha_start = false },
    .{ .name = "R$", .mark = ",", .alpha_start = true },
    .{ .name = "Rs", .mark = ".", .alpha_start = true },
    .{ .name = "kr", .mark = ",", .alpha_start = true },
    .{ .name = "Rp", .mark = "", .alpha_start = true },
    .{ .name = "¥", .mark = "", .alpha_start = false },
    .{ .name = "€", .mark = null, .alpha_start = false },
    .{ .name = "$", .mark = ".", .alpha_start = false },
};

const ScaleSpec = struct {
    word: []const u8,
    mult: f64,
};

// Ordered by byte length descending. Case-folded keys (German "Billion" rejected separately).
const SCALES = [_]ScaleSpec{
    .{ .word = "milliarden", .mult = 1e9 },
    .{ .word = "milliards", .mult = 1e9 },
    .{ .word = "milliarde", .mult = 1e9 },
    .{ .word = "millones", .mult = 1e6 },
    .{ .word = "millions", .mult = 1e6 },
    .{ .word = "billions", .mult = 1e9 },
    .{ .word = "milliard", .mult = 1e9 },
    .{ .word = "miliardo", .mult = 1e9 },
    .{ .word = "miliardi", .mult = 1e9 },
    .{ .word = "trillion", .mult = 1e12 },
    .{ .word = "thousand", .mult = 1e3 },
    .{ .word = "milhões", .mult = 1e6 },
    .{ .word = "millón", .mult = 1e6 },
    .{ .word = "milhão", .mult = 1e6 },
    .{ .word = "million", .mult = 1e6 },
    .{ .word = "billion", .mult = 1e9 },
    .{ .word = "tausend", .mult = 1e3 },
    .{ .word = "milione", .mult = 1e6 },
    .{ .word = "milioni", .mult = 1e6 },
    .{ .word = "crores", .mult = 1e7 },
    .{ .word = "lakhs", .mult = 1e5 },
    .{ .word = "crore", .mult = 1e7 },
    .{ .word = "млрд", .mult = 1e9 },
    .{ .word = "lakh", .mult = 1e5 },
    .{ .word = "тыс", .mult = 1e3 },
    .{ .word = "млн", .mult = 1e6 },
    .{ .word = "mio", .mult = 1e6 },
    .{ .word = "mln", .mult = 1e6 },
    .{ .word = "mrd", .mult = 1e9 },
    .{ .word = "mil", .mult = 1e3 },
    .{ .word = "千", .mult = 1e3 },
    .{ .word = "万", .mult = 1e4 },
    .{ .word = "萬", .mult = 1e4 },
    .{ .word = "亿", .mult = 1e8 },
    .{ .word = "億", .mult = 1e8 },
};

const COUNTED_WORDS = [_][]const u8{
    "money", "price", "invoice", "revenue", "cost", "count", "quantity",
    "population", "people", "items", "units", "users", "downloads",
};

const MonthEntry = struct { name: []const u8, month: u8 };

// Exact MONTHS dict from parsing.py (folded full names + unambiguous 3-char prefixes + janv/fevr/juil/sept).
const MONTHS = [_]MonthEntry{
    .{ .name = "january", .month = 1 }, .{ .name = "janvier", .month = 1 }, .{ .name = "januar", .month = 1 },
    .{ .name = "enero", .month = 1 }, .{ .name = "gennaio", .month = 1 }, .{ .name = "janeiro", .month = 1 },
    .{ .name = "januari", .month = 1 }, .{ .name = "stycznia", .month = 1 }, .{ .name = "styczen", .month = 1 },
    .{ .name = "января", .month = 1 }, .{ .name = "jan", .month = 1 }, .{ .name = "ene", .month = 1 },
    .{ .name = "gen", .month = 1 }, .{ .name = "sty", .month = 1 }, .{ .name = "янв", .month = 1 },
    .{ .name = "janv", .month = 1 },
    .{ .name = "february", .month = 2 }, .{ .name = "fevrier", .month = 2 }, .{ .name = "februar", .month = 2 },
    .{ .name = "febrero", .month = 2 }, .{ .name = "febbraio", .month = 2 }, .{ .name = "fevereiro", .month = 2 },
    .{ .name = "februari", .month = 2 }, .{ .name = "lutego", .month = 2 }, .{ .name = "luty", .month = 2 },
    .{ .name = "февраля", .month = 2 }, .{ .name = "feb", .month = 2 }, .{ .name = "fev", .month = 2 },
    .{ .name = "lut", .month = 2 }, .{ .name = "фев", .month = 2 }, .{ .name = "fevr", .month = 2 },
    .{ .name = "march", .month = 3 }, .{ .name = "mars", .month = 3 }, .{ .name = "marz", .month = 3 },
    .{ .name = "marzo", .month = 3 }, .{ .name = "marco", .month = 3 }, .{ .name = "maart", .month = 3 },
    .{ .name = "marca", .month = 3 }, .{ .name = "марта", .month = 3 }, .{ .name = "mar", .month = 3 },
    .{ .name = "maa", .month = 3 }, .{ .name = "мар", .month = 3 },
    .{ .name = "april", .month = 4 }, .{ .name = "avril", .month = 4 }, .{ .name = "abril", .month = 4 },
    .{ .name = "aprile", .month = 4 }, .{ .name = "kwietnia", .month = 4 }, .{ .name = "kwiecien", .month = 4 },
    .{ .name = "апреля", .month = 4 }, .{ .name = "apr", .month = 4 }, .{ .name = "avr", .month = 4 },
    .{ .name = "abr", .month = 4 }, .{ .name = "kwi", .month = 4 }, .{ .name = "апр", .month = 4 },
    .{ .name = "may", .month = 5 }, .{ .name = "mai", .month = 5 }, .{ .name = "mayo", .month = 5 },
    .{ .name = "maggio", .month = 5 }, .{ .name = "maio", .month = 5 }, .{ .name = "mei", .month = 5 },
    .{ .name = "maj", .month = 5 }, .{ .name = "maja", .month = 5 }, .{ .name = "мая", .month = 5 },
    .{ .name = "mag", .month = 5 },
    .{ .name = "june", .month = 6 }, .{ .name = "juin", .month = 6 }, .{ .name = "juni", .month = 6 },
    .{ .name = "junio", .month = 6 }, .{ .name = "giugno", .month = 6 }, .{ .name = "junho", .month = 6 },
    .{ .name = "czerwca", .month = 6 }, .{ .name = "czerwiec", .month = 6 }, .{ .name = "июня", .month = 6 },
    .{ .name = "jun", .month = 6 }, .{ .name = "giu", .month = 6 }, .{ .name = "cze", .month = 6 },
    .{ .name = "июн", .month = 6 },
    .{ .name = "july", .month = 7 }, .{ .name = "juillet", .month = 7 }, .{ .name = "juli", .month = 7 },
    .{ .name = "julio", .month = 7 }, .{ .name = "luglio", .month = 7 }, .{ .name = "julho", .month = 7 },
    .{ .name = "lipca", .month = 7 }, .{ .name = "lipiec", .month = 7 }, .{ .name = "июля", .month = 7 },
    .{ .name = "jul", .month = 7 }, .{ .name = "lug", .month = 7 }, .{ .name = "lip", .month = 7 },
    .{ .name = "июл", .month = 7 }, .{ .name = "juil", .month = 7 },
    .{ .name = "august", .month = 8 }, .{ .name = "aout", .month = 8 }, .{ .name = "agosto", .month = 8 },
    .{ .name = "augustus", .month = 8 }, .{ .name = "augusti", .month = 8 }, .{ .name = "sierpnia", .month = 8 },
    .{ .name = "sierpien", .month = 8 }, .{ .name = "августа", .month = 8 }, .{ .name = "aug", .month = 8 },
    .{ .name = "aou", .month = 8 }, .{ .name = "ago", .month = 8 }, .{ .name = "sie", .month = 8 },
    .{ .name = "авг", .month = 8 },
    .{ .name = "september", .month = 9 }, .{ .name = "septembre", .month = 9 }, .{ .name = "septiembre", .month = 9 },
    .{ .name = "settembre", .month = 9 }, .{ .name = "setembro", .month = 9 }, .{ .name = "wrzesnia", .month = 9 },
    .{ .name = "wrzesien", .month = 9 }, .{ .name = "сентября", .month = 9 }, .{ .name = "sep", .month = 9 },
    .{ .name = "set", .month = 9 }, .{ .name = "wrz", .month = 9 }, .{ .name = "сен", .month = 9 },
    .{ .name = "sept", .month = 9 },
    .{ .name = "october", .month = 10 }, .{ .name = "octobre", .month = 10 }, .{ .name = "oktober", .month = 10 },
    .{ .name = "octubre", .month = 10 }, .{ .name = "ottobre", .month = 10 }, .{ .name = "outubro", .month = 10 },
    .{ .name = "pazdziernika", .month = 10 }, .{ .name = "pazdziernik", .month = 10 }, .{ .name = "октября", .month = 10 },
    .{ .name = "oct", .month = 10 }, .{ .name = "okt", .month = 10 }, .{ .name = "ott", .month = 10 },
    .{ .name = "out", .month = 10 }, .{ .name = "paz", .month = 10 }, .{ .name = "окт", .month = 10 },
    .{ .name = "november", .month = 11 }, .{ .name = "novembre", .month = 11 }, .{ .name = "noviembre", .month = 11 },
    .{ .name = "novembro", .month = 11 }, .{ .name = "listopada", .month = 11 }, .{ .name = "listopad", .month = 11 },
    .{ .name = "ноября", .month = 11 }, .{ .name = "nov", .month = 11 }, .{ .name = "lis", .month = 11 },
    .{ .name = "ноя", .month = 11 },
    .{ .name = "december", .month = 12 }, .{ .name = "decembre", .month = 12 }, .{ .name = "dezember", .month = 12 },
    .{ .name = "diciembre", .month = 12 }, .{ .name = "dicembre", .month = 12 }, .{ .name = "dezembro", .month = 12 },
    .{ .name = "grudnia", .month = 12 }, .{ .name = "grudzien", .month = 12 }, .{ .name = "декабря", .month = 12 },
    .{ .name = "dec", .month = 12 }, .{ .name = "dez", .month = 12 }, .{ .name = "dic", .month = 12 },
    .{ .name = "gru", .month = 12 }, .{ .name = "дек", .month = 12 },
};

const WEEKDAYS = [_][]const u8{
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
    "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag",
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
    "lunedi", "martedi", "mercoledi", "giovedi", "venerdi", "sabato", "domenica",
    "segunda", "terca", "quarta", "quinta", "sexta",
};

fn trimUtf8Ws(s: []const u8) []const u8 {
    return trimUtf8WsEnd(trimUtf8WsStart(s));
}

fn trimUtf8WsStart(s: []const u8) []const u8 {
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == '\x0b' or b == '\x0c') {
            i += 1;
        } else if (b == 0xc2 and i + 1 < s.len and s[i + 1] == 0xa0) {
            i += 2;
        } else if (b == 0xe2 and i + 2 < s.len and s[i + 1] == 0x80 and s[i + 2] == 0xaf) {
            i += 3;
        } else break;
    }
    return s[i..];
}

fn trimUtf8WsEnd(s: []const u8) []const u8 {
    var end = s.len;
    while (end > 0) {
        const b = s[end - 1];
        if (b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == '\x0b' or b == '\x0c') {
            end -= 1;
        } else if (end >= 2 and s[end - 2] == 0xc2 and b == 0xa0) {
            end -= 2;
        } else if (end >= 3 and s[end - 3] == 0xe2 and s[end - 2] == 0x80 and b == 0xaf) {
            end -= 3;
        } else break;
    }
    return s[0..end];
}

fn skipUtf8Ws(s: []const u8, pos: usize) usize {
    var p = pos;
    while (p < s.len) {
        const d = utf8DecodeOne(s, p);
        if (!isWsCp(d.cp)) break;
        p += d.len;
    }
    return p;
}

fn utf8DecodeOne(s: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const l = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + l > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(s[pos .. pos + l]) catch return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = l };
}

fn utf8PrevCp(s: []const u8, pos: usize) ?u21 {
    if (pos == 0) return null;
    var i = pos - 1;
    while (i > 0 and (s[i] & 0xc0) == 0x80) i -= 1;
    return utf8DecodeOne(s, i).cp;
}

fn isPyWordCp(cp: u21) bool {
    if (cp < 128) {
        const c: u8 = @intCast(cp);
        return std.ascii.isAlphanumeric(c) or c == '_';
    }
    return cp >= 0x00c0 and cp != 0x00d7 and cp != 0x00f7 and
        !(cp >= 0x2000 and cp <= 0x206f) and
        !(cp >= 0x20a0 and cp <= 0x20cf) and
        !(cp >= 0x2190 and cp <= 0x2bff) and
        !(cp >= 0x3000 and cp <= 0x303f) and
        !(cp >= 0xff00 and cp <= 0xff0f);
}

fn isWsCp(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0b or cp == 0x0c or cp == 0x00a0 or cp == 0x202f;
}

fn cpLower(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x00c0 and cp <= 0x00d6) return cp + 32;
    if (cp >= 0x00d8 and cp <= 0x00de) return cp + 32;
    if (cp == 0x0130) return 'i'; // İ -> i
    if (cp >= 0x0100 and cp <= 0x012e and (cp & 1) == 0) return cp + 1;
    if (cp >= 0x0132 and cp <= 0x0136 and (cp & 1) == 0) return cp + 1;
    if (cp >= 0x0139 and cp <= 0x0147 and (cp & 1) == 1) return cp + 1;
    if (cp >= 0x014a and cp <= 0x0176 and (cp & 1) == 0) return cp + 1;
    if (cp == 0x0178) return 0x00ff; // Ÿ -> ÿ
    if (cp >= 0x0179 and cp <= 0x017d and (cp & 1) == 1) return cp + 1;
    if (cp >= 0x0410 and cp <= 0x042f) return cp + 32; // Cyrillic А-Я -> а-я
    if (cp == 0x0401) return 0x0451; // Ё -> ё
    return cp;
}

fn cpFoldBase(cp: u21) ?u21 {
    const l = cpLower(cp);
    // Drop combining diacritical marks.
    if (l >= 0x0300 and l <= 0x036f) return null;
    return switch (l) {
        0x00aa => 'a', // ª NFKD -> a
        0x00ba => 'o', // º NFKD -> o
        0x00e0...0x00e5, 0x0101, 0x0103, 0x0105 => 'a',
        0x00e7, 0x0107, 0x0109, 0x010b, 0x010d => 'c',
        0x010f, 0x0111 => 'd',
        0x00e8...0x00eb, 0x0113, 0x0115, 0x0117, 0x0119, 0x011b => 'e',
        0x011d, 0x011f, 0x0121, 0x0123 => 'g',
        0x0125, 0x0127 => 'h',
        0x00ec...0x00ef, 0x0129, 0x012b, 0x012d, 0x012f, 0x0131 => 'i',
        0x0135 => 'j',
        0x0137 => 'k',
        0x013a, 0x013c, 0x013e, 0x0140, 0x0142 => 'l',
        0x00f1, 0x0144, 0x0146, 0x0148 => 'n',
        0x00f2...0x00f6, 0x00f8, 0x014d, 0x014f, 0x0151 => 'o',
        0x0155, 0x0157, 0x0159 => 'r',
        0x015b, 0x015d, 0x015f, 0x0161 => 's',
        0x0163, 0x0165, 0x0167 => 't',
        0x00f9...0x00fc, 0x0169, 0x016b, 0x016d, 0x016f, 0x0171, 0x0173 => 'u',
        0x0175 => 'w',
        0x00fd, 0x00ff, 0x0177 => 'y',
        0x017a, 0x017c, 0x017e => 'z',
        else => l,
    };
}

fn foldText(a: Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const d = utf8DecodeOne(text, i);
        i += d.len;
        if (cpFoldBase(d.cp)) |b| {
            var ubuf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(b, &ubuf) catch continue;
            try out.appendSlice(a, ubuf[0..n]);
        }
    }
    return out.toOwnedSlice(a);
}

fn lowerText(a: Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const d = utf8DecodeOne(text, i);
        i += d.len;
        const l = cpLower(d.cp);
        var ubuf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(l, &ubuf) catch continue;
        try out.appendSlice(a, ubuf[0..n]);
    }
    return out.toOwnedSlice(a);
}

fn matchCaseInsensitivePrefix(hay: []const u8, pos: usize, needle: []const u8) ?usize {
    var hi = pos;
    var ni: usize = 0;
    while (ni < needle.len) {
        if (hi >= hay.len) return null;
        const dh = utf8DecodeOne(hay, hi);
        const dn = utf8DecodeOne(needle, ni);
        if (cpLower(dh.cp) != cpLower(dn.cp)) return null;
        hi += dh.len;
        ni += dn.len;
    }
    return hi;
}

fn matchCurrencyAt(text: []const u8, pos: usize) ?struct { spec: CurrencySpec, end: usize } {
    for (CURRENCIES) |spec| {
        if (spec.alpha_start) {
            if (utf8PrevCp(text, pos)) |prev| {
                if (isPyWordCp(prev)) continue;
            }
        }
        const end = matchCaseInsensitivePrefix(text, pos, spec.name) orelse continue;
        if (spec.alpha_start and end < text.len) {
            const next_b = text[end];
            if (std.ascii.isAlphabetic(next_b)) continue;
        }
        return .{ .spec = spec, .end = end };
    }
    return null;
}

fn isFullCurrency(s: []const u8) bool {
    const t = trimUtf8Ws(s);
    if (t.len == 0) return false;
    const m = matchCurrencyAt(t, 0) orelse return false;
    return m.end == t.len;
}

fn hasCurrency(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        if (matchCurrencyAt(text, i) != null) return true;
        i += utf8DecodeOne(text, i).len;
    }
    return false;
}

pub fn writtenUnit(text: []const u8) ?[]const u8 {
    const trimmed = trimUtf8WsEnd(text);
    if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '%') return "%";
    var found: ?[]const u8 = null;
    var i: usize = 0;
    while (i < trimmed.len) {
        if (matchCurrencyAt(trimmed, i)) |m| {
            if (found != null) return null;
            found = m.spec.name;
            i = m.end;
            continue;
        }
        i += utf8DecodeOne(trimmed, i).len;
    }
    return found;
}

const MarkSet = struct {
    dot: bool = false,
    comma: bool = false,
    empty: bool = false,

    fn addMark(self: *MarkSet, mark: []const u8) void {
        if (mark.len == 0) self.empty = true else if (mark[0] == '.') self.dot = true else if (mark[0] == ',') self.comma = true;
    }

    fn any(self: MarkSet) bool {
        return self.dot or self.comma or self.empty;
    }

    fn single(self: MarkSet) ?[]const u8 {
        const c = @as(u8, @intFromBool(self.dot)) + @intFromBool(self.comma) + @intFromBool(self.empty);
        if (c != 1) return null;
        if (self.dot) return ".";
        if (self.comma) return ",";
        return "";
    }
};

fn currencyMarks(text: []const u8) MarkSet {
    var ms: MarkSet = .{};
    var i: usize = 0;
    while (i < text.len) {
        if (matchCurrencyAt(text, i)) |m| {
            if (m.spec.mark) |mk| ms.addMark(mk);
            i = m.end;
            continue;
        }
        i += utf8DecodeOne(text, i).len;
    }
    return ms;
}

fn isSepAt(s: []const u8, pos: usize) ?struct { sep: u21, len: usize } {
    if (pos >= s.len) return null;
    const b = s[pos];
    if (b == ',' or b == '.' or b == ' ' or b == '\'') return .{ .sep = b, .len = 1 };
    if (b == 0xc2 and pos + 1 < s.len and s[pos + 1] == 0xa0) return .{ .sep = 0x00a0, .len = 2 };
    if (b == 0xe2 and pos + 2 < s.len and s[pos + 1] == 0x80 and s[pos + 2] == 0xaf) return .{ .sep = 0x202f, .len = 3 };
    if (b == 0xe2 and pos + 2 < s.len and s[pos + 1] == 0x80 and s[pos + 2] == 0x99) return .{ .sep = 0x2019, .len = 3 };
    return null;
}

fn isNumBoundary(s: []const u8, pos: usize) bool {
    if (pos >= s.len) return true;
    const b = s[pos];
    return !std.ascii.isDigit(b) and b != '.' and b != ',';
}

fn stripXmlDecl(a: Allocator, text: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        if (i + 1 < text.len and text[i] == '<' and text[i + 1] == '?') {
            if (std.mem.indexOfScalarPos(u8, text, i + 2, '>')) |gt| {
                if (gt > i + 2 and text[gt - 1] == '?') {
                    i = gt + 1;
                    continue;
                }
            }
        }
        try out.append(a, text[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

fn countDigits(s: []const u8, pos: usize) usize {
    var i = pos;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    return i - pos;
}

fn decimalMark(a: Allocator, written: []const u8, context: []const u8) !?[]const u8 {
    const wm = currencyMarks(written);
    if (wm.any()) return wm.single();

    const ctx = try stripXmlDecl(a, context);
    var nm: MarkSet = .{};
    var i: usize = 0;
    while (i < ctx.len) : (i += 1) {
        if (!std.ascii.isDigit(ctx[i])) continue;
        if (i > 0 and !isNumBoundary(ctx, i - 1)) continue;

        // _GROUPED: (?<![\d.,])\d{1,3}(?:([,. \u00a0\u202f'’])\d{3})+(?!\1)([.,])\d+(?![\d.,])
        const lead = countDigits(ctx, i);
        if (lead >= 1 and lead <= 3) {
            if (isSepAt(ctx, i + lead)) |first_sep| {
                var p = i + lead;
                var groups: usize = 0;
                while (isSepAt(ctx, p)) |sp| {
                    if (sp.sep != first_sep.sep) break;
                    const q = p + sp.len;
                    if (countDigits(ctx, q) < 3) break;
                    if (q + 3 < ctx.len and std.ascii.isDigit(ctx[q + 3])) break;
                    groups += 1;
                    p = q + 3;
                }
                if (groups >= 1 and p < ctx.len and (ctx[p] == '.' or ctx[p] == ',')) {
                    const dec = ctx[p];
                    if (@as(u21, dec) != first_sep.sep) {
                        const frac = countDigits(ctx, p + 1);
                        if (frac >= 1 and isNumBoundary(ctx, p + 1 + frac)) {
                            nm.addMark(if (dec == '.') "." else ",");
                        }
                    }
                }
                // _REPEATED: (?<![\d.,])\d{1,3}(?:([.,])\d{3}){2,}(?![\d.,])
                if (groups >= 2 and (first_sep.sep == '.' or first_sep.sep == ',') and isNumBoundary(ctx, p)) {
                    nm.addMark(if (first_sep.sep == '.') "," else ".");
                }
            }
        }
        // _SHORT: (?<![\d.,])\d+([.,])\d{1,2}(?![\d.,])
        if (lead >= 1) {
            const p = i + lead;
            if (p < ctx.len and (ctx[p] == '.' or ctx[p] == ',')) {
                const frac = countDigits(ctx, p + 1);
                if (frac >= 1 and frac <= 2 and isNumBoundary(ctx, p + 1 + frac)) {
                    nm.addMark(if (ctx[p] == '.') "." else ",");
                }
            }
        }
    }
    if (nm.any()) return nm.single();

    const cm = currencyMarks(ctx);
    if (cm.any()) return cm.single();

    const lc = try lowerText(a, ctx);
    var lm: MarkSet = .{};
    const keys = [_][]const u8{ "language", "locale", "lang" };
    const langs = [_][]const u8{ "en", "fr", "de", "es", "it", "pt", "nl", "pl", "ru", "sv", "ja", "zh", "ko" };
    var k: usize = 0;
    while (k < lc.len) : (k += 1) {
        if (k > 0) {
            if (utf8PrevCp(lc, k)) |prev| {
                if (isPyWordCp(prev)) continue;
            }
        }
        for (keys) |kw| {
            if (!std.mem.startsWith(u8, lc[k..], kw)) continue;
            var p = k + kw.len;
            if (p < lc.len and (lc[p] == '"' or lc[p] == '\'')) p += 1;
            p = skipUtf8Ws(lc, p);
            if (p >= lc.len or (lc[p] != '=' and lc[p] != ':')) continue;
            p += 1;
            p = skipUtf8Ws(lc, p);
            if (p < lc.len and (lc[p] == '"' or lc[p] == '\'')) p += 1;
            for (langs) |lg| {
                if (!std.mem.startsWith(u8, lc[p..], lg)) continue;
                var q = p + lg.len;
                if (q + 3 <= lc.len and (lc[q] == '-' or lc[q] == '_') and
                    std.ascii.isLower(lc[q + 1]) and std.ascii.isLower(lc[q + 2]))
                {
                    q += 3;
                }
                if (q < lc.len and isPyWordCp(utf8DecodeOne(lc, q).cp)) continue;
                if (std.mem.eql(u8, lg, "en") or std.mem.eql(u8, lg, "ja") or
                    std.mem.eql(u8, lg, "zh") or std.mem.eql(u8, lg, "ko"))
                {
                    lm.addMark(".");
                } else {
                    lm.addMark(",");
                }
                break;
            }
        }
    }
    if (lm.any()) return lm.single();
    return null;
}

fn hasWordCI(text: []const u8, words: []const []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const prev_word = if (utf8PrevCp(text, i)) |prev| isPyWordCp(prev) else false;
        if (!prev_word) {
            for (words) |w| {
                if (matchCaseInsensitivePrefix(text, i, w)) |end| {
                    const next_word = if (end < text.len) isPyWordCp(utf8DecodeOne(text, end).cp) else false;
                    if (!next_word) return true;
                }
            }
        }
        i += utf8DecodeOne(text, i).len;
    }
    return false;
}

fn hasIndianMarker(text: []const u8) bool {
    if (std.mem.indexOf(u8, text, "₹") != null) return true;
    var i: usize = 0;
    while (i < text.len) {
        const prev_word = if (utf8PrevCp(text, i)) |prev| isPyWordCp(prev) else false;
        if (!prev_word) {
            const bwords = [_][]const u8{ "inr", "rs" };
            for (bwords) |w| {
                if (matchCaseInsensitivePrefix(text, i, w)) |end| {
                    const next_word = if (end < text.len) isPyWordCp(utf8DecodeOne(text, end).cp) else false;
                    if (!next_word) return true;
                }
            }
        }
        if (matchCaseInsensitivePrefix(text, i, "lakh") != null or
            matchCaseInsensitivePrefix(text, i, "crore") != null)
        {
            return true;
        }
        i += utf8DecodeOne(text, i).len;
    }
    return false;
}

fn isValidGroupedInt(s: []const u8, sep_match: u21) bool {
    var p: usize = 0;
    const lead = countDigits(s, p);
    if (lead < 1 or lead > 3) return false;
    p += lead;
    var groups: usize = 0;
    while (p < s.len) {
        const sp = isSepAt(s, p) orelse return false;
        if (sp.sep != sep_match) return false;
        p += sp.len;
        if (countDigits(s, p) != 3) return false;
        p += 3;
        groups += 1;
    }
    return groups >= 1;
}

fn isValidSpaceApostrophe(s: []const u8) bool {
    // ^(\d{1,3}(?:[ '’]\d{3})+)([.,]\d+)?$
    var p: usize = 0;
    const lead = countDigits(s, p);
    if (lead < 1 or lead > 3) return false;
    p += lead;
    var groups: usize = 0;
    while (p < s.len) {
        const sp = isSepAt(s, p) orelse break;
        if (sp.sep != ' ' and sp.sep != '\'' and sp.sep != 0x2019) break;
        p += sp.len;
        if (countDigits(s, p) != 3) return false;
        p += 3;
        groups += 1;
    }
    if (groups < 1) return false;
    if (p == s.len) return true;
    if (s[p] != '.' and s[p] != ',') return false;
    const frac = countDigits(s, p + 1);
    return frac >= 1 and p + 1 + frac == s.len;
}

fn isValidIndianLakh(s: []const u8) bool {
    // ^\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$
    var p: usize = 0;
    const lead = countDigits(s, p);
    if (lead < 1 or lead > 2) return false;
    p += lead;
    var twos: usize = 0;
    while (p < s.len and s[p] == ',') {
        const d = countDigits(s, p + 1);
        if (d == 2) {
            twos += 1;
            p += 3;
        } else if (d == 3 and twos >= 1) {
            p += 4;
            if (p == s.len) return true;
            if (s[p] != '.') return false;
            const frac = countDigits(s, p + 1);
            return frac >= 1 and p + 1 + frac == s.len;
        } else return false;
    }
    return false;
}

fn parseDigits(a: Allocator, text: []const u8, written: []const u8, context: []const u8) !?[]const u8 {
    if (text.len == 0 or !std.ascii.isDigit(text[0])) return null;
    // Validate allowed charset: [\d., '’]*
    var has_sp_ap = false;
    var has_dot = false;
    var has_comma = false;
    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (std.ascii.isDigit(b)) {
            i += 1;
        } else if (b == '.') {
            has_dot = true;
            i += 1;
        } else if (b == ',') {
            has_comma = true;
            i += 1;
        } else if (b == ' ' or b == '\'') {
            has_sp_ap = true;
            i += 1;
        } else if (b == 0xe2 and i + 2 < text.len and text[i + 1] == 0x80 and text[i + 2] == 0x99) {
            has_sp_ap = true;
            i += 3;
        } else return null;
    }
    if (has_sp_ap) {
        if (!isValidSpaceApostrophe(text)) return null;
        var stripped: std.ArrayList(u8) = .empty;
        var j: usize = 0;
        while (j < text.len) {
            if (text[j] == ' ' or text[j] == '\'') {
                j += 1;
            } else if (text[j] == 0xe2 and j + 2 < text.len and text[j + 1] == 0x80 and text[j + 2] == 0x99) {
                j += 3;
            } else {
                try stripped.append(a, text[j]);
                j += 1;
            }
        }
        return parseDigits(a, stripped.items, written, context);
    }
    const combined = try std.fmt.allocPrint(a, "{s}\n{s}", .{ written, context });
    if (isValidIndianLakh(text) and hasIndianMarker(combined)) {
        var stripped: std.ArrayList(u8) = .empty;
        for (text) |c| {
            if (c != ',') try stripped.append(a, c);
        }
        return try stripped.toOwnedSlice(a);
    }
    if (has_dot and has_comma) {
        const last_dot = std.mem.lastIndexOfScalar(u8, text, '.').?;
        const last_comma = std.mem.lastIndexOfScalar(u8, text, ',').?;
        const point: u8 = if (last_dot > last_comma) '.' else ',';
        const group: u8 = if (point == '.') ',' else '.';
        const p_idx = @max(last_dot, last_comma);
        if (!isValidGroupedInt(text[0..p_idx], group)) return null;
        const frac = countDigits(text, p_idx + 1);
        if (frac == 0 or p_idx + 1 + frac != text.len) return null;
        var out: std.ArrayList(u8) = .empty;
        for (text[0..p_idx]) |c| {
            if (c != group) try out.append(a, c);
        }
        try out.append(a, '.');
        try out.appendSlice(a, text[p_idx + 1 ..]);
        return try out.toOwnedSlice(a);
    }
    if (!has_dot and !has_comma) return text;
    const mark: u8 = if (has_dot) '.' else ',';
    const mark_s: []const u8 = if (has_dot) "." else ",";
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, mark);
    while (it.next()) |part| {
        if (part.len == 0) return null;
        try parts.append(a, part);
    }
    const point = try decimalMark(a, written, context);
    if (parts.items.len > 2 or (point != null and !std.mem.eql(u8, point.?, mark_s))) {
        if (parts.items[0].len < 1 or parts.items[0].len > 3) return null;
        for (parts.items[1..]) |p| {
            if (p.len != 3) return null;
        }
        var out: std.ArrayList(u8) = .empty;
        for (parts.items) |p| try out.appendSlice(a, p);
        return try out.toOwnedSlice(a);
    }
    if (point == null and parts.items.len == 2 and parts.items[1].len == 3 and parts.items[0].len <= 3) {
        return null;
    }
    return try std.fmt.allocPrint(a, "{s}.{s}", .{ parts.items[0], parts.items[1] });
}

fn replaceUtf8Literal(a: Allocator, text: []const u8, from: []const u8, to: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], from)) {
            try out.appendSlice(a, to);
            i += from.len;
        } else {
            try out.append(a, text[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(a);
}

pub fn parseWrittenNumber(a: Allocator, text: []const u8, context: []const u8, unit: ?[]const u8) ?f64 {
    const eff_ctx = blk: {
        if (unit) |u| {
            if (isFullCurrency(u)) {
                break :blk std.fmt.allocPrint(a, "{s}\n{s}", .{ context, u }) catch return null;
            }
        }
        break :blk context;
    };
    const written = text;
    var s = trimUtf8Ws(text);
    s = replaceUtf8Literal(a, s, "\u{2212}", "-") catch return null;
    s = replaceUtf8Literal(a, s, "\u{00a0}", " ") catch return null;
    s = replaceUtf8Literal(a, s, "\u{202f}", " ") catch return null;
    if (std.mem.endsWith(u8, s, "%")) s = s[0 .. s.len - 1];
    s = trimUtf8WsEnd(s);

    const negative = s.len >= 2 and s[0] == '(' and s[s.len - 1] == ')';
    if (negative) s = trimUtf8Ws(s[1 .. s.len - 1]);

    var sign: ?u8 = null;
    var got_currency = false;
    for (0..2) |_| {
        if (!got_currency) {
            // Prefix currency first, else suffix currency (matching parsing.py:111).
            if (matchCurrencyAt(s, 0)) |m| {
                got_currency = true;
                s = trimUtf8WsStart(s[m.end..]);
            } else {
                var i: usize = 0;
                while (i < s.len) {
                    if (matchCurrencyAt(s, i)) |m| {
                        if (m.end == s.len) {
                            got_currency = true;
                            s = trimUtf8WsEnd(s[0..i]);
                            break;
                        }
                    }
                    i += utf8DecodeOne(s, i).len;
                }
            }
        }
        if (sign == null and s.len > 0 and (s[0] == '-' or s[0] == '+')) {
            sign = s[0];
            s = trimUtf8WsStart(s[1..]);
        }
    }
    if (negative and sign != null) return null;

    var scale: f64 = 1.0;
    const s_no_dot = if (s.len > 0 and s[s.len - 1] == '.') s[0 .. s.len - 1] else s;
    var matched_scale = false;
    for (SCALES) |sc| {
        if (s_no_dot.len < sc.word.len) continue;
        const start = s_no_dot.len - sc.word.len;
        // Require start on a UTF-8 codepoint boundary.
        if ((s_no_dot[start] & 0xc0) == 0x80) continue;
        const end = matchCaseInsensitivePrefix(s_no_dot, start, sc.word) orelse continue;
        if (end != s_no_dot.len) continue;
        // German noun "Billion" (10^12) is rejected verbatim.
        if (std.mem.eql(u8, s_no_dot[start..end], "Billion")) return null;
        scale = sc.mult;
        s = trimUtf8WsEnd(s_no_dot[0..start]);
        matched_scale = true;
        break;
    }
    if (!matched_scale) {
        const sfx_candidates = [_]struct { sfx: []const u8, mult: f64 }{
            .{ .sfx = "bn", .mult = 1e9 },
            .{ .sfx = "k", .mult = 1e3 },
            .{ .sfx = "m", .mult = 1e6 },
            .{ .sfx = "b", .mult = 1e9 },
        };
        for (sfx_candidates) |cand| {
            if (s.len <= cand.sfx.len) continue;
            const start = s.len - cand.sfx.len;
            if (!std.ascii.isDigit(s[start - 1])) continue;
            if (!std.ascii.eqlIgnoreCase(s[start..], cand.sfx)) continue;
            const combined = std.fmt.allocPrint(a, "{s}\n{s}", .{ written, eff_ctx }) catch return null;
            if (!hasCurrency(combined) and !hasWordCI(eff_ctx, &COUNTED_WORDS)) return null;
            scale = cand.mult;
            s = s[0..start];
            break;
        }
    }

    const digits = (parseDigits(a, s, written, eff_ctx) catch return null) orelse return null;
    if (scale == 0.0) return null;
    const prefix: []const u8 = if (negative) "-" else if (sign) |sg| (if (sg == '-') "-" else "") else "";
    const signed = std.fmt.allocPrint(a, "{s}{s}", .{ prefix, digits }) catch return null;
    const raw_v = std.fmt.parseFloat(f64, signed) catch return null;
    const out = raw_v * scale;
    if (!std.math.isFinite(out)) return null;
    return if (out == 0.0) 0.0 else out;
}

fn isLeapYear(y: i32) bool {
    return (@rem(y, 4) == 0 and @rem(y, 100) != 0) or (@rem(y, 400) == 0);
}

fn daysInMonth(y: i32, m: u32) u32 {
    return switch (m) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        2 => if (isLeapYear(y)) 29 else 28,
        else => 0,
    };
}

fn validDate(y: i32, m: u32, d: u32) bool {
    if (y < 1 or y > 9999 or m < 1 or m > 12 or d < 1) return false;
    return d <= daysInMonth(y, m);
}

fn fmtIsoDate(a: Allocator, y: i32, m: u32, d: u32) ![]const u8 {
    return std.fmt.allocPrint(a, "{d:0>4}-{d:0>2}-{d:0>2}", .{ @as(u32, @intCast(y)), m, d });
}

fn monthLookup(name: []const u8) ?u8 {
    for (MONTHS) |e| {
        if (std.mem.eql(u8, e.name, name)) return e.month;
    }
    return null;
}

fn isWeekday(word: []const u8) bool {
    const stem = if (std.mem.endsWith(u8, word, "-feira")) word[0 .. word.len - 6] else word;
    for (WEEKDAYS) |w| {
        if (std.mem.eql(u8, w, stem)) return true;
    }
    return false;
}

const NumericDateMatch = struct {
    start: usize,
    end: usize,
    p1: []const u8,
    p2: []const u8,
    p3: []const u8,
};

fn matchNumericDateAt(text: []const u8, pos: usize) ?NumericDateMatch {
    if (pos > 0 and std.ascii.isDigit(text[pos - 1])) return null;
    const l1 = countDigits(text, pos);
    if (l1 < 1 or l1 > 4) return null;
    var p = pos + l1;
    if (p >= text.len) return null;
    const sep = text[p];
    if (sep != '/' and sep != '.' and sep != '-') return null;
    p += 1;
    const l2 = countDigits(text, p);
    if (l2 < 1 or l2 > 2) return null;
    const p2 = text[p .. p + l2];
    p += l2;
    if (p >= text.len or text[p] != sep) return null;
    p += 1;
    const l3 = countDigits(text, p);
    if (l3 < 2 or l3 > 4) return null;
    if (p + l3 < text.len and std.ascii.isDigit(text[p + l3])) return null;
    return .{
        .start = pos,
        .end = p + l3,
        .p1 = text[pos .. pos + l1],
        .p2 = p2,
        .p3 = text[p .. p + l3],
    };
}

fn matchWordListAt(s: []const u8, pos: usize, list: []const []const u8) ?usize {
    for (list) |w| {
        if (std.mem.startsWith(u8, s[pos..], w)) return pos + w.len;
    }
    return null;
}

fn hasDateFormatToken(folded: []const u8, order_dmy: bool) bool {
    const day_pats = [_][]const u8{ "giorno", "jour", "tag", "day", "dia", "dd", "jj", "tt", "gg", "d", "j", "t", "g" };
    const mon_pats = [_][]const u8{ "month", "monat", "mois", "mese", "mes", "mm", "m" };
    const yr_pats = [_][]const u8{ "annee", "year", "jahr", "anno", "yyyy", "aaaa", "jjjj", "ano", "yy", "aa", "jj" };
    const first_list: []const []const u8 = if (order_dmy) &day_pats else &mon_pats;
    const second_list: []const []const u8 = if (order_dmy) &mon_pats else &day_pats;

    var i: usize = 0;
    while (i < folded.len) {
        const prev_word = if (utf8PrevCp(folded, i)) |prev| isPyWordCp(prev) else false;
        if (!prev_word) {
            for (first_list) |p1| {
                if (!std.mem.startsWith(u8, folded[i..], p1)) continue;
                var p = i + p1.len;
                p = skipUtf8Ws(folded, p);
                if (p >= folded.len or (folded[p] != '/' and folded[p] != '.' and folded[p] != '-')) continue;
                p += 1;
                p = skipUtf8Ws(folded, p);
                const p2_end = matchWordListAt(folded, p, second_list) orelse continue;
                p = p2_end;
                p = skipUtf8Ws(folded, p);
                if (p >= folded.len or (folded[p] != '/' and folded[p] != '.' and folded[p] != '-')) continue;
                p += 1;
                p = skipUtf8Ws(folded, p);
                const p3_end = matchWordListAt(folded, p, &yr_pats) orelse continue;
                if (p3_end < folded.len and isPyWordCp(utf8DecodeOne(folded, p3_end).cp)) continue;
                return true;
            }
        }
        i += utf8DecodeOne(folded, i).len;
    }
    return false;
}

const DateOrder = enum { dmy, mdy };

fn dateOrder(context: []const u8, folded: []const u8) ?DateOrder {
    const has_dmy = hasDateFormatToken(folded, true);
    const has_mdy = hasDateFormatToken(folded, false);
    if (has_dmy or has_mdy) {
        if (has_dmy and has_mdy) return null;
        return if (has_dmy) .dmy else .mdy;
    }
    // Locale keywords.
    const keys = [_][]const u8{ "language", "sprache", "langue", "idioma", "lingua", "locale", "lang" };
    const locales = [_]struct { name: []const u8, ord: DateOrder }{
        .{ .name = "en-us", .ord = .mdy }, .{ .name = "en_us", .ord = .mdy },
        .{ .name = "en-gb", .ord = .dmy }, .{ .name = "en_gb", .ord = .dmy },
        .{ .name = "en-au", .ord = .dmy }, .{ .name = "en_au", .ord = .dmy },
        .{ .name = "en-ca", .ord = .dmy }, .{ .name = "en_ca", .ord = .dmy },
        .{ .name = "fr-fr", .ord = .dmy }, .{ .name = "fr_fr", .ord = .dmy },
        .{ .name = "de-de", .ord = .dmy }, .{ .name = "de_de", .ord = .dmy },
        .{ .name = "es-es", .ord = .dmy }, .{ .name = "es_es", .ord = .dmy },
        .{ .name = "it-it", .ord = .dmy }, .{ .name = "it_it", .ord = .dmy },
        .{ .name = "en", .ord = .mdy }, .{ .name = "fr", .ord = .dmy },
        .{ .name = "de", .ord = .dmy }, .{ .name = "es", .ord = .dmy },
        .{ .name = "it", .ord = .dmy },
    };
    var saw_dmy = false;
    var saw_mdy = false;
    var i: usize = 0;
    while (i < folded.len) {
        const prev_word = if (utf8PrevCp(folded, i)) |prev| isPyWordCp(prev) else false;
        if (!prev_word) {
            for (keys) |kw| {
                if (!std.mem.startsWith(u8, folded[i..], kw)) continue;
                var p = i + kw.len;
                if (p < folded.len and (folded[p] == '"' or folded[p] == '\'')) p += 1;
                p = skipUtf8Ws(folded, p);
                if (p >= folded.len or (folded[p] != '=' and folded[p] != ':')) continue;
                p += 1;
                p = skipUtf8Ws(folded, p);
                if (p < folded.len and (folded[p] == '"' or folded[p] == '\'')) p += 1;
                for (locales) |loc| {
                    if (!std.mem.startsWith(u8, folded[p..], loc.name)) continue;
                    const q = p + loc.name.len;
                    if (q < folded.len and isPyWordCp(utf8DecodeOne(folded, q).cp)) continue;
                    if (loc.ord == .dmy) saw_dmy = true else saw_mdy = true;
                    break;
                }
            }
        }
        i += utf8DecodeOne(folded, i).len;
    }
    if (saw_dmy or saw_mdy) {
        if (saw_dmy and saw_mdy) return null;
        return if (saw_dmy) .dmy else .mdy;
    }
    // Unambiguous numeric dates in context.
    saw_dmy = false;
    saw_mdy = false;
    i = 0;
    while (i < context.len) : (i += 1) {
        const m = matchNumericDateAt(context, i) orelse continue;
        if (m.p3.len == 4) {
            const av = std.fmt.parseInt(u32, m.p1, 10) catch continue;
            const bv = std.fmt.parseInt(u32, m.p2, 10) catch continue;
            const yv = std.fmt.parseInt(i32, m.p3, 10) catch continue;
            if (av >= 1 and av <= 31 and bv >= 1 and bv <= 31) {
                if ((av > 12) != (bv > 12)) {
                    if (validDate(yv, bv, av)) saw_dmy = true;
                    if (validDate(yv, av, bv)) saw_mdy = true;
                }
            }
        }
        i = m.end - 1;
    }
    if (saw_dmy and !saw_mdy) return .dmy;
    if (saw_mdy and !saw_dmy) return .mdy;
    return null;
}

const DateResult = struct { iso: ?[]const u8, ambiguous: bool };

fn parseCjkDate(a: Allocator, text: []const u8) !?[]const u8 {
    if (text.len < 4) return null;
    if (countDigits(text, 0) != 4) return null;
    const y = std.fmt.parseInt(i32, text[0..4], 10) catch return null;
    var p: usize = 4;
    while (p < text.len and isWsCp(utf8DecodeOne(text, p).cp)) p += utf8DecodeOne(text, p).len;
    if (!(std.mem.startsWith(u8, text[p..], "年") or std.mem.startsWith(u8, text[p..], "년"))) return null;
    p += 3;
    while (p < text.len and isWsCp(utf8DecodeOne(text, p).cp)) p += utf8DecodeOne(text, p).len;
    const ml = countDigits(text, p);
    if (ml < 1 or ml > 2) return null;
    const mo = std.fmt.parseInt(u32, text[p .. p + ml], 10) catch return null;
    p += ml;
    while (p < text.len and isWsCp(utf8DecodeOne(text, p).cp)) p += utf8DecodeOne(text, p).len;
    if (!(std.mem.startsWith(u8, text[p..], "月") or std.mem.startsWith(u8, text[p..], "월"))) return null;
    p += 3;
    while (p < text.len and isWsCp(utf8DecodeOne(text, p).cp)) p += utf8DecodeOne(text, p).len;
    const dl = countDigits(text, p);
    if (dl < 1 or dl > 2) return null;
    const d = std.fmt.parseInt(u32, text[p .. p + dl], 10) catch return null;
    p += dl;
    while (p < text.len and isWsCp(utf8DecodeOne(text, p).cp)) p += utf8DecodeOne(text, p).len;
    if (!(std.mem.startsWith(u8, text[p..], "日") or std.mem.startsWith(u8, text[p..], "일"))) return null;
    p += 3;
    if (p != text.len) return null;
    if (!validDate(y, mo, d)) return null;
    return try fmtIsoDate(a, y, mo, d);
}

fn parseWordDateFolded(a: Allocator, folded: []const u8) !?[]const u8 {
    // Strip ordinals after digits: (?<=\d)(?:st|nd|rd|th|er)\b and (?<=\d)\.?(?:o|a|°)\b
    var step1: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < folded.len) {
        if (i > 0 and std.ascii.isDigit(folded[i - 1])) {
            const ords1 = [_][]const u8{ "st", "nd", "rd", "th", "er" };
            var skipped = false;
            for (ords1) |o| {
                if (std.mem.startsWith(u8, folded[i..], o)) {
                    const e = i + o.len;
                    if (e == folded.len or !isPyWordCp(utf8DecodeOne(folded, e).cp)) {
                        i = e;
                        skipped = true;
                        break;
                    }
                }
            }
            if (skipped) continue;
            var q = i;
            if (folded[q] == '.') q += 1;
            const ords2 = [_][]const u8{ "°", "o", "a" };
            for (ords2) |o| {
                if (std.mem.startsWith(u8, folded[q..], o)) {
                    const e = q + o.len;
                    const boundary_ok = if (std.mem.eql(u8, o, "°"))
                        (e < folded.len and isPyWordCp(utf8DecodeOne(folded, e).cp))
                    else
                        (e == folded.len or !isPyWordCp(utf8DecodeOne(folded, e).cp));
                    if (boundary_ok) {
                        i = e;
                        skipped = true;
                        break;
                    }
                }
            }
            if (skipped) continue;
        }
        try step1.append(a, folded[i]);
        i += 1;
    }
    // Replace connectors \b(?:de|of|the|le|el|il|den)\b and [,.] with spaces.
    const conns = [_][]const u8{ "the", "den", "de", "of", "le", "el", "il" };
    var step2: std.ArrayList(u8) = .empty;
    i = 0;
    while (i < step1.items.len) {
        const s = step1.items;
        if (s[i] == ',' or s[i] == '.') {
            try step2.append(a, ' ');
            i += 1;
            continue;
        }
        const prev_word = if (utf8PrevCp(s, i)) |prev| isPyWordCp(prev) else false;
        var matched_conn = false;
        if (!prev_word) {
            for (conns) |c| {
                if (std.mem.startsWith(u8, s[i..], c)) {
                    const e = i + c.len;
                    if (e == s.len or !isPyWordCp(utf8DecodeOne(s, e).cp)) {
                        try step2.append(a, ' ');
                        i = e;
                        matched_conn = true;
                        break;
                    }
                }
            }
        }
        if (!matched_conn) {
            try step2.append(a, s[i]);
            i += 1;
        }
    }
    // Split on whitespace.
    var toks: std.ArrayList([]const u8) = .empty;
    i = 0;
    while (i < step2.items.len) {
        const d = utf8DecodeOne(step2.items, i);
        if (isWsCp(d.cp)) {
            i += d.len;
            continue;
        }
        const start = i;
        while (i < step2.items.len) {
            const d2 = utf8DecodeOne(step2.items, i);
            if (isWsCp(d2.cp)) break;
            i += d2.len;
        }
        try toks.append(a, step2.items[start..i]);
    }
    var parts = toks.items;
    if (parts.len > 0 and isWeekday(parts[0])) parts = parts[1..];
    if (parts.len != 3) return null;
    var month: u32 = 0;
    var day_s: []const u8 = "";
    const year_s = parts[2];
    if (monthLookup(parts[0])) |m| {
        month = m;
        day_s = parts[1];
    } else if (monthLookup(parts[1])) |m| {
        month = m;
        day_s = parts[0];
    } else return null;
    if (day_s.len == 0 or year_s.len != 4) return null;
    if (countDigits(day_s, 0) != day_s.len or countDigits(year_s, 0) != 4) return null;
    const d = std.fmt.parseInt(u32, day_s, 10) catch return null;
    const y = std.fmt.parseInt(i32, year_s, 10) catch return null;
    if (!validDate(y, month, d)) return null;
    return try fmtIsoDate(a, y, month, d);
}

fn findCompleteCentury(a: Allocator, context: []const u8, folded: []const u8, ord: ?DateOrder) Allocator.Error!?i32 {
    var century: ?i32 = null;
    // Complete numeric dates (4-digit year first or last).
    var i: usize = 0;
    while (i < context.len) : (i += 1) {
        const m = matchNumericDateAt(context, i) orelse continue;
        if (m.p1.len == 4 or m.p3.len == 4) {
            const dr = try parseDateCore(a, context[m.start..m.end], context, folded, ord, true);
            if (dr.iso) |iso| {
                if (!dr.ambiguous and iso.len >= 4) {
                    const y = std.fmt.parseInt(i32, iso[0..4], 10) catch continue;
                    const c = @divFloor(y, 100) * 100;
                    if (century != null and century.? != c) return null;
                    century = c;
                }
            }
        }
        i = m.end - 1;
    }
    // Complete word dates in folded context.
    i = 0;
    while (i < folded.len) {
        const prev_word = if (utf8PrevCp(folded, i)) |prev| isPyWordCp(prev) else false;
        if (!prev_word) {
            // Form 1: \d{1,2}\w*[ .]+(?:de\s+)?<month>[ ,.]+(?:de\s+)?\d{4}
            const dl = countDigits(folded, i);
            if (dl == 1 or dl == 2) {
                var p = i + dl;
                while (p < folded.len and isPyWordCp(utf8DecodeOne(folded, p).cp)) p += utf8DecodeOne(folded, p).len;
                const sp1 = p;
                while (p < folded.len and (folded[p] == ' ' or folded[p] == '.')) p += 1;
                if (p > sp1) {
                    if (std.mem.startsWith(u8, folded[p..], "de ")) {
                        p += 3;
                        while (p < folded.len and isWsCp(utf8DecodeOne(folded, p).cp)) p += utf8DecodeOne(folded, p).len;
                    }
                    for (MONTHS) |me| {
                        if (!std.mem.startsWith(u8, folded[p..], me.name)) continue;
                        var q = p + me.name.len;
                        const sp2 = q;
                        while (q < folded.len and (folded[q] == ' ' or folded[q] == ',' or folded[q] == '.')) q += 1;
                        if (q == sp2) continue;
                        if (std.mem.startsWith(u8, folded[q..], "de ")) {
                            q += 3;
                            while (q < folded.len and isWsCp(utf8DecodeOne(folded, q).cp)) q += utf8DecodeOne(folded, q).len;
                        }
                        if (countDigits(folded, q) == 4 and (q + 4 == folded.len or !isPyWordCp(utf8DecodeOne(folded, q + 4).cp))) {
                            if (try parseWordDateFolded(a, folded[i .. q + 4])) |iso| {
                                const y = std.fmt.parseInt(i32, iso[0..4], 10) catch continue;
                                const c = @divFloor(y, 100) * 100;
                                if (century != null and century.? != c) return null;
                                century = c;
                            }
                            break;
                        }
                    }
                }
            }
            // Form 2: <month>[ .]+\d{1,2}\w*[ ,.]+\d{4}
            for (MONTHS) |me| {
                if (!std.mem.startsWith(u8, folded[i..], me.name)) continue;
                var p = i + me.name.len;
                const sp1 = p;
                while (p < folded.len and (folded[p] == ' ' or folded[p] == '.')) p += 1;
                if (p == sp1) continue;
                const dl2 = countDigits(folded, p);
                if (dl2 != 1 and dl2 != 2) continue;
                p += dl2;
                while (p < folded.len and isPyWordCp(utf8DecodeOne(folded, p).cp)) p += utf8DecodeOne(folded, p).len;
                const sp2 = p;
                while (p < folded.len and (folded[p] == ' ' or folded[p] == ',' or folded[p] == '.')) p += 1;
                if (p == sp2) continue;
                if (countDigits(folded, p) == 4 and (p + 4 == folded.len or !isPyWordCp(utf8DecodeOne(folded, p + 4).cp))) {
                    if (try parseWordDateFolded(a, folded[i .. p + 4])) |iso| {
                        const y = std.fmt.parseInt(i32, iso[0..4], 10) catch continue;
                        const c = @divFloor(y, 100) * 100;
                        if (century != null and century.? != c) return null;
                        century = c;
                    }
                    break;
                }
            }
        }
        i += utf8DecodeOne(folded, i).len;
    }
    return century;
}

fn formatValidatedClock(a: Allocator, clock: []const u8) !?[]const u8 {
    // ^(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?(Z|[+-]\d{2}:\d{2})?$
    const hl = countDigits(clock, 0);
    if (hl < 1 or hl > 2) return null;
    const hour = std.fmt.parseInt(u32, clock[0..hl], 10) catch return null;
    if (hour > 23) return null;
    var p = hl;
    if (p >= clock.len or clock[p] != ':') return null;
    p += 1;
    if (countDigits(clock, p) != 2) return null;
    const minute = std.fmt.parseInt(u32, clock[p .. p + 2], 10) catch return null;
    if (minute > 59) return null;
    p += 2;
    var sec: u32 = 0;
    var frac_buf: [6]u8 = .{ '0', '0', '0', '0', '0', '0' };
    var has_frac = false;
    if (p < clock.len and clock[p] == ':') {
        p += 1;
        if (countDigits(clock, p) != 2) return null;
        sec = std.fmt.parseInt(u32, clock[p .. p + 2], 10) catch return null;
        if (sec > 59) return null;
        p += 2;
        if (p < clock.len and clock[p] == '.') {
            p += 1;
            const fl = countDigits(clock, p);
            if (fl == 0) return null;
            const take = @min(fl, 6);
            for (0..take) |fi| frac_buf[fi] = clock[p + fi];
            has_frac = !std.mem.eql(u8, &frac_buf, "000000");
            p += fl;
        }
    }
    var tz_out: []const u8 = "";
    if (p < clock.len) {
        if (clock[p] == 'Z') {
            p += 1;
            tz_out = "+00:00";
        } else if (clock[p] == '+' or clock[p] == '-') {
            const sign = clock[p];
            if (p + 6 != clock.len or clock[p + 3] != ':') return null;
            if (countDigits(clock, p + 1) != 2 or countDigits(clock, p + 4) != 2) return null;
            const tzh = std.fmt.parseInt(u32, clock[p + 1 .. p + 3], 10) catch return null;
            const tzm = std.fmt.parseInt(u32, clock[p + 4 .. p + 6], 10) catch return null;
            if (tzh > 23 or tzm > 59) return null;
            const norm_sign: u8 = if (tzh == 0 and tzm == 0) '+' else sign;
            tz_out = try std.fmt.allocPrint(a, "{c}{d:0>2}:{d:0>2}", .{ norm_sign, tzh, tzm });
            p += 6;
        } else return null;
    }
    if (p != clock.len) return null;
    if (has_frac) {
        return try std.fmt.allocPrint(a, "{d:0>2}:{d:0>2}:{d:0>2}.{s}{s}", .{ hour, minute, sec, &frac_buf, tz_out });
    }
    return try std.fmt.allocPrint(a, "{d:0>2}:{d:0>2}:{d:0>2}{s}", .{ hour, minute, sec, tz_out });
}

fn splitTimedDate(text: []const u8) ?struct { date: []const u8, clock: []const u8 } {
    // ^(.+?)[T\s]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)$
    // Scan from the first possible separator position so `(.+?)` is lazy.
    var i: usize = 1;
    while (i < text.len) {
        const d = utf8DecodeOne(text, i);
        if (d.cp == 'T' or isWsCp(d.cp)) {
            const date_part = text[0..i];
            var p = i + d.len;
            while (p < text.len) {
                const d2 = utf8DecodeOne(text, p);
                if (d2.cp == 'T' or isWsCp(d2.cp)) {
                    p += d2.len;
                } else break;
            }
            if (p < text.len and std.ascii.isDigit(text[p])) {
                const clock = text[p..];
                const hl = countDigits(clock, 0);
                if ((hl == 1 or hl == 2) and hl < clock.len and clock[hl] == ':' and countDigits(clock, hl + 1) == 2) {
                    var q = hl + 3;
                    var ok = true;
                    if (q < clock.len and clock[q] == ':') {
                        q += 1;
                        if (countDigits(clock, q) != 2) ok = false else {
                            q += 2;
                            if (q < clock.len and clock[q] == '.') {
                                q += 1;
                                const fl = countDigits(clock, q);
                                if (fl == 0) ok = false else q += fl;
                            }
                        }
                    }
                    if (ok and q < clock.len) {
                        if (clock[q] == 'Z') {
                            q += 1;
                        } else if ((clock[q] == '+' or clock[q] == '-') and q + 6 == clock.len and
                            clock[q + 3] == ':' and countDigits(clock, q + 1) == 2 and countDigits(clock, q + 4) == 2)
                        {
                            q += 6;
                        } else ok = false;
                    }
                    if (ok and q == clock.len) return .{ .date = date_part, .clock = clock };
                }
            }
        }
        i += d.len;
    }
    return null;
}

fn parseDateCore(a: Allocator, raw: []const u8, context: []const u8, folded_ctx: []const u8, ord: ?DateOrder, in_century_scan: bool) Allocator.Error!DateResult {
    const text = trimUtf8Ws(raw);
    if (text.len == 0) return .{ .iso = null, .ambiguous = false };

    if (splitTimedDate(text)) |td| {
        const dr = try parseDateCore(a, td.date, context, folded_ctx, ord, in_century_scan);
        if (dr.iso == null) return dr;
        if (std.mem.indexOfScalar(u8, dr.iso.?, 'T') != null) return .{ .iso = null, .ambiguous = false };
        const clock = (try formatValidatedClock(a, td.clock)) orelse return .{ .iso = null, .ambiguous = false };
        return .{ .iso = try std.fmt.allocPrint(a, "{s}T{s}", .{ dr.iso.?, clock }), .ambiguous = false };
    }

    if (matchNumericDateAt(text, 0)) |m| {
        if (m.end == text.len) {
            const av = std.fmt.parseInt(u32, m.p1, 10) catch return .{ .iso = null, .ambiguous = false };
            const bv = std.fmt.parseInt(u32, m.p2, 10) catch return .{ .iso = null, .ambiguous = false };
            const cv = std.fmt.parseInt(u32, m.p3, 10) catch return .{ .iso = null, .ambiguous = false };
            var vals: [2]?[]const u8 = .{ null, null };
            var n_vals: usize = 0;
            if (m.p1.len == 4) {
                const y: i32 = @intCast(av);
                if (validDate(y, bv, cv)) {
                    vals[n_vals] = try fmtIsoDate(a, y, bv, cv);
                    n_vals += 1;
                }
            } else {
                const year: i32 = if (m.p3.len == 4)
                    @intCast(cv)
                else if (m.p3.len == 2 and !in_century_scan) blk: {
                    const cent = (try findCompleteCentury(a, context, folded_ctx, ord)) orelse return .{ .iso = null, .ambiguous = false };
                    break :blk cent + @as(i32, @intCast(cv));
                } else return .{ .iso = null, .ambiguous = false };
                if (ord == null or ord.? == .dmy) {
                    if (validDate(year, bv, av)) {
                        vals[n_vals] = try fmtIsoDate(a, year, bv, av);
                        n_vals += 1;
                    }
                }
                if (ord == null or ord.? == .mdy) {
                    if (validDate(year, av, bv)) {
                        const iso = try fmtIsoDate(a, year, av, bv);
                        if (n_vals == 0 or !std.mem.eql(u8, vals[0].?, iso)) {
                            vals[n_vals] = iso;
                            n_vals += 1;
                        }
                    }
                }
            }
            if (n_vals > 1) return .{ .iso = null, .ambiguous = true };
            return .{ .iso = if (n_vals == 1) vals[0] else null, .ambiguous = false };
        }
    }

    if (try parseCjkDate(a, text)) |iso| return .{ .iso = iso, .ambiguous = false };
    const folded = try foldText(a, text);
    if (try parseWordDateFolded(a, folded)) |iso| return .{ .iso = iso, .ambiguous = false };
    return .{ .iso = null, .ambiguous = false };
}

pub fn parseDate(a: Allocator, text: []const u8, context: []const u8) ?[]const u8 {
    const folded_ctx = foldText(a, context) catch return null;
    const ord = dateOrder(context, folded_ctx);
    const dr = parseDateCore(a, text, context, folded_ctx, ord, false) catch return null;
    return dr.iso;
}

// ---------------------------------------------------------------------------
// Prepared execution plan for one request (allows --bench without re-tokenizing)
// ---------------------------------------------------------------------------

const PreparedSlot = struct {
    q_idx: usize,
    sub_idx: usize,
    pos: u32,
    is_pointer: bool,
    readout: ?SlotReadout,
    /// Offset into chunk's flat code_opt_ids / out_code_logits.
    opt_base: usize = 0,
    /// Index into chunk's ptr_query_pos.
    ptr_idx: usize = 0,
};

const PreparedChunk = struct {
    q_start: usize,
    q_count: usize,
    packed_set: PackedSet,
    state_pos: ?StatePositions,
    slots: []PreparedSlot,
    code_slot_pos: []u32,
    code_opt_ids: []u32,
    code_opt_offsets: []u32,
    code_opt_counts: []u32,
    ptr_query_pos: []u32,
    ptr_state_len: u32,
    mask_state_len: u32,
    mask_question_ids: ?[]const i32,
    /// Total tokens in this chunk.
    len: usize,
};

pub const PreparedRequest = struct {
    cfg: D1Config,
    req: Request,
    chunks: []PreparedChunk,
    total_input_tokens: u64,
    max_seq_len: u32,
    score_readout: ScoreReadout,
    abstain_below: ?f64,
};

pub fn prepareRequest(
    a: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    cfg: D1Config,
    req: Request,
    image_counts: []const u32,
    set_size_override: ?u32,
    score_readout_override: ?ScoreReadout,
    abstain_below_override: ?f64,
) !PreparedRequest {
    var has_box = false;
    for (req.questions) |q| {
        if (q.qtype == .box or q.qtype == .boxes) has_box = true;
    }
    if (has_box and image_counts.len != 1) return error.BoxRequiresExactlyOneImage;

    const specials = try collectSpecialTokens(a, tok);
    const bos = tok.piece(cfg.bos_token_id) orelse "";
    const lead = cfg.defaultLead();
    const eg = try edgeGrid(a, tok, cfg);
    const media_markup = try buildMediaMarkup(a, image_counts);
    const prefix = try prefixText(a, specials, req.state, bos, media_markup);
    const header: []const u8 = if (req.state != null) "QUESTION:\n" else "";

    const suffixes = try a.alloc([]const u8, req.questions.len);
    const offsets = try a.alloc([]const i32, req.questions.len);
    for (req.questions, suffixes, offsets) |q, *suf, *off| {
        const lay = try suffixLayout(a, tok, specials, cfg, q, lead, eg);
        suf.* = lay.text;
        off.* = lay.offsets;
    }

    const eff_set_size: usize = if (cfg.d1_attention == .set)
        @intCast(set_size_override orelse req.set_size orelse cfg.d1_set_size)
    else
        1;
    if (eff_set_size < 1) return error.InvalidSetSize;

    var chunks: std.ArrayList(PreparedChunk) = .empty;
    var total_tokens: u64 = 0;
    var max_len: usize = 0;

    var k: usize = 0;
    while (k < req.questions.len) : (k += eff_set_size) {
        const q_end = @min(req.questions.len, k + eff_set_size);
        const q_count = q_end - k;
        const ps = try packSet(a, tok, prefix, suffixes[k..q_end], header, offsets[k..q_end]);
        total_tokens += ps.ids.len;
        if (ps.ids.len > max_len) max_len = ps.ids.len;

        var has_read = false;
        for (req.questions[k..q_end]) |q| {
            if (q.qtype == .text or q.qtype == .number_read or q.qtype == .date) has_read = true;
        }
        const state_pos: ?StatePositions = if (has_read)
            try buildStatePositions(a, tok, specials, req.state, prefix, ps.first_text, ps.first_ids)
        else
            null;

        var slots: std.ArrayList(PreparedSlot) = .empty;
        var code_slot_pos: std.ArrayList(u32) = .empty;
        var code_opt_ids: std.ArrayList(u32) = .empty;
        var code_opt_offsets: std.ArrayList(u32) = .empty;
        var code_opt_counts: std.ArrayList(u32) = .empty;
        var ptr_query_pos: std.ArrayList(u32) = .empty;

        for (0..q_count) |local_i| {
            const q_idx = k + local_i;
            const q = req.questions[q_idx];
            const pos_list = ps.slot_positions[local_i];
            switch (q.qtype) {
                .text, .number_read, .date => {
                    for (pos_list, 0..) |pos, sub_i| {
                        const ptr_idx = ptr_query_pos.items.len;
                        try ptr_query_pos.append(a, pos);
                        try slots.append(a, .{
                            .q_idx = q_idx,
                            .sub_idx = sub_i,
                            .pos = pos,
                            .is_pointer = true,
                            .readout = null,
                            .ptr_idx = ptr_idx,
                        });
                    }
                },
                .noul => {
                    const ro = try buildNoulSlot(a, tok, true);
                    try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, 0, pos_list[0], ro);
                },
                .score => {
                    const ro = try buildScoreSlot(a, tok, q.score_criteria.len, true);
                    try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, 0, pos_list[0], ro);
                },
                .choice => {
                    if (q.multiple) {
                        for (pos_list, 0..) |pos, sub_i| {
                            const ro = try buildNoulSlot(a, tok, false);
                            try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, sub_i, pos, ro);
                        }
                    } else {
                        const labs = try a.alloc([]const u8, q.criteria.len);
                        for (q.criteria, labs) |c, *dst| dst.* = c.key;
                        const ro = try buildChoiceSlot(a, tok, labs, cfg.d1_codes, true);
                        try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, 0, pos_list[0], ro);
                    }
                },
                .estimate => {
                    const grid = try q.estimateGrid();
                    const ro = try buildGridSlot(a, tok, cfg, grid, 1, null);
                    try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, 0, pos_list[0], ro);
                },
                .box, .boxes => {
                    const blocks: usize = if (q.qtype == .box) 1 else q.boxesBlocks();
                    for (0..blocks) |b| {
                        const p_ro = try buildNoulSlot(a, tok, false);
                        try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, b * 5, pos_list[b * 5], p_ro);
                        for (1..5) |e| {
                            const e_ro = try buildGridSlot(a, tok, cfg, eg.grid, eg.scale, eg.number_groups);
                            try appendCodeSlot(a, &slots, &code_slot_pos, &code_opt_ids, &code_opt_offsets, &code_opt_counts, q_idx, b * 5 + e, pos_list[b * 5 + e], e_ro);
                        }
                    }
                },
            }
        }

        const MaskPair = struct { u32, ?[]const i32 };
        const mask_pair: MaskPair = switch (cfg.d1_attention) {
            .causal => .{ 0, null },
            .state => .{ ps.state_len, null },
            .prompt => .{ @intCast(ps.ids.len), null },
            .set => if (q_count == 1)
                .{ @intCast(ps.ids.len), null }
            else
                .{ ps.state_len, ps.question_ids },
        };
        const mask_state_len = mask_pair[0];
        const mask_qids = mask_pair[1];

        try chunks.append(a, .{
            .q_start = k,
            .q_count = q_count,
            .packed_set = ps,
            .state_pos = state_pos,
            .slots = try slots.toOwnedSlice(a),
            .code_slot_pos = try code_slot_pos.toOwnedSlice(a),
            .code_opt_ids = try code_opt_ids.toOwnedSlice(a),
            .code_opt_offsets = try code_opt_offsets.toOwnedSlice(a),
            .code_opt_counts = try code_opt_counts.toOwnedSlice(a),
            .ptr_query_pos = try ptr_query_pos.toOwnedSlice(a),
            .ptr_state_len = if (state_pos) |sp| sp.ptr_state_len else 0,
            .mask_state_len = mask_state_len,
            .mask_question_ids = mask_qids,
            .len = ps.ids.len,
        });
    }

    return .{
        .cfg = cfg,
        .req = req,
        .chunks = try chunks.toOwnedSlice(a),
        .total_input_tokens = total_tokens,
        .max_seq_len = @intCast(max_len),
        .score_readout = score_readout_override orelse req.score_readout orelse .median,
        .abstain_below = abstain_below_override orelse req.abstain_below,
    };
}

fn appendCodeSlot(
    a: Allocator,
    slots: *std.ArrayList(PreparedSlot),
    code_slot_pos: *std.ArrayList(u32),
    code_opt_ids: *std.ArrayList(u32),
    code_opt_offsets: *std.ArrayList(u32),
    code_opt_counts: *std.ArrayList(u32),
    q_idx: usize,
    sub_idx: usize,
    pos: u32,
    ro: SlotReadout,
) !void {
    const opt_base = code_opt_ids.items.len;
    try code_slot_pos.append(a, pos);
    try code_opt_offsets.append(a, @intCast(opt_base));
    try code_opt_counts.append(a, @intCast(ro.opt_ids.len));
    try code_opt_ids.appendSlice(a, ro.opt_ids);
    try slots.append(a, .{
        .q_idx = q_idx,
        .sub_idx = sub_idx,
        .pos = pos,
        .is_pointer = false,
        .readout = ro,
        .opt_base = opt_base,
    });
}

// ---------------------------------------------------------------------------
// Running a PreparedRequest against exec.Engine
// ---------------------------------------------------------------------------

pub const LatencyStats = struct {
    median: f64,
    min: f64,
    max: f64,
    mean: f64,
    iterations: u32,
};

pub const PrefixCache = struct {
    gpa: Allocator,
    engine_id: u64 = 0,
    snapshot: ?exec.D1PrefixSnapshot = null,
    prefix_tokens: ?[]u32 = null,
    state_len: u32 = 0,
    has_images: bool = false,
    img_batch_id: u64 = 0,
    img_total_tokens: u32 = 0,
    img_token_id: u32 = 0,
    has_state_norm_h: bool = false,

    pub fn init(gpa: Allocator) PrefixCache {
        return .{ .gpa = gpa };
    }

    pub fn clear(self: *PrefixCache) void {
        if (self.snapshot) |*snap| snap.deinit();
        self.snapshot = null;
        if (self.prefix_tokens) |toks| self.gpa.free(toks);
        self.prefix_tokens = null;
        self.engine_id = 0;
        self.state_len = 0;
        self.has_images = false;
        self.img_batch_id = 0;
        self.img_total_tokens = 0;
        self.img_token_id = 0;
        self.has_state_norm_h = false;
    }

    pub fn deinit(self: *PrefixCache) void {
        self.clear();
    }

    pub fn matches(
        self: *const PrefixCache,
        engine_id: u64,
        engine_gen: u64,
        tokens: []const u32,
        state_len: u32,
        encoded_images: ?*const lfm3_vision.EncodedBatch,
        img_token_id: u32,
        need_ptr: bool,
    ) bool {
        const snap = self.snapshot orelse return false;
        const cached_tokens = self.prefix_tokens orelse return false;
        if (self.engine_id != engine_id) return false;
        if (snap.generation != engine_gen) return false;
        if (self.state_len != state_len) return false;
        if (!std.mem.eql(u32, cached_tokens, tokens)) return false;
        if (encoded_images) |enc| {
            if (!self.has_images) return false;
            if (self.img_batch_id != enc.id) return false;
            if (self.img_total_tokens != enc.total_tokens) return false;
            if (self.img_token_id != img_token_id) return false;
        } else {
            if (self.has_images) return false;
        }
        if (need_ptr and !self.has_state_norm_h) return false;
        return true;
    }
};

pub fn executePrepared(
    a: Allocator,
    engine: *exec.Engine,
    cal: ?*const Calibration,
    prep: *const PreparedRequest,
    encoded_images: ?*const lfm3_vision.EncodedBatch,
) ![]const u8 {
    return executePreparedWithCache(a, engine, cal, prep, encoded_images, null);
}

pub fn executePreparedWithCache(
    a: Allocator,
    engine: *exec.Engine,
    cal: ?*const Calibration,
    prep: *const PreparedRequest,
    encoded_images: ?*const lfm3_vision.EncodedBatch,
    prefix_cache: ?*PrefixCache,
) ![]const u8 {
    // Scratch buffers for answers (per question).
    const code_probs = try a.alloc(std.ArrayList([]const f64), prep.req.questions.len);
    for (code_probs) |*list| list.* = .empty;
    const read_results = try a.alloc(?StatePositions.ReadResult, prep.req.questions.len);
    const read_found_raw = try a.alloc(f64, prep.req.questions.len);
    @memset(read_results, null);
    @memset(read_found_raw, 0.0);

    var need_ptr = false;
    for (prep.chunks) |c| {
        if (c.ptr_query_pos.len > 0 and c.ptr_state_len > 0) {
            need_ptr = true;
            break;
        }
    }
    const mode_ok = prep.cfg.d1_attention == .state or prep.cfg.d1_attention == .causal;

    for (prep.chunks) |chunk| {
        const out_code = try a.alloc(f32, chunk.code_opt_ids.len);
        const ptr_total = chunk.ptr_query_pos.len * @as(usize, chunk.ptr_state_len);
        const out_ptr = try a.alloc(f32, ptr_total);

        const use_prefix = blk: {
            if (prefix_cache == null or !mode_ok or !engine.supportsD1Prefix()) break :blk false;
            const prefix_len = chunk.packed_set.state_len;
            if (prefix_len == 0 or prefix_len >= chunk.len) break :blk false;
            if (chunk.ptr_state_len > prefix_len) break :blk false;
            for (chunk.code_slot_pos) |sp| {
                if (sp < prefix_len) break :blk false;
            }
            for (chunk.ptr_query_pos) |qp| {
                if (qp < prefix_len) break :blk false;
            }
            for (chunk.packed_set.ids[prefix_len..]) |tid| {
                if (tid == prep.cfg.image_token_id) break :blk false;
            }
            break :blk true;
        };

        if (use_prefix) {
            const pc = prefix_cache.?;
            const prefix_len: usize = chunk.packed_set.state_len;
            const prefix_ids = chunk.packed_set.ids[0..prefix_len];
            const delta_ids = chunk.packed_set.ids[prefix_len..];
            if (!pc.matches(engine.engine_id, engine.d1_prefix_gen, prefix_ids, chunk.mask_state_len, encoded_images, prep.cfg.image_token_id, need_ptr)) {
                pc.clear();
                var vs_storage: ?exec.VisionStream = null;
                defer if (vs_storage) |*vs| vs.deinit();
                var ov_storage: ?exec.EmbedOverride = null;
                if (encoded_images) |enc| {
                    vs_storage = try exec.VisionStream.init(engine.ctx, @intCast(prefix_len), enc.buffer, enc.width, enc.total_tokens, prep.cfg.image_token_id);
                    ov_storage = try vs_storage.?.prepareChunk(prefix_ids);
                    try vs_storage.?.finish();
                }
                var snap = try engine.forwardD1Prefix(
                    prefix_ids,
                    chunk.mask_state_len,
                    prep.max_seq_len,
                    if (ov_storage) |*ov| ov else null,
                    need_ptr,
                );
                errdefer snap.deinit();
                const cached_toks = try pc.gpa.dupe(u32, prefix_ids);
                pc.engine_id = engine.engine_id;
                pc.snapshot = snap;
                pc.prefix_tokens = cached_toks;
                pc.state_len = chunk.mask_state_len;
                if (encoded_images) |enc| {
                    pc.has_images = true;
                    pc.img_batch_id = enc.id;
                    pc.img_total_tokens = enc.total_tokens;
                    pc.img_token_id = prep.cfg.image_token_id;
                } else {
                    pc.has_images = false;
                    pc.img_batch_id = 0;
                    pc.img_total_tokens = 0;
                    pc.img_token_id = 0;
                }
                pc.has_state_norm_h = need_ptr;
            }
            try engine.forwardD1Delta(
                &pc.snapshot.?,
                delta_ids,
                chunk.code_slot_pos,
                chunk.code_opt_ids,
                chunk.code_opt_offsets,
                chunk.code_opt_counts,
                chunk.ptr_query_pos,
                chunk.ptr_state_len,
                out_code,
                out_ptr,
            );
        } else {
            var vs_storage: ?exec.VisionStream = null;
            defer if (vs_storage) |*vs| vs.deinit();
            var ov_storage: ?exec.EmbedOverride = null;
            if (encoded_images) |enc| {
                vs_storage = try exec.VisionStream.init(engine.ctx, @intCast(chunk.len), enc.buffer, enc.width, enc.total_tokens, prep.cfg.image_token_id);
                ov_storage = try vs_storage.?.prepareChunk(chunk.packed_set.ids);
                try vs_storage.?.finish();
            }

            const mask: exec.D1MaskSpec = .{
                .state_len = chunk.mask_state_len,
                .question_ids = chunk.mask_question_ids,
            };
            try engine.forwardD1(
                chunk.packed_set.ids,
                mask,
                if (ov_storage) |*ov| ov else null,
                chunk.code_slot_pos,
                chunk.code_opt_ids,
                chunk.code_opt_offsets,
                chunk.code_opt_counts,
                chunk.ptr_query_pos,
                chunk.ptr_state_len,
                out_code,
                out_ptr,
            );
        }

        // Decode code slots.
        for (chunk.slots) |slot| {
            if (slot.is_pointer) continue;
            const ro = slot.readout.?;
            const group_scores = try a.alloc(f64, ro.groups.len);
            for (ro.groups, group_scores) |g, *dst| {
                var best: f32 = -std.math.inf(f32);
                for (0..g.len) |j| {
                    const lv = out_code[slot.opt_base + g.start + j];
                    if (lv > best) best = lv;
                }
                dst.* = best;
            }
            const temp: f64 = if (ro.tempered and cal != null) cal.?.temperature(ro.kind, ro.num_opts) else 1.0;
            const probs = try softmaxF64(a, group_scores, temp);
            try code_probs[slot.q_idx].append(a, probs);
        }

        // Decode pointer slots (start/end pairs).
        if (chunk.ptr_query_pos.len > 0) {
            const sp = chunk.state_pos.?;
            const tlen: usize = chunk.ptr_state_len;
            var s_i: usize = 0;
            while (s_i < chunk.slots.len) : (s_i += 1) {
                const start_slot = chunk.slots[s_i];
                if (!start_slot.is_pointer or start_slot.sub_idx != 0) continue;
                const end_slot = chunk.slots[s_i + 1];
                const start_row = out_ptr[start_slot.ptr_idx * tlen ..][0..tlen];
                const end_row = out_ptr[end_slot.ptr_idx * tlen ..][0..tlen];
                const cap = prep.req.questions[start_slot.q_idx].readSpanCap();
                const sc = try selectPointerSpan(a, start_row, end_row, sp.valid, cap);
                read_found_raw[start_slot.q_idx] = sc.found;
                read_results[start_slot.q_idx] = try sp.read(a, sc.first, sc.last, cap);
            }
        }
    }

    // Format `answers` JSON object matching api.py verbatim.
    const ctx_text = try stateText(a, prep.req.state);
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '{');
    for (prep.req.questions, 0..) |q, qi| {
        if (qi > 0) try out.append(a, ',');
        try appendJsonStringUtf8(a, &out, q.name);
        try out.append(a, ':');
        try appendAnswerJson(a, &out, q, ctx_text, code_probs[qi].items, read_results[qi], read_found_raw[qi], cal, prep.score_readout, prep.abstain_below, prep.cfg.d1_box_edges);
    }
    try out.append(a, '}');
    return out.toOwnedSlice(a);
}

fn appendAnswerJson(
    a: Allocator,
    out: *std.ArrayList(u8),
    q: Question,
    ctx_text: []const u8,
    probs_list: []const []const f64,
    read_res_opt: ?StatePositions.ReadResult,
    read_found_raw: f64,
    cal: ?*const Calibration,
    score_readout: ScoreReadout,
    abstain_below: ?f64,
    edge_read: BoxEdgeRead,
) !void {
    switch (q.qtype) {
        .noul => {
            try out.appendSlice(a, "{\"type\":\"noul\",\"noul\":");
            try appendJsonF64(a, out, probs_list[0][0]);
            try out.append(a, '}');
        },
        .choice => {
            if (q.multiple) {
                const cal_probs = try a.alloc(f64, q.criteria.len);
                for (q.criteria, cal_probs, 0..) |_, *dst, i| {
                    const p = probs_list[i][0];
                    dst.* = if (cal) |c| c.through("multiple", p) else p;
                }
                try out.appendSlice(a, "{\"type\":\"choice\",\"choices\":[");
                var first = true;
                for (q.criteria, cal_probs) |c, p| {
                    if (p >= 0.5) {
                        if (!first) try out.append(a, ',');
                        first = false;
                        try appendJsonStringUtf8(a, out, c.key);
                    }
                }
                try out.appendSlice(a, "],\"probabilities\":{");
                for (q.criteria, cal_probs, 0..) |c, p, i| {
                    if (i > 0) try out.append(a, ',');
                    try appendJsonStringUtf8(a, out, c.key);
                    try out.append(a, ':');
                    try appendJsonF64(a, out, p);
                }
                try out.appendSlice(a, "}}");
                return;
            }
            const probs = probs_list[0];
            const names = try a.alloc([]const u8, q.criteria.len);
            const descs = try a.alloc(?[]const u8, q.criteria.len);
            for (q.criteria, names, descs) |c, *n, *d| {
                n.* = c.key;
                d.* = c.desc;
            }
            const idk: ?usize = if (abstain_below != null) try abstainOptionIndex(a, names, descs) else null;
            const pick = choiceIndex(probs, idk, abstain_below);
            try out.appendSlice(a, "{\"type\":\"choice\",\"choice\":");
            try appendJsonStringUtf8(a, out, names[pick]);
            try out.appendSlice(a, ",\"confidence\":");
            try appendJsonF64(a, out, probs[pick]);
            try out.appendSlice(a, ",\"probabilities\":{");
            for (names, probs, 0..) |n, p, i| {
                if (i > 0) try out.append(a, ',');
                try appendJsonStringUtf8(a, out, n);
                try out.append(a, ':');
                try appendJsonF64(a, out, p);
            }
            try out.appendSlice(a, "}}");
        },
        .score => {
            const probs = probs_list[0];
            var best: usize = 0;
            for (probs, 0..) |p, i| {
                if (p > probs[best]) best = i;
            }
            const level: f64 = if (score_readout == .mean)
                scoreExpected(probs)
            else
                @floatFromInt(scoreLevel(probs, score_readout));
            try out.appendSlice(a, "{\"type\":\"score\",\"score\":");
            try appendJsonF64(a, out, level);
            try out.appendSlice(a, ",\"confidence\":");
            try appendJsonF64(a, out, probs[best]);
            try out.appendSlice(a, ",\"probabilities\":{");
            for (probs, 0..) |p, i| {
                if (i > 0) try out.append(a, ',');
                try out.appendSlice(a, try std.fmt.allocPrint(a, "\"{d}\":", .{i}));
                try appendJsonF64(a, out, p);
            }
            try out.appendSlice(a, "},\"legend\":{");
            for (q.score_criteria, 0..) |txt, i| {
                if (i > 0) try out.append(a, ',');
                try out.appendSlice(a, try std.fmt.allocPrint(a, "\"{d}\":", .{i}));
                try appendJsonStringUtf8(a, out, txt);
            }
            try out.appendSlice(a, "}}");
        },
        .estimate => {
            const grid = try q.estimateGrid();
            const summary = grid.read(probs_list[0], cal, "estimate");
            try out.appendSlice(a, "{\"type\":\"number\",\"number\":");
            try appendJsonF64(a, out, summary.median);
            try out.appendSlice(a, ",\"interval\":[");
            try appendJsonF64(a, out, summary.p10);
            try out.append(a, ',');
            try appendJsonF64(a, out, summary.p90);
            try out.appendSlice(a, "],\"unit\":");
            if (q.unit) |u| try appendJsonStringUtf8(a, out, u) else try out.appendSlice(a, "null");
            try out.append(a, '}');
        },
        .text, .number_read, .date => {
            const kind = q.readKindName();
            const table_name = try std.fmt.allocPrint(a, "found:{s}", .{kind});
            const found = if (cal) |c| c.through(table_name, read_found_raw) else read_found_raw;
            const present = found >= 0.5;
            const rr = read_res_opt.?;
            const text: ?[]const u8 = if (present) rr.text else null;
            const span: ?[2]usize = if (present) rr.span else null;

            try out.appendSlice(a, "{\"type\":");
            try appendJsonStringUtf8(a, out, kind);
            try out.append(a, ',');
            try appendJsonStringUtf8(a, out, kind);
            try out.append(a, ':');
            if (text) |t| {
                switch (q.qtype) {
                    .text => try appendJsonStringUtf8(a, out, t),
                    .number_read => if (parseWrittenNumber(a, t, ctx_text, q.unit)) |num| try appendJsonF64(a, out, num) else try out.appendSlice(a, "null"),
                    .date => if (parseDate(a, t, ctx_text)) |ds| try appendJsonStringUtf8(a, out, ds) else try out.appendSlice(a, "null"),
                    else => unreachable,
                }
            } else {
                try out.appendSlice(a, "null");
            }
            try out.appendSlice(a, ",\"span\":");
            if (span) |sp| {
                try out.appendSlice(a, try std.fmt.allocPrint(a, "[{d},{d}]", .{ sp[0], sp[1] }));
            } else {
                try out.appendSlice(a, "null");
            }
            try out.appendSlice(a, ",\"found\":");
            try appendJsonF64(a, out, found);
            if (q.qtype != .text) {
                try out.appendSlice(a, ",\"text\":");
                if (text) |t| try appendJsonStringUtf8(a, out, t) else try out.appendSlice(a, "null");
            }
            if (present) {
                if (rr.path) |p| {
                    try out.appendSlice(a, ",\"path\":");
                    try appendJsonStringUtf8(a, out, p);
                }
            }
            if (q.qtype == .number_read) {
                const u_out: ?[]const u8 = if (q.unit) |u| (if (u.len > 0) u else (if (text) |t| writtenUnit(t) else null)) else (if (text) |t| writtenUnit(t) else null);
                try out.appendSlice(a, ",\"unit\":");
                if (u_out) |u| try appendJsonStringUtf8(a, out, u) else try out.appendSlice(a, "null");
            }
            try out.append(a, '}');
        },
        .box => {
            const ans = try boxAnswer(a, probs_list, cal, edge_read);
            try out.appendSlice(a, "{\"type\":\"box\",\"box\":");
            if (ans.box) |rect| {
                try appendRectJson(a, out, rect);
            } else {
                try out.appendSlice(a, "null");
            }
            try out.appendSlice(a, ",\"found\":");
            try appendJsonF64(a, out, ans.found);
            try out.appendSlice(a, ",\"confidence\":");
            try appendJsonF64(a, out, ans.confidence);
            try out.append(a, '}');
        },
        .boxes => {
            const ans = try boxesAnswer(a, probs_list, cal, edge_read);
            try out.appendSlice(a, "{\"type\":\"boxes\",\"boxes\":[");
            for (ans.boxes, 0..) |b, i| {
                if (i > 0) try out.append(a, ',');
                try out.appendSlice(a, "{\"box\":");
                try appendRectJson(a, out, b.box);
                try out.appendSlice(a, ",\"found\":");
                try appendJsonF64(a, out, b.found);
                try out.appendSlice(a, ",\"confidence\":");
                try appendJsonF64(a, out, b.confidence);
                try out.append(a, '}');
            }
            try out.appendSlice(a, try std.fmt.allocPrint(a, "],\"count\":{d},\"at_least\":{s},\"presence\":[", .{
                ans.count,
                if (ans.at_least) "true" else "false",
            }));
            for (ans.presence, 0..) |p, i| {
                if (i > 0) try out.append(a, ',');
                try appendJsonF64(a, out, p);
            }
            try out.appendSlice(a, "]}");
        },
    }
}

fn appendRectJson(a: Allocator, out: *std.ArrayList(u8), r: Rect) !void {
    try out.appendSlice(a, "{\"top\":");
    try appendJsonF64(a, out, r.top);
    try out.appendSlice(a, ",\"bottom\":");
    try appendJsonF64(a, out, r.bottom);
    try out.appendSlice(a, ",\"left\":");
    try appendJsonF64(a, out, r.left);
    try out.appendSlice(a, ",\"right\":");
    try appendJsonF64(a, out, r.right);
    try out.append(a, '}');
}

fn appendJsonF64(a: Allocator, out: *std.ArrayList(u8), v: f64) !void {
    if (!std.math.isFinite(v)) {
        try out.appendSlice(a, "null");
        return;
    }
    var buf: [64]u8 = undefined;
    const s = try std.fmt.bufPrint(&buf, "{d}", .{v});
    try out.appendSlice(a, s);
}

pub fn runRequest(
    a: Allocator,
    engine: *exec.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    cfg: D1Config,
    cal: ?*const Calibration,
    req: Request,
    encoded_images: ?*const lfm3_vision.EncodedBatch,
    set_size_override: ?u32,
    score_readout_override: ?ScoreReadout,
    abstain_below_override: ?f64,
) ![]const u8 {
    const counts: []const u32 = if (encoded_images) |enc| enc.counts else &.{};
    const prep = try prepareRequest(a, tok, cfg, req, counts, set_size_override, score_readout_override, abstain_below_override);
    if (prep.max_seq_len > engine.batch) return error.SequenceExceedsBatch;
    if (prep.max_seq_len > engine.context) return error.ContextExhausted;
    const t0 = try io.now();
    const answers_json = try executePrepared(a, engine, cal, &prep, encoded_images);
    const ms = (try io.now() - t0) * 1000.0;
    return std.fmt.allocPrint(a, "{{\"answers\":{s},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}},\"latency_ms\":{d:.3}}}\n", .{
        answers_json,
        prep.total_input_tokens,
        ms,
    });
}

// ---------------------------------------------------------------------------
// CLI entry point: `nano decide CHECKPOINT [--attention state|set|causal|prompt] [--no-prefix-cache] ...`
// ---------------------------------------------------------------------------

pub fn runCli(gpa: Allocator, a: Allocator, args: []const []const u8) !void {
    if (args.len == 0) return error.MissingCheckpoint;
    const directory = args[0];

    var request_arg: ?[]const u8 = null;
    var cli_images: std.ArrayList([]const u8) = .empty;
    var set_size_override: ?u32 = null;
    var score_readout_override: ?ScoreReadout = null;
    var abstain_below_override: ?f64 = null;
    var bench_iters: ?u32 = null;
    var max_pixels_override: ?u64 = null;
    var context_override: ?u32 = null;
    var knobs_arg: ?[]const u8 = null;
    var no_prefix_cache = false;
    var serve_mode = false;
    var attention_override: ?D1Attention = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--no-prefix-cache")) {
            no_prefix_cache = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--serve")) {
            serve_mode = true;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingArgumentValue;
        i += 1;
        const value = args[i];
        if (std.mem.eql(u8, flag, "--request")) {
            request_arg = value;
        } else if (std.mem.eql(u8, flag, "--image")) {
            try cli_images.append(a, value);
        } else if (std.mem.eql(u8, flag, "--set-size")) {
            const n = try std.fmt.parseInt(u32, value, 10);
            if (n < 1) return error.InvalidSetSize;
            set_size_override = n;
        } else if (std.mem.eql(u8, flag, "--score-readout")) {
            score_readout_override = std.meta.stringToEnum(ScoreReadout, value) orelse return error.InvalidScoreReadout;
        } else if (std.mem.eql(u8, flag, "--abstain-below")) {
            const f = try std.fmt.parseFloat(f64, value);
            if (!(f > 0.0 and f <= 1.0)) return error.InvalidAbstainBelow;
            abstain_below_override = f;
        } else if (std.mem.eql(u8, flag, "--bench")) {
            const n = try std.fmt.parseInt(u32, value, 10);
            if (n < 1) return error.InvalidBenchIterations;
            bench_iters = n;
        } else if (std.mem.eql(u8, flag, "--max-pixels")) {
            const mp = try std.fmt.parseInt(u64, value, 10);
            if (mp == 0) return error.InvalidMaxPixels;
            max_pixels_override = mp;
        } else if (std.mem.eql(u8, flag, "--context")) {
            const ctx_n = try std.fmt.parseInt(u32, value, 10);
            if (ctx_n == 0) return error.InvalidContext;
            context_override = ctx_n;
        } else if (std.mem.eql(u8, flag, "--knobs")) {
            knobs_arg = value;
        } else if (std.mem.eql(u8, flag, "--attention")) {
            attention_override = std.meta.stringToEnum(D1Attention, value) orelse return error.InvalidD1Attention;
        } else {
            std.debug.print("nano decide: unknown flag {s}\n", .{flag});
            return error.UnknownFlag;
        }
    }

    if (serve_mode) {
        if (request_arg != null) return error.ServeDoesNotAcceptRequest;
        if (bench_iters != null) return error.ServeDoesNotAcceptBench;
        if (cli_images.items.len > 0) return error.ServeDoesNotAcceptCliImage;
        return runServe(
            gpa,
            a,
            directory,
            attention_override,
            context_override,
            knobs_arg,
            !no_prefix_cache,
            max_pixels_override,
            set_size_override,
            score_readout_override,
            abstain_below_override,
        );
    }

    const req_spec = request_arg orelse return error.MissingRequest;
    const trimmed_spec = std.mem.trimStart(u8, req_spec, " \t\r\n");
    const req_bytes = if (trimmed_spec.len > 0 and trimmed_spec[0] == '{')
        req_spec
    else
        try loader.readFile(a, req_spec);

    const cfg_path = try std.fs.path.join(a, &.{ directory, "config.json" });
    const cfg_bytes = try loader.readFile(a, cfg_path);
    var d1_cfg = try D1Config.parseJson(a, cfg_bytes);
    if (attention_override) |att| d1_cfg.d1_attention = att;

    var cal: ?Calibration = null;
    const cal_path = try std.fs.path.join(a, &.{ directory, "calibration.json" });
    const cal_path_z = try a.alloc(u8, cal_path.len + 1);
    @memcpy(cal_path_z[0..cal_path.len], cal_path);
    cal_path_z[cal_path.len] = 0;
    const cal_fd = std.c.open(@ptrCast(cal_path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (cal_fd >= 0) {
        _ = std.c.close(cal_fd);
        const cal_bytes = try loader.readFile(a, cal_path);
        cal = try Calibration.parseJson(a, cal_bytes);
    } else if (std.c._errno().* != @intFromEnum(std.c.E.NOENT)) {
        return error.CalibrationOpenFailed;
    }

    const tok_path = try std.fs.path.join(a, &.{ directory, "tokenizer.json" });
    const tok_map = try metal.Mapping.open(a, tok_path);
    defer tok_map.deinit();
    var diag: tokenizer_mod.Diagnostic = .{};
    var tok = tokenizer_mod.Tokenizer.init(gpa, tok_map.bytes, &diag) catch |err| switch (err) {
        error.UnsupportedTokenizer => {
            std.debug.print("nano decide: tokenizer error: {s}\n", .{diag.message()});
            return err;
        },
        else => return err,
    };
    defer tok.deinit();

    const req = try parseRequestJson(a, req_bytes, d1_cfg);
    var all_images: std.ArrayList([]const u8) = .empty;
    try all_images.appendSlice(a, req.media_paths);
    try all_images.appendSlice(a, cli_images.items);

    for (req.questions) |q| {
        if ((q.qtype == .box or q.qtype == .boxes) and all_images.items.len != 1) {
            return error.BoxRequiresExactlyOneImage;
        }
    }

    if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
    const ctx = try gpu.openHybrid();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, directory, try exec.quantGroup(a, cfg_bytes));
    defer store.deinit();

    var enc_batch: ?lfm3_vision.EncodedBatch = null;
    defer if (enc_batch) |*eb| eb.deinit(gpa);
    if (all_images.items.len > 0) {
        var vis = try lfm3_vision.VisionEncoder.init(gpa, ctx, &store, cfg_bytes);
        defer vis.deinit();
        const inputs = try a.alloc(vision_mod.ImageInput, all_images.items.len);
        for (all_images.items, inputs) |p, *dst| dst.* = .{ .source = p };
        const eff_max_pixels = max_pixels_override orelse d1_cfg.d1_vision_max_pixels;
        enc_batch = try vis.encodeInputsWithMaxPixels(a, inputs, 0, eff_max_pixels);
    }

    const image_counts: []const u32 = if (enc_batch) |eb| eb.counts else &.{};
    const prep = try prepareRequest(
        a,
        &tok,
        d1_cfg,
        req,
        image_counts,
        set_size_override,
        score_readout_override,
        abstain_below_override,
    );

    const context: u32 = if (context_override) |c| blk: {
        if (c < prep.max_seq_len) return error.ContextExhausted;
        break :blk c;
    } else @max(@as(u32, 4096), prep.max_seq_len);

    var knobs: Knobs = .{};
    if (knobs_arg) |arg| {
        const kb = presets.byName(arg) orelse try loader.readFile(a, arg);
        knobs = try Knobs.parseJson(a, kb);
    } else {
        const preset_name = presets.defaultNameForModel(d1_cfg.model_type);
        knobs = try Knobs.parseJson(a, presets.byName(preset_name).?);
    }
    // Run each packed chunk in a single forwardD1 pass.
    knobs.batch = @min(context, @max(knobs.batch, prep.max_seq_len));
    try knobs.validate();

    var program = try loader.buildProgram(gpa, a, directory, &store, .{});
    defer program.deinit();
    var engine = try exec.Engine.initWithSlots(gpa, &program, ctx, &store, knobs, context, 1);
    defer engine.deinit();
    var prefix_cache = PrefixCache.init(gpa);
    defer prefix_cache.deinit();
    const pc_ptr: ?*PrefixCache = if (!no_prefix_cache) &prefix_cache else null;

    const cal_ptr: ?*const Calibration = if (cal) |*c| c else null;
    const enc_ptr: ?*const lfm3_vision.EncodedBatch = if (enc_batch) |*eb| eb else null;

    if (bench_iters) |iters| {
        // 1 warmup + N timed iterations.
        _ = try executePreparedWithCache(a, &engine, cal_ptr, &prep, enc_ptr, pc_ptr);
        const samples_ms = try a.alloc(f64, iters);
        var sum: f64 = 0.0;
        var min_v: f64 = std.math.inf(f64);
        var max_v: f64 = 0.0;
        var last_answers: []const u8 = "{}";
        for (samples_ms) |*s| {
            const t0 = try io.now();
            last_answers = try executePreparedWithCache(a, &engine, cal_ptr, &prep, enc_ptr, pc_ptr);
            const dt = (try io.now() - t0) * 1000.0;
            s.* = dt;
            sum += dt;
            if (dt < min_v) min_v = dt;
            if (dt > max_v) max_v = dt;
        }
        std.mem.sort(f64, samples_ms, {}, std.sort.asc(f64));
        const median_v = if (iters % 2 == 1)
            samples_ms[iters / 2]
        else
            0.5 * (samples_ms[iters / 2 - 1] + samples_ms[iters / 2]);
        const mean_v = sum / @as(f64, @floatFromInt(iters));
        const out = try std.fmt.allocPrint(a, "{{\"answers\":{s},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}},\"latency_ms\":{{\"median\":{d:.3},\"min\":{d:.3},\"max\":{d:.3},\"mean\":{d:.3},\"iterations\":{d}}}}}\n", .{
            last_answers,
            prep.total_input_tokens,
            median_v,
            min_v,
            max_v,
            mean_v,
            iters,
        });
        return io.out(out);
    }

    const t0 = try io.now();
    const answers = try executePreparedWithCache(a, &engine, cal_ptr, &prep, enc_ptr, pc_ptr);
    const dt_ms = (try io.now() - t0) * 1000.0;
    const out = try std.fmt.allocPrint(a, "{{\"answers\":{s},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}},\"latency_ms\":{d:.3}}}\n", .{
        answers,
        prep.total_input_tokens,
        dt_ms,
    });
    return io.out(out);
}

// ---------------------------------------------------------------------------
// Persistent NDJSON server mode: `nano decide CHECKPOINT --serve ...`
// ---------------------------------------------------------------------------

extern "c" fn read(c_int, [*]u8, usize) isize;

pub const serve_max_line_bytes: usize = 16 * 1024 * 1024;

pub const ServeLineKind = enum {
    empty,
    quit,
    request,
};

pub fn classifyServeLine(ra: Allocator, line: []const u8) ServeLineKind {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (trimmed.len == 0) return .empty;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ra, trimmed, .{}) catch return .request;
    const obj = switch (parsed) {
        .object => |o| o,
        else => return .request,
    };
    if (obj.get("questions") != null) return .request;
    const cmd = obj.get("cmd") orelse return .request;
    if (cmd == .string and std.mem.eql(u8, cmd.string, "quit")) return .quit;
    return .request;
}

fn handleServeRequest(
    gpa: Allocator,
    ra: Allocator,
    ctx: metal.Context,
    store: *const weights.Store,
    cfg_bytes: []const u8,
    d1_cfg: D1Config,
    cal_ptr: ?*const Calibration,
    tok: *const tokenizer_mod.Tokenizer,
    engine: *exec.Engine,
    vis_encoder: *?lfm3_vision.VisionEncoder,
    pc_ptr: ?*PrefixCache,
    max_pixels_override: ?u64,
    set_size_override: ?u32,
    score_readout_override: ?ScoreReadout,
    abstain_below_override: ?f64,
    line: []const u8,
) ![]const u8 {
    const req = try parseRequestJson(ra, line, d1_cfg);
    for (req.questions) |q| {
        if ((q.qtype == .box or q.qtype == .boxes) and req.media_paths.len != 1) {
            return error.BoxRequiresExactlyOneImage;
        }
    }

    var enc_batch: ?lfm3_vision.EncodedBatch = null;
    defer if (enc_batch) |*eb| eb.deinit(gpa);
    if (req.media_paths.len > 0) {
        if (vis_encoder.* == null) {
            vis_encoder.* = try lfm3_vision.VisionEncoder.init(gpa, ctx, store, cfg_bytes);
        }
        if (vis_encoder.*) |*vis| {
            const inputs = try ra.alloc(vision_mod.ImageInput, req.media_paths.len);
            for (req.media_paths, inputs) |p, *dst| dst.* = .{ .source = p };
            const eff_max_pixels = max_pixels_override orelse d1_cfg.d1_vision_max_pixels;
            enc_batch = try vis.encodeInputsWithMaxPixels(ra, inputs, 0, eff_max_pixels);
        }
    }

    const image_counts: []const u32 = if (enc_batch) |eb| eb.counts else &.{};
    const prep = try prepareRequest(
        ra,
        tok,
        d1_cfg,
        req,
        image_counts,
        set_size_override,
        score_readout_override,
        abstain_below_override,
    );
    if (prep.max_seq_len > engine.batch) return error.SequenceExceedsBatch;
    if (prep.max_seq_len > engine.context) return error.ContextExhausted;

    const enc_ptr: ?*const lfm3_vision.EncodedBatch = if (enc_batch) |*eb| eb else null;
    const t0 = try io.now();
    const answers = try executePreparedWithCache(ra, engine, cal_ptr, &prep, enc_ptr, pc_ptr);
    const dt_ms = (try io.now() - t0) * 1000.0;
    return std.fmt.allocPrint(ra, "{{\"answers\":{s},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}},\"latency_ms\":{d:.3}}}\n", .{
        answers,
        prep.total_input_tokens,
        dt_ms,
    });
}

fn serveOneLine(
    gpa: Allocator,
    ctx: metal.Context,
    store: *const weights.Store,
    cfg_bytes: []const u8,
    d1_cfg: D1Config,
    cal_ptr: ?*const Calibration,
    tok: *const tokenizer_mod.Tokenizer,
    engine: *exec.Engine,
    vis_encoder: *?lfm3_vision.VisionEncoder,
    pc_ptr: ?*PrefixCache,
    max_pixels_override: ?u64,
    set_size_override: ?u32,
    score_readout_override: ?ScoreReadout,
    abstain_below_override: ?f64,
    line: []const u8,
) !bool {
    var req_arena = std.heap.ArenaAllocator.init(gpa);
    defer req_arena.deinit();
    const ra = req_arena.allocator();

    switch (classifyServeLine(ra, line)) {
        .empty => return true,
        .quit => {
            try io.out("{\"event\":\"bye\"}\n");
            return false;
        },
        .request => {},
    }

    const resp = handleServeRequest(
        gpa,
        ra,
        ctx,
        store,
        cfg_bytes,
        d1_cfg,
        cal_ptr,
        tok,
        engine,
        vis_encoder,
        pc_ptr,
        max_pixels_override,
        set_size_override,
        score_readout_override,
        abstain_below_override,
        line,
    ) catch |err| {
        var err_buf: [256]u8 = undefined;
        const err_line = if (engine.failed)
            std.fmt.bufPrint(&err_buf, "{{\"error\":\"{s}\",\"fatal\":true}}\n", .{@errorName(err)}) catch "{\"error\":\"ErrorNameTooLong\",\"fatal\":true}\n"
        else
            std.fmt.bufPrint(&err_buf, "{{\"error\":\"{s}\"}}\n", .{@errorName(err)}) catch "{\"error\":\"ErrorNameTooLong\"}\n";
        try io.out(err_line);
        if (engine.failed) return false;
        return true;
    };
    try io.out(resp);
    return true;
}

fn runServe(
    gpa: Allocator,
    a: Allocator,
    directory: []const u8,
    attention_override: ?D1Attention,
    context_override: ?u32,
    knobs_arg: ?[]const u8,
    use_prefix_cache: bool,
    max_pixels_override: ?u64,
    set_size_override: ?u32,
    score_readout_override: ?ScoreReadout,
    abstain_below_override: ?f64,
) !void {
    const context: u32 = context_override orelse 4096;

    const cfg_path = try std.fs.path.join(a, &.{ directory, "config.json" });
    const cfg_bytes = try loader.readFile(a, cfg_path);
    var d1_cfg = try D1Config.parseJson(a, cfg_bytes);
    if (attention_override) |att| d1_cfg.d1_attention = att;

    var cal: ?Calibration = null;
    const cal_path = try std.fs.path.join(a, &.{ directory, "calibration.json" });
    const cal_path_z = try a.alloc(u8, cal_path.len + 1);
    @memcpy(cal_path_z[0..cal_path.len], cal_path);
    cal_path_z[cal_path.len] = 0;
    const cal_fd = std.c.open(@ptrCast(cal_path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (cal_fd >= 0) {
        _ = std.c.close(cal_fd);
        const cal_bytes = try loader.readFile(a, cal_path);
        cal = try Calibration.parseJson(a, cal_bytes);
    } else if (std.c._errno().* != @intFromEnum(std.c.E.NOENT)) {
        return error.CalibrationOpenFailed;
    }

    const tok_path = try std.fs.path.join(a, &.{ directory, "tokenizer.json" });
    const tok_map = try metal.Mapping.open(a, tok_path);
    defer tok_map.deinit();
    var diag: tokenizer_mod.Diagnostic = .{};
    var tok = tokenizer_mod.Tokenizer.init(gpa, tok_map.bytes, &diag) catch |err| switch (err) {
        error.UnsupportedTokenizer => {
            std.debug.print("nano decide: tokenizer error: {s}\n", .{diag.message()});
            return err;
        },
        else => return err,
    };
    defer tok.deinit();

    if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
    const ctx = try gpu.openHybrid();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, directory, try exec.quantGroup(a, cfg_bytes));
    defer store.deinit();

    var knobs: Knobs = .{};
    if (knobs_arg) |arg| {
        const kb = presets.byName(arg) orelse try loader.readFile(a, arg);
        knobs = try Knobs.parseJson(a, kb);
    } else {
        const preset_name = presets.defaultNameForModel(d1_cfg.model_type);
        knobs = try Knobs.parseJson(a, presets.byName(preset_name).?);
    }
    knobs.batch = @min(context, 4096);
    try knobs.validate();

    var program = try loader.buildProgram(gpa, a, directory, &store, .{});
    defer program.deinit();
    var engine = try exec.Engine.initWithSlots(gpa, &program, ctx, &store, knobs, context, 1);
    defer engine.deinit();
    var prefix_cache = PrefixCache.init(gpa);
    defer prefix_cache.deinit();
    const pc_ptr: ?*PrefixCache = if (use_prefix_cache) &prefix_cache else null;
    const cal_ptr: ?*const Calibration = if (cal) |*c| c else null;

    var vis_encoder: ?lfm3_vision.VisionEncoder = null;
    defer if (vis_encoder) |*v| v.deinit();

    var ready_buf: std.ArrayList(u8) = .empty;
    try ready_buf.appendSlice(a, "{\"event\":\"ready\",\"model\":\"d1-2B\",\"model_type\":");
    try appendJsonStringUtf8(a, &ready_buf, d1_cfg.model_type);
    const ready_tail = try std.fmt.allocPrint(a, ",\"context\":{d},\"max_batch\":{d},\"attention\":\"{s}\",\"prefix_cache\":{s}}}\n", .{
        context,
        knobs.batch,
        @tagName(d1_cfg.d1_attention),
        if (use_prefix_cache) "true" else "false",
    });
    try ready_buf.appendSlice(a, ready_tail);
    try io.out(ready_buf.items);

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);
    try line_buf.ensureTotalCapacity(gpa, 64 * 1024);
    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = read(0, &chunk, chunk.len);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.InputFailed;
        }
        if (n == 0) {
            if (line_buf.items.len > 0) {
                _ = try serveOneLine(
                    gpa,
                    ctx,
                    &store,
                    cfg_bytes,
                    d1_cfg,
                    cal_ptr,
                    &tok,
                    &engine,
                    &vis_encoder,
                    pc_ptr,
                    max_pixels_override,
                    set_size_override,
                    score_readout_override,
                    abstain_below_override,
                    line_buf.items,
                );
                line_buf.clearRetainingCapacity();
            }
            return;
        }
        const data = chunk[0..@intCast(n)];
        var start: usize = 0;
        while (std.mem.indexOfScalarPos(u8, data, start, '\n')) |nl| {
            const part = data[start..nl];
            if (part.len > serve_max_line_bytes - line_buf.items.len) return error.LineTooLong;
            try line_buf.appendSlice(gpa, part);
            const keep_going = try serveOneLine(
                gpa,
                ctx,
                &store,
                cfg_bytes,
                d1_cfg,
                cal_ptr,
                &tok,
                &engine,
                &vis_encoder,
                pc_ptr,
                max_pixels_override,
                set_size_override,
                score_readout_override,
                abstain_below_override,
                line_buf.items,
            );
            line_buf.clearRetainingCapacity();
            if (!keep_going) return;
            start = nl + 1;
        }
        const tail = data[start..];
        if (tail.len > 0) {
            if (tail.len > serve_max_line_bytes - line_buf.items.len) return error.LineTooLong;
            try line_buf.appendSlice(gpa, tail);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "Calibration temperature buckets and piecewise table interpolation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const json =
        \\{
        \\  "default": 1.337398453966105,
        \\  "temperatures": { "noul": 1.5, "choice:small": 2.0 },
        \\  "tables": {
        \\    "found:number": [[0.01, 0.0], [0.25, 0.5], [0.75, 1.0]]
        \\  }
        \\}
    ;
    const cal = try Calibration.parseJson(a, json);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), cal.temperature(.noul, 2), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), cal.temperature(.choice, 3), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.337398453966105), cal.temperature(.choice, 4), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.337398453966105), cal.temperature(.score, 5), 1e-12);

    // Clamping at endpoints.
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), cal.through("found:number", 0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), cal.through("found:number", 0.01), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cal.through("found:number", 0.75), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cal.through("found:number", 0.99), 1e-12);
    // Linear midpoint.
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), cal.through("found:number", 0.13), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), cal.through("found:number", 0.50), 1e-12);
    // Reverse lookup (level).
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), cal.level("found:number", 0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.13), cal.level("found:number", 0.25), 1e-12);
    // Missing table is identity.
    try std.testing.expectApproxEqAbs(@as(f64, 0.42), cal.through("unknown", 0.42), 1e-12);
}

test "box Halton sequence, IoU, crossing, medians, and answer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // First Halton points in bases (2, 3, 5, 7).
    const h0 = haltonPoint(0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), h0[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), h0[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), h0[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 7.0), h0[3], 1e-12);
    const h1 = haltonPoint(1);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), h1[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), h1[1], 1e-12);

    // IoU.
    const r1: Rect = .{ .top = 0.0, .bottom = 1.0, .left = 0.0, .right = 1.0 };
    const r2: Rect = .{ .top = 0.0, .bottom = 1.0, .left = 0.5, .right = 1.5 };
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), boxIou(r1, r2), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), boxIou(r1, r1), 1e-12);

    // crossing (interp) on uniform 2-bin grid [0, 1] matches box.py: 0 - 0.5 + 1.0 = 0.5.
    const g2 = try Grid.init(0.0, 1.0, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), boxCrossing(&.{ 0.5, 0.5 }, g2), 1e-12);
    // Single sharp bin on 1000-bin thousandths grid.
    const edge_t = try a.alloc(f64, 1000);
    const edge_b = try a.alloc(f64, 1000);
    const edge_l = try a.alloc(f64, 1000);
    const edge_r = try a.alloc(f64, 1000);
    @memset(edge_t, 0.0);
    @memset(edge_b, 0.0);
    @memset(edge_l, 0.0);
    @memset(edge_r, 0.0);
    edge_t[100] = 1.0;
    edge_b[600] = 1.0;
    edge_l[200] = 1.0;
    edge_r[800] = 1.0;
    const med = boxMedians(.{ edge_t, edge_b, edge_l, edge_r }, .median);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), med.top, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), med.bottom, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), med.left, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), med.right, 1e-6);

    const interp = boxMedians(.{ edge_t, edge_b, edge_l, edge_r }, .interp);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), interp.top, 1e-6);

    const pres_yes = [_]f64{ 0.9, 0.1 };
    const ans = try boxAnswer(a, &.{ &pres_yes, edge_t, edge_b, edge_l, edge_r }, null, .median);
    try std.testing.expect(ans.box != null);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), ans.found, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), ans.confidence, 1e-12);

    const pres_no = [_]f64{ 0.1, 0.9 };
    const miss = try boxAnswer(a, &.{ &pres_no, edge_t, edge_b, edge_l, edge_r }, null, .median);
    try std.testing.expect(miss.box == null);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), miss.confidence, 1e-12);
}

test "score_level and choice_index with abstain_below" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p_score = [_]f64{ 0.1, 0.2, 0.1, 0.6 };
    try std.testing.expectEqual(@as(usize, 3), scoreLevel(&p_score, .argmax));
    try std.testing.expectEqual(@as(usize, 3), scoreLevel(&p_score, .median));
    try std.testing.expectEqual(@as(usize, 2), scoreLevel(&p_score, .mean));

    const p_skew = [_]f64{ 0.3, 0.25, 0.05, 0.4 };
    try std.testing.expectEqual(@as(usize, 3), scoreLevel(&p_skew, .argmax));
    try std.testing.expectEqual(@as(usize, 1), scoreLevel(&p_skew, .median));

    const names = [_][]const u8{ "a", "b", "idk" };
    const descs = [_]?[]const u8{ "Alpha", "Beta", "I don't know." };
    const idk = try abstainOptionIndex(a, &names, &descs);
    try std.testing.expectEqual(@as(?usize, 2), idk);

    // Best other is 0.4 out of 0.7 (0.571); below 0.6 triggers abstain.
    const p_choice = [_]f64{ 0.4, 0.3, 0.3 };
    try std.testing.expectEqual(@as(usize, 0), choiceIndex(&p_choice, idk, null));
    try std.testing.expectEqual(@as(usize, 0), choiceIndex(&p_choice, idk, 0.5));
    try std.testing.expectEqual(@as(usize, 2), choiceIndex(&p_choice, idk, 0.6));
}

test "resolveSlotPositions and packSet helpers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const off = [_]i32{ -4, -3, -2, -1, 0 };
    const pos = try resolveSlotPositions(a, &off, 10, 29);
    try std.testing.expectEqualSlices(u32, &.{ 25, 26, 27, 28, 29 }, pos);

    // Invalid: offset outside question length.
    try std.testing.expectError(error.InvalidSlotOffsets, resolveSlotPositions(a, &.{ -10, 0 }, 10, 29));
    // Invalid: not ending at 0.
    try std.testing.expectError(error.InvalidSlotOffsets, resolveSlotPositions(a, &.{ -2, -1 }, 10, 29));
    // Invalid: not strictly increasing.
    try std.testing.expectError(error.InvalidSlotOffsets, resolveSlotPositions(a, &.{ -1, -1, 0 }, 10, 29));
}

test "parseRequestJson parses all 7 primitive types" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const req_json =
        \\{
        \\  "state": {"msg": "Refund $42.50 from 2026-10-20"},
        \\  "questions": {
        \\    "q_noul": {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "Yes urgent", "false": "Not urgent"}},
        \\    "q_choice": {"type": "choice", "instructions": "Pick one.", "criteria": {"billing": "Billing", "tech": "Tech"}},
        \\    "q_multi": {"type": "choice", "multiple": true, "instructions": "Pick any.", "criteria": {"a": "A", "b": "B"}},
        \\    "q_score": {"type": "score", "instructions": "Rate it.", "criteria": ["Low", "Med", "High"]},
        \\    "q_text": {"type": "text", "instructions": "Quote msg."},
        \\    "q_num": {"type": "number", "instructions": "Amount?"},
        \\    "q_date": {"type": "date", "instructions": "Date?"},
        \\    "q_est": {"type": "number", "instructions": "Estimate.", "range": [0, 100], "step": 10, "unit": "USD"},
        \\    "q_box": {"type": "box", "instructions": "Where is the cat?"},
        \\    "q_boxes": {"type": "boxes", "instructions": "Every cat.", "max": 4}
        \\  }
        \\}
    ;
    const cfg: D1Config = .{};
    const req = try parseRequestJson(a, req_json, cfg);
    try std.testing.expect(req.state != null);
    try std.testing.expectEqual(@as(usize, 10), req.questions.len);
    try std.testing.expectEqual(QuestionType.noul, req.questions[0].qtype);
    try std.testing.expectEqual(QuestionType.choice, req.questions[1].qtype);
    try std.testing.expect(!req.questions[1].multiple);
    try std.testing.expectEqual(QuestionType.choice, req.questions[2].qtype);
    try std.testing.expect(req.questions[2].multiple);
    try std.testing.expectEqual(QuestionType.score, req.questions[3].qtype);
    try std.testing.expectEqual(QuestionType.text, req.questions[4].qtype);
    try std.testing.expectEqual(QuestionType.number_read, req.questions[5].qtype);
    try std.testing.expectEqual(QuestionType.date, req.questions[6].qtype);
    try std.testing.expectEqual(QuestionType.estimate, req.questions[7].qtype);
    try std.testing.expectEqual(@as(usize, 11), (try req.questions[7].estimateGrid()).size);
    try std.testing.expectEqual(QuestionType.box, req.questions[8].qtype);
    try std.testing.expectEqual(QuestionType.boxes, req.questions[9].qtype);
    try std.testing.expectEqual(@as(usize, 4), req.questions[9].boxesBlocks());
}

test "D1Config parsing and stringPaths" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cfg_json =
        \\{
        \\  "model_type": "lfm3_vl",
        \\  "d1_attention": "set",
        \\  "d1_codes": 2,
        \\  "d1_numbers": true,
        \\  "d1_set_size": 16,
        \\  "d1_vision_max_pixels": 1638400,
        \\  "bos_token_id": 124894,
        \\  "image_token_id": 125030,
        \\  "vision_start_token_id": 125009,
        \\  "vision_end_token_id": 125010
        \\}
    ;
    const cfg = try D1Config.parseJson(a, cfg_json);
    try std.testing.expectEqual(D1Attention.set, cfg.d1_attention);
    try std.testing.expectEqual(@as(u32, 2), cfg.d1_codes);
    try std.testing.expect(cfg.d1_numbers);
    try std.testing.expectEqual(@as(u32, 16), cfg.d1_set_size);
    try std.testing.expectEqual(@as(u64, 1638400), cfg.d1_vision_max_pixels);
    try std.testing.expectEqualStrings("<think></think>", cfg.defaultLead());

    const json_text = "{\n  \"a/b\": \"hello\",\n  \"items\": [\n    \"x~y\"\n  ]\n}";
    const paths = try stringPaths(a, json_text);
    try std.testing.expectEqual(@as(usize, 2), paths.len);
    try std.testing.expectEqualStrings("/a~1b", paths[0].path);
    try std.testing.expectEqualStrings("hello", json_text[paths[0].start..paths[0].end]);
    try std.testing.expectEqualStrings("/items/0", paths[1].path);
    try std.testing.expectEqualStrings("x~y", json_text[paths[1].start..paths[1].end]);
}

test "plainEscape breaks special tokens and tracks byte boundaries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const specials = [_][]const u8{ "<|im_end|>", "<image>" };
    const orig = "hi <|im_end|> ok";
    const res = try plainEscape(a, &specials, orig, true);
    try std.testing.expectEqualStrings("hi <\u{200b}|im_end|> ok", res.text);
    try std.testing.expectEqual(res.text.len + 1, res.boundaries.len);
    try std.testing.expectEqual(@as(usize, 0), res.boundaries[0]);
    try std.testing.expectEqual(orig.len, res.boundaries[res.text.len]);
    try std.testing.expectEqual(@as(usize, 4), res.boundaries[4]);
    try std.testing.expectEqual(@as(usize, 4), res.boundaries[7]);
}

test "parsing.py parity for writtenUnit, parseWrittenNumber, and parseDate" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // writtenUnit: word boundaries, case-insensitivity, % precedence, extended currencies
    try std.testing.expectEqualStrings("%", writtenUnit("12.5%").?);
    try std.testing.expectEqualStrings("CAD", writtenUnit("100 CAD").?);
    try std.testing.expect(writtenUnit("decade") == null);
    try std.testing.expect(writtenUnit("EUROPE") == null);
    try std.testing.expect(writtenUnit("AUDIT") == null);
    try std.testing.expectEqualStrings("EUR", writtenUnit("50 eur").?);
    try std.testing.expectEqualStrings("INR", writtenUnit("1000 inr").?);
    try std.testing.expectEqualStrings("NZD", writtenUnit("NZD 12.5").?);
    try std.testing.expectEqualStrings("R$", writtenUnit("R$ 10,50").?);
    try std.testing.expectEqualStrings("zł", writtenUnit("20 zł").?);
    try std.testing.expect(writtenUnit("$10 EUR") == null);

    // parseWrittenNumber: strict grammar
    try std.testing.expect(parseWrittenNumber(a, "(-5)", "", null) == null);
    try std.testing.expectEqual(@as(?f64, -5.0), parseWrittenNumber(a, "\u{2212}5", "", null));
    try std.testing.expect(parseWrittenNumber(a, "not a number 5", "", null) == null);
    try std.testing.expect(parseWrittenNumber(a, "50% off", "", null) == null);
    try std.testing.expect(parseWrittenNumber(a, "5k", "", null) == null);
    try std.testing.expectEqual(@as(?f64, 5000.0), parseWrittenNumber(a, "5k", "revenue", null));
    try std.testing.expectEqual(@as(?f64, 5000.0), parseWrittenNumber(a, "$5k", "", null));
    try std.testing.expect(parseWrittenNumber(a, "1,250", "", null) == null);
    try std.testing.expectEqual(@as(?f64, 1234.5678), parseWrittenNumber(a, "1234,5678", "", null));
    try std.testing.expect(parseWrittenNumber(a, "1,23,456", "", null) == null);
    try std.testing.expect(parseWrittenNumber(a, "1.2.3", "", null) == null);
    try std.testing.expectEqual(@as(?f64, 1234.0), parseWrittenNumber(a, "1.234", "total EUR 9,50", null));
    try std.testing.expectEqual(@as(?f64, 1234.0), parseWrittenNumber(a, "1.234", "<?xml version=\"1.0\"?> locale=de", null));
    try std.testing.expectEqual(@as(?f64, 123456.0), parseWrittenNumber(a, "1,23,456", "INR", null));
    try std.testing.expectEqual(@as(?f64, 1234.5), parseWrittenNumber(a, "1\u{00a0}234,5", "EUR 9,99", null));
    try std.testing.expectEqual(@as(?f64, 1234.5), parseWrittenNumber(a, "1\u{2019}234.5", "CHF 9.99", null));
    try std.testing.expect(parseWrittenNumber(a, "5 Billion", "", null) == null);
    try std.testing.expectEqual(@as(?f64, 5e9), parseWrittenNumber(a, "5 billion", "", null));
    try std.testing.expectEqual(@as(?f64, 2.5e6), parseWrittenNumber(a, "2,5 mln", "EUR 9,99", null));
    try std.testing.expectEqual(@as(?f64, 1.25e6), parseWrittenNumber(a, "1.25 млн.", "USD", null));

    // parseDate: ISO, timed+TZ, invalid rejection, numeric + order + 2-digit century, CJK, multilingual word
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "2026-10-20", "").?);
    try std.testing.expect(parseDate(a, "2026-99-99", "") == null);
    try std.testing.expect(parseDate(a, "2026-02-29", "") == null);
    try std.testing.expectEqualStrings("2024-02-29", parseDate(a, "2024-02-29", "").?);
    try std.testing.expectEqualStrings("2026-10-20T14:30:00+00:00", parseDate(a, "2026-10-20T14:30:00Z", "").?);
    try std.testing.expectEqualStrings("2026-10-20T09:05:00", parseDate(a, "2026-10-20 9:05", "").?);
    try std.testing.expectEqualStrings("2026-10-20T09:05:01.500000", parseDate(a, "2026-10-20T09:05:01.5", "").?);
    try std.testing.expect(parseDate(a, "2026-10-20 trailing", "") == null);
    try std.testing.expect(parseDate(a, "03/04/2026", "") == null);
    try std.testing.expectEqualStrings("2026-04-03", parseDate(a, "03/04/2026", "date format: dd/mm/yyyy").?);
    try std.testing.expectEqualStrings("2026-03-04", parseDate(a, "03/04/2026", "locale=en-US").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "20/10/26", "filed 19/09/2026").?);
    try std.testing.expect(parseDate(a, "20/10/26", "") == null);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "2026年10月20日", "").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "Tue, 20 octobre 2026", "").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "segunda-feira, 20 de outubro de 2026", "").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "20 октября 2026", "").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "October 20th, 2026", "").?);

    // Wave 4C delta edge cases: double-timestamp, frac seconds, -00:00, Latin Ext-A upper, º/ª, U+200B, °\b, XML decl, NBSP locale
    try std.testing.expect(parseDate(a, "2026-10-20 14:30 15:00", "") == null);
    try std.testing.expect(parseDate(a, "2026-10-20 14:30T15:00", "") == null);
    try std.testing.expectEqualStrings("2026-10-20T14:30:00+00:00", parseDate(a, "2026-10-20T14:30:00.000Z", "").?);
    try std.testing.expectEqualStrings("2026-10-20T14:30:00.123456+00:00", parseDate(a, "2026-10-20T14:30:00.123456789Z", "").?);
    try std.testing.expectEqualStrings("2026-10-20T14:30:00+00:00", parseDate(a, "2026-10-20T14:30:00.0000009Z", "").?);
    try std.testing.expectEqualStrings("2026-10-20T14:30:00+00:00", parseDate(a, "2026-10-20T14:30:00-00:00", "").?);
    try std.testing.expectEqualStrings("2026-10-20", parseDate(a, "20 PAŹDZIERNIKA 2026", "").?);
    try std.testing.expectEqualStrings("2026-09-20", parseDate(a, "20 WRZEŚNIA 2026", "").?);
    try std.testing.expectEqualStrings("2026-01-20", parseDate(a, "20 STYCZEŃ 2026", "").?);
    try std.testing.expectEqualStrings("2026-04-20", parseDate(a, "20 KWIECIEŃ 2026", "").?);
    try std.testing.expectEqualStrings("2026-08-20", parseDate(a, "20 SIERPIEŃ 2026", "").?);
    try std.testing.expectEqualStrings("2026-12-20", parseDate(a, "20 GRUDZIEŃ 2026", "").?);
    try std.testing.expectEqualStrings("2026-05-01", parseDate(a, "1º de maio de 2026", "").?);
    try std.testing.expectEqualStrings("2026-05-01", parseDate(a, "1ª maio 2026", "").?);
    try std.testing.expect(parseWrittenNumber(a, "100\u{200b}", "", null) == null);
    try std.testing.expect(parseDate(a, "2026-10-20\u{200b}", "") == null);
    try std.testing.expect(parseDate(a, "1° maggio 2026", "") == null);
    try std.testing.expectEqual(@as(?f64, 1234.0), parseWrittenNumber(a, "1.234", "<?bad> 9,50 ?>", null));
    try std.testing.expectEqual(@as(?f64, 1234.0), parseWrittenNumber(a, "1.234", "locale\u{00a0}=\u{00a0}de", null));
}

test "d1 validation hardening: fmtG, optionCodes, estimateGrid, Calibration, D1Config, noul" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // fmtG matches Python {v:g}
    try std.testing.expectEqualStrings("1.23457", try fmtG(a, 1.234567));
    try std.testing.expectEqualStrings("123457", try fmtG(a, 123456.7));
    try std.testing.expectEqualStrings("1e-05", try fmtG(a, 1e-5));
    try std.testing.expectEqualStrings("1e+06", try fmtG(a, 999999.5));
    try std.testing.expectEqualStrings("0", try fmtG(a, 0.0));

    // appendPyFloat sci notation
    var fbuf: std.ArrayList(u8) = .empty;
    try appendPyFloat(a, &fbuf, 1e-5);
    try std.testing.expectEqualStrings("1e-05", fbuf.items);

    // optionCodes > 702 under scheme 2 errors loudly
    const many = try a.alloc([]const u8, 703);
    for (many) |*s| s.* = "item";
    try std.testing.expectError(error.TooManyOptions, optionCodes(a, many, 2));

    // abstainOptionIndex empty desc falls back to name
    const names = [_][]const u8{ "ok", "i don't know" };
    const descs = [_]?[]const u8{ "fine", "" };
    try std.testing.expectEqual(@as(?usize, 1), try abstainOptionIndex(a, &names, &descs));

    // estimateGrid clamps huge ratio safely and parseQuestion rejects non-finite
    const cfg: D1Config = .{};
    const q_big: Question = .{ .name = "x", .qtype = .estimate, .instructions = "x", .low = 0, .high = 1e20, .step = 1e-20 };
    try std.testing.expectEqual(@as(usize, 128), (try q_big.estimateGrid()).size);
    try std.testing.expectError(error.InvalidEstimateRange, parseRequestJson(a, "{\"questions\":{\"x\":{\"type\":\"number\",\"instructions\":\"x\",\"range\":[-1e308,1e308]}}}", cfg));

    // noul empty criteria {} stays false
    const req_noul = try parseRequestJson(a, "{\"questions\":{\"x\":{\"type\":\"noul\",\"instructions\":\"ok?\",\"criteria\":{}}}}", cfg);
    try std.testing.expect(!req_noul.questions[0].noul_has_criteria);

    // strict validation on multiple, unit, boxes max:null, Calibration, D1Config
    try std.testing.expectError(error.InvalidQuestionMultiple, parseRequestJson(a, "{\"questions\":{\"x\":{\"type\":\"choice\",\"instructions\":\"x\",\"criteria\":{\"a\":\"a\"},\"multiple\":\"yes\"}}}", cfg));
    try std.testing.expectError(error.InvalidQuestionUnit, parseRequestJson(a, "{\"questions\":{\"x\":{\"type\":\"number\",\"instructions\":\"x\",\"unit\":5}}}", cfg));
    try std.testing.expectError(error.InvalidBoxesMax, parseRequestJson(a, "{\"questions\":{\"x\":{\"type\":\"boxes\",\"instructions\":\"x\",\"max\":null}}}", cfg));
    try std.testing.expectError(error.InvalidCalibration, Calibration.parseJson(a, "{\"default\":0}"));
    try std.testing.expectError(error.InvalidCalibration, Calibration.parseJson(a, "{\"temperatures\":{\"noul\":-1}}"));
    try std.testing.expectError(error.InvalidD1Config, D1Config.parseJson(a, "{\"model_type\":123}"));
}

test "classifyServeLine handles empty, quit, requests, and malformed JSON" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectEqual(ServeLineKind.empty, classifyServeLine(a, ""));
    try std.testing.expectEqual(ServeLineKind.empty, classifyServeLine(a, "   \t\r\n  "));
    try std.testing.expectEqual(ServeLineKind.quit, classifyServeLine(a, "{\"cmd\":\"quit\"}"));
    try std.testing.expectEqual(ServeLineKind.quit, classifyServeLine(a, "  { \"cmd\" : \"quit\" } \r\n"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "{\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "{\"cmd\":\"quit\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "{\"cmd\":\"ping\"}"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "{\"cmd\":123}"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "{not valid json"));
    try std.testing.expectEqual(ServeLineKind.request, classifyServeLine(a, "[]"));
}
