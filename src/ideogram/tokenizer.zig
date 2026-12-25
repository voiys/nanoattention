//! Standalone Qwen3-VL byte-level BPE tokenizer loaded from HuggingFace `tokenizer.json`.
//! Supports optional NFC normalization via CoreFoundation (`fm_normalize_nfc`),
//! exact Qwen3-VL pre-tokenizer regex over Unicode 16.0.0 tables, both string and
//! pair-array BPE merge formats, and longest-first added/special token matching.
const std = @import("std");
const tables = @import("unicode_tables");
const Allocator = std.mem.Allocator;

extern fn fm_normalize_nfc(src: [*]const u8, src_len: usize, out_utf8: *?[*]u8, out_len: *usize) c_int;
extern fn fm_free_bytes(ptr: [*]u8) void;

pub const qwen3_vl_split_pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const replacement = "\u{FFFD}";

/// GPT-2 bytes_to_unicode mapping matching HuggingFace `ByteLevel`.
const byte_to_cp: [256]u21 = blk: {
    var t: [256]u21 = undefined;
    var n: u21 = 0;
    for (0..256) |b| {
        if ((b >= 0x21 and b <= 0x7E) or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF)) {
            t[b] = b;
        } else {
            t[b] = 256 + n;
            n += 1;
        }
    }
    break :blk t;
};

const cp_to_byte: [324]i16 = blk: {
    var t: [324]i16 = @splat(-1);
    for (byte_to_cp, 0..) |cp, b| t[cp] = b;
    break :blk t;
};

fn byteLevelDecode(a: Allocator, s: []const u8) ![]const u8 {
    const out = try a.alloc(u8, s.len);
    var n: usize = 0;
    var view = std.unicode.Utf8View.init(s) catch return s;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp >= cp_to_byte.len or cp_to_byte[cp] < 0) return s;
        out[n] = @intCast(cp_to_byte[cp]);
        n += 1;
    }
    return out[0..n];
}

fn countAsciiPrefix(bytes: []const u8) usize {
    var i: usize = 0;
    const V = @Vector(16, u8);
    while (i + 16 <= bytes.len) : (i += 16) {
        const chunk: V = bytes[i..][0..16].*;
        if (@reduce(.Max, chunk) >= 0x80) break;
    }
    while (i < bytes.len and bytes[i] < 0x80) : (i += 1) {}
    return i;
}

fn validUtf8(bytes: []const u8) bool {
    var i: usize = 0;
    while (i < bytes.len) {
        if (bytes[i] < 0x80) {
            i += 1 + countAsciiPrefix(bytes[i + 1 ..]);
            continue;
        }
        const b = bytes[i];
        const need: usize, const lo: u8, const hi: u8 = switch (b) {
            0xC2...0xDF => .{ 1, 0x80, 0xBF },
            0xE0 => .{ 2, 0xA0, 0xBF },
            0xE1...0xEC, 0xEE, 0xEF => .{ 2, 0x80, 0xBF },
            0xED => .{ 2, 0x80, 0x9F },
            0xF0 => .{ 3, 0x90, 0xBF },
            0xF1...0xF3 => .{ 3, 0x80, 0xBF },
            0xF4 => .{ 3, 0x80, 0x8F },
            else => return false,
        };
        if (i + need >= bytes.len) return false;
        if (bytes[i + 1] < lo or bytes[i + 1] > hi) return false;
        for (bytes[i + 2 ..][0 .. need - 1]) |c| if (c < 0x80 or c > 0xBF) return false;
        i += need + 1;
    }
    return true;
}

fn appendLossy(gpa: Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            const run = 1 + countAsciiPrefix(bytes[i + 1 ..]);
            try out.appendSlice(gpa, bytes[i..][0..run]);
            i += run;
            continue;
        }
        const need: usize, const lo: u8, const hi: u8 = switch (b) {
            0xC2...0xDF => .{ 1, 0x80, 0xBF },
            0xE0 => .{ 2, 0xA0, 0xBF },
            0xE1...0xEC, 0xEE, 0xEF => .{ 2, 0x80, 0xBF },
            0xED => .{ 2, 0x80, 0x9F },
            0xF0 => .{ 3, 0x90, 0xBF },
            0xF1...0xF3 => .{ 3, 0x80, 0xBF },
            0xF4 => .{ 3, 0x80, 0x8F },
            else => {
                try out.appendSlice(gpa, replacement);
                i += 1;
                continue;
            },
        };
        var k: usize = 1;
        while (k <= need) : (k += 1) {
            if (i + k >= bytes.len) break;
            const c = bytes[i + k];
            if (!(if (k == 1) c >= lo and c <= hi else c >= 0x80 and c <= 0xBF)) break;
        }
        if (k > need) {
            try out.appendSlice(gpa, bytes[i..][0 .. need + 1]);
            i += need + 1;
        } else {
            try out.appendSlice(gpa, replacement);
            i += k;
        }
    }
}

const Cp = struct { cp: u21, len: u3 };
inline fn cpAt(s: []const u8, i: usize) Cp {
    const b = s[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    if (b < 0xE0) return .{ .cp = (@as(u21, b & 0x1F) << 6) | (s[i + 1] & 0x3F), .len = 2 };
    if (b < 0xF0) return .{ .cp = (@as(u21, b & 0x0F) << 12) | (@as(u21, s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F), .len = 3 };
    return .{ .cp = (@as(u21, b & 0x07) << 18) | (@as(u21, s[i + 1] & 0x3F) << 12) | (@as(u21, s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F), .len = 4 };
}

const Class = tables.Class;

fn classSearch(cp: u21) Class {
    var lo: usize = 0;
    var hi: usize = tables.ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const r = tables.ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else return r.class;
    }
    return .other;
}

const ascii_class: [128]Class = blk: {
    @setEvalBranchQuota(100000);
    var t: [128]Class = undefined;
    for (&t, 0..) |*c, i| c.* = classSearch(i);
    break :blk t;
};

pub inline fn classOf(cp: u21) Class {
    return if (cp < 128) ascii_class[cp] else classSearch(cp);
}

fn runOf(s: []const u8, start: usize, class: Class) usize {
    var j = start;
    while (j < s.len) {
        const c = cpAt(s, j);
        if (classOf(c.cp) != class) break;
        j += c.len;
    }
    return j;
}

/// Exact hand-matched Qwen3-VL regex at byte offset `i` (< s.len) of valid UTF-8:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pieceEndQwen3VL(s: []const u8, i: usize) usize {
    const c0 = cpAt(s, i);
    const k0 = classOf(c0.cp);
    const j1 = i + c0.len;

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0.cp == '\'' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        const j2 = j1 + c1.len;
        switch (c1.cp) {
            's', 'S', 0x17F, 't', 'T', 'm', 'M', 'd', 'D' => return j2,
            'r', 'R', 'v', 'V' => if (j2 < s.len and (s[j2] == 'e' or s[j2] == 'E')) return j2 + 1,
            'l', 'L' => if (j2 < s.len and (s[j2] == 'l' or s[j2] == 'L')) return j2 + 1,
            else => {},
        }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (k0 == .letter) return runOf(s, j1, .letter);
    if (k0 != .number and c0.cp != '\r' and c0.cp != '\n' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (classOf(c1.cp) == .letter) return runOf(s, j1 + c1.len, .letter);
    }

    // \p{N} (single Unicode numeric codepoint)
    if (k0 == .number) return j1;

    // ' '?[^\s\p{L}\p{N}]+[\r\n]*
    var other_start: ?usize = null;
    if (k0 == .other) {
        other_start = j1;
    } else if (c0.cp == ' ' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (classOf(c1.cp) == .other) other_start = j1 + c1.len;
    }
    if (other_start) |start| {
        var j = runOf(s, start, .other);
        while (j < s.len and (s[j] == '\r' or s[j] == '\n')) j += 1;
        return j;
    }

    // \s*[\r\n]+ | \s+(?!\S) | \s+
    var j = j1;
    var last = i;
    var newline: ?usize = if (c0.cp == '\r' or c0.cp == '\n') i else null;
    while (j < s.len) {
        const c = cpAt(s, j);
        if (classOf(c.cp) != .space) break;
        if (c.cp == '\r' or c.cp == '\n') newline = j;
        last = j;
        j += c.len;
    }
    if (newline) |p| return p + 1;
    if (j == s.len) return j;
    if (last > i) return last;
    return j;
}

const Merge = struct { rank: u32, id: u32 };
pub const AddedToken = struct { content: []const u8, id: u32, special: bool, normalized: bool };

const Symbol = struct { c: u32, prev: i32, next: i32, len: u32 };
const Pending = struct {
    pos: u32,
    rank: u32,
    id: u32,
    fn before(x: Pending, y: Pending) bool {
        return x.rank < y.rank or (x.rank == y.rank and x.pos < y.pos);
    }
};

const Scratch = struct {
    symbols: std.ArrayList(Symbol) = .empty,
    heap: std.ArrayList(Pending) = .empty,
    fixed: std.ArrayList(u8) = .empty,

    fn deinit(self: *Scratch, gpa: Allocator) void {
        self.symbols.deinit(gpa);
        self.heap.deinit(gpa);
        self.fixed.deinit(gpa);
    }
};

const AddedSet = struct {
    tokens: []AddedToken = &.{}, // sorted longest-first
    first: [256]bool = @splat(false),

    fn longestAt(self: *const AddedSet, s: []const u8, i: usize) ?AddedToken {
        if (!self.first[s[i]]) return null;
        for (self.tokens) |t| {
            if (t.content.len <= s.len - i and std.mem.eql(u8, s[i..][0..t.content.len], t.content)) {
                return t;
            }
        }
        return null;
    }
};

fn addedLongerFirst(_: void, a: AddedToken, b: AddedToken) bool {
    return a.content.len > b.content.len;
}

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    byte_ids: [256]?u32 = @splat(null),
    use_nfc: bool = false,
    ignore_merges: bool = false,
    non_normalized: AddedSet = .{},
    normalized: AddedSet = .{},
    added: []AddedToken = &.{},
    pieces: []?[]const u8 = &.{},
    special: []bool = &.{},

    pub fn init(gpa: Allocator, json_bytes: []const u8) !Tokenizer {
        var self: Tokenizer = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer self.arena.deinit();
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        try self.load(tmp.allocator(), json_bytes);
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn vocabSize(self: *const Tokenizer) u32 {
        return @intCast(self.pieces.len);
    }

    pub fn addedId(self: *const Tokenizer, content: []const u8) ?u32 {
        for (self.added) |t| {
            if (std.mem.eql(u8, t.content, content)) return t.id;
        }
        return null;
    }

    pub fn isSpecial(self: *const Tokenizer, id: u32) bool {
        return id < self.special.len and self.special[id];
    }

    fn load(self: *Tokenizer, t: Allocator, json_bytes: []const u8) !void {
        const a = self.arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, t, json_bytes, .{ .allocate = .alloc_always });
        if (root != .object) return error.InvalidTokenizerJson;
        const o = root.object;

        if (o.get("normalizer")) |norm_v| {
            switch (norm_v) {
                .null => self.use_nfc = false,
                .object => |no| {
                    const ty = typeName(no) orelse return error.UnsupportedNormalizer;
                    if (std.mem.eql(u8, ty, "NFC")) {
                        self.use_nfc = true;
                    } else {
                        return error.UnsupportedNormalizer;
                    }
                },
                else => return error.UnsupportedNormalizer,
            }
        }

        try validatePreTokenizer(o.get("pre_tokenizer"));

        const model_v = o.get("model") orelse return error.InvalidTokenizerJson;
        if (model_v != .object) return error.InvalidTokenizerJson;
        const m = model_v.object;
        const model_ty = typeName(m) orelse return error.UnsupportedTokenizerModel;
        if (!std.mem.eql(u8, model_ty, "BPE")) return error.UnsupportedTokenizerModel;
        if (m.get("dropout")) |v| if (v != .null) return error.UnsupportedTokenizerModel;
        if (m.get("unk_token")) |v| if (v != .null) return error.UnsupportedTokenizerModel;
        if (m.get("byte_fallback")) |v| if (v != .null and (v != .bool or v.bool)) return error.UnsupportedTokenizerModel;
        if (m.get("ignore_merges")) |v| {
            if (v == .null) {
                self.ignore_merges = false;
            } else if (v == .bool) {
                self.ignore_merges = v.bool;
            } else {
                return error.InvalidTokenizerJson;
            }
        }

        const vocab_v = m.get("vocab") orelse return error.InvalidTokenizerJson;
        if (vocab_v != .object) return error.InvalidTokenizerJson;
        const vocab = vocab_v.object;

        var max_id: u32 = 0;
        var it = vocab.iterator();
        while (it.next()) |e| {
            const id = asId(e.value_ptr.*) orelse return error.InvalidTokenizerJson;
            max_id = @max(max_id, id);
        }

        const added_items: []const std.json.Value = if (o.get("added_tokens")) |av| blk: {
            if (av != .array) return error.InvalidTokenizerJson;
            break :blk av.array.items;
        } else &.{};

        for (added_items) |item| {
            if (item != .object) return error.InvalidTokenizerJson;
            const id = asId(item.object.get("id") orelse .null) orelse return error.InvalidTokenizerJson;
            max_id = @max(max_id, id);
        }

        const n_ids = @as(usize, max_id) + 1;
        self.pieces = try a.alloc(?[]const u8, n_ids);
        @memset(self.pieces, null);
        self.special = try a.alloc(bool, n_ids);
        @memset(self.special, false);

        try self.vocab.ensureTotalCapacity(a, @intCast(vocab.count()));
        it = vocab.iterator();
        while (it.next()) |e| {
            const id = asId(e.value_ptr.*).?;
            if (self.pieces[id] != null) return error.DuplicateVocabId;
            const raw = try byteLevelDecode(a, e.key_ptr.*);
            if (raw.ptr != e.key_ptr.*.ptr or e.key_ptr.*.len == 0) {
                self.pieces[id] = raw;
                self.vocab.putAssumeCapacity(raw, id);
                if (raw.len == 1 and (std.unicode.utf8CountCodepoints(e.key_ptr.*) catch 0) == 1) {
                    self.byte_ids[raw[0]] = id;
                }
            } else {
                self.pieces[id] = try a.dupe(u8, raw);
            }
        }

        const merges_v = m.get("merges") orelse return error.InvalidTokenizerJson;
        if (merges_v != .array) return error.InvalidTokenizerJson;
        try self.merges.ensureTotalCapacity(a, @intCast(merges_v.array.items.len));
        var joined: std.ArrayList(u8) = .empty;
        for (merges_v.array.items, 0..) |item, rank| {
            var left: []const u8 = undefined;
            var right: []const u8 = undefined;
            switch (item) {
                .array => |pair| {
                    if (pair.items.len != 2 or pair.items[0] != .string or pair.items[1] != .string) {
                        return error.InvalidMergeEntry;
                    }
                    left = pair.items[0].string;
                    right = pair.items[1].string;
                },
                .string => |s| {
                    var parts = std.mem.splitScalar(u8, s, ' ');
                    left = parts.next().?;
                    right = parts.next() orelse return error.InvalidMergeEntry;
                    if (parts.next() != null) return error.InvalidMergeEntry;
                },
                else => return error.InvalidMergeEntry,
            }
            const l = asId(vocab.get(left) orelse .null) orelse return error.InvalidMergeEntry;
            const r = asId(vocab.get(right) orelse .null) orelse return error.InvalidMergeEntry;
            joined.clearRetainingCapacity();
            try joined.appendSlice(t, left);
            try joined.appendSlice(t, right);
            const id = asId(vocab.get(joined.items) orelse .null) orelse return error.InvalidMergeEntry;
            self.merges.putAssumeCapacity(pairKey(l, r), .{ .rank = @intCast(rank), .id = id });
        }

        var added_list: std.ArrayList(AddedToken) = .empty;
        var non_norm: std.ArrayList(AddedToken) = .empty;
        var norm: std.ArrayList(AddedToken) = .empty;
        for (added_items) |item| {
            const ao = item.object;
            const content_v = ao.get("content") orelse return error.InvalidAddedToken;
            if (content_v != .string) return error.InvalidAddedToken;
            if (content_v.string.len == 0) continue;
            for ([_][]const u8{ "single_word", "lstrip", "rstrip" }) |key| {
                if (ao.get(key)) |v| if (v != .bool or v.bool) return error.UnsupportedAddedTokenOption;
            }
            const id = asId(ao.get("id") orelse .null) orelse return error.InvalidAddedToken;
            const is_special = if (ao.get("special")) |v| (v == .bool and v.bool) else false;
            const is_normalized = if (ao.get("normalized")) |v| (v == .bool and v.bool) else !is_special;
            const content = try a.dupe(u8, content_v.string);
            for (added_list.items) |prev| {
                if (std.mem.eql(u8, prev.content, content)) return error.DuplicateAddedToken;
            }
            const tok: AddedToken = .{
                .content = content,
                .id = id,
                .special = is_special,
                .normalized = is_normalized,
            };
            try added_list.append(a, tok);
            try (if (is_normalized) &norm else &non_norm).append(a, tok);
            self.pieces[id] = content;
            if (is_special) self.special[id] = true;
        }

        std.mem.sort(AddedToken, non_norm.items, {}, addedLongerFirst);
        std.mem.sort(AddedToken, norm.items, {}, addedLongerFirst);
        self.added = added_list.items;
        self.non_normalized = .{ .tokens = non_norm.items };
        self.normalized = .{ .tokens = norm.items };
        for (self.non_normalized.tokens) |tk| self.non_normalized.first[tk.content[0]] = true;
        for (self.normalized.tokens) |tk| self.normalized.first[tk.content[0]] = true;
    }

    /// Encodes `text` into token IDs (caller owns the returned slice).
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text_in: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        var sc: Scratch = .{};
        defer sc.deinit(gpa);

        var text = text_in;
        if (!validUtf8(text)) {
            try appendLossy(gpa, &sc.fixed, text);
            text = sc.fixed.items;
        }

        // First split on non-normalized added/special tokens verbatim (never NFC-normalized).
        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.non_normalized.longestAt(text, i)) |tok| {
                try self.encodeNormalSpan(gpa, text[start..i], &sc, &out);
                try out.append(gpa, tok.id);
                i += tok.content.len;
                start = i;
            } else {
                i += 1;
            }
        }
        try self.encodeNormalSpan(gpa, text[start..], &sc, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Formats and encodes `<|im_start|>user\n{prompt}<|im_end|>\n` (plus `<|im_start|>assistant\n` when requested).
    pub fn encodeChatPrompt(self: *const Tokenizer, gpa: Allocator, prompt: []const u8, add_generation_prompt: bool) ![]u32 {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        try buf.appendSlice(gpa, "<|im_start|>user\n");
        try buf.appendSlice(gpa, prompt);
        try buf.appendSlice(gpa, "<|im_end|>\n");
        if (add_generation_prompt) {
            try buf.appendSlice(gpa, "<|im_start|>assistant\n");
        }
        return self.encode(gpa, buf.items);
    }

    /// Decodes token IDs back to UTF-8 bytes (caller owns the returned slice).
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const u32) ![]u8 {
        return self.decodeOpts(gpa, ids, false);
    }

    pub fn decodeOpts(self: *const Tokenizer, gpa: Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(gpa);
        for (ids) |id| {
            if (skip_special and self.isSpecial(id)) continue;
            if (id < self.pieces.len) {
                if (self.pieces[id]) |p| try raw.appendSlice(gpa, p);
            }
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try appendLossy(gpa, &out, raw.items);
        return out.toOwnedSlice(gpa);
    }

    fn encodeNormalSpan(self: *const Tokenizer, gpa: Allocator, span: []const u8, sc: *Scratch, out: *std.ArrayList(u32)) !void {
        if (span.len == 0) return;

        var norm_ptr: ?[*]u8 = null;
        var text = span;
        if (self.use_nfc) {
            var norm_len: usize = 0;
            if (fm_normalize_nfc(span.ptr, span.len, &norm_ptr, &norm_len) == 0) {
                return error.UnicodeNormalizeFailed;
            }
            text = norm_ptr.?[0..norm_len];
        }
        defer if (norm_ptr) |p| fm_free_bytes(p);

        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.normalized.longestAt(text, i)) |tok| {
                try self.pretokenizeAndBpe(gpa, text[start..i], sc, out);
                try out.append(gpa, tok.id);
                i += tok.content.len;
                start = i;
            } else {
                i += 1;
            }
        }
        try self.pretokenizeAndBpe(gpa, text[start..], sc, out);
    }

    fn pretokenizeAndBpe(self: *const Tokenizer, gpa: Allocator, text: []const u8, sc: *Scratch, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const end = pieceEndQwen3VL(text, i);
            try self.bpe(gpa, text[i..end], sc, out);
            i = end;
        }
    }

    fn bpe(self: *const Tokenizer, gpa: Allocator, word: []const u8, sc: *Scratch, out: *std.ArrayList(u32)) !void {
        if (word.len == 0) return;
        if (self.ignore_merges) {
            if (self.vocab.get(word)) |id| return out.append(gpa, id);
        }
        const syms = &sc.symbols;
        syms.clearRetainingCapacity();
        for (word) |b| {
            const id = self.byte_ids[b] orelse continue;
            const n: i32 = @intCast(syms.items.len);
            if (n > 0) syms.items[@intCast(n - 1)].next = n;
            try syms.append(gpa, .{ .c = id, .prev = n - 1, .next = -1, .len = 1 });
        }

        const s = syms.items;
        const heap = &sc.heap;
        heap.clearRetainingCapacity();
        if (s.len > 1) {
            for (0..s.len - 1) |idx| {
                if (self.merges.get(pairKey(s[idx].c, s[idx + 1].c))) |mg| {
                    try heapPush(gpa, heap, .{ .pos = @intCast(idx), .rank = mg.rank, .id = mg.id });
                }
            }
        }
        while (heapPop(heap)) |top| {
            const cur = &s[top.pos];
            if (cur.len == 0 or cur.next == -1) continue;
            const next_pos: usize = @intCast(cur.next);
            const right = s[next_pos];
            const target = self.merges.get(pairKey(cur.c, right.c)) orelse continue;
            if (target.id != top.id or target.rank != top.rank) continue;

            cur.c = top.id;
            cur.len += right.len;
            cur.next = right.next;
            s[next_pos].len = 0;
            if (right.next >= 0 and right.next < s.len) {
                s[@intCast(right.next)].prev = @intCast(top.pos);
            }
            if (cur.prev >= 0) {
                const prev_pos: usize = @intCast(cur.prev);
                if (self.merges.get(pairKey(s[prev_pos].c, cur.c))) |mg| {
                    try heapPush(gpa, heap, .{ .pos = @intCast(prev_pos), .rank = mg.rank, .id = mg.id });
                }
            }
            if (cur.next >= 0 and cur.next < s.len) {
                if (self.merges.get(pairKey(cur.c, s[@intCast(cur.next)].c))) |mg| {
                    try heapPush(gpa, heap, .{ .pos = top.pos, .rank = mg.rank, .id = mg.id });
                }
            }
        }
        for (s) |sym| {
            if (sym.len != 0) try out.append(gpa, sym.c);
        }
    }
};

fn validatePreTokenizer(pt_opt: ?std.json.Value) !void {
    const pt = pt_opt orelse return error.UnsupportedPreTokenizer;
    if (pt != .object) return error.UnsupportedPreTokenizer;
    const ty = typeName(pt.object) orelse return error.UnsupportedPreTokenizer;
    if (!std.mem.eql(u8, ty, "Sequence")) return error.UnsupportedPreTokenizer;
    const list_v = pt.object.get("pretokenizers") orelse return error.UnsupportedPreTokenizer;
    if (list_v != .array or list_v.array.items.len != 2) return error.UnsupportedPreTokenizer;

    const first = list_v.array.items[0];
    const second = list_v.array.items[1];
    if (first != .object or second != .object) return error.UnsupportedPreTokenizer;
    const t0 = typeName(first.object) orelse return error.UnsupportedPreTokenizer;
    const t1 = typeName(second.object) orelse return error.UnsupportedPreTokenizer;
    if (!std.mem.eql(u8, t0, "Split") or !std.mem.eql(u8, t1, "ByteLevel")) {
        return error.UnsupportedPreTokenizer;
    }

    const pat_v = first.object.get("pattern") orelse return error.UnsupportedPreTokenizer;
    if (pat_v != .object) return error.UnsupportedPreTokenizer;
    const regex_v = pat_v.object.get("Regex") orelse return error.UnsupportedPreTokenizer;
    if (regex_v != .string or !std.mem.eql(u8, regex_v.string, qwen3_vl_split_pattern)) {
        return error.UnsupportedPreTokenizer;
    }
    if (first.object.get("behavior")) |bv| {
        if (bv != .string or !std.mem.eql(u8, bv.string, "Isolated")) return error.UnsupportedPreTokenizer;
    }
    if (first.object.get("invert")) |iv| {
        if (iv != .bool or iv.bool) return error.UnsupportedPreTokenizer;
    }
    if (second.object.get("add_prefix_space")) |ap| {
        if (ap != .bool or ap.bool) return error.UnsupportedPreTokenizer;
    }
}

fn pairKey(l: u32, r: u32) u64 {
    return (@as(u64, l) << 32) | r;
}

fn typeName(o: std.json.ObjectMap) ?[]const u8 {
    const v = o.get("type") orelse return null;
    return if (v == .string) v.string else null;
}

fn asId(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

fn heapPush(gpa: Allocator, heap: *std.ArrayList(Pending), item: Pending) !void {
    try heap.append(gpa, item);
    const h = heap.items;
    var i = h.len - 1;
    while (i > 0) {
        const parent = (i - 1) / 2;
        if (!h[i].before(h[parent])) break;
        std.mem.swap(Pending, &h[i], &h[parent]);
        i = parent;
    }
}

fn heapPop(heap: *std.ArrayList(Pending)) ?Pending {
    const h = heap.items;
    if (h.len == 0) return null;
    const top = h[0];
    h[0] = h[h.len - 1];
    heap.items.len -= 1;
    const n = heap.items.len;
    var i: usize = 0;
    while (true) {
        const l = 2 * i + 1;
        if (l >= n) break;
        var best = l;
        if (l + 1 < n and h[l + 1].before(h[l])) best = l + 1;
        if (!h[best].before(h[i])) break;
        std.mem.swap(Pending, &h[i], &h[best]);
        i = best;
    }
    return top;
}
