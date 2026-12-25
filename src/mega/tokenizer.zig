//! Native Hugging Face tokenizer (a checkpoint's tokenizer.json): byte-level BPE
//! with added tokens. Encoding and decoding are identical to the `tokenizers`
//! library (0.23.3) for every file it accepts; tools/nano_tokenizer_check.py is
//! the evidence. Anything in the file this code does not implement is an
//! error naming the feature (`Diagnostic`), never silently different ids.
//!
//! Encode: input bytes (invalid UTF-8 -> U+FFFD per maximal invalid subpart,
//! as Python's "replace" and Rust's from_utf8_lossy) -> split on added tokens
//! (leftmost-longest; non-normalized tokens first, then normalized ones in the
//! gaps; there is no normalizer) -> the pre-tokenizer regex, matched by hand
//! over Unicode 16.0.0 classes (unicode_tables.zig, the version the library's
//! Oniguruma uses) -> byte-level -> BPE (lowest merge rank first, leftmost on
//! ties; `ignore_merges` looks the whole word up first).
const std = @import("std");
const tables = @import("unicode_tables.zig");
const Allocator = std.mem.Allocator;

/// Supported pre-tokenizer regexes (Llama 3 / LFM3, o200k_base / Inkling 2 Mini, and Qwen4).
pub const split_pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const o200k_split_pattern = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const tekken_split_pattern = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const qwen4_split_pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const SplitPattern = enum { llama3, o200k, qwen4, tekken };
pub const Mode = enum { byte_level, metaspace };
pub const PrependScheme = enum { first, always, never };

pub const replacement = "\u{FFFD}";

pub const Diagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }
    fn fail(self: *Diagnostic, comptime fmt: []const u8, args: anytype) error{UnsupportedTokenizer} {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
        return error.UnsupportedTokenizer;
    }
};

/// GPT-2 bytes_to_unicode: printable Latin-1 bytes map to themselves, the rest to 256 + n.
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

/// Bytes of a token string through the ByteLevel decoder: every character mapped
/// back to its byte, or (if any character is outside the byte alphabet) the
/// string's own UTF-8, as tokenizers' ByteLevel::decode_chain does.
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

// ---- UTF-8 ----

/// Counts the leading contiguous ASCII bytes (< 0x80) using a 16-byte SIMD check.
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

/// Append `bytes` as UTF-8, each maximal invalid subpart replaced by U+FFFD (the
/// Unicode-recommended practice: Python's "replace", Rust's from_utf8_lossy).
/// With `final` false an incomplete, so far valid sequence at the end is left
/// unconsumed. Returns the bytes consumed.
pub fn appendLossy(gpa: Allocator, out: *std.ArrayList(u8), bytes: []const u8, final: bool) !usize {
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
            if (i + k >= bytes.len) {
                if (!final) return i;
                break;
            }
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
    return i;
}

pub fn validUtf8(bytes: []const u8) bool {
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

const Cp = struct { cp: u21, len: u3 };

/// Decode at `i` of known-valid UTF-8.
inline fn cpAt(s: []const u8, i: usize) Cp {
    const b = s[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    if (b < 0xE0) return .{ .cp = (@as(u21, b & 0x1F) << 6) | (s[i + 1] & 0x3F), .len = 2 };
    if (b < 0xF0) return .{ .cp = (@as(u21, b & 0x0F) << 12) | (@as(u21, s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F), .len = 3 };
    return .{ .cp = (@as(u21, b & 0x07) << 18) | (@as(u21, s[i + 1] & 0x3F) << 12) | (@as(u21, s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F), .len = 4 };
}

// ---- the pre-tokenizer regex ----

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

/// End of the regex match starting at `i` (< s.len) of valid UTF-8. Alternatives
/// in order, each with the backtracking Oniguruma would do; every position has
/// a match, so successive matches tile the input (behaviour Isolated).
pub fn pieceEnd(s: []const u8, i: usize) usize {
    const c0 = cpAt(s, i);
    const k0 = classOf(c0.cp);
    const j1 = i + c0.len;
    // (?i:'s|'t|'re|'ve|'m|'ll|'d): ASCII case pairs, and U+017F (long s) folds to s.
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
    // \p{N}{1,3}
    if (k0 == .number) {
        var j = j1;
        var n: usize = 1;
        while (n < 3 and j < s.len) : (n += 1) {
            const c = cpAt(s, j);
            if (classOf(c.cp) != .number) break;
            j += c.len;
        }
        return j;
    }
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
    // c0 is whitespace. Its run is [i, j); `last` starts the run's last character.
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
    // \s*[\r\n]+: \s* backs off to the run's last CR or LF, which ends the match.
    if (newline) |p| return p + 1;
    // \s+(?!\S): the whole run at the end of input, else all but its last character.
    if (j == s.len) return j;
    if (last > i) return last;
    // \s+
    return j;
}

const O200kClass = tables.O200kClass;

fn o200kClassSearch(cp: u21) O200kClass {
    var lo: usize = 0;
    var hi: usize = tables.o200k_ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const r = tables.o200k_ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else return r.class;
    }
    return .other;
}
const ascii_o200k_class: [128]O200kClass = blk: {
    @setEvalBranchQuota(100000);
    var t: [128]O200kClass = undefined;
    for (&t, 0..) |*c, i| c.* = o200kClassSearch(i);
    break :blk t;
};
pub inline fn o200kClassOf(cp: u21) O200kClass {
    return if (cp < 128) ascii_o200k_class[cp] else o200kClassSearch(cp);
}

inline fn isO200kLetter(k: O200kClass) bool {
    return k == .upper or k == .lower or k == .other_letter;
}
inline fn isO200kA(k: O200kClass) bool {
    return k == .upper or k == .other_letter or k == .mark;
}
inline fn isO200kB(k: O200kClass) bool {
    return k == .lower or k == .other_letter or k == .mark;
}
inline fn isO200kPrefix(cp: u21, k: O200kClass) bool {
    return cp != '\r' and cp != '\n' and !isO200kLetter(k) and k != .number;
}
inline fn isO200kNonWordNonSpace(k: O200kClass) bool {
    return k == .other or k == .mark;
}

fn matchContraction(s: []const u8, i: usize) ?usize {
    if (i >= s.len) return null;
    const c0 = cpAt(s, i);
    const j1 = i + c0.len;
    if (c0.cp != '\'' or j1 >= s.len) return null;
    const c1 = cpAt(s, j1);
    const j2 = j1 + c1.len;
    switch (c1.cp) {
        's', 'S', 0x17F, 't', 'T', 'm', 'M', 'd', 'D' => return j2,
        'r', 'R', 'v', 'V' => if (j2 < s.len and (s[j2] == 'e' or s[j2] == 'E')) return j2 + 1,
        'l', 'L' => if (j2 < s.len and (s[j2] == 'l' or s[j2] == 'L')) return j2 + 1,
        else => {},
    }
    return null;
}

/// Greedy `A* B+` where A = Lu|Lt|Lm|Lo|M and B = Ll|Lm|Lo|M, with backtracking on `A*`.
fn matchABPlus(s: []const u8, start: usize) ?usize {
    var a_end = start;
    var last_b_end: ?usize = null;
    while (a_end < s.len) {
        const c = cpAt(s, a_end);
        const k = o200kClassOf(c.cp);
        if (!isO200kA(k)) break;
        const next_end = a_end + c.len;
        if (isO200kB(k)) last_b_end = next_end;
        a_end = next_end;
    }
    if (a_end < s.len and isO200kB(o200kClassOf(cpAt(s, a_end).cp))) {
        var b_end = a_end;
        while (b_end < s.len) {
            const c = cpAt(s, b_end);
            if (!isO200kB(o200kClassOf(c.cp))) break;
            b_end += c.len;
        }
        return b_end;
    }
    return last_b_end;
}

/// Greedy `A+ B*` where A = Lu|Lt|Lm|Lo|M and B = Ll|Lm|Lo|M.
fn matchAPlusBStar(s: []const u8, start: usize) ?usize {
    var a_end = start;
    while (a_end < s.len) {
        const c = cpAt(s, a_end);
        if (!isO200kA(o200kClassOf(c.cp))) break;
        a_end += c.len;
    }
    if (a_end == start) return null;
    var b_end = a_end;
    while (b_end < s.len) {
        const c = cpAt(s, b_end);
        if (!isO200kB(o200kClassOf(c.cp))) break;
        b_end += c.len;
    }
    return b_end;
}

/// Exact hand-matched `o200k_base` Split regex starting at `i` (< s.len) of valid UTF-8.
pub fn pieceEndO200k(s: []const u8, i: usize) usize {
    const c0 = cpAt(s, i);
    const k0 = o200kClassOf(c0.cp);
    const j1 = i + c0.len;

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (isO200kPrefix(c0.cp, k0) and j1 < s.len) {
        if (matchABPlus(s, j1)) |end| return matchContraction(s, end) orelse end;
    }
    if (matchABPlus(s, i)) |end| return matchContraction(s, end) orelse end;

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (isO200kPrefix(c0.cp, k0) and j1 < s.len) {
        if (matchAPlusBStar(s, j1)) |end| return matchContraction(s, end) orelse end;
    }
    if (matchAPlusBStar(s, i)) |end| return matchContraction(s, end) orelse end;

    // Alt 3: \p{N}{1,3}
    if (k0 == .number) {
        var j = j1;
        var n: usize = 1;
        while (n < 3 and j < s.len) : (n += 1) {
            const c = cpAt(s, j);
            if (o200kClassOf(c.cp) != .number) break;
            j += c.len;
        }
        return j;
    }

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    var other_start: ?usize = null;
    if (isO200kNonWordNonSpace(k0)) {
        other_start = j1;
    } else if (c0.cp == ' ' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (isO200kNonWordNonSpace(o200kClassOf(c1.cp))) other_start = j1 + c1.len;
    }
    if (other_start) |start| {
        var j = start;
        while (j < s.len) {
            const c = cpAt(s, j);
            if (!isO200kNonWordNonSpace(o200kClassOf(c.cp))) break;
            j += c.len;
        }
        while (j < s.len and (s[j] == '\r' or s[j] == '\n' or s[j] == '/')) j += 1;
        return j;
    }

    // Alts 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
    var j = j1;
    var last = i;
    var newline: ?usize = if (c0.cp == '\r' or c0.cp == '\n') i else null;
    while (j < s.len) {
        const c = cpAt(s, j);
        if (o200kClassOf(c.cp) != .space) break;
        if (c.cp == '\r' or c.cp == '\n') newline = j;
        last = j;
        j += c.len;
    }
    if (newline) |p| return p + 1;
    if (j == s.len) return j;
    if (last > i) return last;
    return j;
}

/// Exact hand-matched Tekken (Mistral / NemoChonk) Split regex starting at `i` (< s.len) of valid UTF-8.
pub fn pieceEndTekken(s: []const u8, i: usize) usize {
    const c0 = cpAt(s, i);
    const k0 = o200kClassOf(c0.cp);
    const j1 = i + c0.len;

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    if (isO200kPrefix(c0.cp, k0) and j1 < s.len) {
        if (matchABPlus(s, j1)) |end| return end;
    }
    if (matchABPlus(s, i)) |end| return end;

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    if (isO200kPrefix(c0.cp, k0) and j1 < s.len) {
        if (matchAPlusBStar(s, j1)) |end| return end;
    }
    if (matchAPlusBStar(s, i)) |end| return end;

    // Alt 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} (right-aligned groups of 3 digits).
    if (k0 == .number) {
        var total_digits: usize = 1;
        var scan = j1;
        while (scan < s.len) {
            const c = cpAt(s, scan);
            if (o200kClassOf(c.cp) != .number) break;
            scan += c.len;
            total_digits += 1;
        }
        const rem = total_digits % 3;
        const take: usize = if (rem == 0) 3 else rem;
        var j = j1;
        var n: usize = 1;
        while (n < take and j < s.len) : (n += 1) {
            j += cpAt(s, j).len;
        }
        return j;
    }

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    var other_start: ?usize = null;
    if (isO200kNonWordNonSpace(k0)) {
        other_start = j1;
    } else if (c0.cp == ' ' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (isO200kNonWordNonSpace(o200kClassOf(c1.cp))) other_start = j1 + c1.len;
    }
    if (other_start) |start| {
        var j = start;
        while (j < s.len) {
            const c = cpAt(s, j);
            if (!isO200kNonWordNonSpace(o200kClassOf(c.cp))) break;
            j += c.len;
        }
        while (j < s.len and (s[j] == '\r' or s[j] == '\n' or s[j] == '/')) j += 1;
        return j;
    }

    // Alts 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
    var j = j1;
    var last = i;
    var newline: ?usize = if (c0.cp == '\r' or c0.cp == '\n') i else null;
    while (j < s.len) {
        const c = cpAt(s, j);
        if (o200kClassOf(c.cp) != .space) break;
        if (c.cp == '\r' or c.cp == '\n') newline = j;
        last = j;
        j += c.len;
    }
    if (newline) |p| return p + 1;
    if (j == s.len) return j;
    if (last > i) return last;
    return j;
}

inline fn isQwen4LetterOrMark(k: O200kClass) bool {
    return isO200kLetter(k) or k == .mark;
}

/// Exact hand-matched Qwen4 Split regex starting at `i` (< s.len) of valid UTF-8.
pub fn pieceEndQwen4(s: []const u8, i: usize) usize {
    const c0 = cpAt(s, i);
    const k0 = o200kClassOf(c0.cp);
    const j1 = i + c0.len;

    if (matchContraction(s, i)) |end| return end;

    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    var word_start: ?usize = null;
    if (isQwen4LetterOrMark(k0)) {
        word_start = j1;
    } else if (c0.cp != '\r' and c0.cp != '\n' and !isO200kLetter(k0) and k0 != .number and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (isQwen4LetterOrMark(o200kClassOf(c1.cp))) word_start = j1 + c1.len;
    }
    if (word_start) |start| {
        var j = start;
        while (j < s.len) {
            const c = cpAt(s, j);
            if (!isQwen4LetterOrMark(o200kClassOf(c.cp))) break;
            j += c.len;
        }
        return j;
    }

    // \p{N}
    if (k0 == .number) return j1;

    // ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    var other_start: ?usize = null;
    if (k0 == .other) {
        other_start = j1;
    } else if (c0.cp == ' ' and j1 < s.len) {
        const c1 = cpAt(s, j1);
        if (o200kClassOf(c1.cp) == .other) other_start = j1 + c1.len;
    }
    if (other_start) |start| {
        var j = start;
        while (j < s.len) {
            const c = cpAt(s, j);
            if (o200kClassOf(c.cp) != .other) break;
            j += c.len;
        }
        while (j < s.len and (s[j] == '\r' or s[j] == '\n')) j += 1;
        return j;
    }

    // \s*[\r\n]+ | \s+(?!\S) | \s+
    var j = j1;
    var last = i;
    var newline: ?usize = if (c0.cp == '\r' or c0.cp == '\n') i else null;
    while (j < s.len) {
        const c = cpAt(s, j);
        if (o200kClassOf(c.cp) != .space) break;
        if (c.cp == '\r' or c.cp == '\n') newline = j;
        last = j;
        j += c.len;
    }
    if (newline) |p| return p + 1;
    if (j == s.len) return j;
    if (last > i) return last;
    return j;
}

// ---- the tokenizer ----

pub const ByteSpan = struct {
    start: u32,
    end: u32,
};

pub const EncodedWithSpans = struct {
    tokens: []u32,
    spans: []ByteSpan,
};

const Merge = struct { rank: u32, id: u32 };
pub const AddedToken = struct { content: []const u8, id: u32, special: bool };

const Symbol = struct { c: u32, prev: i32, next: i32, len: u32, byte_start: u32 = 0, byte_end: u32 = 0 };
const Pending = struct {
    pos: u32,
    rank: u32,
    id: u32,
    fn before(x: Pending, y: Pending) bool {
        return x.rank < y.rank or (x.rank == y.rank and x.pos < y.pos);
    }
};

/// Reusable buffers for one encode.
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
    tokens: []AddedToken = &.{},
    first: [256]bool = @splat(false),

    /// Longest token matching at `i`, if any.
    fn longestAt(self: *const AddedSet, s: []const u8, i: usize) ?AddedToken {
        if (!self.first[s[i]]) return null;
        var best: ?AddedToken = null;
        for (self.tokens) |t| {
            if (t.content.len <= s.len - i and std.mem.eql(u8, s[i..][0..t.content.len], t.content)) {
                if (best == null or t.content.len > best.?.content.len) best = t;
            }
        }
        return best;
    }
};

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    /// Raw bytes (byte-level characters mapped back) -> id, for model tokens
    /// whose string lies in the byte alphabet (no others can match a word).
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    byte_ids: [256]?u32 = @splat(null),
    ignore_merges: bool = false,
    split: SplitPattern = .llama3,
    mode: Mode = .byte_level,
    prepend_scheme: PrependScheme = .first,
    unk_id: ?u32 = null,
    fuse_unk: bool = false,
    byte_fallback: bool = false,
    strip_leading_space: bool = false,
    non_normalized: AddedSet = .{},
    normalized: AddedSet = .{},
    added: []AddedToken = &.{},
    /// id -> decoded bytes (null: no token has this id); id -> special.
    pieces: []?[]const u8 = &.{},
    special: []bool = &.{},

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
    }

    /// Number of ids (one past the largest).
    pub fn size(self: *const Tokenizer) u32 {
        return @intCast(self.pieces.len);
    }

    /// Id of an added token by its content (e.g. "<|im_end|>").
    pub fn addedId(self: *const Tokenizer, content: []const u8) ?u32 {
        for (self.added) |t| if (std.mem.eql(u8, t.content, content)) return t.id;
        return null;
    }

    /// Best-effort BOS token id if present in added tokens or model vocab.
    pub fn bosId(self: *const Tokenizer) ?u32 {
        const candidates = [_][]const u8{
            "<|begin_of_text|>",
            "<|startoftext|>",
            "<s>",
            "<bos>",
            "<|start_of_text|>",
            "<|begin_of_sentence|>",
        };
        for (candidates) |name| {
            if (self.addedId(name)) |id| return id;
            if (self.vocab.get(name)) |id| return id;
        }
        return null;
    }

    pub fn isSpecial(self: *const Tokenizer, id: u32) bool {
        return id < self.special.len and self.special[id];
    }

    fn isByteFallback(self: *const Tokenizer, id: u32, p: []const u8) bool {
        return self.mode == .metaspace and self.byte_fallback and p.len == 1 and self.byte_ids[p[0]] == id;
    }

    /// Decoded bytes of one id (possibly a partial UTF-8 sequence), null if unknown.
    pub fn piece(self: *const Tokenizer, id: u32) ?[]const u8 {
        return if (id < self.pieces.len) self.pieces[id] else null;
    }

    pub fn init(gpa: Allocator, json_bytes: []const u8, diag: *Diagnostic) !Tokenizer {
        var self: Tokenizer = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer self.arena.deinit();
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        try self.load(tmp.allocator(), json_bytes, diag);
        return self;
    }

    fn load(self: *Tokenizer, t: Allocator, json_bytes: []const u8, diag: *Diagnostic) !void {
        const a = self.arena.allocator();
        const root = std.json.parseFromSliceLeaky(std.json.Value, t, json_bytes, .{ .allocate = .alloc_always }) catch
            return diag.fail("tokenizer.json is not valid JSON", .{});
        if (root != .object) return diag.fail("tokenizer.json is not a JSON object", .{});
        const o = root.object;
        for ([_][]const u8{ "truncation", "padding", "normalizer" }) |key| {
            if (o.get(key)) |v| if (v != .null) return diag.fail("\"{s}\" is not supported (only null)", .{key});
        }
        const pre = try checkPreTokenizer(o.get("pre_tokenizer"), diag);
        self.mode = pre.mode;
        self.split = pre.split;
        self.prepend_scheme = pre.prepend_scheme;
        if (o.get("post_processor")) |v| if (v != .null) {
            const ty = typeName(v);
            const ok_pp = std.mem.eql(u8, ty, "ByteLevel") or
                std.mem.eql(u8, ty, "TemplateProcessing");
            if (!ok_pp) return diag.fail("post_processor \"{s}\" is not supported", .{ty});
        };
        const decoder = o.get("decoder") orelse return diag.fail("no decoder", .{});
        self.strip_leading_space = try checkDecoder(decoder, self.mode, diag);

        const model = o.get("model") orelse return diag.fail("no model", .{});
        if (model != .object) return diag.fail("model is not an object", .{});
        const m = model.object;
        const ty = typeName(model);
        if (!std.mem.eql(u8, ty, "BPE")) return diag.fail("model \"{s}\" is not supported (only BPE)", .{ty});
        if (m.get("dropout")) |v| if (v != .null) return diag.fail("BPE \"dropout\" is not supported (only null)", .{});
        var unk_token_str: ?[]const u8 = null;
        if (m.get("unk_token")) |v| if (v != .null) {
            if (self.mode != .metaspace or v != .string) return diag.fail("BPE \"unk_token\" is not supported", .{});
            unk_token_str = v.string;
        };
        for ([_][]const u8{ "continuing_subword_prefix", "end_of_word_suffix" }) |key| {
            if (m.get(key)) |v| if (v != .null and (v != .string or v.string.len != 0)) return diag.fail("BPE \"{s}\" is not supported (only null or empty)", .{key});
        }
        if (m.get("fuse_unk")) |v| {
            if (v != .bool) return diag.fail("BPE fuse_unk is not a boolean", .{});
            self.fuse_unk = v.bool;
        }
        if (m.get("byte_fallback")) |v| {
            if (v != .bool) return diag.fail("BPE byte_fallback is not a boolean", .{});
            if (v.bool and self.mode != .metaspace) return diag.fail("BPE byte_fallback is not supported", .{});
            self.byte_fallback = v.bool;
        }
        if (m.get("ignore_merges")) |v| {
            if (v != .bool) return diag.fail("BPE ignore_merges is not a boolean", .{});
            self.ignore_merges = v.bool;
        }
        const vocab_v = m.get("vocab") orelse return diag.fail("BPE has no vocab", .{});
        if (vocab_v != .object) return diag.fail("BPE vocab is not an object", .{});
        const vocab = vocab_v.object;
        const model_size: u32 = @intCast(vocab.count());

        // Ids: the model's, then the added tokens' (checked below).
        var max_id: u32 = 0;
        var it = vocab.iterator();
        while (it.next()) |e| {
            const id = asId(e.value_ptr.*) orelse return diag.fail("vocab entry \"{s}\" has no valid id", .{trunc(e.key_ptr.*)});
            max_id = @max(max_id, id);
        }
        const added_v = o.get("added_tokens") orelse std.json.Value{ .array = .init(t) };
        if (added_v != .array) return diag.fail("added_tokens is not an array", .{});
        for (added_v.array.items) |item| {
            if (item != .object) return diag.fail("an added token is not an object", .{});
            const id = asId(item.object.get("id") orelse .null) orelse return diag.fail("an added token has no valid id", .{});
            max_id = @max(max_id, id);
        }
        const n_ids = @as(usize, max_id) + 1;
        self.pieces = try a.alloc(?[]const u8, n_ids);
        @memset(self.pieces, null);
        self.special = try a.alloc(bool, n_ids);
        @memset(self.special, false);

        try self.vocab.ensureTotalCapacity(a, model_size);
        it = vocab.iterator();
        while (it.next()) |e| {
            const id = asId(e.value_ptr.*).?;
            if (self.pieces[id] != null) return diag.fail("vocab id {d} appears twice", .{id});
            if (self.mode == .metaspace) {
                const raw_tok = try a.dupe(u8, e.key_ptr.*);
                self.vocab.putAssumeCapacity(raw_tok, id);
                if (self.byte_fallback) {
                    if (parseByteFallbackToken(e.key_ptr.*)) |bv| {
                        self.byte_ids[bv] = id;
                        const single = try a.alloc(u8, 1);
                        single[0] = bv;
                        self.pieces[id] = single;
                        continue;
                    }
                }
                self.pieces[id] = try replaceMetaspace(a, e.key_ptr.*);
            } else {
                const raw = try byteLevelDecode(a, e.key_ptr.*);
                self.pieces[id] = raw;
                if (raw.ptr != e.key_ptr.*.ptr or e.key_ptr.*.len == 0) {
                    // In the byte alphabet (or empty): reachable by a word.
                    self.vocab.putAssumeCapacity(raw, id);
                    if (raw.len == 1 and std.unicode.utf8CountCodepoints(e.key_ptr.*) catch 0 == 1) self.byte_ids[raw[0]] = id;
                } else {
                    self.pieces[id] = try a.dupe(u8, raw);
                }
            }
        }
        if (unk_token_str) |u| {
            self.unk_id = self.vocab.get(u) orelse return diag.fail("BPE unk_token \"{s}\" is not in vocab", .{trunc(u)});
        }

        const merges_v = m.get("merges") orelse return diag.fail("BPE has no merges", .{});
        if (merges_v != .array) return diag.fail("BPE merges is not an array", .{});
        try self.merges.ensureTotalCapacity(a, @intCast(merges_v.array.items.len));
        var joined: std.ArrayList(u8) = .empty;
        for (merges_v.array.items, 0..) |item, rank| {
            var left: []const u8 = undefined;
            var right: []const u8 = undefined;
            switch (item) {
                .array => |pair| {
                    if (pair.items.len != 2 or pair.items[0] != .string or pair.items[1] != .string) return diag.fail("merge {d} is not a pair of strings", .{rank});
                    left = pair.items[0].string;
                    right = pair.items[1].string;
                },
                .string => |s| {
                    var parts = std.mem.splitScalar(u8, s, ' ');
                    left = parts.next().?;
                    right = parts.next() orelse return diag.fail("merge {d} is not \"a b\"", .{rank});
                    if (parts.next() != null) return diag.fail("merge {d} is not \"a b\"", .{rank});
                },
                else => return diag.fail("merge {d} is neither a pair nor a string", .{rank}),
            }
            const l = asId(vocab.get(left) orelse .null) orelse return diag.fail("merge {d}: \"{s}\" is not in the vocab", .{ rank, trunc(left) });
            const r = asId(vocab.get(right) orelse .null) orelse return diag.fail("merge {d}: \"{s}\" is not in the vocab", .{ rank, trunc(right) });
            joined.clearRetainingCapacity();
            try joined.appendSlice(t, left);
            try joined.appendSlice(t, right);
            const id = asId(vocab.get(joined.items) orelse .null) orelse return diag.fail("merge {d}: \"{s}\" is not in the vocab", .{ rank, trunc(joined.items) });
            // A repeated pair takes its later rank, as the library's map does.
            self.merges.putAssumeCapacity(pairKey(l, r), .{ .rank = @intCast(rank), .id = id });
        }

        // Added tokens: ids as the library assigns them (its vocab id if the
        // content is a model token, else one past the largest so far).
        var added: std.ArrayList(AddedToken) = .empty;
        var non_norm: std.ArrayList(AddedToken) = .empty;
        var norm: std.ArrayList(AddedToken) = .empty;
        var specials: std.ArrayList([]const u8) = .empty;
        var largest: ?u32 = null;
        for (added_v.array.items) |item| {
            const ao = item.object;
            const content_v = ao.get("content") orelse .null;
            if (content_v != .string) return diag.fail("an added token has no content", .{});
            const content = try a.dupe(u8, content_v.string);
            for ([_][]const u8{ "single_word", "lstrip", "rstrip" }) |key| {
                if (ao.get(key)) |v| if (v != .bool or v.bool) return diag.fail("added token \"{s}\": {s} is not supported", .{ trunc(content), key });
            }
            const special = if (ao.get("special")) |v| (v == .bool and v.bool) else false;
            const normalized = if (ao.get("normalized")) |v| (v == .bool and v.bool) else !special;
            if (content.len == 0) continue;
            for (added.items) |prev| if (std.mem.eql(u8, prev.content, content)) return diag.fail("added token \"{s}\" appears twice", .{trunc(content)});
            const id = asId(ao.get("id").?).?;
            const expected: u32 = if (vocab.get(content)) |v| asId(v).? else if (largest) |x| (if (x >= model_size) x + 1 else model_size) else model_size;
            if (id != expected) return diag.fail("added token \"{s}\" has id {d}; the tokenizers library assigns {d}", .{ trunc(content), id, expected });
            largest = @max(largest orelse 0, id);
            const tok: AddedToken = .{ .content = content, .id = id, .special = special };
            try added.append(a, tok);
            if (special) try specials.append(t, content);
            try (if (normalized) &norm else &non_norm).append(a, tok);
            self.pieces[id] = if (self.mode == .metaspace) try replaceMetaspace(a, content) else try byteLevelDecode(a, content);
        }
        self.added = added.items;
        self.non_normalized = .{ .tokens = non_norm.items };
        self.normalized = .{ .tokens = norm.items };
        for (self.non_normalized.tokens) |tk| self.non_normalized.first[tk.content[0]] = true;
        for (self.normalized.tokens) |tk| self.normalized.first[tk.content[0]] = true;
        // Special is by content: an id is skipped in decoding if its token string is a special token's.
        for (specials.items) |content| {
            for (self.added) |tk| if (std.mem.eql(u8, tk.content, content)) {
                self.special[tk.id] = true;
            };
        }
    }

    fn pairKey(l: u32, r: u32) u64 {
        return (@as(u64, l) << 32) | r;
    }

    fn bpeFinish(self: *const Tokenizer, gpa: Allocator, sc: *Scratch, out: *std.ArrayList(u32), out_spans: ?*std.ArrayList(ByteSpan)) !void {
        const s = sc.symbols.items;
        const heap = &sc.heap;
        heap.clearRetainingCapacity();
        if (s.len > 1) for (0..s.len - 1) |i| {
            if (self.merges.get(pairKey(s[i].c, s[i + 1].c))) |m| try heapPush(gpa, heap, .{ .pos = @intCast(i), .rank = m.rank, .id = m.id });
        };
        while (heapPop(heap)) |top| {
            const cur = &s[top.pos];
            if (cur.len == 0 or cur.next == -1) continue;
            const next_pos: usize = @intCast(cur.next);
            const right = s[next_pos];
            const target = self.merges.get(pairKey(cur.c, right.c)) orelse continue;
            if (target.id != top.id) continue;
            cur.c = top.id;
            cur.len += right.len;
            cur.byte_end = @max(cur.byte_end, right.byte_end);
            cur.next = right.next;
            s[next_pos].len = 0;
            if (right.next > -1 and right.next < s.len) s[@intCast(right.next)].prev = @intCast(top.pos);
            if (cur.prev >= 0) {
                if (self.merges.get(pairKey(s[@intCast(cur.prev)].c, cur.c))) |m| try heapPush(gpa, heap, .{ .pos = @intCast(cur.prev), .rank = m.rank, .id = m.id });
            }
            if (cur.next >= 0 and cur.next < s.len) {
                if (self.merges.get(pairKey(cur.c, s[@intCast(cur.next)].c))) |m| try heapPush(gpa, heap, .{ .pos = top.pos, .rank = m.rank, .id = m.id });
            }
        }
        for (s) |sym| if (sym.len != 0) {
            try out.append(gpa, sym.c);
            if (out_spans) |sp| try sp.append(gpa, .{ .start = sym.byte_start, .end = sym.byte_end });
        };
    }

    fn bpe(self: *const Tokenizer, gpa: Allocator, word: []const u8, word_base: usize, sc: *Scratch, out: *std.ArrayList(u32), out_spans: ?*std.ArrayList(ByteSpan)) !void {
        if (self.ignore_merges) if (self.vocab.get(word)) |id| {
            try out.append(gpa, id);
            if (out_spans) |sp| try sp.append(gpa, .{
                .start = @intCast(word_base),
                .end = @intCast(word_base + word.len),
            });
            return;
        };
        const syms = &sc.symbols;
        syms.clearRetainingCapacity();
        for (word, 0..) |b, bi| {
            // A byte without a token is dropped (no unk token), as the library does.
            const id = self.byte_ids[b] orelse continue;
            const n: i32 = @intCast(syms.items.len);
            if (n > 0) syms.items[@intCast(n - 1)].next = n;
            const bs: u32 = @intCast(word_base + bi);
            try syms.append(gpa, .{ .c = id, .prev = n - 1, .next = -1, .len = 1, .byte_start = bs, .byte_end = bs + 1 });
        }
        try self.bpeFinish(gpa, sc, out, out_spans);
    }

    fn bpeMetaspace(self: *const Tokenizer, gpa: Allocator, chunk: []const u8, chunk_base: usize, at_start: bool, sc: *Scratch, out: *std.ArrayList(u32), out_spans: ?*std.ArrayList(ByteSpan)) !void {
        if (chunk.len == 0) return;
        const meta = "\xe2\x96\x81";
        const prepend = switch (self.prepend_scheme) {
            .always => chunk[0] != ' ' and !std.mem.startsWith(u8, chunk, meta),
            .first => at_start and chunk[0] != ' ' and !std.mem.startsWith(u8, chunk, meta),
            .never => false,
        };
        const syms = &sc.symbols;
        syms.clearRetainingCapacity();
        const pushSym = struct {
            fn f(alloc: Allocator, list: *std.ArrayList(Symbol), id: u32, bs: u32, be: u32) !void {
                const n: i32 = @intCast(list.items.len);
                if (n > 0) list.items[@intCast(n - 1)].next = n;
                try list.append(alloc, .{ .c = id, .prev = n - 1, .next = -1, .len = 1, .byte_start = bs, .byte_end = be });
            }
        }.f;
        var prev_was_unk = false;
        const base_u32: u32 = @intCast(chunk_base);
        if (prepend) {
            if (self.vocab.get(meta)) |id| {
                try pushSym(gpa, syms, id, base_u32, base_u32);
            } else if (self.byte_fallback) {
                for (meta) |b| if (self.byte_ids[b]) |id| try pushSym(gpa, syms, id, base_u32, base_u32);
            } else if (self.unk_id) |uid| {
                try pushSym(gpa, syms, uid, base_u32, base_u32);
                prev_was_unk = true;
            }
        }
        var i: usize = 0;
        while (i < chunk.len) {
            if (chunk[i] == ' ') {
                const bs: u32 = @intCast(chunk_base + i);
                const be: u32 = bs + 1;
                if (self.vocab.get(meta)) |id| {
                    try pushSym(gpa, syms, id, bs, be);
                    prev_was_unk = false;
                } else if (self.byte_fallback) {
                    for (meta) |b| if (self.byte_ids[b]) |id| try pushSym(gpa, syms, id, bs, be);
                    prev_was_unk = false;
                } else if (self.unk_id) |uid| {
                    if (!(self.fuse_unk and prev_was_unk)) {
                        try pushSym(gpa, syms, uid, bs, be);
                    } else if (syms.items.len > 0) {
                        syms.items[syms.items.len - 1].byte_end = be;
                    }
                    prev_was_unk = true;
                }
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(chunk[i]) catch 1;
            const piece_bytes = chunk[i..@min(chunk.len, i + cp_len)];
            const bs: u32 = @intCast(chunk_base + i);
            const be: u32 = @intCast(chunk_base + i + piece_bytes.len);
            if (self.vocab.get(piece_bytes)) |id| {
                try pushSym(gpa, syms, id, bs, be);
                prev_was_unk = false;
            } else if (self.byte_fallback) {
                for (piece_bytes, 0..) |b, k| {
                    const b_s: u32 = @intCast(chunk_base + i + k);
                    const b_e: u32 = b_s + 1;
                    if (self.byte_ids[b]) |id| {
                        try pushSym(gpa, syms, id, b_s, b_e);
                        prev_was_unk = false;
                    } else if (self.unk_id) |uid| {
                        if (!(self.fuse_unk and prev_was_unk)) {
                            try pushSym(gpa, syms, uid, b_s, b_e);
                        } else if (syms.items.len > 0) {
                            syms.items[syms.items.len - 1].byte_end = b_e;
                        }
                        prev_was_unk = true;
                    }
                }
            } else if (self.unk_id) |uid| {
                if (!(self.fuse_unk and prev_was_unk)) {
                    try pushSym(gpa, syms, uid, bs, be);
                } else if (syms.items.len > 0) {
                    syms.items[syms.items.len - 1].byte_end = be;
                }
                prev_was_unk = true;
            }
            i += piece_bytes.len;
        }
        try self.bpeFinish(gpa, sc, out, out_spans);
    }

    fn pretokenized(self: *const Tokenizer, gpa: Allocator, text: []const u8, base_offset: usize, at_start: bool, sc: *Scratch, out: *std.ArrayList(u32), out_spans: ?*std.ArrayList(ByteSpan)) !void {
        if (self.mode == .metaspace) {
            try self.bpeMetaspace(gpa, text, base_offset, at_start, sc, out, out_spans);
            return;
        }
        var i: usize = 0;
        while (i < text.len) {
            if (self.split == .tekken) {
                const c0 = cpAt(text, i);
                if (o200kClassOf(c0.cp) == .number) {
                    // Scan the contiguous \p{N}+ run once (strictly O(N)), then emit
                    // right-aligned 3-digit chunks matching `pieceEndTekken`.
                    var total_digits: usize = 0;
                    var run_end = i;
                    while (run_end < text.len) {
                        const c = cpAt(text, run_end);
                        if (o200kClassOf(c.cp) != .number) break;
                        run_end += c.len;
                        total_digits += 1;
                    }
                    var rem_digits = total_digits;
                    while (i < run_end) {
                        const r = rem_digits % 3;
                        const take: usize = if (r == 0) 3 else r;
                        var end = i;
                        var k: usize = 0;
                        while (k < take and end < run_end) : (k += 1) {
                            end += cpAt(text, end).len;
                        }
                        try self.bpe(gpa, text[i..end], base_offset + i, sc, out, out_spans);
                        i = end;
                        rem_digits -= k;
                    }
                    continue;
                }
            }
            const end = switch (self.split) {
                .llama3 => pieceEnd(text, i),
                .o200k => pieceEndO200k(text, i),
                .qwen4 => pieceEndQwen4(text, i),
                .tekken => pieceEndTekken(text, i),
            };
            try self.bpe(gpa, text[i..end], base_offset + i, sc, out, out_spans);
            i = end;
        }
    }

    fn splitNormalized(self: *const Tokenizer, gpa: Allocator, text: []const u8, base_offset: usize, at_start: bool, sc: *Scratch, out: *std.ArrayList(u32), out_spans: ?*std.ArrayList(ByteSpan)) !void {
        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.normalized.longestAt(text, i)) |tok| {
                try self.pretokenized(gpa, text[start..i], base_offset + start, at_start and start == 0, sc, out, out_spans);
                try out.append(gpa, tok.id);
                if (out_spans) |sp| try sp.append(gpa, .{
                    .start = @intCast(base_offset + i),
                    .end = @intCast(base_offset + i + tok.content.len),
                });
                i += tok.content.len;
                start = i;
            } else i += 1;
        }
        try self.pretokenized(gpa, text[start..], base_offset + start, at_start and start == 0, sc, out, out_spans);
    }

    /// Append the ids of `text` (any bytes) to `out`, as tokenizers' encode with
    /// add_special_tokens (this file's post-processor adds none) would.
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text_in: []const u8, out: *std.ArrayList(u32)) !void {
        var sc: Scratch = .{};
        defer sc.deinit(gpa);
        var text = text_in;
        if (!validUtf8(text)) {
            _ = try appendLossy(gpa, &sc.fixed, text, true);
            text = sc.fixed.items;
        }
        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.non_normalized.longestAt(text, i)) |tok| {
                try self.splitNormalized(gpa, text[start..i], start, start == 0, &sc, out, null);
                try out.append(gpa, tok.id);
                i += tok.content.len;
                start = i;
            } else i += 1;
        }
        try self.splitNormalized(gpa, text[start..], start, start == 0, &sc, out, null);
    }

    /// Encode `text_in` returning both token ids and exact UTF-8 byte spans in `text_in`.
    /// When `add_bos` is true and a BOS token exists, prepends BOS with span `{ 0, 0 }`.
    pub fn encodeWithSpans(self: *const Tokenizer, gpa: Allocator, text_in: []const u8, add_bos: bool) !EncodedWithSpans {
        var sc: Scratch = .{};
        defer sc.deinit(gpa);
        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(gpa);
        var spans: std.ArrayList(ByteSpan) = .empty;
        errdefer spans.deinit(gpa);

        var bos_count: usize = 0;
        if (add_bos) {
            if (self.bosId()) |bos| {
                try tokens.append(gpa, bos);
                try spans.append(gpa, .{ .start = 0, .end = 0 });
                bos_count = 1;
            }
        }

        var orig_starts: std.ArrayList(u32) = .empty;
        defer orig_starts.deinit(gpa);
        var orig_ends: std.ArrayList(u32) = .empty;
        defer orig_ends.deinit(gpa);

        var text = text_in;
        var remapped = false;
        if (!validUtf8(text)) {
            try appendLossyMapped(gpa, &sc.fixed, &orig_starts, &orig_ends, text);
            text = sc.fixed.items;
            remapped = true;
        }

        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.non_normalized.longestAt(text, i)) |tok| {
                try self.splitNormalized(gpa, text[start..i], start, start == 0, &sc, &tokens, &spans);
                try tokens.append(gpa, tok.id);
                try spans.append(gpa, .{
                    .start = @intCast(i),
                    .end = @intCast(i + tok.content.len),
                });
                i += tok.content.len;
                start = i;
            } else i += 1;
        }
        try self.splitNormalized(gpa, text[start..], start, start == 0, &sc, &tokens, &spans);

        if (remapped) {
            const orig_len: u32 = @intCast(@min(text_in.len, std.math.maxInt(u32)));
            for (spans.items[bos_count..]) |*sp| {
                if (sp.start < sp.end and sp.end <= orig_ends.items.len) {
                    sp.start = orig_starts.items[sp.start];
                    sp.end = orig_ends.items[sp.end - 1];
                } else {
                    const mapped: u32 = if (sp.start < orig_starts.items.len) orig_starts.items[sp.start] else orig_len;
                    sp.start = mapped;
                    sp.end = mapped;
                }
            }
        }

        const tok_slice = try tokens.toOwnedSlice(gpa);
        errdefer gpa.free(tok_slice);
        const span_slice = try spans.toOwnedSlice(gpa);
        return .{ .tokens = tok_slice, .spans = span_slice };
    }

    /// O(L) cursor alignment of existing `token_ids` against `source_bytes` using `self.pieces[id]`,
    /// with bounded whitespace/local-window resync and safe clamping to `source_bytes.len`.
    pub fn pieceAlign(self: *const Tokenizer, gpa: Allocator, token_ids: []const u32, source_bytes: []const u8) ![]ByteSpan {
        const out = try gpa.alloc(ByteSpan, token_ids.len);
        const src_len = source_bytes.len;
        const max_u32: usize = std.math.maxInt(u32);
        var cursor: usize = 0;
        var started_non_special = false;

        for (token_ids, 0..) |id, ti| {
            const p_opt = self.piece(id);
            if (p_opt == null) {
                const c: u32 = @intCast(@min(cursor, max_u32));
                out[ti] = .{ .start = c, .end = c };
                continue;
            }
            var p = p_opt.?;

            // Special tokens: consume verbatim only if literally present at cursor; otherwise zero-width (e.g. BOS).
            if (self.isSpecial(id)) {
                if (p.len > 0 and cursor + p.len <= src_len and std.mem.eql(u8, source_bytes[cursor..][0..p.len], p)) {
                    const s: u32 = @intCast(@min(cursor, max_u32));
                    cursor += p.len;
                    out[ti] = .{ .start = s, .end = @intCast(@min(cursor, max_u32)) };
                } else {
                    const c: u32 = @intCast(@min(cursor, max_u32));
                    out[ti] = .{ .start = c, .end = c };
                }
                continue;
            }

            if (!started_non_special) {
                started_non_special = true;
                // Metaspace prepend_scheme adds a synthetic leading space not present in source_bytes.
                if (self.mode == .metaspace and self.strip_leading_space and p.len > 0 and p[0] == ' ') {
                    if (cursor < src_len and source_bytes[cursor] != ' ') {
                        p = p[1..];
                    }
                }
            }

            if (p.len == 0 or cursor >= src_len) {
                const c: u32 = @intCast(@min(cursor, max_u32));
                out[ti] = .{ .start = c, .end = c };
                continue;
            }

            // 1. Exact verbatim match at cursor (common fast path).
            if (cursor + p.len <= src_len and std.mem.eql(u8, source_bytes[cursor..][0..p.len], p)) {
                const s: u32 = @intCast(@min(cursor, max_u32));
                cursor += p.len;
                out[ti] = .{ .start = s, .end = @intCast(@min(cursor, max_u32)) };
                continue;
            }

            // 2. Bounded local resync window (strictly O(1) per token -> O(L) overall).
            const max_jump: usize = if (p.len == 1) 16 else @max(@as(usize, 64), p.len * 2);
            const win_end = @min(src_len, cursor + max_jump + p.len);
            const window = source_bytes[cursor..win_end];
            if (std.mem.indexOf(u8, window, p)) |off| {
                // For single-byte pieces, only resync past whitespace or small drift to avoid leaping over text.
                var allow = p.len >= 2 or off <= 4;
                if (!allow) {
                    allow = true;
                    for (window[0..off]) |b| {
                        if (b != ' ' and b != '\t' and b != '\r' and b != '\n') {
                            allow = false;
                            break;
                        }
                    }
                }
                if (allow) {
                    const m_start = cursor + off;
                    const m_end = @min(src_len, m_start + p.len);
                    out[ti] = .{
                        .start = @intCast(@min(m_start, max_u32)),
                        .end = @intCast(@min(m_end, max_u32)),
                    };
                    cursor = m_end;
                    continue;
                }
            }

            // 3. Whitespace-trimmed fallback (handles metaspace/CRLF normalization drift).
            const p_trim = std.mem.trimStart(u8, p, " \t\r\n");
            if (p_trim.len > 0 and p_trim.len < p.len) {
                var ws_cur = cursor;
                const ws_lim = @min(src_len, cursor + 8);
                while (ws_cur < ws_lim and (source_bytes[ws_cur] == ' ' or source_bytes[ws_cur] == '\t' or source_bytes[ws_cur] == '\r' or source_bytes[ws_cur] == '\n')) : (ws_cur += 1) {}
                if (ws_cur + p_trim.len <= src_len and std.mem.eql(u8, source_bytes[ws_cur..][0..p_trim.len], p_trim)) {
                    const s: u32 = @intCast(@min(cursor, max_u32));
                    cursor = ws_cur + p_trim.len;
                    out[ti] = .{ .start = s, .end = @intCast(@min(cursor, max_u32)) };
                    continue;
                }
            }

            // 4. Safe fallback advance clamped to source_bytes.len.
            const s: u32 = @intCast(@min(cursor, max_u32));
            cursor = @min(src_len, cursor + p.len);
            out[ti] = .{ .start = s, .end = @intCast(@min(cursor, max_u32)) };
        }
        return out;
    }

    /// tokenizers' decode: unknown ids dropped, special tokens dropped when
    /// `skip_special`, ByteLevel or Metaspace bytes joined, then lossy UTF-8.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const u32, skip_special: bool, out: *std.ArrayList(u8)) !void {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        if (self.mode == .metaspace) {
            var started = false;
            for (ids) |id| {
                if (skip_special and self.isSpecial(id)) continue;
                const p = self.piece(id) orelse continue;
                if (p.len == 0) continue;
                if (self.isByteFallback(id, p)) {
                    try bytes.append(gpa, p[0]);
                    continue;
                }
                try flushByteFallback(gpa, &bytes, self.strip_leading_space, &started, out);
                var slice = p;
                if (!started) {
                    started = true;
                    if (self.strip_leading_space and slice[0] == ' ') slice = slice[1..];
                }
                if (slice.len > 0) _ = try appendLossy(gpa, out, slice, true);
            }
            try flushByteFallback(gpa, &bytes, self.strip_leading_space, &started, out);
            return;
        }
        for (ids) |id| {
            if (skip_special and self.isSpecial(id)) continue;
            if (self.piece(id)) |p| try bytes.appendSlice(gpa, p);
        }
        const slice = if (self.strip_leading_space and bytes.items.len > 0 and bytes.items[0] == ' ')
            bytes.items[1..]
        else
            bytes.items;
        _ = try appendLossy(gpa, out, slice, true);
    }
};

fn appendLossyMapped(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    orig_starts: *std.ArrayList(u32),
    orig_ends: *std.ArrayList(u32),
    bytes: []const u8,
) !void {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            try out.append(gpa, b);
            try orig_starts.append(gpa, @intCast(i));
            try orig_ends.append(gpa, @intCast(i + 1));
            i += 1;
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
                for (0..replacement.len) |_| {
                    try orig_starts.append(gpa, @intCast(i));
                    try orig_ends.append(gpa, @intCast(i + 1));
                }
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
            for (0..need + 1) |j| {
                try out.append(gpa, bytes[i + j]);
                try orig_starts.append(gpa, @intCast(i + j));
                try orig_ends.append(gpa, @intCast(i + j + 1));
            }
            i += need + 1;
        } else {
            try out.appendSlice(gpa, replacement);
            for (0..replacement.len) |_| {
                try orig_starts.append(gpa, @intCast(i));
                try orig_ends.append(gpa, @intCast(i + k));
            }
            i += k;
        }
    }
}

fn flushByteFallback(gpa: Allocator, pending: *std.ArrayList(u8), strip_leading_space: bool, started: *bool, out: *std.ArrayList(u8)) !void {
    if (pending.items.len == 0) return;
    if (validUtf8(pending.items)) {
        var slice = pending.items;
        if (!started.*) {
            started.* = true;
            if (strip_leading_space and slice[0] == ' ') slice = slice[1..];
        }
        if (slice.len > 0) try out.appendSlice(gpa, slice);
    } else {
        started.* = true;
        for (0..pending.items.len) |_| try out.appendSlice(gpa, "\u{FFFD}");
    }
    pending.clearRetainingCapacity();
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

/// Streaming decode: each id's bytes are appended, and only complete UTF-8
/// (or U+FFFD for what can no longer become valid) is released, so the
/// concatenated output equals `decode` of all ids.
pub const Stream = struct {
    pending: std.ArrayList(u8) = .empty,
    started: bool = false,
    metaspace: bool = false,
    strip_leading_space: bool = false,

    pub fn deinit(self: *Stream, gpa: Allocator) void {
        self.pending.deinit(gpa);
    }
    pub fn push(self: *Stream, gpa: Allocator, tok: *const Tokenizer, id: u32, skip_special: bool, out: *std.ArrayList(u8)) !void {
        if (skip_special and tok.isSpecial(id)) return;
        const p = tok.piece(id) orelse return;
        if (p.len == 0) return;
        if (tok.mode == .metaspace) {
            self.metaspace = true;
            self.strip_leading_space = tok.strip_leading_space;
            if (tok.isByteFallback(id, p)) {
                try self.pending.append(gpa, p[0]);
                return;
            }
            try flushByteFallback(gpa, &self.pending, self.strip_leading_space, &self.started, out);
            var slice = p;
            if (!self.started) {
                self.started = true;
                if (tok.strip_leading_space and slice[0] == ' ') slice = slice[1..];
            }
            if (slice.len > 0) _ = try appendLossy(gpa, out, slice, true);
            return;
        }
        var slice = p;
        if (!self.started) {
            self.started = true;
            if (tok.strip_leading_space and slice[0] == ' ') slice = slice[1..];
        }
        if (slice.len == 0) return;
        try self.pending.appendSlice(gpa, slice);
        const used = try appendLossy(gpa, out, self.pending.items, false);
        const rest = self.pending.items.len - used;
        std.mem.copyForwards(u8, self.pending.items[0..rest], self.pending.items[used..]);
        self.pending.items.len = rest;
    }
    pub fn finish(self: *Stream, gpa: Allocator, out: *std.ArrayList(u8)) !void {
        if (self.metaspace) {
            try flushByteFallback(gpa, &self.pending, self.strip_leading_space, &self.started, out);
            return;
        }
        _ = try appendLossy(gpa, out, self.pending.items, true);
        self.pending.clearRetainingCapacity();
    }
};

fn typeName(v: std.json.Value) []const u8 {
    if (v != .object) return "?";
    const t = v.object.get("type") orelse return "?";
    return if (t == .string) t.string else "?";
}
fn asId(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}
fn trunc(s: []const u8) []const u8 {
    return s[0..@min(s.len, 80)];
}

const PreTokSpec = struct { mode: Mode, split: SplitPattern, prepend_scheme: PrependScheme };

fn parseByteFallbackToken(s: []const u8) ?u8 {
    if (s.len != 6 or !std.mem.startsWith(u8, s, "<0x") or s[5] != '>') return null;
    const hi = std.fmt.charToDigit(s[3], 16) catch return null;
    const lo = std.fmt.charToDigit(s[4], 16) catch return null;
    if ((s[3] >= 'a' and s[3] <= 'f') or (s[4] >= 'a' and s[4] <= 'f')) return null;
    return @intCast((hi << 4) | lo);
}

fn replaceMetaspace(a: Allocator, s: []const u8) ![]const u8 {
    const meta = "\xe2\x96\x81";
    if (std.mem.indexOf(u8, s, meta) == null) return a.dupe(u8, s);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < s.len) {
        if (i + meta.len <= s.len and std.mem.eql(u8, s[i..][0..meta.len], meta)) {
            try out.append(a, ' ');
            i += meta.len;
        } else {
            try out.append(a, s[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(a);
}

fn checkDecoder(decoder: std.json.Value, mode: Mode, diag: *Diagnostic) !bool {
    if (decoder == .null) return diag.fail("decoder \"?\" is not supported", .{});
    const ty = typeName(decoder);
    if (mode == .byte_level) {
        if (!std.mem.eql(u8, ty, "ByteLevel")) return diag.fail("decoder \"{s}\" is not supported (only ByteLevel)", .{ty});
        return false;
    }
    if (std.mem.eql(u8, ty, "Metaspace")) return false;
    if (!std.mem.eql(u8, ty, "Sequence")) return diag.fail("decoder \"{s}\" is not supported for Metaspace", .{ty});
    const list = decoder.object.get("decoders") orelse return diag.fail("Sequence decoder missing decoders", .{});
    if (list != .array) return diag.fail("Sequence decoder decoders is not an array", .{});
    var strip = false;
    for (list.array.items) |step| {
        const sty = typeName(step);
        if (std.mem.eql(u8, sty, "Replace")) {
            const pat = step.object.get("pattern") orelse return diag.fail("Replace decoder missing pattern", .{});
            const pat_s = if (pat == .object) pat.object.get("String") else null;
            const content = step.object.get("content") orelse .null;
            if (pat_s == null or pat_s.? != .string or !std.mem.eql(u8, pat_s.?.string, "\xe2\x96\x81") or
                content != .string or !std.mem.eql(u8, content.string, " "))
                return diag.fail("Replace decoder only supports \"▁\" -> \" \"", .{});
        } else if (std.mem.eql(u8, sty, "ByteFallback") or std.mem.eql(u8, sty, "Fuse")) {
            continue;
        } else if (std.mem.eql(u8, sty, "Strip")) {
            const content = step.object.get("content") orelse .null;
            const start = asId(step.object.get("start") orelse .null);
            const stop = asId(step.object.get("stop") orelse .null);
            if (content != .string or !std.mem.eql(u8, content.string, " ") or start != 1 or stop != 0)
                return diag.fail("Strip decoder only supports content=\" \", start=1, stop=0", .{});
            strip = true;
        } else {
            return diag.fail("decoder step \"{s}\" is not supported", .{sty});
        }
    }
    return strip;
}

fn checkPreTokenizer(v: ?std.json.Value, diag: *Diagnostic) !PreTokSpec {
    const p = v orelse return diag.fail("no pre_tokenizer (only Sequence[Split, ByteLevel] or Metaspace is supported)", .{});
    const ty = typeName(p);
    if (std.mem.eql(u8, ty, "Metaspace")) {
        const rep = p.object.get("replacement") orelse .null;
        if (rep != .string or !std.mem.eql(u8, rep.string, "\xe2\x96\x81"))
            return diag.fail("Metaspace replacement must be \"▁\"", .{});
        if (p.object.get("split")) |sp| {
            if (sp != .bool or sp.bool) return diag.fail("Metaspace split=true is not supported", .{});
        }
        var scheme: PrependScheme = .first;
        if (p.object.get("prepend_scheme")) |ps| {
            if (ps != .string) return diag.fail("Metaspace prepend_scheme must be a string", .{});
            if (std.mem.eql(u8, ps.string, "first")) scheme = .first
            else if (std.mem.eql(u8, ps.string, "always")) scheme = .always
            else if (std.mem.eql(u8, ps.string, "never")) scheme = .never
            else return diag.fail("Metaspace prepend_scheme \"{s}\" is not supported", .{trunc(ps.string)});
        } else if (p.object.get("add_prefix_space")) |aps| {
            if (aps != .bool) return diag.fail("Metaspace add_prefix_space must be a boolean", .{});
            scheme = if (aps.bool) .always else .never;
        }
        return .{ .mode = .metaspace, .split = .llama3, .prepend_scheme = scheme };
    }
    const unsupported = "pre_tokenizer: only Sequence[Split(Llama 3 or o200k_base regex, Isolated), ByteLevel(no prefix space, no regex)] is supported";
    if (!std.mem.eql(u8, ty, "Sequence")) return diag.fail("pre_tokenizer \"{s}\" is not supported; {s}", .{ ty, unsupported });
    const list = p.object.get("pretokenizers") orelse return diag.fail("{s}", .{unsupported});
    if (list != .array or list.array.items.len != 2) return diag.fail("{s}", .{unsupported});
    const split = list.array.items[0];
    const byte_level = list.array.items[1];
    if (!std.mem.eql(u8, typeName(split), "Split")) return diag.fail("pre_tokenizer \"{s}\" is not supported; {s}", .{ typeName(split), unsupported });
    const pattern = split.object.get("pattern") orelse return diag.fail("{s}", .{unsupported});
    const regex = if (pattern == .object) pattern.object.get("Regex") else null;
    if (regex == null or regex.? != .string) return diag.fail("Split pattern must be a Regex; {s}", .{unsupported});
    const kind: SplitPattern = if (std.mem.eql(u8, regex.?.string, split_pattern))
        .llama3
    else if (std.mem.eql(u8, regex.?.string, o200k_split_pattern))
        .o200k
    else if (std.mem.eql(u8, regex.?.string, qwen4_split_pattern))
        .qwen4
    else if (std.mem.eql(u8, regex.?.string, tekken_split_pattern))
        .tekken
    else
        return diag.fail("Split regex {s} is not implemented (only Llama 3, o200k_base, Qwen4, and Tekken patterns are)", .{trunc(regex.?.string)});
    const behavior = split.object.get("behavior") orelse .null;
    if (behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated")) return diag.fail("Split behavior must be Isolated", .{});
    if (split.object.get("invert")) |inv| if (inv != .bool or inv.bool) return diag.fail("Split invert is not supported", .{});
    if (!std.mem.eql(u8, typeName(byte_level), "ByteLevel")) return diag.fail("pre_tokenizer \"{s}\" is not supported; {s}", .{ typeName(byte_level), unsupported });
    for ([_][]const u8{ "add_prefix_space", "use_regex" }) |key| {
        if (byte_level.object.get(key)) |f| if (f != .bool or f.bool) return diag.fail("ByteLevel pre-tokenizer {s} is not supported", .{key});
    }
    return .{ .mode = .byte_level, .split = kind, .prepend_scheme = .never };
}

// ---- tests (CPU only; fixture made by tools/nano_tokenizer_check.py fixture) ----

const fixture_json = @embedFile("testdata/tokenizer-fixture.json");
const fixture_cases = @embedFile("testdata/tokenizer-fixture-cases.json");

test "tokenizer fixture: encode and decode equal the tokenizers library" {
    const gpa = std.testing.allocator;
    var diag: Diagnostic = .{};
    var tok = Tokenizer.init(gpa, fixture_json, &diag) catch |err| {
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer tok.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const cases = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), fixture_cases, .{});
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var n: usize = 0;
    for (cases.array.items) |case| {
        const input = try std.base64.standard.Decoder.calcSizeForSlice(case.object.get("b64").?.string);
        const raw = try arena.allocator().alloc(u8, input);
        try std.base64.standard.Decoder.decode(raw, case.object.get("b64").?.string);
        ids.clearRetainingCapacity();
        try tok.encode(gpa, raw, &ids);
        const want = case.object.get("ids").?.array.items;
        try std.testing.expectEqual(want.len, ids.items.len);
        for (want, ids.items) |w, got| try std.testing.expectEqual(@as(u32, @intCast(w.integer)), got);
        text.clearRetainingCapacity();
        try tok.decode(gpa, ids.items, true, &text);
        try std.testing.expectEqualStrings(case.object.get("text").?.string, text.items);
        text.clearRetainingCapacity();
        try tok.decode(gpa, ids.items, false, &text);
        try std.testing.expectEqualStrings(case.object.get("text_special").?.string, text.items);
        n += 1;
    }
    try std.testing.expect(n >= 40);
}

test "streaming decode releases only complete UTF-8 and equals one-shot decode" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    // "é" split across two calls, then a lone continuation byte and a truncated 4-byte lead.
    const bytes = "a\xC3\xA9\x80\xF0\x9F";
    var used = try appendLossy(gpa, &out, bytes[0..2], false);
    try std.testing.expectEqualStrings("a", out.items);
    try std.testing.expectEqual(@as(usize, 1), used);
    used += try appendLossy(gpa, &out, bytes[used..], false);
    try std.testing.expectEqualStrings("a\u{E9}\u{FFFD}", out.items);
    _ = try appendLossy(gpa, &out, bytes[used..], true);
    try std.testing.expectEqualStrings("a\u{E9}\u{FFFD}\u{FFFD}", out.items);
    // A surrogate's encoding is three maximal subparts: ED, A0, 80.
    out.clearRetainingCapacity();
    _ = try appendLossy(gpa, &out, "\xED\xA0\x80", true);
    try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD}\u{FFFD}", out.items);
    try std.testing.expect(!validUtf8("\xED\xA0\x80") and validUtf8("\xF4\x8F\xBF\xBF") and !validUtf8("\xF4\x90\x80\x80"));
}

test "pre-tokenizer regex alternatives" {
    const cases = [_]struct { []const u8, []const []const u8 }{
        .{ "Hello world", &.{ "Hello", " world" } },
        .{ "I'm 12345 ok", &.{ "I", "'m", " ", "123", "45", " ok" } },
        .{ "'SA 'ſx", &.{ "'S", "A", " '", "ſx" } },
        .{ "a  \n\n  b", &.{ "a", "  \n\n", " ", " b" } },
        .{ "x   ", &.{ "x", "   " } },
        .{ "x\t\ty", &.{ "x", "\t", "\ty" } },
        .{ " !!\r\n\r\nz", &.{ " !!\r\n\r\n", "z" } },
        .{ "\u{3000}\u{4E2D}\u{6587}", &.{"\u{3000}\u{4E2D}\u{6587}"} },
    };
    for (cases) |case| {
        var i: usize = 0;
        for (case[1]) |want| {
            const end = pieceEnd(case[0], i);
            try std.testing.expectEqualStrings(want, case[0][i..end]);
            i = end;
        }
        try std.testing.expectEqual(case[0].len, i);
    }
}

test "o200k pre-tokenizer regex alternatives" {
    const cases = [_]struct { []const u8, []const []const u8 }{
        .{ "HelloWorld", &.{ "Hello", "World" } },
        .{ "don't IT'S", &.{ "don't", " IT'S" } },
        .{ " 's", &.{ " '", "s" } },
        .{ "\u{4E2D}A", &.{ "\u{4E2D}", "A" } },
        .{ "\u{4E2D}\u{4E2D}A", &.{ "\u{4E2D}\u{4E2D}", "A" } },
        .{ "e\u{0301}x \u{0301}A", &.{ "e\u{0301}x", " \u{0301}", "A" } },
        .{ "!\n/x", &.{ "!\n/", "x" } },
        .{ "12345", &.{ "123", "45" } },
        .{ "a  \n\n  b", &.{ "a", "  \n\n", " ", " b" } },
    };
    for (cases) |case| {
        var i: usize = 0;
        for (case[1]) |want| {
            const end = pieceEndO200k(case[0], i);
            try std.testing.expectEqualStrings(want, case[0][i..end]);
            i = end;
        }
        try std.testing.expectEqual(case[0].len, i);
    }
}

test "unsupported tokenizer features are named" {
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.UnsupportedTokenizer, Tokenizer.init(std.testing.allocator, "{\"normalizer\":{\"type\":\"NFC\"}}", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "normalizer") != null);
    try std.testing.expectError(error.UnsupportedTokenizer, Tokenizer.init(std.testing.allocator, "{\"pre_tokenizer\":{\"type\":\"Whitespace\"}}", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Whitespace") != null);
}

test "metaspace byte-fallback tokenizer matches SentencePiece prepend_scheme=first and Strip" {
    const gpa = std.testing.allocator;
    const spec =
        \\{
        \\  "version": "1.0",
        \\  "truncation": null,
        \\  "padding": null,
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
        \\    {"id": 13, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        \\    {"id": 14, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        \\  ],
        \\  "normalizer": null,
        \\  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false},
        \\  "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|im_start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [], "special_tokens": {}},
        \\  "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        \\  "model": {
        \\    "type": "BPE",
        \\    "dropout": null,
        \\    "unk_token": "<unk>",
        \\    "continuing_subword_prefix": null,
        \\    "end_of_word_suffix": null,
        \\    "fuse_unk": true,
        \\    "byte_fallback": true,
        \\    "ignore_merges": false,
        \\    "vocab": {
        \\      "<unk>": 0, "<0x0A>": 1, "<0xF0>": 2, "<0x9F>": 3, "<0x98>": 4, "<0x80>": 5,
        \\      "▁": 6, "h": 7, "i": 8, "▁hi": 9, "▁h": 10, "<0x55>": 11, "<0x9E>": 12
        \\    },
        \\    "merges": [["▁", "h"], ["▁h", "i"]]
        \\  }
        \\}
    ;
    var diag: Diagnostic = .{};
    var tok = Tokenizer.init(gpa, spec, &diag) catch |err| {
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer tok.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    // prepend_scheme = "first" adds ▁ at start of input and Strip trims one leading space on decode.
    try tok.encode(gpa, "hi", &ids);
    try std.testing.expectEqualSlices(u32, &.{9}, ids.items);
    try tok.decode(gpa, ids.items, true, &out);
    try std.testing.expectEqualStrings("hi", out.items);

    // Non-normalized special tokens don't trigger prepend_scheme on following chunks.
    ids.clearRetainingCapacity();
    try tok.encode(gpa, "<|im_start|>hi<|im_end|>", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 13, 7, 8, 14 }, ids.items);
    out.clearRetainingCapacity();
    try tok.decode(gpa, ids.items, true, &out);
    try std.testing.expectEqualStrings("hi", out.items);
    out.clearRetainingCapacity();
    try tok.decode(gpa, ids.items, false, &out);
    try std.testing.expectEqualStrings("<|im_start|>hi<|im_end|>", out.items);

    // ByteFallback decodes split multi-byte UTF-8 sequences via Stream cleanly.
    ids.clearRetainingCapacity();
    try tok.encode(gpa, "hi\n\u{1F600}", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 9, 1, 2, 3, 4, 5 }, ids.items);
    out.clearRetainingCapacity();
    try tok.decode(gpa, ids.items, true, &out);
    try std.testing.expectEqualStrings("hi\n\u{1F600}", out.items);

    var stream: Stream = .{};
    defer stream.deinit(gpa);
    out.clearRetainingCapacity();
    for (ids.items) |id| try stream.push(gpa, &tok, id, true, &out);
    try stream.finish(gpa, &out);
    try std.testing.expectEqualStrings("hi\n\u{1F600}", out.items);

    // Invalid consecutive ByteFallback run turns every byte in the run to U+FFFD.
    const bad_run = [_]u32{ 11, 12, 11 };
    out.clearRetainingCapacity();
    try tok.decode(gpa, &bad_run, true, &out);
    try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD}\u{FFFD}", out.items);
    var stream2: Stream = .{};
    defer stream2.deinit(gpa);
    out.clearRetainingCapacity();
    for (bad_run) |id| try stream2.push(gpa, &tok, id, true, &out);
    try stream2.finish(gpa, &out);
    try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD}\u{FFFD}", out.items);
}

test "tokenizer SIMD UTF-8 validation and lossy append match across 16-byte boundaries" {
    const gpa = std.testing.allocator;
    var buf: [96]u8 = undefined;
    for (0..66) |n| {
        @memset(buf[0..n], 'a');
        try std.testing.expect(validUtf8(buf[0..n]));
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        const consumed = try appendLossy(gpa, &out, buf[0..n], true);
        try std.testing.expectEqual(n, consumed);
        try std.testing.expectEqualStrings(buf[0..n], out.items);

        // Place valid and invalid UTF-8 right on the tail/boundary at index n.
        var mixed = try gpa.alloc(u8, n + 4);
        defer gpa.free(mixed);
        @memcpy(mixed[0..n], buf[0..n]);
        @memcpy(mixed[n..][0..4], "\xF0\x9F\x98\x80");
        try std.testing.expect(validUtf8(mixed));

        mixed[n + 3] = 0xFF;
        try std.testing.expect(!validUtf8(mixed));
        out.clearRetainingCapacity();
        const c2 = try appendLossy(gpa, &out, mixed, true);
        try std.testing.expectEqual(mixed.len, c2);
        try std.testing.expectEqualStrings(buf[0..n], out.items[0..n]);
        try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD}", out.items[n..]);
    }
}

test "encodeWithSpans and pieceAlign produce exact UTF-8 byte spans" {
    const gpa = std.testing.allocator;
    var diag: Diagnostic = .{};
    var tok = Tokenizer.init(gpa, fixture_json, &diag) catch |err| {
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer tok.deinit();

    const samples = [_][]const u8{
        "Hello world! CTR-8841-992B",
        "caf\u{00E9} \u{4E2D}\u{6587} \u{1F600} secret_key = \"a1b2c3d4\"",
        "<|im_start|>hello <think>ok</think><|im_end|>",
    };

    for (samples) |sample| {
        var plain: std.ArrayList(u32) = .empty;
        defer plain.deinit(gpa);
        try tok.encode(gpa, sample, &plain);

        const enc = try tok.encodeWithSpans(gpa, sample, false);
        defer gpa.free(enc.tokens);
        defer gpa.free(enc.spans);
        try std.testing.expectEqualSlices(u32, plain.items, enc.tokens);
        try std.testing.expectEqual(enc.tokens.len, enc.spans.len);

        // Spans tile the entire input cleanly in exact UTF-8 byte order.
        var prev_end: u32 = 0;
        for (enc.spans) |sp| {
            try std.testing.expectEqual(prev_end, sp.start);
            try std.testing.expect(sp.start <= sp.end);
            try std.testing.expect(sp.end <= sample.len);
            prev_end = sp.end;
        }
        try std.testing.expectEqual(@as(u32, @intCast(sample.len)), prev_end);

        // pieceAlign matches encodeWithSpans exactly on valid UTF-8.
        const aligned = try tok.pieceAlign(gpa, enc.tokens, sample);
        defer gpa.free(aligned);
        try std.testing.expectEqualSlices(ByteSpan, enc.spans, aligned);

        // With add_bos = true, BOS gets {0, 0} and all subsequent spans stay identical.
        const enc_bos = try tok.encodeWithSpans(gpa, sample, true);
        defer gpa.free(enc_bos.tokens);
        defer gpa.free(enc_bos.spans);
        try std.testing.expectEqual(plain.items.len + 1, enc_bos.tokens.len);
        try std.testing.expectEqual(tok.bosId().?, enc_bos.tokens[0]);
        try std.testing.expectEqual(ByteSpan{ .start = 0, .end = 0 }, enc_bos.spans[0]);
        try std.testing.expectEqualSlices(ByteSpan, enc.spans, enc_bos.spans[1..]);

        const aligned_bos = try tok.pieceAlign(gpa, enc_bos.tokens, sample);
        defer gpa.free(aligned_bos);
        try std.testing.expectEqualSlices(ByteSpan, enc_bos.spans, aligned_bos);
    }

    // Invalid UTF-8 bytes remain safely clamped inside input bounds.
    const bad = "ok\xFF\xFEend";
    const enc_bad = try tok.encodeWithSpans(gpa, bad, false);
    defer gpa.free(enc_bad.tokens);
    defer gpa.free(enc_bad.spans);
    try std.testing.expectEqual(enc_bad.tokens.len, enc_bad.spans.len);
    for (enc_bad.spans) |sp| {
        try std.testing.expect(sp.start <= sp.end);
        try std.testing.expect(sp.end <= bad.len);
    }

    // Metaspace byte-fallback tokenizer aligns prepended ▁ and split multi-byte UTF-8 accurately.
    const meta_spec =
        \\{
        \\  "version": "1.0",
        \\  "truncation": null,
        \\  "padding": null,
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
        \\    {"id": 13, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        \\    {"id": 14, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        \\  ],
        \\  "normalizer": null,
        \\  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false},
        \\  "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|im_start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [], "special_tokens": {}},
        \\  "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        \\  "model": {
        \\    "type": "BPE",
        \\    "dropout": null,
        \\    "unk_token": "<unk>",
        \\    "continuing_subword_prefix": null,
        \\    "end_of_word_suffix": null,
        \\    "fuse_unk": true,
        \\    "byte_fallback": true,
        \\    "ignore_merges": false,
        \\    "vocab": {
        \\      "<unk>": 0, "<0x0A>": 1, "<0xF0>": 2, "<0x9F>": 3, "<0x98>": 4, "<0x80>": 5,
        \\      "▁": 6, "h": 7, "i": 8, "▁hi": 9, "▁h": 10, "<0x55>": 11, "<0x9E>": 12
        \\    },
        \\    "merges": [["▁", "h"], ["▁h", "i"]]
        \\  }
        \\}
    ;
    var meta_diag: Diagnostic = .{};
    var meta_tok = try Tokenizer.init(gpa, meta_spec, &meta_diag);
    defer meta_tok.deinit();

    const meta_in = "hi\n\u{1F600}";
    const meta_enc = try meta_tok.encodeWithSpans(gpa, meta_in, false);
    defer gpa.free(meta_enc.tokens);
    defer gpa.free(meta_enc.spans);
    try std.testing.expectEqualSlices(u32, &.{ 9, 1, 2, 3, 4, 5 }, meta_enc.tokens);
    try std.testing.expectEqual(ByteSpan{ .start = 0, .end = 2 }, meta_enc.spans[0]);
    try std.testing.expectEqual(ByteSpan{ .start = 2, .end = 3 }, meta_enc.spans[1]);
    try std.testing.expectEqual(ByteSpan{ .start = 3, .end = 4 }, meta_enc.spans[2]);
    try std.testing.expectEqual(ByteSpan{ .start = 6, .end = 7 }, meta_enc.spans[5]);

    const meta_aligned = try meta_tok.pieceAlign(gpa, meta_enc.tokens, meta_in);
    defer gpa.free(meta_aligned);
    try std.testing.expectEqualSlices(ByteSpan, meta_enc.spans, meta_aligned);
}

test "Tekken pre-tokenizer (right-aligned digits, multi-byte UTF-8, no English contractions) and ByteLevel TemplateProcessing" {
    const gpa = std.testing.allocator;

    // 1. Direct `pieceEndTekken` right-aligned 3-digit splits.
    {
        const s = "1234567 123456 12345 12";
        const expected = [_][]const u8{ "1", "234", "567", " ", "123", "456", " ", "12", "345", " ", "12" };
        var pos: usize = 0;
        for (expected) |want| {
            const end = pieceEndTekken(s, pos);
            try std.testing.expectEqualStrings(want, s[pos..end]);
            pos = end;
        }
        try std.testing.expectEqual(s.len, pos);
    }

    // 2. Multi-byte UTF-8 \p{N} (Arabic-Indic digits ١٢٣٤ = 4 digits -> 1 + 3) and contractions omitted.
    {
        const s = "\u{0661}\u{0662}\u{0663}\u{0664} don't I'll";
        const expected = [_][]const u8{
            "\u{0661}",
            "\u{0662}\u{0663}\u{0664}",
            " don",
            "'t",
            " I",
            "'ll",
        };
        var pos: usize = 0;
        for (expected) |want| {
            const end = pieceEndTekken(s, pos);
            try std.testing.expectEqualStrings(want, s[pos..end]);
            pos = end;
        }
        try std.testing.expectEqual(s.len, pos);
    }

    // 3. Full Tekken Tokenizer.init + O(N) digit-run encode/encodeWithSpans + ByteLevel TemplateProcessing (Glimmer style).
    const tekken_spec =
        \\{
        \\  "version": "1.0",
        \\  "truncation": null,
        \\  "padding": null,
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        \\  ],
        \\  "normalizer": null,
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
        \\      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        \\    ]
        \\  },
        \\  "post_processor": {
        \\    "type": "TemplateProcessing",
        \\    "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        \\    "pair": [],
        \\    "special_tokens": {}
        \\  },
        \\  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        \\  "model": {
        \\    "type": "BPE",
        \\    "dropout": null,
        \\    "unk_token": null,
        \\    "continuing_subword_prefix": null,
        \\    "end_of_word_suffix": null,
        \\    "fuse_unk": false,
        \\    "byte_fallback": false,
        \\    "ignore_merges": false,
        \\    "vocab": {
        \\      "<s>": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
        \\      "12": 8, "23": 9, "234": 10, "56": 11, "567": 12, "123": 13, "45": 14, "456": 15
        \\    },
        \\    "merges": [
        \\      ["1", "2"], ["2", "3"], ["23", "4"], ["5", "6"], ["56", "7"],
        \\      ["12", "3"], ["4", "5"], ["45", "6"]
        \\    ]
        \\  }
        \\}
    ;
    var diag: Diagnostic = .{};
    var tok = Tokenizer.init(gpa, tekken_spec, &diag) catch |err| {
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer tok.deinit();

    // "1234567" -> right-aligned ["1", "234", "567"] -> tokens [1, 10, 12] (NOT left-aligned ["123", "456", "7"]).
    const enc = try tok.encodeWithSpans(gpa, "1234567", false);
    defer gpa.free(enc.tokens);
    defer gpa.free(enc.spans);
    try std.testing.expectEqualSlices(u32, &.{ 1, 10, 12 }, enc.tokens);
    try std.testing.expectEqual(ByteSpan{ .start = 0, .end = 1 }, enc.spans[0]);
    try std.testing.expectEqual(ByteSpan{ .start = 1, .end = 4 }, enc.spans[1]);
    try std.testing.expectEqual(ByteSpan{ .start = 4, .end = 7 }, enc.spans[2]);

    // "123456" -> ["123", "456"] -> [13, 15].
    var ids2: std.ArrayList(u32) = .empty;
    defer ids2.deinit(gpa);
    try tok.encode(gpa, "123456", &ids2);
    try std.testing.expectEqualSlices(u32, &.{ 13, 15 }, ids2.items);

    // ByteLevel + TemplateProcessing round-trips decode cleanly.
    var dec: std.ArrayList(u8) = .empty;
    defer dec.deinit(gpa);
    try tok.decode(gpa, enc.tokens, true, &dec);
    try std.testing.expectEqualStrings("1234567", dec.items);
}
