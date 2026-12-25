//! Persistent JSONL session over the megakernel, the `flint session` protocol:
//! request {id, tokens, max_tokens, reset, return_logits}; tokens are only the
//! new suffix; every generated token (EOS included) is committed to state.
const std = @import("std");
const exec = @import("exec.zig");
const dflash2 = @import("dflash2.zig");
const vision_mod = @import("vision.zig");
const io = @import("io.zig");
const kv_cartridge = @import("kv_cartridge.zig");
const loader = @import("loader.zig");
const sample_mod = @import("sample.zig");
const tokenizer_mod = @import("tokenizer.zig");
const cls_router = @import("cls/serving_router.zig");
const cls_config = @import("cls/config.zig");
const cls_engine = @import("cls/engine.zig");
const Allocator = std.mem.Allocator;

extern "c" fn read(c_int, [*]u8, usize) isize;
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(c_int) c_int;

/// Soft-cancellation flag set by SIGUSR1 so an adapter can stop an in-flight decode
/// (client abort or stop-sequence match) without killing the session process or losing
/// loaded weights / GPU pipelines.
var cancel_requested = std.atomic.Value(bool).init(false);

fn onCancel(_: std.posix.SIG) callconv(.c) void {
    cancel_requested.store(true, .seq_cst);
}

fn catchCancel() void {
    var act: std.posix.Sigaction = .{
        .handler = .{ .handler = onCancel },
        .mask = std.posix.sigemptyset(),
        .flags = std.posix.SA.RESTART,
    };
    std.posix.sigaction(.USR1, &act, null);
}

pub const max_line_bytes = 64 * 1024 * 1024;

pub const Options = struct {
    tree: bool = false,
    tree_nodes: u32 = 7,
    cls_tok: ?*const tokenizer_mod.Tokenizer = null,
    model_cfg_hash: u64 = 0,
};

pub const ClsCmd = enum {
    ingest,
    load,
    diff,
    rollback,
    query,

    pub fn parse(s: []const u8) ?ClsCmd {
        if (std.mem.eql(u8, s, "ingest")) return .ingest;
        if (std.mem.eql(u8, s, "load")) return .load;
        if (std.mem.eql(u8, s, "diff")) return .diff;
        if (std.mem.eql(u8, s, "rollback")) return .rollback;
        if (std.mem.eql(u8, s, "query")) return .query;
        return null;
    }
};

pub const Request = struct {
    id: u32 = 0,
    tokens: []const u32 = &.{},
    images: []const []const u8 = &.{},
    max_image_tokens: u32 = vision_mod.default_max_image_tokens,
    max_tokens: u32 = 128,
    reset: bool = false,
    return_logits: bool = false,
    stream: bool = false,
    kv_in: ?[]const u8 = null,
    kv_out: ?[]const u8 = null,
    kv_dtype: ?[]const u8 = null,
    kv_async: bool = false,
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    repetition_penalty: f32 = 1,
    dry_multiplier: f32 = 0,
    dry_base: f32 = 1.75,
    dry_allowed_length: u32 = 2,
    dry_penalty_last_n: u32 = 512,
    dry_breakers: []const u32 = &.{},
    loop_breaker_repeats: u32 = 0,
    seed: ?u64 = null,
    max_thinking_tokens: u32 = 0,
    think_end_token: u32 = 0,
    cls_cmd: ?ClsCmd = null,
    cls_session: ?[]const u8 = null,
    cls_repo: ?[]const u8 = null,
    cls_context_file: ?[]const u8 = null,
    cls_diff_file: ?[]const u8 = null,
    cls_load_path: ?[]const u8 = null,
    cls_save_path: ?[]const u8 = null,
    cls_tokenizer_path: ?[]const u8 = null,
    cls_hippo_tokens: ?u32 = null,
    cls_salience: ?[]const u8 = null,
    cls_query_symbols: []const []const u8 = &.{},
    cls_strict: bool = false,
    tree: ?bool = null,
    tree_nodes: ?u32 = null,
};

pub const Response = struct {
    id: u32,
    tokens: []const u32,
    eos: bool,
    cancelled: bool = false,
    cache_before: u32,
    cache_after: u32,
    prefill_tokens: usize,
    decode_forward_tokens: usize,
    reused_prefix_tokens: u32,
    prefill_seconds: f64,
    decode_seconds: f64,
    kv_allocated_bytes: u64,
    kv_valid_bytes: u64,
    kv_out_bytes: u64 = 0,
    kv_storage: []const u8 = "fp32",
    speculative_batches: usize = 0,
    speculative_proposed: usize = 0,
    speculative_accepted: usize = 0,
    prefill_forwards: usize,
    dispatches: u64,
    prefill_logits: ?[]const f32,
    final_logits: ?[]const f32,
    image_token_counts: ?[]const u32 = null,
};

/// Bounded framing; same rules as src/session.zig's LineBuffer.
pub const LineBuffer = struct {
    storage: []u8,
    len: usize = 0,

    pub fn push(self: *LineBuffer, byte: u8) !?[]const u8 {
        if (byte == '\n') {
            const line = self.storage[0..self.len];
            self.len = 0;
            return line;
        }
        if (self.len >= @min(self.storage.len, max_line_bytes)) return error.LineTooLong;
        self.storage[self.len] = byte;
        self.len += 1;
        return null;
    }
    pub fn finish(self: *LineBuffer) ?[]const u8 {
        if (self.len == 0) return null;
        const line = self.storage[0..self.len];
        self.len = 0;
        return line;
    }
};

fn jsonU32(value: std.json.Value) !u32 {
    return switch (value) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidRequestInteger,
        else => error.InvalidRequestInteger,
    };
}
fn jsonBool(value: std.json.Value) !bool {
    return switch (value) {
        .bool => |b| b,
        else => error.InvalidRequestBoolean,
    };
}
fn jsonString(value: std.json.Value) ![]const u8 {
    return switch (value) {
        .string => |s| s,
        else => error.InvalidRequestString,
    };
}
fn jsonF32(value: std.json.Value) !f32 {
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |f| @floatCast(f),
        else => error.InvalidRequestNumber,
    };
}
fn jsonU64(value: std.json.Value) !u64 {
    return switch (value) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidRequestInteger,
        else => error.InvalidRequestInteger,
    };
}
fn jsonU32Slice(a: Allocator, value: std.json.Value) ![]const u32 {
    const items = switch (value) {
        .array => |array| array.items,
        else => return error.InvalidRequestArray,
    };
    const out = try a.alloc(u32, items.len);
    for (items, out) |item, *dst| dst.* = try jsonU32(item);
    return out;
}
fn jsonStringSlice(a: Allocator, value: std.json.Value) ![]const []const u8 {
    const items = switch (value) {
        .array => |array| array.items,
        else => return error.InvalidRequestArray,
    };
    const out = try a.alloc([]const u8, items.len);
    for (items, out) |item, *dst| dst.* = try jsonString(item);
    return out;
}

/// Rejects coercions, duplicate and unknown fields, and missing tokens.
pub fn parse(a: Allocator, line: []const u8) !Request {
    if (line.len > max_line_bytes) return error.LineTooLong;
    const value = try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{
        .allocate = .alloc_always,
        .duplicate_field_behavior = .@"error",
        .max_value_len = max_line_bytes,
    });
    const object = switch (value) {
        .object => |object| object,
        else => return error.InvalidRequestObject,
    };
    var fields = object.iterator();
    while (fields.next()) |field| {
        const name = field.key_ptr.*;
        inline for (.{
            "id",
            "tokens",
            "images",
            "max_image_tokens",
            "max_tokens",
            "reset",
            "return_logits",
            "stream",
            "kv_in",
            "kv_out",
            "kv_dtype",
            "kv_async",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_penalty_last_n",
            "dry_breakers",
            "loop_breaker_repeats",
            "seed",
            "max_thinking_tokens",
            "think_end_token",
            "tree",
            "tree_nodes",
            "cls_cmd",
            "cls_session",
            "cls_repo",
            "cls_context_file",
            "cls_diff_file",
            "cls_load_path",
            "cls_save_path",
            "cls_tokenizer_path",
            "tokenizer_path",
            "cls_hippo_tokens",
            "cls_salience",
            "cls_query_symbols",
            "cls_strict",
        }) |known| {
            if (std.mem.eql(u8, name, known)) break;
        } else return error.UnknownRequestField;
    }

    const cls_cmd: ?ClsCmd = if (object.get("cls_cmd")) |v|
        ClsCmd.parse(try jsonString(v)) orelse return error.InvalidClsCmd
    else
        null;

    const needs_tokens = cls_cmd == null or cls_cmd.? == .query;
    var tokens: []const u32 = &.{};
    if (object.get("tokens")) |token_value| {
        const items = switch (token_value) {
            .array => |array| array.items,
            else => return error.InvalidTokens,
        };
        if (needs_tokens and items.len == 0 and (cls_cmd != null or object.get("kv_out") == null)) return error.EmptyPrompt;
        const out_toks = try a.alloc(u32, items.len);
        for (items, out_toks) |item, *token| token.* = try jsonU32(item);
        tokens = out_toks;
    } else if (needs_tokens) {
        return error.MissingTokens;
    }

    var images: []const []const u8 = &.{};
    if (object.get("images")) |iv| {
        const arr = switch (iv) {
            .array => |array| array.items,
            else => return error.InvalidImages,
        };
        const out = try a.alloc([]const u8, arr.len);
        for (arr, out) |item, *dst| dst.* = try jsonString(item);
        images = out;
    }
    const cls_session = if (object.get("cls_session")) |v| try jsonString(v) else null;
    const cls_repo = if (object.get("cls_repo")) |v| try jsonString(v) else null;
    const cls_context_file = if (object.get("cls_context_file")) |v| try jsonString(v) else null;
    const cls_diff_file = if (object.get("cls_diff_file")) |v| try jsonString(v) else null;
    const cls_load_path = if (object.get("cls_load_path")) |v| try jsonString(v) else null;
    const cls_save_path = if (object.get("cls_save_path")) |v| try jsonString(v) else null;

    const cls_tok_raw = object.get("cls_tokenizer_path");
    const tok_alias_raw = object.get("tokenizer_path");
    if (cls_tok_raw != null and tok_alias_raw != null) return error.DuplicateField;
    const cls_tokenizer_path: ?[]const u8 = if (cls_tok_raw) |v|
        try jsonString(v)
    else if (tok_alias_raw) |v|
        try jsonString(v)
    else
        null;

    const cls_hippo_tokens: ?u32 = if (object.get("cls_hippo_tokens")) |v| blk: {
        const n = try jsonU32(v);
        if (n == 0) return error.InvalidRequestInteger;
        break :blk n;
    } else null;

    const cls_salience: ?[]const u8 = if (object.get("cls_salience")) |v| blk: {
        const s = try jsonString(v);
        if (cls_config.SalienceMode.parse(s) == null) return error.InvalidSalienceMode;
        break :blk s;
    } else null;

    const cls_query_symbols: []const []const u8 = if (object.get("cls_query_symbols")) |v|
        try jsonStringSlice(a, v)
    else
        &.{};
    const cls_strict = if (object.get("cls_strict")) |v| try jsonBool(v) else false;

    if (cls_cmd) |cmd| {
        switch (cmd) {
            .ingest => {
                if (cls_session == null or cls_session.?.len == 0) return error.MissingClsSession;
                if (cls_context_file == null or cls_context_file.?.len == 0) return error.MissingClsContextFile;
            },
            .load => {
                if (cls_session == null or cls_session.?.len == 0) return error.MissingClsSession;
                if (cls_load_path == null or cls_load_path.?.len == 0) return error.MissingClsLoadPath;
            },
            .diff => {
                if (cls_session == null or cls_session.?.len == 0) return error.MissingClsSession;
                if (cls_diff_file == null or cls_diff_file.?.len == 0) return error.MissingClsDiffFile;
            },
            .query => {
                if (cls_session == null or cls_session.?.len == 0) return error.MissingClsSession;
            },
            .rollback => {},
        }
    }

    const tree_nodes: ?u32 = if (object.get("tree_nodes")) |v| blk: {
        const tn = try jsonU32(v);
        if (tn == 0 or tn > 31) return error.InvalidTreeSize;
        break :blk tn;
    } else null;
    return .{
        .id = if (object.get("id")) |v| try jsonU32(v) else 0,
        .tokens = tokens,
        .images = images,
        .max_image_tokens = if (object.get("max_image_tokens")) |v| try jsonU32(v) else vision_mod.default_max_image_tokens,
        .max_tokens = if (object.get("max_tokens")) |v| try jsonU32(v) else 128,
        .reset = if (object.get("reset")) |v| try jsonBool(v) else false,
        .return_logits = if (object.get("return_logits")) |v| try jsonBool(v) else false,
        .stream = if (object.get("stream")) |v| try jsonBool(v) else false,
        .kv_in = if (object.get("kv_in")) |v| try jsonString(v) else null,
        .kv_out = if (object.get("kv_out")) |v| try jsonString(v) else null,
        .kv_dtype = if (object.get("kv_dtype")) |v| try jsonString(v) else null,
        .kv_async = if (object.get("kv_async")) |v| try jsonBool(v) else false,
        .temperature = if (object.get("temperature")) |v| try jsonF32(v) else 0,
        .top_p = if (object.get("top_p")) |v| try jsonF32(v) else 1,
        .top_k = if (object.get("top_k")) |v| try jsonU32(v) else 0,
        .min_p = if (object.get("min_p")) |v| try jsonF32(v) else 0,
        .presence_penalty = if (object.get("presence_penalty")) |v| try jsonF32(v) else 0,
        .frequency_penalty = if (object.get("frequency_penalty")) |v| try jsonF32(v) else 0,
        .repetition_penalty = if (object.get("repetition_penalty")) |v| try jsonF32(v) else 1,
        .dry_multiplier = if (object.get("dry_multiplier")) |v| try jsonF32(v) else 0,
        .dry_base = if (object.get("dry_base")) |v| try jsonF32(v) else 1.75,
        .dry_allowed_length = if (object.get("dry_allowed_length")) |v| try jsonU32(v) else 2,
        .dry_penalty_last_n = if (object.get("dry_penalty_last_n")) |v| try jsonU32(v) else 512,
        .dry_breakers = if (object.get("dry_breakers")) |v| try jsonU32Slice(a, v) else &.{},
        .loop_breaker_repeats = if (object.get("loop_breaker_repeats")) |v| try jsonU32(v) else 0,
        .seed = if (object.get("seed")) |v| try jsonU64(v) else null,
        .max_thinking_tokens = if (object.get("max_thinking_tokens")) |v| try jsonU32(v) else 0,
        .think_end_token = if (object.get("think_end_token")) |v| try jsonU32(v) else 0,
        .cls_cmd = cls_cmd,
        .cls_session = cls_session,
        .cls_repo = cls_repo,
        .cls_context_file = cls_context_file,
        .cls_diff_file = cls_diff_file,
        .cls_load_path = cls_load_path,
        .cls_save_path = cls_save_path,
        .cls_tokenizer_path = cls_tokenizer_path,
        .cls_hippo_tokens = cls_hippo_tokens,
        .cls_salience = cls_salience,
        .cls_query_symbols = cls_query_symbols,
        .cls_strict = cls_strict,
        .tree = if (object.get("tree")) |v| try jsonBool(v) else null,
        .tree_nodes = tree_nodes,
    };
}

pub const Preflight = struct { cache_before: u32, required: u64 };

/// Reserve a forward for every generated token, including EOS and the last.
pub fn validate(request: Request, position: u32, context: u32, vocab: u32) !Preflight {
    if (request.tokens.len == 0) return error.EmptyPrompt;
    for (request.tokens) |token| if (token >= vocab) return error.InvalidToken;
    const before = if (request.reset) @as(u32, 0) else position;
    const required = @as(u64, before) + request.tokens.len + request.max_tokens;
    if (required > context) return error.ContextExhausted;
    return .{ .cache_before = before, .required = required };
}

fn finite(logits: []const f32) !void {
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
}

/// Expand single `<|unused_200054|>` image placeholders into `counts[k]` copies if
/// `tokens` has one placeholder per image; otherwise verify exact total count match.
pub fn expandImagePlaceholders(a: Allocator, tokens: []const u32, counts: []const u32, total_vis: u32, token_id: u32) ![]const u32 {
    var placeholders: usize = 0;
    for (tokens) |t| if (t == token_id) {
        placeholders += 1;
    };
    if (placeholders == total_vis) return tokens;
    if (placeholders != counts.len) return error.VisionTokenCountMismatch;
    var out: std.ArrayList(u32) = .empty;
    try out.ensureTotalCapacity(a, tokens.len - placeholders + total_vis);
    var img_i: usize = 0;
    for (tokens) |t| {
        if (t == token_id) {
            for (0..counts[img_i]) |_| try out.append(a, token_id);
            img_i += 1;
        } else {
            try out.append(a, t);
        }
    }
    return out.items;
}

fn saveCartridgeOut(
    engine: *exec.Engine,
    gpa: Allocator,
    a: Allocator,
    draft: ?*dflash2.Draft,
    kv_writer: *kv_cartridge.AsyncWriter,
    out_path: []const u8,
    dtype: kv_cartridge.DType,
    async_write: bool,
) !u64 {
    if (async_write) {
        const ser = try kv_cartridge.serializeToBytes(engine, gpa, dtype, "{}");
        errdefer gpa.free(ser.bytes);
        var df_path_opt: ?[]const u8 = null;
        var df_bytes_opt: ?[]u8 = null;
        errdefer if (df_bytes_opt) |b| gpa.free(b);
        if (draft) |d| {
            try engine.ctx.finish();
            df_path_opt = try std.fmt.allocPrint(a, "{s}.df2", .{out_path});
            df_bytes_opt = try d.serializeCartridge(gpa);
        }
        const total_bytes: u64 = ser.bytes.len + (if (df_bytes_opt) |b| b.len else 0);
        try kv_writer.enqueue(out_path, ser.bytes, df_path_opt, df_bytes_opt);
        return total_bytes;
    } else {
        kv_writer.drain();
        const sum = try kv_cartridge.save(engine, a, out_path, dtype, "{}");
        var total_bytes: u64 = sum.bytes;
        if (draft) |d| {
            try engine.ctx.finish();
            const df_path = try std.fmt.allocPrint(a, "{s}.df2", .{out_path});
            try d.saveCartridge(a, df_path);
            const kv_dim = d.cfg.num_key_value_heads * d.cfg.head_dim;
            const ring_words: u64 = (@as(u64, d.ring_cap) * kv_dim + 1) / 2;
            total_bytes += 32 + @as(u64, d.layers.len) * 2 * ring_words * 4;
        }
        return total_bytes;
    }
}

inline fn cleanF32(v: f32) f32 {
    return if (std.math.isFinite(v)) v else 0.0;
}

inline fn cleanF64(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn emitJsonLine(a: Allocator, val: anytype) !void {
    const json = try std.json.Stringify.valueAlloc(a, val, .{});
    try io.out(json);
    try io.out("\n");
}

fn fileExists(a: Allocator, path: []const u8) bool {
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const fd = open(z, 0);
    if (fd < 0) return false;
    _ = close(fd);
    return true;
}

fn resolveTokenizerPath(a: Allocator, raw_path: []const u8) ![]const u8 {
    if (std.mem.endsWith(u8, raw_path, ".json")) return raw_path;
    const primary = try std.fs.path.join(a, &.{ raw_path, "tokenizer.json" });
    if (fileExists(a, primary)) return primary;
    const compat = try std.fs.path.join(a, &.{ raw_path, "tokenizer-compat", "tokenizer.json" });
    if (fileExists(a, compat)) return compat;
    return raw_path;
}

fn parseHexKey32(hex: []const u8) ![32]u8 {
    if (hex.len != 64) return error.InvalidHmacKey;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        out[i] = std.fmt.parseInt(u8, hex[i * 2 ..][0..2], 16) catch return error.InvalidHmacKey;
    }
    return out;
}

fn deriveClsHmacKey() ![32]u8 {
    if (std.c.getenv("NANO_CLS_HMAC_KEY")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 64) return parseHexKey32(s);
        var out: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(s, &out, .{});
        return out;
    }
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("nanoattention:cls:cli:default-key:v1", &out, .{});
    return out;
}

fn buildClsConfig(request: Request) !cls_config.Config {
    var cfg: cls_config.Config = .{};
    if (comptime @hasField(cls_config.Config, "ttt_enabled")) {
        cfg.ttt_enabled = false;
    }
    if (request.cls_hippo_tokens) |ht| {
        cfg.max_hippo_tokens = ht;
        const cap = cfg.effectiveHippoCap();
        if (cfg.recency_tail_tokens >= cap) {
            cfg.recency_tail_tokens = if (cap > 4) cap / 4 else 0;
        }
    }
    if (request.cls_salience) |sal| {
        cfg.salience_mode = cls_config.SalienceMode.parse(sal) orelse return error.InvalidSalienceMode;
    }
    try cfg.validate();
    return cfg;
}

const ClsIngestEvent = struct {
    id: u32,
    cls_event: []const u8 = "ingested",
    cls_session: []const u8,
    cls_repo: []const u8,
    context_tokens: u32,
    hippo_tokens: u32,
    spans_retained: u32,
    spans_evicted: u32,
    noise_shed_ratio: f32,
    cold_bytes: u64,
    bloom_popcount: u32,
    prefill_ms: f64,
    saved_bytes: ?u64 = null,
};

const ClsLoadEvent = struct {
    id: u32,
    cls_event: []const u8 = "loaded",
    cls_session: []const u8,
    cls_repo: ?[]const u8 = null,
    context_tokens: u32,
    hippo_tokens: u32,
    spans_retained: u32,
    spans_evicted: u32,
    noise_shed_ratio: f32,
    cold_bytes: u64,
    bloom_popcount: u32,
    prefill_ms: f64,
};

const ClsDiffEvent = struct {
    id: u32,
    cls_event: []const u8 = "diff_applied",
    cls_session: []const u8,
    cls_repo: []const u8,
    diff_tokens: u32,
    hippo_tokens: u32,
    spans_retained: u32,
    spans_evicted: u32,
    cold_bytes: u64,
    bloom_popcount: u32,
    diff_ms: f64,
    generation: u32,
    saved_bytes: ?u64 = null,
};

const ClsRollbackEvent = struct {
    id: u32,
    cls_event: []const u8 = "rolled_back",
    rollback_us: f64,
    cache_pos: u32,
};

const ClsRoutedEvent = struct {
    id: u32,
    cls_event: []const u8 = "routed",
    cls_session: []const u8,
    cls_repo: []const u8,
    route: []const u8,
    spill_status: []const u8,
    spill_reason: []const u8,
    escalated: bool,
    spill_eval_us: f64,
    materialized: bool,
    materialize_ms: f64,
    rollback_us: f64,
    hippo_pos: u32,
};

fn initClsRouter(
    gpa: Allocator,
    cfg: cls_config.Config,
    hmac_key: [32]u8,
    model_cfg_hash: u64,
    max_resident_sessions: usize,
) cls_router.HybridServingRouter {
    var r = cls_router.HybridServingRouter.init(gpa, hmac_key, max_resident_sessions);
    r.cfg = cfg;
    r.model_cfg_hash = model_cfg_hash;
    return r;
}

const ClsState = struct {
    gpa: Allocator,
    default_tok: ?*const tokenizer_mod.Tokenizer = null,
    owned_tok: ?tokenizer_mod.Tokenizer = null,
    owned_tok_path: ?[]u8 = null,
    router: ?cls_router.HybridServingRouter = null,
    model_cfg_hash: u64 = 0,
    max_resident_sessions: usize = 64,

    fn deinit(self: *ClsState, engine: *exec.Engine) void {
        if (self.router) |*r| {
            r.deinit(engine);
            self.router = null;
        }
        if (self.owned_tok) |*t| {
            t.deinit();
            self.owned_tok = null;
        }
        if (self.owned_tok_path) |p| {
            self.gpa.free(p);
            self.owned_tok_path = null;
        }
    }

    fn ensureRouter(self: *ClsState, request: Request, apply_cfg: bool) !*cls_router.HybridServingRouter {
        if (self.router == null) {
            const cfg = try buildClsConfig(request);
            const key = try deriveClsHmacKey();
            self.router = initClsRouter(self.gpa, cfg, key, self.model_cfg_hash, self.max_resident_sessions);
        } else if (apply_cfg) {
            const cfg = try buildClsConfig(request);
            if (comptime @hasField(cls_router.HybridServingRouter, "cfg")) {
                self.router.?.cfg = cfg;
            }
        }
        return &self.router.?;
    }

    fn availableTokenizer(self: *const ClsState) ?*const tokenizer_mod.Tokenizer {
        if (self.owned_tok) |*ot| return ot;
        if (self.default_tok) |dt| return dt;
        return null;
    }

    fn resolveTokenizer(self: *ClsState, a: Allocator, req_path: ?[]const u8) !*const tokenizer_mod.Tokenizer {
        if (req_path) |raw_path| {
            const resolved = try resolveTokenizerPath(a, raw_path);
            if (self.owned_tok != null and self.owned_tok_path != null and std.mem.eql(u8, self.owned_tok_path.?, resolved)) {
                return &self.owned_tok.?;
            }
            const bytes = try loader.readFile(a, resolved);
            var diag: tokenizer_mod.Diagnostic = .{};
            var loaded = tokenizer_mod.Tokenizer.init(self.gpa, bytes, &diag) catch |err| switch (err) {
                error.UnsupportedTokenizer => {
                    std.debug.print("Session CLS tokenizer error in {s}: {s}\n", .{ resolved, diag.message() });
                    return err;
                },
                else => return err,
            };
            errdefer loaded.deinit();
            const path_copy = try self.gpa.dupe(u8, resolved);
            if (self.owned_tok) |*old_tok| old_tok.deinit();
            if (self.owned_tok_path) |old_path| self.gpa.free(old_path);
            self.owned_tok = loaded;
            self.owned_tok_path = path_copy;
            return &self.owned_tok.?;
        }
        if (self.default_tok) |dt| return dt;
        if (self.owned_tok) |*ot| return ot;
        return error.MissingClsTokenizer;
    }
};

fn handle(
    engine: *exec.Engine,
    gpa: Allocator,
    line: []const u8,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    kv_writer: *kv_cartridge.AsyncWriter,
    cls_state: *ClsState,
    opts: Options,
) !void {
    cancel_requested.store(false, .seq_cst);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const request = try parse(a, line);
    const is_cls_query = request.cls_cmd != null and request.cls_cmd.? == .query;

    if (request.cls_cmd) |cmd| {
        switch (cmd) {
            .ingest => {
                const session_id = request.cls_session.?;
                const repo_id = request.cls_repo orelse session_id;
                const ctx_file = request.cls_context_file.?;
                const tok = try cls_state.resolveTokenizer(a, request.cls_tokenizer_path);
                const context_bytes = try loader.readFile(a, ctx_file);
                const router = try cls_state.ensureRouter(request, true);
                const summary = try router.ingestAndStore(gpa, engine, tok, session_id, repo_id, context_bytes);
                if (draft) |d| d.reset();
                const saved_bytes: ?u64 = if (request.cls_save_path) |sp|
                    try router.saveSession(gpa, session_id, sp)
                else
                    null;
                const ev: ClsIngestEvent = .{
                    .id = request.id,
                    .cls_session = session_id,
                    .cls_repo = repo_id,
                    .context_tokens = summary.context_tokens,
                    .hippo_tokens = summary.hippo_tokens,
                    .spans_retained = summary.spans_retained,
                    .spans_evicted = summary.spans_evicted,
                    .noise_shed_ratio = cleanF32(summary.noise_shed_ratio),
                    .cold_bytes = summary.cold_bytes,
                    .bloom_popcount = summary.bloom_popcount,
                    .prefill_ms = cleanF64(summary.prefill_ms),
                    .saved_bytes = saved_bytes,
                };
                try emitJsonLine(a, ev);
                return;
            },
            .load => {
                const session_id = request.cls_session.?;
                const load_path = request.cls_load_path.?;
                const router = try cls_state.ensureRouter(request, false);
                const summary = try router.loadAndStore(gpa, engine, session_id, load_path, request.cls_repo);
                const ev: ClsLoadEvent = .{
                    .id = request.id,
                    .cls_session = session_id,
                    .cls_repo = request.cls_repo,
                    .context_tokens = summary.context_tokens,
                    .hippo_tokens = summary.hippo_tokens,
                    .spans_retained = summary.spans_retained,
                    .spans_evicted = summary.spans_evicted,
                    .noise_shed_ratio = cleanF32(summary.noise_shed_ratio),
                    .cold_bytes = summary.cold_bytes,
                    .bloom_popcount = summary.bloom_popcount,
                    .prefill_ms = cleanF64(summary.prefill_ms),
                };
                try emitJsonLine(a, ev);
                return;
            },
            .diff => {
                const session_id = request.cls_session.?;
                const repo_id = request.cls_repo orelse session_id;
                const diff_file = request.cls_diff_file.?;
                const tok = try cls_state.resolveTokenizer(a, request.cls_tokenizer_path);
                const diff_bytes = try loader.readFile(a, diff_file);
                const router = try cls_state.ensureRouter(request, false);
                const summary = try router.applyDiffToSession(gpa, engine, tok, session_id, repo_id, diff_bytes);
                if (draft) |d| d.reset();
                const saved_bytes: ?u64 = if (request.cls_save_path) |sp|
                    try router.saveSession(gpa, session_id, sp)
                else
                    null;
                const ev: ClsDiffEvent = .{
                    .id = request.id,
                    .cls_session = session_id,
                    .cls_repo = repo_id,
                    .diff_tokens = summary.diff_tokens,
                    .hippo_tokens = summary.hippo_tokens,
                    .spans_retained = summary.spans_retained,
                    .spans_evicted = summary.spans_evicted,
                    .cold_bytes = summary.cold_bytes,
                    .bloom_popcount = summary.bloom_popcount,
                    .diff_ms = cleanF64(summary.diff_ms),
                    .generation = summary.generation,
                    .saved_bytes = saved_bytes,
                };
                try emitJsonLine(a, ev);
                return;
            },
            .rollback => {
                const router = try cls_state.ensureRouter(request, false);
                const rollback_us = try router.rollbackActive(engine);
                if (draft) |d| try d.syncClsState(engine.ctx, engine.position, false);
                const ev: ClsRollbackEvent = .{
                    .id = request.id,
                    .rollback_us = cleanF64(rollback_us),
                    .cache_pos = engine.position,
                };
                try emitJsonLine(a, ev);
                return;
            },
            .query => {
                if (request.kv_in != null) return error.ConflictingKvAndCls;
                const session_id = request.cls_session.?;
                const repo_id = request.cls_repo orelse session_id;
                const router = try cls_state.ensureRouter(request, false);
                var decoded_query: std.ArrayList(u8) = .empty;
                if (request.cls_query_symbols.len == 0) {
                    if (cls_state.availableTokenizer()) |tok| {
                        tok.decode(a, request.tokens, true, &decoded_query) catch {};
                    }
                }
                var probe_syms = try cls_engine.buildProbeSymbols(gpa, request.cls_query_symbols, decoded_query.items);
                defer probe_syms.deinit(gpa);
                const rdec = if (request.cls_strict)
                    try router.routeQuery(engine, session_id, repo_id, probe_syms.slices.items, true, .strict_fail_closed)
                else
                    try router.routeQuery(engine, session_id, repo_id, probe_syms.slices.items, true, .cls_raw_with_spill_flag);
                const escalated_strict = (request.cls_strict and rdec.escalated) or rdec.route == .escalate_ol;
                if (!escalated_strict) {
                    _ = try validate(request, engine.position, engine.context, engine.program.meta.vocab);
                }
                const ev: ClsRoutedEvent = .{
                    .id = request.id,
                    .cls_session = session_id,
                    .cls_repo = repo_id,
                    .route = @tagName(rdec.route),
                    .spill_status = @tagName(rdec.spill.status),
                    .spill_reason = @tagName(rdec.spill.reason),
                    .escalated = rdec.escalated,
                    .spill_eval_us = cleanF64(rdec.spill_eval_us),
                    .materialized = rdec.materialized,
                    .materialize_ms = cleanF64(rdec.materialize_ms),
                    .rollback_us = cleanF64(rdec.rollback_us),
                    .hippo_pos = if (escalated_strict) 0 else engine.position,
                };
                try emitJsonLine(a, ev);
                if (escalated_strict) {
                    if (draft) |d| d.reset();
                    return;
                }
                if (draft) |d| try d.syncClsState(engine.ctx, engine.position, rdec.materialized);
            },
        }
    }

    // Wave 21: Fast save-only flush (tokens=[], max_tokens=0, kv_out!=null) + full DFlash2 cartridge support.
    if (!is_cls_query and request.tokens.len == 0 and request.max_tokens == 0 and request.kv_out != null and request.kv_in == null and !request.reset) {
        if (engine.failed) return error.ModelNeedsReset;
        const dtype = if (request.kv_dtype) |ds| kv_cartridge.parseDType(ds) orelse return error.InvalidKvDType else .f32;
        const out_path = request.kv_out.?;
        const out_bytes = try saveCartridgeOut(engine, gpa, a, draft, kv_writer, out_path, dtype, request.kv_async);
        const bytes = engine.stateBytes(engine.position);
        const response: Response = .{
            .id = request.id,
            .tokens = &.{},
            .eos = false,
            .cache_before = engine.position,
            .cache_after = engine.position,
            .prefill_tokens = 0,
            .decode_forward_tokens = 0,
            .reused_prefix_tokens = engine.position,
            .prefill_seconds = 0,
            .decode_seconds = 0,
            .kv_allocated_bytes = bytes.allocated,
            .kv_valid_bytes = bytes.valid,
            .kv_out_bytes = out_bytes,
            .speculative_batches = 0,
            .speculative_proposed = 0,
            .speculative_accepted = 0,
            .prefill_forwards = 0,
            .dispatches = 0,
            .prefill_logits = null,
            .final_logits = null,
            .image_token_counts = null,
        };
        const json = try std.json.Stringify.valueAlloc(a, response, .{});
        try io.out(json);
        try io.out("\n");
        return;
    }

    const tree_nodes: u32 = request.tree_nodes orelse opts.tree_nodes;
    if (tree_nodes == 0 or tree_nodes > 31) return error.InvalidTreeSize;
    const use_tree: bool = if (draft) |d| blk: {
        const use_t = if (request.tree) |t| t else (opts.tree or d.cfg.is_lfm3_dflash2);
        if (!use_t and d.cfg.is_lfm3_dflash2) return error.UnsupportedNonTreeDraft;
        if (use_t and !engine.supportsTree()) return error.UnsupportedTreeModel;
        break :blk use_t;
    } else false;

    var encoded_batch: ?vision_mod.EncodedBatch = null;
    defer if (encoded_batch) |*eb| eb.deinit(gpa);
    var prompt_tokens: []const u32 = request.tokens;
    if (request.images.len > 0) {
        if (request.max_image_tokens == 0) return error.InvalidRequestInteger;
        const enc = vision orelse return error.VisionUnsupported;
        encoded_batch = try enc.encodeFiles(a, request.images, request.max_image_tokens);
        prompt_tokens = try expandImagePlaceholders(a, request.tokens, encoded_batch.?.counts, encoded_batch.?.total_tokens, enc.imageTokenId());
    }

    if (request.kv_in) |kv_path| {
        if (cls_state.router) |*r| {
            if (comptime @hasDecl(cls_router.HybridServingRouter, "clearActive")) {
                r.clearActive(engine);
            }
        }
        const DraftLoader = struct {
            d: ?*dflash2.Draft,
            pub fn load(self: @This(), raw: []const u8, expected_pos: u32) !void {
                if (self.d) |dr| try dr.loadCartridgeFromBytes(raw, expected_pos);
            }
        };
        const pending_hit = try kv_writer.loadPending(kv_path, engine, a, DraftLoader{ .d = draft });
        if (pending_hit == null) {
            _ = try kv_cartridge.load(engine, a, kv_path);
            if (draft) |d| {
                const df_path = try std.fmt.allocPrint(a, "{s}.df2", .{kv_path});
                try d.loadCartridge(a, df_path, engine.position);
            }
        }
    }
    var check_req = request;
    check_req.tokens = prompt_tokens;
    if (request.kv_in != null or is_cls_query) check_req.reset = false;
    const preflight = try validate(check_req, engine.position, engine.context, engine.program.meta.vocab);
    if (engine.failed and !check_req.reset and request.kv_in == null and !is_cls_query) return error.ModelNeedsReset;
    const vocab = engine.program.meta.vocab;
    const generated = try a.alloc(u32, request.max_tokens);
    const prefill_copy: ?[]f32 = if (request.return_logits) try a.alloc(f32, vocab) else null;
    const final_copy: ?[]f32 = if (request.return_logits) try a.alloc(f32, vocab) else null;
    if (!is_cls_query and request.kv_in == null and request.reset) {
        if (cls_state.router) |*r| {
            if (comptime @hasDecl(cls_router.HybridServingRouter, "clearActive")) {
                r.clearActive(engine);
            }
        }
        engine.reset();
        if (draft) |d| d.reset();
    }
    if (encoded_batch) |eb| {
        if (eb.uses_mrope) try engine.enableMrope();
    }

    var vis_stream: ?exec.VisionStream = if (encoded_batch) |eb|
        try eb.openStream(gpa, engine.ctx, engine.batch)
    else
        null;
    defer if (vis_stream) |*vs| vs.deinit();

    var dispatches: u64 = 0;
    var forwards: usize = 0;
    const prefill_start = try io.now();
    var row: u32 = 0;
    if (draft) |d| {
        const pf = try d.prefillWithVision(engine, prompt_tokens, if (vis_stream) |*vs| vs else null);
        dispatches += pf.dispatches;
        forwards += pf.forwards;
        row = pf.last_row;
    } else {
        var i: usize = 0;
        while (i < prompt_tokens.len) {
            const n = @min(engine.batch, prompt_tokens.len - i);
            const chunk = prompt_tokens[i..][0..n];
            const last = i + n == prompt_tokens.len;
            var ov_val: ?exec.EmbedOverride = if (vis_stream) |*vs| try vs.prepareChunk(chunk) else null;
            engine.embed_override = if (ov_val) |*ov| ov else null;
            defer engine.embed_override = null;
            try engine.forward(chunk, if (last) @intCast(n - 1) else @intCast(n));
            dispatches += engine.last.dispatches;
            forwards += 1;
            row = @intCast(n - 1);
            i += n;
        }
        if (vis_stream) |*vs| try vs.finish();
    }
    try finite(try engine.logits(row));
    const prefill_seconds = try io.now() - prefill_start;
    if (prefill_copy) |c| @memcpy(c, try engine.logits(row));

    const decode_start = try io.now();
    var count: usize = 0;
    var eos = false;
    var spec_batches: usize = 0;
    var spec_proposed: usize = 0;
    var spec_accepted: usize = 0;
    const StreamEmitter = struct {
        id: u32,
        emit_deltas: bool,
        fn onToken(ctx: *anyopaque, tok: u32, is_eos: bool) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.emit_deltas) return;
            var buf: [96]u8 = undefined;
            const out_line = try std.fmt.bufPrint(&buf, "{{\"id\":{d},\"delta\":{d},\"eos\":{s}}}\n", .{
                self.id,
                tok,
                if (is_eos) "true" else "false",
            });
            try io.out(out_line);
        }
        fn shouldStop(_: *anyopaque) bool {
            return cancel_requested.load(.seq_cst);
        }
    };
    const sample_seed: u64 = request.seed orelse (@as(u64, @bitCast(try io.now())) ^ (@as(u64, request.id) *% 0x9e3779b97f4a7c15));
    const sample_params: sample_mod.Params = .{
        .temperature = request.temperature,
        .top_p = request.top_p,
        .top_k = request.top_k,
        .min_p = request.min_p,
        .presence_penalty = request.presence_penalty,
        .frequency_penalty = request.frequency_penalty,
        .repetition_penalty = request.repetition_penalty,
        .dry_multiplier = request.dry_multiplier,
        .dry_base = request.dry_base,
        .dry_allowed_length = request.dry_allowed_length,
        .dry_penalty_last_n = request.dry_penalty_last_n,
        .dry_breakers = request.dry_breakers,
        .loop_breaker_repeats = request.loop_breaker_repeats,
        .seed = sample_seed,
    };
    try sample_params.validate();
    var sampler_val: ?sample_mod.Sampler = if (!sample_params.greedy() and request.max_tokens > 0)
        try sample_mod.Sampler.init(gpa, sample_params, engine.program.meta.vocab)
    else
        null;
    defer if (sampler_val) |*s| s.deinit(gpa);
    if (sampler_val) |*s| s.observe(prompt_tokens);

    var emitter = StreamEmitter{ .id = request.id, .emit_deltas = request.stream };
    const stream_hook: dflash2.StreamHook = .{
        .ctx = @ptrCast(&emitter),
        .on_token = StreamEmitter.onToken,
        .should_stop = StreamEmitter.shouldStop,
    };
    const use_think_cap = request.max_thinking_tokens > 0 and request.think_end_token > 0 and request.think_end_token < engine.program.meta.vocab and request.max_tokens > 0;
    var cancelled = cancel_requested.load(.seq_cst);

    // Two-phase decode when `max_thinking_tokens` is set:
    // Phase 0: decode up to `max_thinking_tokens` stopping early on `think_end_token` (or EOS).
    //          If the budget is exhausted without emitting `think_end_token`, inject `think_end_token`.
    // Phase 1: continue decoding the final answer for the remaining `max_tokens - count` budget.
    const phases: usize = if (use_think_cap) 2 else 1;
    var phase: usize = 0;
    while (phase < phases and !eos and !cancelled and count < request.max_tokens) : (phase += 1) {
        const is_think_phase = use_think_cap and phase == 0;
        const phase_end: usize = if (is_think_phase)
            @min(@as(usize, request.max_tokens), @as(usize, request.max_thinking_tokens))
        else
            request.max_tokens;
        const stop_tok: ?u32 = if (is_think_phase) request.think_end_token else null;

        if (count < phase_end) {
            if (draft) |d| {
                const first_tok = if (sampler_val) |*s|
                    try s.sample(gpa, try engine.logits(row))
                else
                    try engine.next(row);
                const d_opts: dflash2.DecodeOptions = .{
                    .stop_on_eos = true,
                    .commit_all = true,
                    .stream = stream_hook,
                    .stop_token = stop_tok,
                    .sampler = if (sampler_val) |*s| s else null,
                    .sampler_gpa = gpa,
                };
                const res = if (use_tree)
                    try d.decodeTree(engine, first_tok, generated[count..phase_end], d_opts, tree_nodes)
                else
                    try d.decodeGreedy(engine, first_tok, generated[count..phase_end], d_opts);
                count += res.count;
                eos = res.eos;
                if (res.interrupted) cancelled = true;
                row = res.last_row;
                spec_batches += res.batches;
                spec_proposed += res.proposed;
                spec_accepted += res.accepted;
                dispatches += res.dispatches;
            } else {
                while (count < phase_end) {
                    if (cancel_requested.load(.seq_cst)) {
                        cancelled = true;
                        break;
                    }
                    const token = if (sampler_val) |*s|
                        try s.sample(gpa, try engine.logits(row))
                    else
                        try engine.next(row);
                    if (sampler_val) |*s| s.observeGenerated(&.{token});
                    const is_eos = std.mem.indexOfScalar(u32, engine.program.meta.eos, token) != null;
                    if (request.stream) try StreamEmitter.onToken(@ptrCast(&emitter), token, is_eos);
                    try engine.forward(&.{token}, 0);
                    dispatches += engine.last.dispatches;
                    row = 0;
                    generated[count] = token;
                    count += 1;
                    if (is_eos) {
                        eos = true;
                        break;
                    }
                    if (stop_tok != null and token == stop_tok.?) break;
                }
            }
        }
        if (!cancelled and cancel_requested.load(.seq_cst)) cancelled = true;

        // If Phase 0 exhausted `max_thinking_tokens` without closing `</think>`, inject `think_end_token` now.
        if (is_think_phase and !eos and !cancelled and count < request.max_tokens) {
            const closed_think = (count > 0 and generated[count - 1] == request.think_end_token);
            if (!closed_think) {
                const end_tok = request.think_end_token;
                if (sampler_val) |*s| s.observeGenerated(&.{end_tok});
                if (request.stream) try StreamEmitter.onToken(@ptrCast(&emitter), end_tok, false);
                if (draft) |d| {
                    var cap = d.makeCapture(0, 1, 0);
                    engine.capture = &cap;
                    defer engine.capture = null;
                    try engine.forward(&.{end_tok}, 0);
                    try d.commitContext(engine.ctx, 1, true);
                } else {
                    try engine.forward(&.{end_tok}, 0);
                }
                dispatches += engine.last.dispatches;
                row = 0;
                generated[count] = end_tok;
                count += 1;
            }
        }
    }
    try finite(try engine.logits(row));
    const decode_seconds = try io.now() - decode_start;
    if (final_copy) |c| @memcpy(c, try engine.logits(row));
    if (engine.position != preflight.cache_before + prompt_tokens.len + count) return error.CachePositionMismatch;
    var kv_out_bytes: u64 = 0;
    if (request.kv_out) |out_path| {
        const dtype = if (request.kv_dtype) |ds| kv_cartridge.parseDType(ds) orelse return error.InvalidKvDType else .f32;
        kv_out_bytes = try saveCartridgeOut(engine, gpa, a, draft, kv_writer, out_path, dtype, request.kv_async);
    }
    const bytes = engine.stateBytes(engine.position);
    const response: Response = .{
        .id = request.id,
        .tokens = generated[0..count],
        .eos = eos,
        .cancelled = cancelled,
        .cache_before = preflight.cache_before,
        .cache_after = engine.position,
        .prefill_tokens = prompt_tokens.len,
        .decode_forward_tokens = count,
        .reused_prefix_tokens = preflight.cache_before,
        .prefill_seconds = prefill_seconds,
        .decode_seconds = decode_seconds,
        .kv_allocated_bytes = bytes.allocated,
        .kv_valid_bytes = bytes.valid,
        .kv_out_bytes = kv_out_bytes,
        .speculative_batches = spec_batches,
        .speculative_proposed = spec_proposed,
        .speculative_accepted = spec_accepted,
        .prefill_forwards = forwards,
        .dispatches = dispatches,
        .prefill_logits = prefill_copy,
        .final_logits = final_copy,
        .image_token_counts = if (encoded_batch) |eb| eb.counts else null,
    };
    const json = try std.json.Stringify.valueAlloc(a, response, .{});
    try io.out(json);
    try io.out("\n");
}

pub fn run(engine: *exec.Engine, gpa: Allocator) !void {
    return runWithOptions(engine, gpa, null, null, .{});
}

pub fn runWithDraft(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft) !void {
    return runWithOptions(engine, gpa, draft, null, .{});
}

pub fn runWithVision(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft, vision: ?*const vision_mod.VisionEncoder) !void {
    return runWithOptions(engine, gpa, draft, vision, .{});
}

pub fn runWithCls(
    engine: *exec.Engine,
    gpa: Allocator,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    cls_tok: ?*const tokenizer_mod.Tokenizer,
) !void {
    return runWithOptions(engine, gpa, draft, vision, .{ .cls_tok = cls_tok });
}

pub fn runWithClsConfig(
    engine: *exec.Engine,
    gpa: Allocator,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    cls_tok: ?*const tokenizer_mod.Tokenizer,
    model_cfg_hash: u64,
) !void {
    return runWithOptions(engine, gpa, draft, vision, .{
        .cls_tok = cls_tok,
        .model_cfg_hash = model_cfg_hash,
    });
}

pub fn runWithOptions(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft, vision: ?*const vision_mod.VisionEncoder, opts: Options) !void {
    if (opts.tree_nodes == 0 or opts.tree_nodes > 31) return error.InvalidTreeSize;
    if (draft) |d| if ((opts.tree or d.cfg.is_lfm3_dflash2) and !engine.supportsTree()) return error.UnsupportedTreeModel;
    return runImpl(engine, gpa, draft, vision, opts) catch |err| {
        std.debug.print("Session failed: {s}\n", .{@errorName(err)});
        return err;
    };
}

fn runImpl(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft, vision: ?*const vision_mod.VisionEncoder, opts: Options) !void {
    catchCancel();
    var kv_writer = kv_cartridge.AsyncWriter.init(gpa);
    defer kv_writer.deinit();
    var cls_state: ClsState = .{
        .gpa = gpa,
        .default_tok = opts.cls_tok,
        .model_cfg_hash = opts.model_cfg_hash,
    };
    defer cls_state.deinit(engine);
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
                try handle(engine, gpa, line_buf.items, draft, vision, &kv_writer, &cls_state, opts);
                line_buf.clearRetainingCapacity();
            }
            return;
        }
        const data = chunk[0..@intCast(n)];
        var start: usize = 0;
        while (std.mem.indexOfScalarPos(u8, data, start, '\n')) |nl| {
            const part = data[start..nl];
            if (line_buf.items.len + part.len > max_line_bytes) return error.LineTooLong;
            try line_buf.appendSlice(gpa, part);
            try handle(engine, gpa, line_buf.items, draft, vision, &kv_writer, &cls_state, opts);
            line_buf.clearRetainingCapacity();
            start = nl + 1;
        }
        const tail = data[start..];
        if (tail.len > 0) {
            if (line_buf.items.len + tail.len > max_line_bytes) return error.LineTooLong;
            try line_buf.appendSlice(gpa, tail);
        }
    }
}

test "session request parsing matches the Flint protocol" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parse(a, "{\"tokens\":[2,3]}");
    try std.testing.expectEqual(@as(u32, 128), r.max_tokens);
    try std.testing.expect(!r.reset and !r.return_logits);
    try std.testing.expectError(error.UnknownRequestField, parse(a, "{\"tokens\":[1],\"typo\":0}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1.0]}"));
    try std.testing.expectError(error.EmptyPrompt, parse(a, "{\"tokens\":[]}"));
    try std.testing.expectError(error.DuplicateField, parse(a, "{\"tokens\":[1],\"tokens\":[2]}"));
}

test "session preflight reserves every generated token and checks tokens first" {
    const req: Request = .{ .tokens = &.{1}, .max_tokens = 2 };
    try std.testing.expectEqual(@as(u64, 10), (try validate(req, 7, 10, 4)).required);
    try std.testing.expectError(error.ContextExhausted, validate(req, 8, 10, 4));
    try std.testing.expectError(error.InvalidToken, validate(.{ .tokens = &.{ 1, 4 }, .reset = true }, 9, 100, 4));
    try std.testing.expectEqual(@as(u32, 0), (try validate(.{ .tokens = &.{1}, .max_tokens = 0, .reset = true }, 10, 10, 4)).cache_before);
}

test "session framing keeps a final unterminated line" {
    var storage: [16]u8 = undefined;
    var lines: LineBuffer = .{ .storage = &storage };
    for ("one\ntwo") |byte| if (try lines.push(byte)) |line| try std.testing.expectEqualStrings("one", line);
    try std.testing.expectEqualStrings("two", lines.finish().?);
    try std.testing.expect(lines.finish() == null);
}

test "session request parses images and expands image placeholders" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parse(a, "{\"tokens\":[1,200054,2,200054,3],\"images\":[\"a.png\",\"b.jpg\"],\"max_image_tokens\":512}");
    try std.testing.expectEqual(@as(usize, 2), r.images.len);
    try std.testing.expectEqualStrings("a.png", r.images[0]);
    try std.testing.expectEqualStrings("b.jpg", r.images[1]);
    try std.testing.expectEqual(@as(u32, 512), r.max_image_tokens);
    try std.testing.expectError(error.InvalidImages, parse(a, "{\"tokens\":[1],\"images\":\"a.png\"}"));

    const expanded = try expandImagePlaceholders(a, r.tokens, &.{ 3, 2 }, 5, 200054);
    try std.testing.expectEqualSlices(u32, &.{ 1, 200054, 200054, 200054, 2, 200054, 200054, 3 }, expanded);
    const passthrough = try expandImagePlaceholders(a, expanded, &.{ 3, 2 }, 5, 200054);
    try std.testing.expectEqualSlices(u32, expanded, passthrough);
    try std.testing.expectError(error.VisionTokenCountMismatch, expandImagePlaceholders(a, &.{ 1, 200054, 2 }, &.{ 3, 2 }, 5, 200054));
}

test "session request parses DRY and loop_breaker_repeats fields strictly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const defaults = try parse(a, "{\"tokens\":[1]}");
    try std.testing.expectEqual(@as(f32, 0), defaults.dry_multiplier);
    try std.testing.expectEqual(@as(f32, 1.75), defaults.dry_base);
    try std.testing.expectEqual(@as(u32, 2), defaults.dry_allowed_length);
    try std.testing.expectEqual(@as(u32, 512), defaults.dry_penalty_last_n);
    try std.testing.expectEqual(@as(usize, 0), defaults.dry_breakers.len);
    try std.testing.expectEqual(@as(u32, 0), defaults.loop_breaker_repeats);

    const r = try parse(a, "{\"tokens\":[1],\"dry_multiplier\":0.8,\"dry_base\":2.0,\"dry_allowed_length\":3,\"dry_penalty_last_n\":0,\"dry_breakers\":[10,20],\"loop_breaker_repeats\":4}");
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), r.dry_multiplier, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), r.dry_base, 1e-6);
    try std.testing.expectEqual(@as(u32, 3), r.dry_allowed_length);
    try std.testing.expectEqual(@as(u32, 0), r.dry_penalty_last_n);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, r.dry_breakers);
    try std.testing.expectEqual(@as(u32, 4), r.loop_breaker_repeats);

    try std.testing.expectError(error.InvalidRequestNumber, parse(a, "{\"tokens\":[1],\"dry_multiplier\":\"0.8\"}"));
    try std.testing.expectError(error.InvalidRequestNumber, parse(a, "{\"tokens\":[1],\"dry_base\":true}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1],\"dry_allowed_length\":2.5}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1],\"dry_penalty_last_n\":-1}"));
    try std.testing.expectError(error.InvalidRequestArray, parse(a, "{\"tokens\":[1],\"dry_breakers\":10}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1],\"dry_breakers\":[10.0]}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1],\"loop_breaker_repeats\":\"4\"}"));
}
test "session request parses all 5 cls_cmd request shapes strictly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. ingest (with optional save_path, hippo_tokens, salience, tokenizer_path)
    const ing = try parse(a, "{\"id\":1,\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_repo\":\"repo-a\",\"cls_context_file\":\"/tmp/ctx.txt\",\"cls_tokenizer_path\":\"/tmp/model/tokenizer.json\",\"cls_save_path\":\"/tmp/s1.ncls\",\"cls_hippo_tokens\":1024,\"cls_salience\":\"hybrid\"}");
    try std.testing.expectEqual(@as(u32, 1), ing.id);
    try std.testing.expectEqual(ClsCmd.ingest, ing.cls_cmd.?);
    try std.testing.expectEqualStrings("s1", ing.cls_session.?);
    try std.testing.expectEqualStrings("repo-a", ing.cls_repo.?);
    try std.testing.expectEqualStrings("/tmp/ctx.txt", ing.cls_context_file.?);
    try std.testing.expectEqualStrings("/tmp/model/tokenizer.json", ing.cls_tokenizer_path.?);
    try std.testing.expectEqualStrings("/tmp/s1.ncls", ing.cls_save_path.?);
    try std.testing.expectEqual(@as(u32, 1024), ing.cls_hippo_tokens.?);
    try std.testing.expectEqualStrings("hybrid", ing.cls_salience.?);
    try std.testing.expectEqual(@as(usize, 0), ing.tokens.len);

    // tokenizer_path alias works when cls_tokenizer_path is omitted
    const ing_alias = try parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_context_file\":\"/tmp/ctx.txt\",\"tokenizer_path\":\"/tmp/model\"}");
    try std.testing.expectEqualStrings("/tmp/model", ing_alias.cls_tokenizer_path.?);
    try std.testing.expectError(error.DuplicateField, parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_context_file\":\"/tmp/ctx.txt\",\"cls_tokenizer_path\":\"a\",\"tokenizer_path\":\"b\"}"));

    // 2. load
    const ld = try parse(a, "{\"id\":2,\"cls_cmd\":\"load\",\"cls_session\":\"s1\",\"cls_repo\":\"repo-a\",\"cls_load_path\":\"/tmp/s1.ncls\"}");
    try std.testing.expectEqual(ClsCmd.load, ld.cls_cmd.?);
    try std.testing.expectEqualStrings("s1", ld.cls_session.?);
    try std.testing.expectEqualStrings("repo-a", ld.cls_repo.?);
    try std.testing.expectEqualStrings("/tmp/s1.ncls", ld.cls_load_path.?);
    try std.testing.expectEqual(@as(usize, 0), ld.tokens.len);

    // 3. diff
    const df = try parse(a, "{\"id\":3,\"cls_cmd\":\"diff\",\"cls_session\":\"s1\",\"cls_repo\":\"repo-a\",\"cls_diff_file\":\"/tmp/patch.diff\",\"cls_tokenizer_path\":\"/tmp/model/tokenizer.json\",\"cls_save_path\":\"/tmp/s1_v2.ncls\"}");
    try std.testing.expectEqual(ClsCmd.diff, df.cls_cmd.?);
    try std.testing.expectEqualStrings("s1", df.cls_session.?);
    try std.testing.expectEqualStrings("/tmp/patch.diff", df.cls_diff_file.?);
    try std.testing.expectEqualStrings("/tmp/s1_v2.ncls", df.cls_save_path.?);

    // 4. rollback
    const rb = try parse(a, "{\"id\":4,\"cls_cmd\":\"rollback\"}");
    try std.testing.expectEqual(ClsCmd.rollback, rb.cls_cmd.?);
    try std.testing.expect(rb.cls_session == null);
    try std.testing.expectEqual(@as(usize, 0), rb.tokens.len);

    // 5. query (combined with query_symbols, strict mode, DRY, and loop_breaker_repeats)
    const q = try parse(a, "{\"id\":5,\"cls_cmd\":\"query\",\"cls_session\":\"s1\",\"cls_repo\":\"repo-a\",\"cls_query_symbols\":[\"Clause 33.4\",\"CTR-8841\"],\"cls_strict\":true,\"tokens\":[10,20,30],\"max_tokens\":64,\"temperature\":0.6,\"dry_multiplier\":0.8,\"dry_breakers\":[13],\"loop_breaker_repeats\":4}");
    try std.testing.expectEqual(ClsCmd.query, q.cls_cmd.?);
    try std.testing.expectEqualStrings("s1", q.cls_session.?);
    try std.testing.expectEqualStrings("repo-a", q.cls_repo.?);
    try std.testing.expectEqual(@as(usize, 2), q.cls_query_symbols.len);
    try std.testing.expectEqualStrings("Clause 33.4", q.cls_query_symbols[0]);
    try std.testing.expectEqualStrings("CTR-8841", q.cls_query_symbols[1]);
    try std.testing.expect(q.cls_strict);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, q.tokens);
    try std.testing.expectEqual(@as(u32, 64), q.max_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), q.dry_multiplier, 1e-6);
    try std.testing.expectEqualSlices(u32, &.{13}, q.dry_breakers);
    try std.testing.expectEqual(@as(u32, 4), q.loop_breaker_repeats);

    // Zero-TTT CLS config builder honors hippo_tokens & salience overrides and adjusts recency tail.
    const cfg_tight = try buildClsConfig(try parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_context_file\":\"x\",\"cls_hippo_tokens\":256,\"cls_salience\":\"intrinsic\"}"));
    if (comptime @hasField(cls_config.Config, "ttt_enabled")) {
        try std.testing.expect(!cfg_tight.ttt_enabled);
    }
    try std.testing.expectEqual(@as(u32, 256), cfg_tight.max_hippo_tokens);
    try std.testing.expectEqual(@as(u32, 64), cfg_tight.recency_tail_tokens);
    try std.testing.expectEqual(cls_config.SalienceMode.intrinsic, cfg_tight.salience_mode);

    // Strict validation failures for malformed CLS requests.
    try std.testing.expectError(error.InvalidClsCmd, parse(a, "{\"cls_cmd\":\"bogus\"}"));
    try std.testing.expectError(error.InvalidRequestString, parse(a, "{\"cls_cmd\":123}"));
    try std.testing.expectError(error.MissingClsSession, parse(a, "{\"cls_cmd\":\"ingest\",\"cls_context_file\":\"x\"}"));
    try std.testing.expectError(error.MissingClsContextFile, parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\"}"));
    try std.testing.expectError(error.MissingClsLoadPath, parse(a, "{\"cls_cmd\":\"load\",\"cls_session\":\"s1\"}"));
    try std.testing.expectError(error.MissingClsDiffFile, parse(a, "{\"cls_cmd\":\"diff\",\"cls_session\":\"s1\"}"));
    try std.testing.expectError(error.MissingTokens, parse(a, "{\"cls_cmd\":\"query\",\"cls_session\":\"s1\"}"));
    try std.testing.expectError(error.EmptyPrompt, parse(a, "{\"cls_cmd\":\"query\",\"cls_session\":\"s1\",\"tokens\":[]}"));
    try std.testing.expectError(error.MissingClsSession, parse(a, "{\"cls_cmd\":\"query\",\"tokens\":[1]}"));
    try std.testing.expectError(error.InvalidSalienceMode, parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_context_file\":\"x\",\"cls_salience\":\"magic\"}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"cls_cmd\":\"ingest\",\"cls_session\":\"s1\",\"cls_context_file\":\"x\",\"cls_hippo_tokens\":0}"));
    try std.testing.expectError(error.InvalidRequestArray, parse(a, "{\"cls_cmd\":\"query\",\"cls_session\":\"s1\",\"tokens\":[1],\"cls_query_symbols\":\"foo\"}"));
    try std.testing.expectError(error.InvalidRequestBoolean, parse(a, "{\"cls_cmd\":\"query\",\"cls_session\":\"s1\",\"tokens\":[1],\"cls_strict\":\"yes\"}"));

    // Canonicalized probe symbols catch evicted canonical legal designators (e.g. "Clause 33.4" -> "clause:33.4").
    var probe = try cls_engine.buildProbeSymbols(std.testing.allocator, q.cls_query_symbols, "");
    defer probe.deinit(std.testing.allocator);
    var saw_canonical_clause = false;
    var saw_raw_ctr = false;
    for (probe.slices.items) |sym| {
        if (std.mem.eql(u8, sym, "clause:33.4")) saw_canonical_clause = true;
        if (std.mem.eql(u8, sym, "CTR-8841")) saw_raw_ctr = true;
    }
    try std.testing.expect(saw_canonical_clause);
    try std.testing.expect(saw_raw_ctr);
}
