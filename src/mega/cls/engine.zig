//! `nano cls eval` CLI Driver & End-to-End CLS O(1) Evaluation Engine.
//!
//! Supports all 4 evaluation modes (`full-kv`, `sink-recent`, `cls-zero-ttt`, `cls-ttt`),
//! single-query, `--queries-jsonl`, `--multi-session-jsonl` (W6 concurrent resident sessions),
//! `--dump-logits` (both per-query and stacked batch `[Q, V]` raw LE f32),
//! `--save-cls` / `--load-cls` (`NANOCLS1` authenticated cartridges), `--diff-file`
//! (O(|diff|) CoW register updates), `--warmup`, and live Metal + Mach VM memory telemetry.
const std = @import("std");
const builtin = @import("builtin");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router_mod = @import("router.zig");
const hippocampus_mod = @import("hippocampus.zig");
const cartridge = @import("cartridge.zig");
const diff_mod = @import("diff.zig");
const neocortex = @import("neocortex.zig");
const session_mod = @import("session.zig");
const serving_router = @import("serving_router.zig");

const exec = @import("../exec.zig");
const gpu = @import("../gpu.zig");
const io = @import("../io.zig");
const ir = @import("../ir.zig");
const loader = @import("../loader.zig");
const presets = @import("../presets.zig");
const Knobs = @import("../knobs.zig").Knobs;
const tokenizer_mod = @import("../tokenizer.zig");
const weights = @import("weights");
const metal = weights.metal;

const Allocator = std.mem.Allocator;

const cls_usage =
    \\nano cls eval CHECKPOINT [options]
    \\  --mode full-kv|sink-recent|cls-zero-ttt|cls-ttt   (default: cls-zero-ttt)
    \\  --salience hybrid|intrinsic|plugins               (default: hybrid)
    \\  --budget BYTES                                    (default: 33554432)
    \\  --hippo-tokens N                                  (default: 1536)
    \\  --tail-tokens N                                   (default: 256)
    \\  --ttt-layers K                                    (default: 4)
    \\  --ttt-rank R                                      (default: 16)
    \\  --ttt-lr F                                        (default: 3e-3)
    \\  --ttt-alpha F                                     (default: 1.0)
    \\  --ttt-frob-clamp F                                (default: 0.15)
    \\  --chunk-size N                                    (default: 512)
    \\  --tau-noise-bpb F                                 (default: 5.5)
    \\  --max-tokens N                                    (default: 32)
    \\  --context N                                       (default: 4096)
    \\  --repo-id ID                                      (default: "default")
    \\  --expect-repo-id ID                               (strict repo MAC check on --load-cls)
    \\  --warmup 0|1                                      (default: 0)
    \\  --context-file PATH
    \\  --query-file PATH | --query TEXT
    \\  --query-symbols SYM1,SYM2,...
    \\  --queries-jsonl PATH
    \\  --multi-session-jsonl PATH
    \\  --diff-file PATH
    \\  --save-cls PATH
    \\  --load-cls PATH
    \\  --dump-logits PATH
    \\  --knobs PRESET|FILE.json
    \\  --knob name=value                                 (repeatable)
    \\  --hmac-key-hex 64HEX
    \\
;

pub const EvalMode = enum {
    full_kv,
    sink_recent,
    cls_zero_ttt,
    cls_ttt,

    pub fn parse(s: []const u8) ?EvalMode {
        if (std.mem.eql(u8, s, "full-kv")) return .full_kv;
        if (std.mem.eql(u8, s, "sink-recent")) return .sink_recent;
        if (std.mem.eql(u8, s, "cls-zero-ttt")) return .cls_zero_ttt;
        if (std.mem.eql(u8, s, "cls-ttt")) return .cls_ttt;
        return null;
    }

    pub fn name(self: EvalMode) []const u8 {
        return switch (self) {
            .full_kv => "full-kv",
            .sink_recent => "sink-recent",
            .cls_zero_ttt => "cls-zero-ttt",
            .cls_ttt => "cls-ttt",
        };
    }

    pub fn isCls(self: EvalMode) bool {
        return self == .cls_zero_ttt or self == .cls_ttt;
    }
};

const CliArgs = struct {
    checkpoint: []const u8 = "",
    mode: EvalMode = .cls_zero_ttt,
    cfg: config.Config = .{},
    tail_explicit: bool = false,
    max_tokens: u32 = 32,
    context: u32 = 4096,
    repo_id: []const u8 = "default",
    expect_repo_id: ?[]const u8 = null,
    warmup: bool = false,
    context_file: ?[]const u8 = null,
    query_file: ?[]const u8 = null,
    query_inline: ?[]const u8 = null,
    query_symbols_csv: ?[]const u8 = null,
    queries_jsonl: ?[]const u8 = null,
    multi_session_jsonl: ?[]const u8 = null,
    diff_file: ?[]const u8 = null,
    save_cls: ?[]const u8 = null,
    load_cls: ?[]const u8 = null,
    dump_logits: ?[]const u8 = null,
    knobs_arg: ?[]const u8 = null,
    knob_flags: std.ArrayList([]const u8) = .empty,
    hmac_key_hex: ?[]const u8 = null,
};

const QueryItem = struct {
    id: []const u8 = "",
    query_text: []const u8 = "",
    query_tokens: []u32 = &.{},
    max_tokens: u32 = 32,
    query_symbols: []const []const u8 = &.{},
    dump_logits: ?[]const u8 = null,
};

const ProbeSymbols = struct {
    owned: std.ArrayList([]u8) = .empty,
    slices: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *ProbeSymbols, gpa: std.mem.Allocator) void {
        for (self.owned.items) |s| gpa.free(s);
        self.owned.deinit(gpa);
        self.slices.deinit(gpa);
    }
};

fn appendUniqueSlice(gpa: std.mem.Allocator, list: *std.ArrayList([]const u8), item: []const u8) !void {
    if (item.len == 0) return;
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, item)) return;
    }
    try list.append(gpa, item);
}

/// Build the Bloom probe symbol list for SPILL evaluation.
/// When explicit `--query-symbols` / JSONL `query_symbols` are given, include BOTH the raw
/// explicit symbols AND any canonical symbols extracted from them (e.g., `"Clause 33.4"` ->
/// `"clause:33.4"`, `"Article 14.2"` -> `"article:14.2"`) so explicit human-readable designators
/// never fail open against Stage-1 canonical Bloom entries.
fn buildProbeSymbols(
    gpa: std.mem.Allocator,
    explicit_syms: []const []const u8,
    query_text: []const u8,
) !ProbeSymbols {
    var out: ProbeSymbols = .{};
    errdefer out.deinit(gpa);

    if (explicit_syms.len > 0) {
        for (explicit_syms) |raw| {
            try appendUniqueSlice(gpa, &out.slices, raw);
            const canon = try router_mod.extractQuerySymbols(gpa, raw);
            defer gpa.free(canon);
            var ci: usize = 0;
            errdefer for (canon[ci..]) |rem| gpa.free(rem);
            while (ci < canon.len) : (ci += 1) {
                const cs = canon[ci];
                var dup = false;
                for (out.slices.items) |existing| {
                    if (std.mem.eql(u8, existing, cs)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    gpa.free(cs);
                } else {
                    try out.owned.append(gpa, cs);
                    // `cs` is now owned by `out.owned`, so advance `ci` before fallible `slices.append`
                    // to avoid double-free if `out.slices.append` OOMs.
                    ci += 1;
                    try out.slices.append(gpa, cs);
                    ci -= 1;
                }
            }
        }
    } else {
        const extracted = try router_mod.extractQuerySymbols(gpa, query_text);
        defer gpa.free(extracted);
        var ei: usize = 0;
        errdefer for (extracted[ei..]) |rem| gpa.free(rem);
        while (ei < extracted.len) : (ei += 1) {
            const cs = extracted[ei];
            try out.owned.append(gpa, cs);
            ei += 1;
            try out.slices.append(gpa, cs);
            ei -= 1;
        }
    }
    return out;
}

const MultiSessionItem = struct {
    session_id: []const u8,
    repo_id: []const u8,
    context_file: []const u8,
    query_text: []const u8,
    query_tokens: []u32 = &.{},
    max_tokens: u32 = 48,
    query_symbols: []const []const u8 = &.{},
};

const EvalJsonRow = struct {
    mode: []const u8,
    salience_mode: []const u8,
    context_tokens: u32,
    query_tokens: u32,
    hippo_valid_tokens: u32,
    hippo_spans_retained: u32,
    hippo_spans_evicted: u32,
    noise_shed_ratio: f32,
    bloom_popcount: u32,
    bloom_fill_ratio: f32,
    bloom_saturated: bool,
    spill_status: []const u8,
    spill_reason: []const u8,
    escalated: bool,
    cold_bytes: u64,
    neocortex_bytes: u64,
    hippo_bytes: u64,
    warm_live_bytes: u64,
    metal_idle_bytes: u64,
    metal_prefill_peak_bytes: u64,
    metal_post_mat_bytes: u64,
    metal_post_query_bytes: u64,
    metal_recommended_max_bytes: u64,
    phys_footprint_bytes: u64,
    prefill_ms: f64,
    prefill_tok_s: f64,
    ttt_ms: f64,
    ttt_active_chunks: u32,
    ttt_skipped_chunks: u32,
    materialize_ms: f64,
    diff_ms: f64,
    rollback_us: f64,
    query_prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    tpot_ms: f64,
    ttft_ms: f64,
    gen_tokens: u32,
    gen_text: []const u8,
};

const MultiSessionSummaryJson = struct {
    kind: []const u8 = "summary",
    mode: []const u8,
    num_sessions: usize,
    warm_live_bytes: u64,
    total_warm_live_bytes: u64,
    total_cold_bytes: u64,
    metal_idle_bytes: u64,
    metal_post_query_bytes: u64,
    metal_recommended_max_bytes: u64,
    phys_footprint_bytes: u64,
};

inline fn cleanF32(v: f32) f32 {
    return if (std.math.isFinite(v)) v else 0.0;
}

inline fn cleanF64(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn deriveDefaultHmacKey(hex_override: ?[]const u8) ![32]u8 {
    if (hex_override) |hx| return parseHexKey32(hx);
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

fn parseHexKey32(hex: []const u8) ![32]u8 {
    if (hex.len != 64) return error.InvalidHmacKey;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        out[i] = std.fmt.parseInt(u8, hex[i * 2 ..][0..2], 16) catch return error.InvalidHmacKey;
    }
    return out;
}

fn deriveRepoSalt(repo_id: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("NANOCLS1:REPO_SALT:v1:");
    h.update(repo_id);
    return h.finalResult();
}

fn fileExists(a: Allocator, path: []const u8) bool {
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const fd = openC(z, 0);
    if (fd < 0) return false;
    _ = closeC(fd);
    return true;
}

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(c_int) c_int;
fn openC(path: [*:0]const u8, flags: c_int) c_int {
    return open(path, flags);
}
fn closeC(fd: c_int) c_int {
    return close(fd);
}

fn readFileBytes(gpa: Allocator, path: []const u8) ![]u8 {
    const map = try metal.Mapping.open(gpa, path);
    defer map.deinit();
    return gpa.dupe(u8, map.bytes);
}

fn loadTokenizer(gpa: Allocator, a: Allocator, dir: []const u8) !tokenizer_mod.Tokenizer {
    const primary = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    const compat = try std.fs.path.join(a, &.{ dir, "tokenizer-compat", "tokenizer.json" });
    const path = if (fileExists(a, primary)) primary else if (fileExists(a, compat)) compat else primary;
    const map = try metal.Mapping.open(a, path);
    defer map.deinit();
    var diag: tokenizer_mod.Diagnostic = .{};
    return tokenizer_mod.Tokenizer.init(gpa, map.bytes, &diag) catch |err| switch (err) {
        error.UnsupportedTokenizer => {
            std.debug.print("nano cls: tokenizer error in {s}: {s}\n", .{ path, diag.message() });
            return err;
        },
        else => return err,
    };
}

fn parseCsvSymbols(a: Allocator, csv: []const u8) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) try list.append(a, try a.dupe(u8, s));
    }
    return list.toOwnedSlice(a);
}

fn parseJsonSymbols(a: Allocator, val_opt: ?std.json.Value) ![][]const u8 {
    const val = val_opt orelse return &.{};
    switch (val) {
        .null => return &.{},
        .string => |s| return parseCsvSymbols(a, s),
        .array => |arr| {
            var list: std.ArrayList([]const u8) = .empty;
            for (arr.items) |item| {
                if (item == .string) {
                    const trimmed = std.mem.trim(u8, item.string, " \t\r\n");
                    if (trimmed.len > 0) try list.append(a, try a.dupe(u8, trimmed));
                }
            }
            return list.toOwnedSlice(a);
        },
        else => return error.InvalidQuerySymbols,
    }
}

fn jsonStringField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonU32Field(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn parseQueriesJsonl(a: Allocator, path: []const u8, default_max_tokens: u32) ![]QueryItem {
    const raw = try loader.readFile(a, path);
    var items: std.ArrayList(QueryItem) = .empty;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{});
        if (parsed != .object) return error.InvalidQueriesJsonl;
        const obj = parsed.object;

        const id = jsonStringField(obj, "id") orelse "";
        const q_inline = jsonStringField(obj, "query");
        const q_file = jsonStringField(obj, "query_file");
        const q_text: []const u8 = if (q_inline) |qi|
            (if (qi.len > 0) qi else if (q_file) |qf| try loader.readFile(a, qf) else "")
        else if (q_file) |qf|
            try loader.readFile(a, qf)
        else
            "";
        const max_tok = jsonU32Field(obj, "max_tokens") orelse default_max_tokens;
        const syms = try parseJsonSymbols(a, obj.get("query_symbols"));
        const dump_lp = jsonStringField(obj, "dump_logits");

        try items.append(a, .{
            .id = id,
            .query_text = q_text,
            .max_tokens = max_tok,
            .query_symbols = syms,
            .dump_logits = if (dump_lp) |dp| (if (dp.len > 0) dp else null) else null,
        });
    }
    if (items.items.len == 0) return error.EmptyQueriesJsonl;
    return items.toOwnedSlice(a);
}

fn parseMultiSessionJsonl(a: Allocator, path: []const u8, default_max_tokens: u32) ![]MultiSessionItem {
    const raw = try loader.readFile(a, path);
    var items: std.ArrayList(MultiSessionItem) = .empty;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{});
        if (parsed != .object) return error.InvalidMultiSessionJsonl;
        const obj = parsed.object;

        const sid = jsonStringField(obj, "session_id") orelse jsonStringField(obj, "id") orelse return error.MissingSessionId;
        const rid = jsonStringField(obj, "repo_id") orelse sid;
        const cfile = jsonStringField(obj, "context_file") orelse return error.MissingContextFile;
        const q_inline = jsonStringField(obj, "query");
        const q_file = jsonStringField(obj, "query_file");
        const q_text: []const u8 = if (q_inline) |qi|
            (if (qi.len > 0) qi else if (q_file) |qf| try loader.readFile(a, qf) else "")
        else if (q_file) |qf|
            try loader.readFile(a, qf)
        else
            "";
        const max_tok = jsonU32Field(obj, "max_tokens") orelse default_max_tokens;
        const syms = try parseJsonSymbols(a, obj.get("query_symbols"));

        try items.append(a, .{
            .session_id = sid,
            .repo_id = rid,
            .context_file = cfile,
            .query_text = q_text,
            .max_tokens = max_tok,
            .query_symbols = syms,
        });
    }
    if (items.items.len == 0) return error.EmptyMultiSessionJsonl;
    return items.toOwnedSlice(a);
}

fn tokenizeQuery(a: Allocator, tok: *const tokenizer_mod.Tokenizer, query_text: []const u8) ![]u32 {
    const formatted = try std.fmt.allocPrint(a, "\n\n{s}", .{query_text});
    var list: std.ArrayList(u32) = .empty;
    try tok.encode(a, formatted, &list);
    return list.toOwnedSlice(a);
}

fn isEos(engine: *const exec.Engine, token: u32) bool {
    return std.mem.indexOfScalar(u32, engine.program.meta.eos, token) != null;
}

fn runWarmup(engine: *exec.Engine) !void {
    const warm_len: usize = @min(@as(usize, 16), @as(usize, engine.batch));
    if (warm_len == 0 or warm_len + 1 > @as(usize, engine.context)) return;
    var buf: [16]u32 = @splat(0);
    engine.reset();
    try engine.forward(buf[0..warm_len], @intCast(warm_len - 1));
    const tok0 = try engine.next(@intCast(warm_len - 1));
    try engine.forward(&.{tok0}, 0);
    _ = try engine.next(0);
    engine.reset();
}

const QueryExecResult = struct {
    query_prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    tpot_ms: f64,
    ttft_ms: f64,
    gen_tokens: u32,
    gen_text: []u8,
    first_logits: ?[]f32 = null,

    fn deinit(self: *QueryExecResult, gpa: Allocator) void {
        if (self.gen_text.len > 0) gpa.free(self.gen_text);
        if (self.first_logits) |fl| gpa.free(fl);
    }
};

fn runQueryPrefillAndDecode(
    gpa: Allocator,
    engine: *exec.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    query_tokens: []const u32,
    max_tokens: u32,
    capture_first_logits: bool,
) !QueryExecResult {
    const vocab = engine.program.meta.vocab;

    // 1. Query prefill (computing logits on final query row).
    const t_qp0 = try io.now();
    var last_row: u32 = 0;
    if (query_tokens.len > 0) {
        if (@as(u64, engine.position) + @as(u64, query_tokens.len) > @as(u64, engine.context)) return error.ContextExhausted;
        var off: usize = 0;
        while (off < query_tokens.len) {
            const n = @min(@as(usize, engine.batch), query_tokens.len - off);
            const is_last = off + n == query_tokens.len;
            try engine.forward(query_tokens[off..][0..n], if (is_last) @intCast(n - 1) else @intCast(n));
            last_row = @intCast(n - 1);
            off += n;
        }
    } else {
        // Edge case: empty query — feed BOS/0 token so logits exist.
        try engine.forward(&.{0}, 0);
        last_row = 0;
    }
    const query_prefill_ms = ((try io.now()) - t_qp0) * 1000.0;

    // Capture exact first-step logits before any decode step mutates the arena!
    var first_logits: ?[]f32 = null;
    errdefer if (first_logits) |fl| gpa.free(fl);
    if (capture_first_logits) {
        const raw_logits = try engine.logits(last_row);
        if (raw_logits.len < vocab) return error.InvalidLogitsLength;
        first_logits = try gpa.dupe(f32, raw_logits[0..vocab]);
    }

    // 2. Greedy decode up to `max_tokens`.
    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);

    const t_dec0 = try io.now();
    var decode_steps: u32 = 0;
    if (max_tokens > 0) {
        const first_tok = try engine.next(last_row);
        if (!isEos(engine, first_tok)) {
            try gen_ids.append(gpa, first_tok);
            var step: u32 = 1;
            var cur_tok = first_tok;
            while (step < max_tokens) : (step += 1) {
                if (engine.position >= engine.context) break;
                try engine.forward(&.{cur_tok}, 0);
                decode_steps += 1;
                const next_tok = try engine.next(0);
                if (isEos(engine, next_tok)) break;
                try gen_ids.append(gpa, next_tok);
                cur_tok = next_tok;
            }
        }
    }
    const decode_ms = ((try io.now()) - t_dec0) * 1000.0;
    // Immediately release any speculative d2_ahead CB before host decode/JSON/disk work so
    // the GPU gate never times out between queries and triggers spurious d2_redos / d2_gate_disabled.
    try engine.d2DiscardAhead();

    var decoded_text: std.ArrayList(u8) = .empty;
    errdefer decoded_text.deinit(gpa);
    if (gen_ids.items.len > 0) {
        try tok.decode(gpa, gen_ids.items, true, &decoded_text);
    }
    const gen_text = try decoded_text.toOwnedSlice(gpa);

    const gen_cnt: u32 = @intCast(gen_ids.items.len);
    const tpot_ms: f64 = if (decode_steps > 0)
        decode_ms / @as(f64, @floatFromInt(decode_steps))
    else if (gen_cnt > 0)
        query_prefill_ms
    else
        0.0;
    const decode_tok_s: f64 = if (decode_steps > 0 and decode_ms > 0.0)
        @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
    else if (gen_cnt > 0 and query_prefill_ms > 0.0)
        @as(f64, @floatFromInt(gen_cnt)) / (query_prefill_ms / 1000.0)
    else
        0.0;

    return .{
        .query_prefill_ms = query_prefill_ms,
        .decode_ms = decode_ms,
        .decode_tok_s = decode_tok_s,
        .tpot_ms = tpot_ms,
        .ttft_ms = query_prefill_ms,
        .gen_tokens = gen_cnt,
        .gen_text = gen_text,
        .first_logits = first_logits,
    };
}

// ---------------------------------------------------------------------------
// Stage 1 + Optional Stage 2 (Online-TTT) + Stage 3 + Stage 4 Context Ingest
// ---------------------------------------------------------------------------

const IngestResult = struct {
    reg: cartridge.ClsRegister,
    context_tokens: u32,
    prefill_ms: f64,
    prefill_tok_s: f64,
    ttt_ms: f64,
    ttt_active_chunks: u32,
    ttt_skipped_chunks: u32,
    metal_prefill_peak_bytes: u64,
};

fn ingestContextCls(
    gpa: Allocator,
    engine: *exec.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    cls_cfg: config.Config,
    mode: EvalMode,
    context_bytes: []const u8,
    repo_id: []const u8,
    model_cfg_hash: u64,
    hmac_key: [32]u8,
    add_bos: bool,
    generation: u32,
) !IngestResult {
    const vocab = engine.program.meta.vocab;
    const enc = try tok.encodeWithSpans(gpa, context_bytes, add_bos);
    defer {
        gpa.free(enc.tokens);
        gpa.free(enc.spans);
    }
    const L = enc.tokens.len;

    const noise_chunks = try router_mod.precheckNoiseChunks(gpa, cls_cfg, enc.spans, context_bytes);
    defer gpa.free(noise_chunks);

    const use_ttt = (mode == .cls_ttt);
    const ttt_chunk_cap: u32 = @min(cls_cfg.chunk_size, @as(u32, 64));

    // Estimate non-noise sub-chunk count for length-invariant Online-TTT LR schedule.
    var non_noise_toks_est: usize = 0;
    const cs: usize = @max(@as(usize, 1), @as(usize, cls_cfg.chunk_size));
    for (0..noise_chunks.len) |ci| {
        if (!noise_chunks[ci]) {
            const c0 = ci * cs;
            const c1 = @min(L, c0 + cs);
            non_noise_toks_est += c1 - c0;
        }
    }
    const n_active_chunks_est: u32 = @intCast(@max(@as(usize, 1), (non_noise_toks_est + @as(usize, ttt_chunk_cap) - 1) / @as(usize, ttt_chunk_cap)));

    var trainer_opt: ?neocortex.OnlineTttTrainer = null;
    defer if (trainer_opt) |*tr| tr.deinit();
    if (use_ttt) {
        const targets = try neocortex.discoverTargets(gpa, engine.program, cls_cfg.ttt_layers);
        defer gpa.free(targets);
        if (engine.findClsHeadInfo()) |hi| {
            trainer_opt = try neocortex.OnlineTttTrainer.init(
                gpa,
                engine.ctx,
                cls_cfg,
                targets,
                ttt_chunk_cap,
                hi.hidden_dim,
                vocab,
                0xC150_2026,
                engine.bound,
            );
        }
    }

    const telemetry = try gpa.alloc(router_mod.TelemetryRow, L);
    defer gpa.free(telemetry);
    @memset(telemetry, .{
        .nll_bits = 0.0,
        .entropy_bits = 0.0,
        .p1 = 0.0,
        .p2 = 0.0,
        .p3 = 0.0,
        .p4 = 0.0,
    });

    const raw_step_cap: usize = if (trainer_opt != null)
        @min(@as(usize, engine.batch), @as(usize, ttt_chunk_cap))
    else
        @min(@as(usize, engine.batch), cs);
    const step_cap: usize = @max(@as(usize, 1), @min(raw_step_cap, @as(usize, engine.context)));

    const next_targets = try gpa.alloc(u32, @max(@as(usize, 1), step_cap));
    defer gpa.free(next_targets);
    const chunk_stats = try gpa.alloc(router_mod.TelemetryRow, @max(@as(usize, 1), step_cap));
    defer gpa.free(chunk_stats);

    const max_ent_bits: f32 = @floatCast(@log2(@as(f64, @floatFromInt(@max(vocab, 2)))));

    try engine.d2Settle();
    engine.cls_lora = null;
    engine.reset();

    const t_pre0 = try io.now();
    var peak_metal: u64 = engine.ctx.currentAllocatedSize();
    var total_ttt_ms: f64 = 0.0;
    var noise_skipped_chunks: u32 = 0;

    var last_clean_start: usize = 0;
    var just_skipped_noise = false;
    var pos: usize = 0;
    while (pos < L) {
        const ci = pos / cs;
        if (ci < noise_chunks.len and noise_chunks[ci]) {
            const end = @min(L, (ci + 1) * cs);
            var t = @max(@as(usize, 1), pos);
            while (t < end) : (t += 1) {
                const sp = enc.spans[t];
                const b0 = @min(@as(usize, sp.start), context_bytes.len);
                const b1 = @min(@max(@as(usize, sp.end), b0), context_bytes.len);
                const tb: f32 = @floatFromInt(@max(@as(usize, 1), b1 - b0));
                telemetry[t] = .{
                    .nll_bits = (cls_cfg.tau_noise_bpb + 2.0) * tb,
                    .entropy_bits = max_ent_bits,
                    .p1 = 0.0,
                    .p2 = 0.0,
                    .p3 = 0.0,
                    .p4 = 0.0,
                };
            }
            if (use_ttt) noise_skipped_chunks += 1;
            last_clean_start = end;
            just_skipped_noise = true;
            pos = end;
            continue;
        }

        // Evaluate the exact noise->clean boundary token `pos` via 1 prefix token `pos - 1`
        // (with TTT disabled on the boundary token) so `telemetry[pos]` is NEVER left at 0.0.
        if (just_skipped_noise and pos > 0) {
            if (@as(u64, engine.position) + 1 > @as(u64, engine.context)) {
                engine.reset();
            }
            var pfx_tgt = [1]u32{enc.tokens[pos]};
            var pfx_stat: [1]router_mod.TelemetryRow = undefined;
            _ = try engine.forwardClsTelemetry(
                enc.tokens[pos - 1 ..][0..1],
                &pfx_tgt,
                null,
                &pfx_stat,
                null,
                n_active_chunks_est,
            );
            telemetry[pos] = pfx_stat[0];
            peak_metal = @max(peak_metal, engine.ctx.currentAllocatedSize());
            just_skipped_noise = false;
        }

        // Stop before the next pure-noise chunk boundary so clean & pure-noise never mix in one forward.
        var run_end: usize = L;
        var scan_ci = ci + 1;
        while (scan_ci < noise_chunks.len) : (scan_ci += 1) {
            if (noise_chunks[scan_ci]) {
                run_end = @min(L, scan_ci * cs);
                break;
            }
        }

        const n = @min(step_cap, run_end - pos);
        // Bounded O(1) rolling KV window during Stage-1 prefill so peak Metal memory stays strictly O(1)!
        if (@as(u64, engine.position) + @as(u64, n) > @as(u64, engine.context)) {
            engine.reset();
            const max_ov = @as(usize, engine.context) - n;
            const overlap_start = @max(last_clean_start, pos -| 256);
            const clean_avail = pos -| overlap_start;
            const overlap: usize = @min(clean_avail, max_ov);
            var ov_off: usize = 0;
            while (ov_off < overlap) {
                const ov_n = @min(@as(usize, engine.batch), overlap - ov_off);
                try engine.forward(enc.tokens[pos - overlap + ov_off ..][0..ov_n], @intCast(ov_n));
                ov_off += ov_n;
            }
        }

        for (0..n) |r| {
            next_targets[r] = if (pos + r + 1 < L) enc.tokens[pos + r + 1] else 0xFFFFFFFF;
        }

        const tr_ptr: ?*neocortex.OnlineTttTrainer = if (trainer_opt) |*tr| tr else null;
        const tres = try engine.forwardClsTelemetry(
            enc.tokens[pos..][0..n],
            next_targets[0..n],
            null,
            chunk_stats[0..n],
            tr_ptr,
            n_active_chunks_est,
        );
        for (0..n) |r| {
            if (pos + r + 1 < L) {
                telemetry[pos + r + 1] = chunk_stats[r];
            }
        }
        total_ttt_ms += tres.ttt_ms;
        peak_metal = @max(peak_metal, engine.ctx.currentAllocatedSize());
        pos += n;
    }

    var stage1 = try router_mod.runStage1(gpa, cls_cfg, enc.tokens, telemetry, enc.spans, context_bytes, vocab);
    defer stage1.deinit(gpa);

    var hippo = try hippocampus_mod.pack(gpa, cls_cfg, enc.tokens, &stage1, generation);
    errdefer hippo.deinit(gpa);

    var neo_blob: cartridge.PackedNeocortexBlob = .{};
    errdefer neo_blob.deinit(gpa);
    var ttt_active_chunks: u32 = 0;
    var ttt_skipped_chunks: u32 = noise_skipped_chunks;
    if (trainer_opt) |*tr| {
        neo_blob = try tr.finalizeToBlob(gpa);
        ttt_active_chunks = tr.steps_run;
        ttt_skipped_chunks += tr.chunks_skipped;
        tr.deinit();
        trainer_opt = null;
    }

    // Release temporary Stage-1/Stage-2 GPU scratch buffers BEFORE measuring post-mat memory!
    engine.releaseClsTempBuffers();

    const total_wall_ms = ((try io.now()) - t_pre0) * 1000.0;
    const prefill_ms = @max(0.0, total_wall_ms - total_ttt_ms);
    const prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(L)) / (prefill_ms / 1000.0) else 0.0;

    const repo_owned = try gpa.dupe(u8, repo_id);
    errdefer gpa.free(repo_owned);

    var reg: cartridge.ClsRegister = .{
        .cfg = cls_cfg,
        .model_cfg_hash = model_cfg_hash,
        .vocab_size = vocab,
        .generation = generation,
        .diff_updates_applied = 0,
        .repo_id = repo_owned,
        .repo_hmac_salt = deriveRepoSalt(repo_id),
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = neo_blob,
        .hippocampus = hippo,
    };
    reg.sign(hmac_key);

    return .{
        .reg = reg,
        .context_tokens = @intCast(L),
        .prefill_ms = prefill_ms,
        .prefill_tok_s = prefill_tok_s,
        .ttt_ms = total_ttt_ms,
        .ttt_active_chunks = ttt_active_chunks,
        .ttt_skipped_chunks = ttt_skipped_chunks,
        .metal_prefill_peak_bytes = peak_metal,
    };
}

fn applyDiffFromFile(
    gpa: Allocator,
    engine: *exec.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    base: *const cartridge.ClsRegister,
    diff_path: []const u8,
    hmac_key: [32]u8,
) !struct { reg: cartridge.ClsRegister, diff_ms: f64, metal_peak: u64 } {
    const diff_bytes = try readFileBytes(gpa, diff_path);
    defer gpa.free(diff_bytes);

    const t0 = try io.now();
    const vocab = engine.program.meta.vocab;
    const cls_cfg = base.cfg;
    const enc = try tok.encodeWithSpans(gpa, diff_bytes, false);
    defer {
        gpa.free(enc.tokens);
        gpa.free(enc.spans);
    }
    const L = enc.tokens.len;

    const noise_chunks = try router_mod.precheckNoiseChunks(gpa, cls_cfg, enc.spans, diff_bytes);
    defer gpa.free(noise_chunks);

    const telemetry = try gpa.alloc(router_mod.TelemetryRow, L);
    defer gpa.free(telemetry);
    @memset(telemetry, .{
        .nll_bits = 0.0,
        .entropy_bits = 0.0,
        .p1 = 0.0,
        .p2 = 0.0,
        .p3 = 0.0,
        .p4 = 0.0,
    });

    const cs: usize = @max(@as(usize, 1), @as(usize, cls_cfg.chunk_size));
    const step_cap: usize = @max(@as(usize, 1), @min(@as(usize, engine.context), @min(@as(usize, engine.batch), cs)));
    const next_targets = try gpa.alloc(u32, @max(@as(usize, 1), step_cap));
    defer gpa.free(next_targets);
    const chunk_stats = try gpa.alloc(router_mod.TelemetryRow, @max(@as(usize, 1), step_cap));
    defer gpa.free(chunk_stats);
    const max_ent_bits: f32 = @floatCast(@log2(@as(f64, @floatFromInt(@max(vocab, 2)))));

    try engine.d2Settle();
    engine.cls_lora = null;
    engine.reset();
    var peak_metal: u64 = engine.ctx.currentAllocatedSize();

    var last_clean_start: usize = 0;
    var just_skipped_noise = false;
    var pos: usize = 0;
    while (pos < L) {
        const ci = pos / cs;
        if (ci < noise_chunks.len and noise_chunks[ci]) {
            const end = @min(L, (ci + 1) * cs);
            var t = @max(@as(usize, 1), pos);
            while (t < end) : (t += 1) {
                const sp = enc.spans[t];
                const b0 = @min(@as(usize, sp.start), diff_bytes.len);
                const b1 = @min(@max(@as(usize, sp.end), b0), diff_bytes.len);
                const tb: f32 = @floatFromInt(@max(@as(usize, 1), b1 - b0));
                telemetry[t] = .{
                    .nll_bits = (cls_cfg.tau_noise_bpb + 2.0) * tb,
                    .entropy_bits = max_ent_bits,
                    .p1 = 0.0,
                    .p2 = 0.0,
                    .p3 = 0.0,
                    .p4 = 0.0,
                };
            }
            last_clean_start = end;
            just_skipped_noise = true;
            pos = end;
            continue;
        }
        if (just_skipped_noise and pos > 0) {
            if (@as(u64, engine.position) + 1 > @as(u64, engine.context)) {
                engine.reset();
            }
            var pfx_tgt = [1]u32{enc.tokens[pos]};
            var pfx_stat: [1]router_mod.TelemetryRow = undefined;
            _ = try engine.forwardClsTelemetry(
                enc.tokens[pos - 1 ..][0..1],
                &pfx_tgt,
                null,
                &pfx_stat,
                null,
                1,
            );
            telemetry[pos] = pfx_stat[0];
            peak_metal = @max(peak_metal, engine.ctx.currentAllocatedSize());
            just_skipped_noise = false;
        }

        // Stop before the next pure-noise chunk boundary so clean & pure-noise never mix in one forward.
        var run_end: usize = L;
        var scan_ci = ci + 1;
        while (scan_ci < noise_chunks.len) : (scan_ci += 1) {
            if (noise_chunks[scan_ci]) {
                run_end = @min(L, scan_ci * cs);
                break;
            }
        }

        const n = @min(step_cap, run_end - pos);
        if (@as(u64, engine.position) + @as(u64, n) > @as(u64, engine.context)) {
            engine.reset();
            const max_ov = @as(usize, engine.context) - n;
            const overlap_start = @max(last_clean_start, pos -| 256);
            const clean_avail = pos -| overlap_start;
            const overlap: usize = @min(clean_avail, max_ov);
            var ov_off: usize = 0;
            while (ov_off < overlap) {
                const ov_n = @min(@as(usize, engine.batch), overlap - ov_off);
                try engine.forward(enc.tokens[pos - overlap + ov_off ..][0..ov_n], @intCast(ov_n));
                ov_off += ov_n;
            }
        }
        for (0..n) |r| {
            next_targets[r] = if (pos + r + 1 < L) enc.tokens[pos + r + 1] else 0xFFFFFFFF;
        }
        _ = try engine.forwardClsTelemetry(enc.tokens[pos..][0..n], next_targets[0..n], null, chunk_stats[0..n], null, 1);
        for (0..n) |r| {
            if (pos + r + 1 < L) telemetry[pos + r + 1] = chunk_stats[r];
        }
        peak_metal = @max(peak_metal, engine.ctx.currentAllocatedSize());
        pos += n;
    }

    var diff_stage1 = try router_mod.runStage1(gpa, cls_cfg, enc.tokens, telemetry, enc.spans, diff_bytes, vocab);
    defer diff_stage1.deinit(gpa);

    const updated = try diff_mod.applyDiff(gpa, base, enc.tokens, &diff_stage1, hmac_key);
    engine.releaseClsTempBuffers();
    const diff_ms = ((try io.now()) - t0) * 1000.0;
    return .{ .reg = updated, .diff_ms = diff_ms, .metal_peak = peak_metal };
}

// ---------------------------------------------------------------------------
// Full-KV Resident Snapshot Helper (for W6 multi-session density comparison)
// ---------------------------------------------------------------------------

const FullKvStateSlice = struct {
    state_id: ir.StateId,
    kind: ir.StateKind,
    buf: metal.Buffer,
    bytes: usize,
};

const FullKvSnapshot = struct {
    gpa: Allocator,
    pos: u32,
    context_tokens: u32,
    kept_tokens: u32,
    prefill_ms: f64,
    prefill_tok_s: f64,
    metal_prefill_peak: u64,
    slices: []FullKvStateSlice,
    total_bytes: u64,

    fn deinit(self: *FullKvSnapshot) void {
        for (self.slices) |s| s.buf.deinit();
        if (self.slices.len > 0) self.gpa.free(self.slices);
        self.slices = &.{};
    }
};

fn captureFullKvSnapshot(
    gpa: Allocator,
    engine: *exec.Engine,
    context_tokens: u32,
    kept_tokens: u32,
    prefill_ms: f64,
    prefill_tok_s: f64,
    metal_prefill_peak: u64,
) !FullKvSnapshot {
    try engine.d2Settle();
    if (engine.gdn_tape_active) try engine.flushGdnTape();

    var list: std.ArrayList(FullKvStateSlice) = .empty;
    errdefer {
        for (list.items) |s| s.buf.deinit();
        list.deinit(gpa);
    }

    var total_bytes: u64 = 0;
    var any_blit = false;
    const pos = engine.position;
    for (engine.program.states, 0..) |s, id| {
        if (!s.persistent()) continue;
        const src = engine.caches[id] orelse continue;
        if (src.len == 0) continue;
        const cap = engine.stateCapacity(@intCast(id));
        const copy_bytes: usize = switch (s.kind) {
            .sequence => blk: {
                const valid_rows = @min(s.validRows(engine.batch, engine.context, pos), cap);
                const row_bytes = if (cap > 0) src.len / cap else 0;
                break :blk @min(src.len, @as(usize, valid_rows) * row_bytes);
            },
            .ring, .recurrent => src.len,
            else => 0,
        };
        if (copy_bytes == 0) continue;
        const snap = try engine.ctx.allocPrivate((copy_bytes + 3) / 4);
        errdefer snap.deinit();
        try engine.ctx.blitCopy(src, 0, snap, 0, copy_bytes);
        any_blit = true;
        total_bytes += copy_bytes;
        try list.append(gpa, .{
            .state_id = @intCast(id),
            .kind = s.kind,
            .buf = snap,
            .bytes = copy_bytes,
        });
    }
    if (any_blit) try engine.ctx.finish();

    return .{
        .gpa = gpa,
        .pos = pos,
        .context_tokens = context_tokens,
        .kept_tokens = kept_tokens,
        .prefill_ms = prefill_ms,
        .prefill_tok_s = prefill_tok_s,
        .metal_prefill_peak = metal_prefill_peak,
        .slices = try list.toOwnedSlice(gpa),
        .total_bytes = total_bytes,
    };
}

fn restoreFullKvSnapshot(engine: *exec.Engine, snap: *const FullKvSnapshot) !f64 {
    const t0 = try io.now();
    try engine.d2Settle();
    engine.reset();
    if (snap.pos > 0) try engine.ensureSequenceCapacity(snap.pos);

    var any_blit = false;
    for (snap.slices) |sl| {
        const dst = engine.caches[sl.state_id] orelse return error.MissingBackingCache;
        if (sl.bytes > dst.len) return error.SnapshotSizeMismatch;
        try engine.ctx.blitCopy(sl.buf, 0, dst, 0, sl.bytes);
        any_blit = true;
    }
    if (any_blit) try engine.ctx.finish();
    try engine.syncDerivedCaches(snap.pos);
    return ((try io.now()) - t0) * 1000.0;
}

fn selectSinkRecent(a: Allocator, tokens: []const u32, cap: u32) ![]u32 {
    const cap_u: usize = @intCast(cap);
    if (tokens.len <= cap_u) return a.dupe(u32, tokens);
    if (cap_u == 0) return a.alloc(u32, 0);
    const sink_n: usize = @min(@as(usize, 64), cap_u / 4);
    const recent_n: usize = cap_u - sink_n;
    const out = try a.alloc(u32, cap_u);
    if (sink_n > 0) @memcpy(out[0..sink_n], tokens[0..sink_n]);
    if (recent_n > 0) @memcpy(out[sink_n..cap_u], tokens[tokens.len - recent_n ..]);
    return out;
}

fn prefillTokensBounded(engine: *exec.Engine, tokens: []const u32) !struct { prefill_ms: f64, peak_metal: u64 } {
    if (tokens.len > engine.context) return error.ContextExhausted;
    try engine.d2Settle();
    engine.cls_lora = null;
    engine.reset();
    const t0 = try io.now();
    var peak: u64 = engine.ctx.currentAllocatedSize();
    var off: usize = 0;
    while (off < tokens.len) {
        const n = @min(@as(usize, engine.batch), tokens.len - off);
        try engine.forward(tokens[off..][0..n], @intCast(n));
        peak = @max(peak, engine.ctx.currentAllocatedSize());
        off += n;
    }
    const ms = ((try io.now()) - t0) * 1000.0;
    return .{ .prefill_ms = ms, .peak_metal = peak };
}

fn emitJsonLine(a: Allocator, val: anytype) !void {
    const encoded = try std.json.Stringify.valueAlloc(a, val, .{});
    try io.out(encoded);
    try io.out("\n");
}

// ---------------------------------------------------------------------------
// Main CLI Entry Point: `nano cls eval CHECKPOINT ...`
// ---------------------------------------------------------------------------

fn parseCliArgs(a: Allocator, args: []const []const u8) !?CliArgs {
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "help") or std.mem.eql(u8, args[0], "-h")) {
        try io.out(cls_usage);
        return null;
    }
    if (!std.mem.eql(u8, args[0], "eval")) {
        std.debug.print("nano cls: unknown subcommand '{s}' (expected 'eval')\n", .{args[0]});
        return error.UnknownCommand;
    }
    if (args.len < 2) return error.MissingCheckpoint;

    var cli: CliArgs = .{ .checkpoint = args[1] };
    var idx: usize = 2;
    while (idx < args.len) : (idx += 1) {
        const flag = args[idx];
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            try io.out(cls_usage);
            return null;
        }
        if (idx + 1 >= args.len) return error.MissingArgumentValue;
        idx += 1;
        const val = args[idx];

        if (std.mem.eql(u8, flag, "--mode")) {
            cli.mode = EvalMode.parse(val) orelse return error.InvalidClsMode;
        } else if (std.mem.eql(u8, flag, "--salience")) {
            cli.cfg.salience_mode = config.SalienceMode.parse(val) orelse return error.InvalidSalienceMode;
        } else if (std.mem.eql(u8, flag, "--budget")) {
            cli.cfg.budget_bytes = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, flag, "--hippo-tokens")) {
            cli.cfg.max_hippo_tokens = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--tail-tokens")) {
            cli.cfg.recency_tail_tokens = try std.fmt.parseInt(u32, val, 10);
            cli.tail_explicit = true;
        } else if (std.mem.eql(u8, flag, "--ttt-layers")) {
            cli.cfg.ttt_layers = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--ttt-rank")) {
            cli.cfg.ttt_rank = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--ttt-lr")) {
            cli.cfg.ttt_lr = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--ttt-alpha")) {
            cli.cfg.ttt_alpha = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--ttt-frob-clamp")) {
            cli.cfg.ttt_frob_clamp = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--chunk-size")) {
            cli.cfg.chunk_size = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--tau-noise-bpb")) {
            cli.cfg.tau_noise_bpb = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--max-tokens")) {
            cli.max_tokens = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--context")) {
            cli.context = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--repo-id")) {
            cli.repo_id = val;
        } else if (std.mem.eql(u8, flag, "--expect-repo-id")) {
            cli.expect_repo_id = val;
        } else if (std.mem.eql(u8, flag, "--warmup")) {
            cli.warmup = std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, flag, "--context-file")) {
            cli.context_file = val;
        } else if (std.mem.eql(u8, flag, "--query-file")) {
            cli.query_file = val;
        } else if (std.mem.eql(u8, flag, "--query")) {
            cli.query_inline = val;
        } else if (std.mem.eql(u8, flag, "--query-symbols")) {
            cli.query_symbols_csv = val;
        } else if (std.mem.eql(u8, flag, "--queries-jsonl")) {
            cli.queries_jsonl = val;
        } else if (std.mem.eql(u8, flag, "--multi-session-jsonl")) {
            cli.multi_session_jsonl = val;
        } else if (std.mem.eql(u8, flag, "--diff-file")) {
            cli.diff_file = val;
        } else if (std.mem.eql(u8, flag, "--save-cls")) {
            cli.save_cls = val;
        } else if (std.mem.eql(u8, flag, "--load-cls")) {
            cli.load_cls = val;
        } else if (std.mem.eql(u8, flag, "--dump-logits")) {
            cli.dump_logits = val;
        } else if (std.mem.eql(u8, flag, "--knobs")) {
            cli.knobs_arg = val;
        } else if (std.mem.eql(u8, flag, "--knob")) {
            try cli.knob_flags.append(a, val);
        } else if (std.mem.eql(u8, flag, "--hmac-key-hex")) {
            cli.hmac_key_hex = val;
        } else {
            std.debug.print("nano cls eval: unknown flag '{s}'\n", .{flag});
            return error.UnknownFlag;
        }
    }

    cli.cfg.ttt_enabled = (cli.mode == .cls_ttt);
    if (!cli.tail_explicit and cli.cfg.recency_tail_tokens >= cli.cfg.effectiveHippoCap()) {
        const cap = cli.cfg.effectiveHippoCap();
        cli.cfg.recency_tail_tokens = if (cap > 4) cap / 4 else 0;
    }
    try cli.cfg.validate();
    return cli;
}

pub fn runCli(gpa: Allocator, a: Allocator, args: []const []const u8) !void {
    const cli = (try parseCliArgs(a, args)) orelse return;
    const hmac_key = try deriveDefaultHmacKey(cli.hmac_key_hex);

    // Load model config, knobs, Metal context, weights, program, and tokenizer.
    const cfg_path = try std.fs.path.join(a, &.{ cli.checkpoint, "config.json" });
    const cfg_bytes = try loader.readFile(a, cfg_path);
    const model_type = try exec.modelType(a, cfg_bytes);
    const model_cfg_hash = std.hash.Wyhash.hash(0, cfg_bytes);

    var knobs: Knobs = blk: {
        const json_bytes = if (cli.knobs_arg) |arg|
            presets.byName(arg) orelse try loader.readFile(a, arg)
        else if (builtin.os.tag != .ios and (std.mem.eql(u8, model_type, "lfm3") or std.mem.eql(u8, model_type, "lfm2")))
            presets.mlx_prefill
        else
            presets.defaultJsonForModel(model_type);
        break :blk try Knobs.parseJson(a, json_bytes);
    };
    for (cli.knob_flags.items) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return error.InvalidKnob;
        try knobs.set(kv[0..eq], kv[eq + 1 ..]);
    }
    try knobs.validate();

    const ctx = try gpu.open();
    defer ctx.deinit();

    var store = try weights.Store.init(a, ctx, cli.checkpoint, try exec.quantGroup(a, cfg_bytes));
    defer store.deinit();

    var program = try loader.buildProgram(gpa, a, cli.checkpoint, &store, .{});
    defer program.deinit();

    if (cli.mode == .cls_ttt) {
        _ = try neocortex.verifyFp32Routers(&program);
    }

    var tok = try loadTokenizer(gpa, a, cli.checkpoint);
    defer tok.deinit();

    // Baseline idle Metal allocation: model weights mapped/resident, ZERO KV allocated yet.
    const metal_idle_bytes: u64 = ctx.currentAllocatedSize();
    const metal_recommended_max_bytes: u64 = ctx.recommendedWorkingSetSize();

    // Dispatch multi-session (W6) vs single-context evaluation.
    if (cli.multi_session_jsonl) |ms_path| {
        try runMultiSessionMode(
            gpa,
            a,
            cli,
            hmac_key,
            model_cfg_hash,
            ctx,
            &store,
            &program,
            knobs,
            &tok,
            ms_path,
            metal_idle_bytes,
            metal_recommended_max_bytes,
        );
        return;
    }

    // Build queries list (either `--queries-jsonl` or single `--query-file` / `--query`).
    var queries: []QueryItem = undefined;
    if (cli.queries_jsonl) |qpath| {
        queries = try parseQueriesJsonl(a, qpath, cli.max_tokens);
    } else {
        const q_text: []const u8 = if (cli.query_inline) |qi|
            qi
        else if (cli.query_file) |qf|
            try loader.readFile(a, qf)
        else
            "";
        const syms = if (cli.query_symbols_csv) |csv| try parseCsvSymbols(a, csv) else &.{};
        const one = try a.alloc(QueryItem, 1);
        one[0] = .{
            .id = "single",
            .query_text = q_text,
            .max_tokens = cli.max_tokens,
            .query_symbols = syms,
            .dump_logits = null,
        };
        queries = one;
    }

    var max_query_tokens: u32 = 1;
    var max_gen_tokens: u32 = 1;
    for (queries) |*q| {
        q.query_tokens = try tokenizeQuery(a, &tok, q.query_text);
        max_query_tokens = @max(max_query_tokens, @as(u32, @intCast(q.query_tokens.len)));
        max_gen_tokens = @max(max_gen_tokens, q.max_tokens);
    }

    // For `full-kv`, pre-tokenize context to size the native O(L) KV cache honestly.
    // For CLS & `sink-recent`, strictly bound engine context to O(1) (Gate G2!!).
    // When `--load-cls` is passed, load the cartridge BEFORE sizing `engine_context` so
    // `engine_context` always covers `reg.hippocampus.tokens.len`.
    var baseline_ctx_tokens: ?[]u32 = null;
    defer if (baseline_ctx_tokens) |bt| gpa.free(bt);

    var reg_opt: ?cartridge.ClsRegister = null;
    defer if (reg_opt) |*r| r.deinit(gpa);

    var engine_context: u32 = undefined;
    if (cli.mode == .full_kv) {
        const cf = cli.context_file orelse return error.MissingContextFile;
        const cbytes = try readFileBytes(gpa, cf);
        defer gpa.free(cbytes);
        const enc = try tok.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        baseline_ctx_tokens = enc.tokens;
        const need: u32 = @intCast(@min(@as(u64, program.meta.max_context), @as(u64, enc.tokens.len) + @as(u64, max_query_tokens) + @as(u64, max_gen_tokens) + 64));
        engine_context = @min(program.meta.max_context, @max(cli.context, need));
    } else if (cli.mode == .sink_recent) {
        const cf = cli.context_file orelse return error.MissingContextFile;
        const cbytes = try readFileBytes(gpa, cf);
        defer gpa.free(cbytes);
        const enc = try tok.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        baseline_ctx_tokens = enc.tokens;
        const cap = cli.cfg.effectiveHippoCap();
        const bounded: u32 = @max(@as(u32, 4096), cap +| max_query_tokens +| max_gen_tokens +| 256);
        engine_context = @min(program.meta.max_context, bounded);
    } else {
        if (cli.load_cls) |load_path| {
            reg_opt = try cartridge.loadFromFile(gpa, load_path, hmac_key, cli.expect_repo_id, model_cfg_hash);
        }
        // Strictly O(1) bounded KV window regardless of cli.context or input length L!
        const loaded_hippo: u32 = if (reg_opt) |*r|
            @max(r.cfg.effectiveHippoCap(), @as(u32, @intCast(r.hippocampus.tokens.len)))
        else
            0;
        const cap = @max(cli.cfg.effectiveHippoCap(), loaded_hippo);
        const eff_chunk = if (reg_opt) |*r| @max(cli.cfg.chunk_size, r.cfg.chunk_size) else cli.cfg.chunk_size;
        const bounded: u32 = @max(@as(u32, 4096), @max(eff_chunk *| 4, cap +| max_query_tokens +| max_gen_tokens +| 256));
        engine_context = @min(program.meta.max_context, bounded);
    }

    // Declare `lora_opt` BEFORE `engine` AND settle `engine` before detaching/deinit so no
    // GPU command buffer can ever outlive `lora_opt`.
    var lora_opt: ?neocortex.ClsLoraBinding = null;
    defer if (lora_opt) |*lb| lb.deinit();

    var engine = try exec.Engine.init(gpa, &program, ctx, &store, knobs, engine_context);
    defer {
        engine.d2Settle() catch {};
        engine.cls_lora = null;
        engine.deinit();
    }

    if (cli.mode == .cls_ttt) {
        _ = try neocortex.verifyFp32RoutersBound(&program, engine.bound);
    }

    if (cli.warmup) {
        try runWarmup(&engine);
    }

    var ckpt_opt: ?session_mod.ClsSessionCheckpoint = null;
    defer if (ckpt_opt) |*ck| ck.deinit();

    var context_tokens: u32 = 0;
    var hippo_valid_tokens: u32 = 0;
    var prefill_ms: f64 = 0.0;
    var prefill_tok_s: f64 = 0.0;
    var ttt_ms: f64 = 0.0;
    var ttt_active_chunks: u32 = 0;
    var ttt_skipped_chunks: u32 = 0;
    var materialize_ms: f64 = 0.0;
    var diff_ms: f64 = 0.0;
    var metal_prefill_peak_bytes: u64 = ctx.currentAllocatedSize();
    var metal_post_mat_bytes: u64 = 0;
    var warm_live_bytes: u64 = 0;

    switch (cli.mode) {
        .full_kv => {
            const toks = baseline_ctx_tokens.?;
            context_tokens = @intCast(toks.len);
            hippo_valid_tokens = context_tokens;
            const pf = try prefillTokensBounded(&engine, toks);
            prefill_ms = pf.prefill_ms;
            prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(context_tokens)) / (prefill_ms / 1000.0) else 0.0;
            metal_prefill_peak_bytes = pf.peak_metal;
            ckpt_opt = try session_mod.captureCheckpoint(gpa, &engine);
            metal_post_mat_bytes = ctx.currentAllocatedSize();
            warm_live_bytes = engine.warmLiveKvBytes() + ckpt_opt.?.saved_bytes;
            // Release raw host token buffer before measuring queries.
            gpa.free(toks);
            baseline_ctx_tokens = null;
        },
        .sink_recent => {
            const toks = baseline_ctx_tokens.?;
            context_tokens = @intCast(toks.len);
            const selected = try selectSinkRecent(gpa, toks, cli.cfg.effectiveHippoCap());
            defer gpa.free(selected);
            hippo_valid_tokens = @intCast(selected.len);
            const pf = try prefillTokensBounded(&engine, selected);
            prefill_ms = pf.prefill_ms;
            prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(context_tokens)) / (prefill_ms / 1000.0) else 0.0;
            metal_prefill_peak_bytes = pf.peak_metal;
            ckpt_opt = try session_mod.captureCheckpoint(gpa, &engine);
            metal_post_mat_bytes = ctx.currentAllocatedSize();
            warm_live_bytes = engine.warmLiveKvBytes() + ckpt_opt.?.saved_bytes;
            gpa.free(toks);
            baseline_ctx_tokens = null;
        },
        .cls_zero_ttt, .cls_ttt => {
            if (cli.load_cls != null) {
                context_tokens = reg_opt.?.hippocampus.total_context_tokens;
                metal_prefill_peak_bytes = ctx.currentAllocatedSize();
            } else {
                const cf = cli.context_file orelse return error.MissingContextFile;
                const cbytes = try readFileBytes(gpa, cf);
                defer gpa.free(cbytes);
                const ing = try ingestContextCls(
                    gpa,
                    &engine,
                    &tok,
                    cli.cfg,
                    cli.mode,
                    cbytes,
                    cli.repo_id,
                    model_cfg_hash,
                    hmac_key,
                    true,
                    1,
                );
                reg_opt = ing.reg;
                context_tokens = ing.context_tokens;
                prefill_ms = ing.prefill_ms;
                prefill_tok_s = ing.prefill_tok_s;
                ttt_ms = ing.ttt_ms;
                ttt_active_chunks = ing.ttt_active_chunks;
                ttt_skipped_chunks = ing.ttt_skipped_chunks;
                metal_prefill_peak_bytes = ing.metal_prefill_peak_bytes;
            }

            if (cli.diff_file) |dpath| {
                const dres = try applyDiffFromFile(gpa, &engine, &tok, &reg_opt.?, dpath, hmac_key);
                reg_opt.?.deinit(gpa);
                reg_opt = dres.reg;
                context_tokens = reg_opt.?.hippocampus.total_context_tokens;
                diff_ms = dres.diff_ms;
                metal_prefill_peak_bytes = @max(metal_prefill_peak_bytes, dres.metal_peak);
            }

            if (cli.save_cls) |save_path| {
                try cartridge.saveAtomic(gpa, save_path, &reg_opt.?, hmac_key);
            }

            const reg = &reg_opt.?;
            hippo_valid_tokens = @intCast(reg.hippocampus.tokens.len);

            var lora_gpu_bytes: u64 = 0;
            if (reg.neocortex.target_count > 0) {
                lora_opt = try neocortex.ClsLoraBinding.initFromBlob(
                    gpa,
                    engine.ctx,
                    &reg.neocortex,
                    program.ops.len,
                    engine.batch,
                );
                lora_gpu_bytes = @as(u64, lora_opt.?.buf_weights.len) + @as(u64, lora_opt.?.buf_mid.len);
            }
            const lora_ptr: ?*const neocortex.ClsLoraBinding = if (lora_opt) |*lb| lb else null;
            ckpt_opt = try session_mod.materializeSession(gpa, &engine, reg, lora_ptr);
            materialize_ms = ckpt_opt.?.last_materialize_ms;
            metal_post_mat_bytes = ctx.currentAllocatedSize();
            warm_live_bytes = engine.warmLiveKvBytes() + lora_gpu_bytes + ckpt_opt.?.saved_bytes;
        },
    }

    // Execute query stream with zero-clone rollback between queries (hippo_prefill_calls == 1!).
    const vocab = program.meta.vocab;
    var stacked_logits: std.ArrayList(f32) = .empty;
    defer stacked_logits.deinit(gpa);
    if (cli.dump_logits != null) {
        try stacked_logits.ensureTotalCapacity(gpa, queries.len * @as(usize, vocab));
    }

    for (queries, 0..) |q, qi| {
        const rollback_us: f64 = if (qi > 0)
            try session_mod.rollbackToHippocampus(&engine, &ckpt_opt.?)
        else
            0.0;

        // Pre-decode O(1) SPILL evaluation for CLS modes.
        var spill_dec: plan.SpillDecision = .{
            .status = .within_capacity,
            .reason = .none,
            .should_escalate_to_ol = false,
        };
        if (reg_opt) |*reg| {
            var probe_syms = try buildProbeSymbols(gpa, q.query_symbols, q.query_text);
            defer probe_syms.deinit(gpa);
            spill_dec = reg.hippocampus.spill.evaluate(reg.cfg, probe_syms.slices.items);
        }

        const want_logits = (q.dump_logits != null) or (cli.dump_logits != null);
        var qres = try runQueryPrefillAndDecode(gpa, &engine, &tok, q.query_tokens, q.max_tokens, want_logits);
        defer qres.deinit(gpa);

        if (qres.first_logits) |fl| {
            if (q.dump_logits) |lp| {
                try io.writeFile(a, lp, std.mem.sliceAsBytes(fl));
            }
            if (cli.dump_logits != null) {
                try stacked_logits.appendSlice(gpa, fl);
            }
        }

        const metal_post_query_bytes: u64 = ctx.currentAllocatedSize();
        const phys_footprint_bytes: u64 = metal.physFootprintBytes();

        const is_first = (qi == 0);
        const row: EvalJsonRow = .{
            .mode = cli.mode.name(),
            .salience_mode = cli.cfg.salience_mode.name(),
            .context_tokens = context_tokens,
            .query_tokens = @intCast(q.query_tokens.len),
            .hippo_valid_tokens = hippo_valid_tokens,
            .hippo_spans_retained = if (reg_opt) |*r| @intCast(r.hippocampus.spans.len) else 0,
            .hippo_spans_evicted = if (reg_opt) |*r| r.hippocampus.spill.evicted_critical_count else 0,
            .noise_shed_ratio = cleanF32(if (reg_opt) |*r| r.hippocampus.spill.noise_shed_ratio else 0.0),
            .bloom_popcount = if (reg_opt) |*r| r.hippocampus.spill.popcount else 0,
            .bloom_fill_ratio = cleanF32(if (reg_opt) |*r| r.hippocampus.spill.fillRatio() else 0.0),
            .bloom_saturated = if (reg_opt) |*r| (r.hippocampus.spill.bloom_saturated_fuse != 0 or plan.bloomIsSaturated(r.hippocampus.spill.popcount)) else false,
            .spill_status = @tagName(spill_dec.status),
            .spill_reason = @tagName(spill_dec.reason),
            .escalated = spill_dec.should_escalate_to_ol,
            .cold_bytes = if (reg_opt) |*r| r.coldBytes() else 0,
            .neocortex_bytes = if (reg_opt) |*r| @as(u64, r.neocortex.payload.len) else 0,
            .hippo_bytes = if (reg_opt) |*r| r.hippocampus.exactBytes() else 0,
            .warm_live_bytes = warm_live_bytes,
            .metal_idle_bytes = metal_idle_bytes,
            .metal_prefill_peak_bytes = metal_prefill_peak_bytes,
            .metal_post_mat_bytes = metal_post_mat_bytes,
            .metal_post_query_bytes = metal_post_query_bytes,
            .metal_recommended_max_bytes = metal_recommended_max_bytes,
            .phys_footprint_bytes = phys_footprint_bytes,
            .prefill_ms = cleanF64(if (is_first) prefill_ms else 0.0),
            .prefill_tok_s = cleanF64(if (is_first) prefill_tok_s else 0.0),
            .ttt_ms = cleanF64(if (is_first) ttt_ms else 0.0),
            .ttt_active_chunks = if (is_first) ttt_active_chunks else 0,
            .ttt_skipped_chunks = if (is_first) ttt_skipped_chunks else 0,
            .materialize_ms = cleanF64(if (is_first) materialize_ms else 0.0),
            .diff_ms = cleanF64(if (is_first) diff_ms else 0.0),
            .rollback_us = cleanF64(rollback_us),
            .query_prefill_ms = cleanF64(qres.query_prefill_ms),
            .decode_ms = cleanF64(qres.decode_ms),
            .decode_tok_s = cleanF64(qres.decode_tok_s),
            .tpot_ms = cleanF64(qres.tpot_ms),
            .ttft_ms = cleanF64(qres.ttft_ms),
            .gen_tokens = qres.gen_tokens,
            .gen_text = qres.gen_text,
        };
        try emitJsonLine(a, row);
    }

    if (cli.dump_logits) |batch_lp| {
        if (stacked_logits.items.len > 0) {
            try io.writeFile(a, batch_lp, std.mem.sliceAsBytes(stacked_logits.items));
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Session Mode (`--multi-session-jsonl`, Workload W6)
// ---------------------------------------------------------------------------

fn runMultiSessionMode(
    gpa: Allocator,
    a: Allocator,
    cli: CliArgs,
    hmac_key: [32]u8,
    model_cfg_hash: u64,
    ctx: metal.Context,
    store: *const weights.Store,
    program: *const ir.Program,
    knobs: Knobs,
    tok: *const tokenizer_mod.Tokenizer,
    ms_path: []const u8,
    metal_idle_bytes: u64,
    metal_recommended_max_bytes: u64,
) !void {
    const sessions = try parseMultiSessionJsonl(a, ms_path, cli.max_tokens);
    var max_query_tokens: u32 = 1;
    var max_gen_tokens: u32 = 1;
    for (sessions) |*s| {
        s.query_tokens = try tokenizeQuery(a, tok, s.query_text);
        max_query_tokens = @max(max_query_tokens, @as(u32, @intCast(s.query_tokens.len)));
        max_gen_tokens = @max(max_gen_tokens, s.max_tokens);
    }

    const engine_context: u32 = if (cli.mode == .full_kv) blk: {
        var max_ctx_tokens: u64 = 0;
        for (sessions) |s| {
            const cbytes = try readFileBytes(gpa, s.context_file);
            defer gpa.free(cbytes);
            const enc = try tok.encodeWithSpans(gpa, cbytes, true);
            gpa.free(enc.spans);
            const tok_len = enc.tokens.len;
            gpa.free(enc.tokens);
            max_ctx_tokens = @max(max_ctx_tokens, @as(u64, tok_len));
        }
        const need: u32 = @intCast(@min(
            @as(u64, program.meta.max_context),
            max_ctx_tokens + @as(u64, max_query_tokens) + @as(u64, max_gen_tokens) + 64,
        ));
        break :blk @min(program.meta.max_context, @max(@max(cli.context, @as(u32, 4096)), need));
    } else blk: {
        const cap = cli.cfg.effectiveHippoCap();
        const bounded: u32 = @max(@as(u32, 4096), @max(cli.cfg.chunk_size *| 4, cap +| max_query_tokens +| max_gen_tokens +| 256));
        break :blk @min(program.meta.max_context, bounded);
    };

    var engine = try exec.Engine.init(gpa, program, ctx, store, knobs, engine_context);
    defer engine.deinit();

    if (cli.mode == .cls_ttt) {
        _ = try neocortex.verifyFp32RoutersBound(program, engine.bound);
    }
    if (cli.warmup) {
        try runWarmup(&engine);
    }

    if (cli.mode.isCls()) {
        const IngestMeta = struct {
            context_tokens: u32,
            prefill_ms: f64,
            prefill_tok_s: f64,
            ttt_ms: f64,
            ttt_active_chunks: u32,
            ttt_skipped_chunks: u32,
            peak_metal: u64,
        };
        var router_srv = serving_router.HybridServingRouter.init(gpa, hmac_key, @max(@as(usize, 64), sessions.len));
        defer router_srv.deinit(&engine);

        const metas = try gpa.alloc(IngestMeta, sessions.len);
        defer gpa.free(metas);

        // Phase 1: Ingest ALL N sessions into resident cold ClsRegisters inside HybridServingRouter.
        for (sessions, 0..) |s, si| {
            const cbytes = try readFileBytes(gpa, s.context_file);
            defer gpa.free(cbytes);
            var ing = try ingestContextCls(
                gpa,
                &engine,
                tok,
                cli.cfg,
                cli.mode,
                cbytes,
                s.repo_id,
                model_cfg_hash,
                hmac_key,
                true,
                1,
            );
            errdefer ing.reg.deinit(gpa);
            metas[si] = .{
                .context_tokens = ing.context_tokens,
                .prefill_ms = ing.prefill_ms,
                .prefill_tok_s = ing.prefill_tok_s,
                .ttt_ms = ing.ttt_ms,
                .ttt_active_chunks = ing.ttt_active_chunks,
                .ttt_skipped_chunks = ing.ttt_skipped_chunks,
                .peak_metal = ing.metal_prefill_peak_bytes,
            };
            try router_srv.putSession(s.session_id, ing.reg, &engine);
        }

        // Phase 2: Query every resident session with strict cross-tenant repo_id isolation!
        for (sessions, 0..) |s, si| {
            var probe_syms = try buildProbeSymbols(gpa, s.query_symbols, s.query_text);
            defer probe_syms.deinit(gpa);

            const rdec = try router_srv.routeQuery(
                &engine,
                s.session_id,
                s.repo_id,
                probe_syms.slices.items,
                false,
                .cls_raw_with_spill_flag,
            );
            const post_mat_bytes = ctx.currentAllocatedSize();

            var qres = try runQueryPrefillAndDecode(gpa, &engine, tok, s.query_tokens, s.max_tokens, false);
            defer qres.deinit(gpa);

            const reg = router_srv.getSession(s.session_id).?;
            const post_q_bytes = ctx.currentAllocatedSize();
            const phys_fp = metal.physFootprintBytes();
            const m = metas[si];

            const row: EvalJsonRow = .{
                .mode = cli.mode.name(),
                .salience_mode = cli.cfg.salience_mode.name(),
                .context_tokens = m.context_tokens,
                .query_tokens = @intCast(s.query_tokens.len),
                .hippo_valid_tokens = @intCast(reg.hippocampus.tokens.len),
                .hippo_spans_retained = @intCast(reg.hippocampus.spans.len),
                .hippo_spans_evicted = reg.hippocampus.spill.evicted_critical_count,
                .noise_shed_ratio = cleanF32(reg.hippocampus.spill.noise_shed_ratio),
                .bloom_popcount = reg.hippocampus.spill.popcount,
                .bloom_fill_ratio = cleanF32(reg.hippocampus.spill.fillRatio()),
                .bloom_saturated = reg.hippocampus.spill.bloom_saturated_fuse != 0 or plan.bloomIsSaturated(reg.hippocampus.spill.popcount),
                .spill_status = @tagName(rdec.spill.status),
                .spill_reason = @tagName(rdec.spill.reason),
                .escalated = rdec.escalated,
                .cold_bytes = reg.coldBytes(),
                .neocortex_bytes = @as(u64, reg.neocortex.payload.len),
                .hippo_bytes = reg.hippocampus.exactBytes(),
                .warm_live_bytes = engine.warmLiveKvBytes() + router_srv.activeLoraGpuBytes() + router_srv.activeCheckpointBytes(),
                .metal_idle_bytes = metal_idle_bytes,
                .metal_prefill_peak_bytes = m.peak_metal,
                .metal_post_mat_bytes = post_mat_bytes,
                .metal_post_query_bytes = post_q_bytes,
                .metal_recommended_max_bytes = metal_recommended_max_bytes,
                .phys_footprint_bytes = phys_fp,
                .prefill_ms = cleanF64(m.prefill_ms),
                .prefill_tok_s = cleanF64(m.prefill_tok_s),
                .ttt_ms = cleanF64(m.ttt_ms),
                .ttt_active_chunks = m.ttt_active_chunks,
                .ttt_skipped_chunks = m.ttt_skipped_chunks,
                .materialize_ms = cleanF64(rdec.materialize_ms),
                .diff_ms = 0.0,
                .rollback_us = cleanF64(rdec.rollback_us),
                .query_prefill_ms = cleanF64(qres.query_prefill_ms),
                .decode_ms = cleanF64(qres.decode_ms),
                .decode_tok_s = cleanF64(qres.decode_tok_s),
                .tpot_ms = cleanF64(qres.tpot_ms),
                .ttft_ms = cleanF64(qres.ttft_ms),
                .gen_tokens = qres.gen_tokens,
                .gen_text = qres.gen_text,
            };
            try emitJsonLine(a, row);
        }

        const total_cold = router_srv.totalColdBytes();
        const total_warm = engine.warmLiveKvBytes() + router_srv.activeLoraGpuBytes() + router_srv.activeCheckpointBytes() + total_cold;
        const summary: MultiSessionSummaryJson = .{
            .mode = cli.mode.name(),
            .num_sessions = sessions.len,
            .warm_live_bytes = total_warm,
            .total_warm_live_bytes = total_warm,
            .total_cold_bytes = total_cold,
            .metal_idle_bytes = metal_idle_bytes,
            .metal_post_query_bytes = ctx.currentAllocatedSize(),
            .metal_recommended_max_bytes = metal_recommended_max_bytes,
            .phys_footprint_bytes = metal.physFootprintBytes(),
        };
        try emitJsonLine(a, summary);
        return;
    }

    // Baselines (`full-kv` / `sink-recent`) in W6: hold ALL N sessions' actual KV snapshots
    // concurrently resident in private Metal buffers so Metal & phys_footprint telemetry are 100% real!
    const snaps = try gpa.alloc(FullKvSnapshot, sessions.len);
    var built: usize = 0;
    defer {
        for (snaps[0..built]) |*sn| sn.deinit();
        gpa.free(snaps);
    }

    var total_resident_kv_bytes: u64 = 0;
    for (sessions, 0..) |s, si| {
        const cbytes = try readFileBytes(gpa, s.context_file);
        defer gpa.free(cbytes);
        const enc = try tok.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        defer gpa.free(enc.tokens);

        const kept: []u32 = if (cli.mode == .sink_recent)
            try selectSinkRecent(gpa, enc.tokens, cli.cfg.effectiveHippoCap())
        else
            try gpa.dupe(u32, enc.tokens);
        defer gpa.free(kept);

        const pf = try prefillTokensBounded(&engine, kept);
        const pf_tok_s = if (pf.prefill_ms > 0.0) @as(f64, @floatFromInt(enc.tokens.len)) / (pf.prefill_ms / 1000.0) else 0.0;
        snaps[si] = try captureFullKvSnapshot(
            gpa,
            &engine,
            @intCast(enc.tokens.len),
            @intCast(kept.len),
            pf.prefill_ms,
            pf_tok_s,
            pf.peak_metal,
        );
        built += 1;
        total_resident_kv_bytes += snaps[si].total_bytes;
    }

    for (sessions, 0..) |s, si| {
        const restore_ms = try restoreFullKvSnapshot(&engine, &snaps[si]);
        const post_mat_bytes = ctx.currentAllocatedSize();
        var qres = try runQueryPrefillAndDecode(gpa, &engine, tok, s.query_tokens, s.max_tokens, false);
        defer qres.deinit(gpa);

        const post_q_bytes = ctx.currentAllocatedSize();
        const phys_fp = metal.physFootprintBytes();
        const sn = &snaps[si];

        const row: EvalJsonRow = .{
            .mode = cli.mode.name(),
            .salience_mode = cli.cfg.salience_mode.name(),
            .context_tokens = sn.context_tokens,
            .query_tokens = @intCast(s.query_tokens.len),
            .hippo_valid_tokens = sn.kept_tokens,
            .hippo_spans_retained = 0,
            .hippo_spans_evicted = 0,
            .noise_shed_ratio = 0.0,
            .bloom_popcount = 0,
            .bloom_fill_ratio = 0.0,
            .bloom_saturated = false,
            .spill_status = "within_capacity",
            .spill_reason = "none",
            .escalated = false,
            .cold_bytes = 0,
            .neocortex_bytes = 0,
            .hippo_bytes = 0,
            .warm_live_bytes = sn.total_bytes,
            .metal_idle_bytes = metal_idle_bytes,
            .metal_prefill_peak_bytes = sn.metal_prefill_peak,
            .metal_post_mat_bytes = post_mat_bytes,
            .metal_post_query_bytes = post_q_bytes,
            .metal_recommended_max_bytes = metal_recommended_max_bytes,
            .phys_footprint_bytes = phys_fp,
            .prefill_ms = cleanF64(sn.prefill_ms),
            .prefill_tok_s = cleanF64(sn.prefill_tok_s),
            .ttt_ms = 0.0,
            .ttt_active_chunks = 0,
            .ttt_skipped_chunks = 0,
            .materialize_ms = cleanF64(restore_ms),
            .diff_ms = 0.0,
            .rollback_us = 0.0,
            .query_prefill_ms = cleanF64(qres.query_prefill_ms),
            .decode_ms = cleanF64(qres.decode_ms),
            .decode_tok_s = cleanF64(qres.decode_tok_s),
            .tpot_ms = cleanF64(qres.tpot_ms),
            .ttft_ms = cleanF64(qres.ttft_ms),
            .gen_tokens = qres.gen_tokens,
            .gen_text = qres.gen_text,
        };
        try emitJsonLine(a, row);
    }

    const summary: MultiSessionSummaryJson = .{
        .mode = cli.mode.name(),
        .num_sessions = sessions.len,
        .warm_live_bytes = total_resident_kv_bytes,
        .total_warm_live_bytes = total_resident_kv_bytes,
        .total_cold_bytes = 0,
        .metal_idle_bytes = metal_idle_bytes,
        .metal_post_query_bytes = ctx.currentAllocatedSize(),
        .metal_recommended_max_bytes = metal_recommended_max_bytes,
        .phys_footprint_bytes = metal.physFootprintBytes(),
    };
    try emitJsonLine(a, summary);
}

// ---------------------------------------------------------------------------
// Unit & End-to-End Headless Metal Integration Tests
// ---------------------------------------------------------------------------

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

test "CLI parser accepts all bench_cls_o1 flags and validates config" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const argv = [_][]const u8{
        "eval",
        "/tmp/model",
        "--mode",
        "cls-ttt",
        "--salience",
        "intrinsic",
        "--budget",
        "33554432",
        "--hippo-tokens",
        "1024",
        "--tail-tokens",
        "128",
        "--ttt-layers",
        "4",
        "--ttt-rank",
        "16",
        "--max-tokens",
        "32",
        "--context",
        "133120",
        "--repo-id",
        "w1-L131072",
        "--warmup",
        "1",
        "--context-file",
        "/tmp/ctx.txt",
        "--query-file",
        "/tmp/q.txt",
        "--queries-jsonl",
        "/tmp/queries.jsonl",
        "--dump-logits",
        "/tmp/logits.bin",
    };

    const parsed = (try parseCliArgs(a, &argv)).?;
    try std.testing.expectEqualStrings("/tmp/model", parsed.checkpoint);
    try std.testing.expectEqual(EvalMode.cls_ttt, parsed.mode);
    try std.testing.expectEqual(config.SalienceMode.intrinsic, parsed.cfg.salience_mode);
    try std.testing.expect(parsed.cfg.ttt_enabled);
    try std.testing.expectEqual(@as(u32, 1024), parsed.cfg.max_hippo_tokens);
    try std.testing.expectEqual(@as(u32, 128), parsed.cfg.recency_tail_tokens);
    try std.testing.expectEqual(@as(u32, 133120), parsed.context);
    try std.testing.expect(parsed.warmup);
}

test "sink-recent selects exact 64 sink + remaining tail tokens at cap" {
    const gpa = std.testing.allocator;
    var toks: [500]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i);

    const sel = try selectSinkRecent(gpa, &toks, 256);
    defer gpa.free(sel);
    try std.testing.expectEqual(@as(usize, 256), sel.len);
    // First 64 tokens are 0..63; last 192 tokens are 308..499.
    for (0..64) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), sel[i]);
    for (0..192) |i| try std.testing.expectEqual(@as(u32, @intCast(500 - 192 + i)), sel[64 + i]);
}

test "Engine.forwardClsTelemetry + OnlineTttTrainer + ClsLoraBinding end-to-end on hybrid GDN+GQA" {
    if (metal.is_cuda) return error.SkipZigTest;
    const qwen3_5 = @import("../qwen3_5.zig");
    const inkling = @import("../inkling2_loop.zig");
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

    var tmp = "/tmp/nano-cls-eng-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try inkling.writeFixture(a, &prog, wpath);

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const knobs: Knobs = .{ .batch = 16, .head_trim = true };
    var engine = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 64);
    defer engine.deinit();

    // Live Metal memory telemetry returns non-zero allocated & phys_footprint on macOS.
    try std.testing.expect(ctx.currentAllocatedSize() > 0);
    try std.testing.expect(metal.physFootprintBytes() > 0);
    try std.testing.expect(engine.warmLiveKvBytes() > 0);

    var cfg: config.Config = .{ .ttt_enabled = true, .ttt_layers = 2, .ttt_rank = 4 };
    try cfg.validate();

    const targets = try neocortex.discoverTargets(gpa, &prog, cfg.ttt_layers);
    defer gpa.free(targets);
    const hi = engine.findClsHeadInfo().?;
    var trainer = try neocortex.OnlineTttTrainer.init(gpa, ctx, cfg, targets, 16, hi.hidden_dim, 32, 42, engine.bound);
    defer trainer.deinit();

    const toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var next_tgts: [12]u32 = undefined;
    for (0..12) |i| next_tgts[i] = if (i + 1 < 12) toks[i + 1] else 0xFFFFFFFF;
    var stats: [12]router_mod.TelemetryRow = undefined;

    const res = try engine.forwardClsTelemetry(&toks, &next_tgts, null, &stats, &trainer, 1);
    try std.testing.expect(std.math.isFinite(res.mean_loss));
    try std.testing.expect(res.mean_loss > 0.0);
    try std.testing.expect(res.ttt_ran);
    try std.testing.expect(trainer.peak_frob <= cfg.ttt_frob_clamp + 1e-4);

    // Pack trained LoRA adapters into INT8 blob, bind on Engine, and verify forward runs cleanly.
    var blob = try trainer.finalizeToBlob(gpa);
    defer blob.deinit(gpa);
    try std.testing.expect(blob.target_count > 0);

    var binding = try neocortex.ClsLoraBinding.initFromBlob(gpa, ctx, &blob, prog.ops.len, engine.batch);
    defer binding.deinit();

    engine.releaseClsTempBuffers();
    engine.reset();
    engine.cls_lora = &binding;
    defer {
        engine.d2Settle() catch {};
        engine.cls_lora = null;
    }
    try engine.forward(toks[0..4], 3);
    const lg = try engine.logits(3);
    for (lg) |v| try std.testing.expect(std.math.isFinite(v));
}

test "buildProbeSymbols canonicalizes explicit legal designators for SPILL Bloom lookup" {
    const gpa = std.testing.allocator;
    const explicit = [_][]const u8{ "Clause 33.4", "Article 14.2" };
    var ps = try buildProbeSymbols(gpa, &explicit, "");
    defer ps.deinit(gpa);

    var found_clause = false;
    var found_article = false;
    var found_raw = false;
    for (ps.slices.items) |sym| {
        if (std.mem.eql(u8, sym, "clause:33.4")) found_clause = true;
        if (std.mem.eql(u8, sym, "article:14.2")) found_article = true;
        if (std.mem.eql(u8, sym, "Clause 33.4")) found_raw = true;
    }
    try std.testing.expect(found_raw);
    try std.testing.expect(found_clause);
    try std.testing.expect(found_article);
}
