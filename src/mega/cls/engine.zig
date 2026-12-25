//! `nano cls eval` CLI Driver & End-to-End CLS O(1) Evaluation Engine.
//!
//! Dispatches automatically through the pluggable `adapters/registry.zig` layer
//! (`MegaAdapter` for all 6 `src/mega/` families + optional DFlash2 + Sampler/DRY,
//! `SubprocessAdapter` for `nano-glimmer`, `nano-nemochonk`, or any `--backend-cmd`).
//!
//! Supports `full-kv`, `sink-recent`, and `cls-zero-ttt` (alias `cls`) modes,
//! single-query, `--queries-jsonl`, `--multi-session-jsonl` (W6 concurrent resident
//! sessions), `--dump-logits`, `--save-cls` / `--load-cls` (`NANOCLS1`), `--diff-file`
//! (O(|diff|) CoW register updates), `--warmup`, and live Metal + Mach VM memory telemetry.
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router_mod = @import("router.zig");
const hippocampus_mod = @import("hippocampus.zig");
const cartridge = @import("cartridge.zig");
const session_mod = @import("session.zig");
const serving_router = @import("serving_router.zig");
const adapter_mod = @import("adapter.zig");
const mega_adapter = @import("adapters/mega.zig");
const registry = @import("adapters/registry.zig");

const exec = @import("../exec.zig");
const gpu = @import("../gpu.zig");
const io = @import("../io.zig");
const ir = @import("../ir.zig");
const loader = @import("../loader.zig");
const Knobs = @import("../knobs.zig").Knobs;
const sample_mod = @import("../sample.zig");
const tokenizer_mod = @import("../tokenizer.zig");
const weights = @import("weights");
const metal = weights.metal;

const Allocator = std.mem.Allocator;

const cls_usage =
    \\nano cls eval CHECKPOINT [options]
    \\  --mode full-kv|sink-recent|cls-zero-ttt|cls       (default: cls-zero-ttt; 'cls' is alias for 'cls-zero-ttt')
    \\  --backend mega|glimmer|nemochonk|cmd              (default: auto-detected from config.json model_type)
    \\  --backend-cmd PATH                                (external binary for glimmer/nemochonk/cmd backend)
    \\  --backend-arg ARG                                 (repeatable extra arg forwarded to external backend)
    \\  --dflash DIR                                      (optional DFlash2 draft model dir on MegaAdapter)
    \\  --salience hybrid|intrinsic|plugins               (default: hybrid)
    \\  --budget BYTES                                    (default: 33554432)
    \\  --hippo-tokens N                                  (default: 1536)
    \\  --tail-tokens N                                   (default: 256)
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
    \\  --temperature F                                   (default: 0 = greedy)
    \\  --top-p F                                         (default: 1.0)
    \\  --top-k N                                         (default: 0)
    \\  --min-p F                                         (default: 0.0)
    \\  --repetition-penalty F                            (default: 1.0)
    \\  --presence-penalty F                              (default: 0.0)
    \\  --frequency-penalty F                             (default: 0.0)
    \\  --dry-multiplier F                                (default: 0.0 = off)
    \\  --dry-base F                                      (default: 1.75)
    \\  --dry-allowed-length N                            (default: 2)
    \\  --dry-penalty-last-n N                            (default: 512)
    \\  --loop-breaker-repeats N                          (default: 0 = off)
    \\  --seed N                                          (default: 0)
    \\
;

pub const EvalMode = enum {
    full_kv,
    sink_recent,
    cls_zero_ttt,

    pub fn parse(s: []const u8) !EvalMode {
        if (std.mem.eql(u8, s, "full-kv")) return .full_kv;
        if (std.mem.eql(u8, s, "sink-recent")) return .sink_recent;
        if (std.mem.eql(u8, s, "cls-zero-ttt") or std.mem.eql(u8, s, "cls")) return .cls_zero_ttt;
        if (std.mem.eql(u8, s, "cls-ttt")) {
            std.debug.print(
                "nano cls eval: --mode cls-ttt was removed (Stage-2 Online-TTT failed empirical ablation: -20pp accuracy, -162% KL, 42x heavier cold state). Use --mode cls-zero-ttt (or --mode cls).\n",
                .{},
            );
            return error.OnlineTttRemoved;
        }
        return error.InvalidClsMode;
    }

    pub fn name(self: EvalMode) []const u8 {
        return switch (self) {
            .full_kv => "full-kv",
            .sink_recent => "sink-recent",
            .cls_zero_ttt => "cls-zero-ttt",
        };
    }

    pub fn isCls(self: EvalMode) bool {
        return self == .cls_zero_ttt;
    }
};

const CliArgs = struct {
    checkpoint: []const u8 = "",
    mode: EvalMode = .cls_zero_ttt,
    backend: ?adapter_mod.BackendKind = null,
    backend_cmd: ?[]const u8 = null,
    backend_args: std.ArrayList([]const u8) = .empty,
    dflash_dir: ?[]const u8 = null,
    cfg: config.Config = .{},
    sample: sample_mod.Params = .{},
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

pub const ProbeSymbols = struct {
    owned: std.ArrayList([]u8) = .empty,
    slices: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *ProbeSymbols, gpa: Allocator) void {
        for (self.owned.items) |s| gpa.free(s);
        self.owned.deinit(gpa);
        self.slices.deinit(gpa);
    }
};

fn appendUniqueSlice(gpa: Allocator, list: *std.ArrayList([]const u8), item: []const u8) !void {
    if (item.len == 0) return;
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, item)) return;
    }
    try list.append(gpa, item);
}

/// Build the Bloom probe symbol list for SPILL evaluation.
/// When explicit `--query-symbols` / JSONL `query_symbols` are given, include BOTH the raw
/// explicit symbols AND any canonical symbols extracted from them (e.g., `"Clause 33.4"` ->
/// `"clause:33.4"`, `"Article 14.2"` -> `"article:14.2"`).
pub fn buildProbeSymbols(
    gpa: Allocator,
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

fn readFileBytes(gpa: Allocator, path: []const u8) ![]u8 {
    return adapter_mod.readFileAlloc(gpa, path, 512 * 1024 * 1024);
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

fn finishIfBlit(ctx: metal.Context, any_blit: *bool) void {
    if (any_blit.*) {
        ctx.finish() catch {};
        any_blit.* = false;
    }
}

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

    var any_blit = false;
    errdefer finishIfBlit(engine.ctx, &any_blit);

    var list: std.ArrayList(FullKvStateSlice) = .empty;
    errdefer {
        finishIfBlit(engine.ctx, &any_blit);
        for (list.items) |s| s.buf.deinit();
        list.deinit(gpa);
    }

    var total_bytes: u64 = 0;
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
        errdefer {
            finishIfBlit(engine.ctx, &any_blit);
            snap.deinit();
        }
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
    if (any_blit) {
        try engine.ctx.finish();
        any_blit = false;
    }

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
    errdefer finishIfBlit(engine.ctx, &any_blit);
    for (snap.slices) |sl| {
        const dst = engine.caches[sl.state_id] orelse return error.MissingBackingCache;
        if (sl.bytes > dst.len) return error.SnapshotSizeMismatch;
        try engine.ctx.blitCopy(sl.buf, 0, dst, 0, sl.bytes);
        any_blit = true;
    }
    if (any_blit) {
        try engine.ctx.finish();
        any_blit = false;
    }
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
            cli.mode = try EvalMode.parse(val);
        } else if (std.mem.eql(u8, flag, "--backend")) {
            cli.backend = adapter_mod.BackendKind.parse(val) orelse return error.InvalidBackend;
        } else if (std.mem.eql(u8, flag, "--backend-cmd")) {
            cli.backend_cmd = val;
        } else if (std.mem.eql(u8, flag, "--backend-arg")) {
            try cli.backend_args.append(a, val);
        } else if (std.mem.eql(u8, flag, "--dflash")) {
            cli.dflash_dir = val;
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
            // Deprecated no-op retained for CLI script compatibility when mode != cls-ttt.
            _ = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--ttt-rank")) {
            _ = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--ttt-lr")) {
            _ = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--ttt-alpha")) {
            _ = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--ttt-frob-clamp")) {
            _ = try std.fmt.parseFloat(f32, val);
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
        } else if (std.mem.eql(u8, flag, "--temperature")) {
            cli.sample.temperature = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--top-p")) {
            cli.sample.top_p = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--top-k")) {
            cli.sample.top_k = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--min-p")) {
            cli.sample.min_p = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--repetition-penalty")) {
            cli.sample.repetition_penalty = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--presence-penalty")) {
            cli.sample.presence_penalty = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--frequency-penalty")) {
            cli.sample.frequency_penalty = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--dry-multiplier")) {
            cli.sample.dry_multiplier = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--dry-base")) {
            cli.sample.dry_base = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--dry-allowed-length")) {
            cli.sample.dry_allowed_length = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--dry-penalty-last-n")) {
            cli.sample.dry_penalty_last_n = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--loop-breaker-repeats")) {
            cli.sample.loop_breaker_repeats = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--seed")) {
            cli.sample.seed = try std.fmt.parseInt(u64, val, 10);
        } else {
            std.debug.print("nano cls eval: unknown flag '{s}'\n", .{flag});
            return error.UnknownFlag;
        }
    }

    cli.cfg.ttt_enabled = false;
    if (!cli.tail_explicit and cli.cfg.recency_tail_tokens >= cli.cfg.effectiveHippoCap()) {
        const cap = cli.cfg.effectiveHippoCap();
        cli.cfg.recency_tail_tokens = if (cap > 4) cap / 4 else 0;
    }
    try cli.cfg.validate();
    try cli.sample.validate();
    return cli;
}

pub fn runCli(gpa: Allocator, a: Allocator, args: []const []const u8) !void {
    const cli = (try parseCliArgs(a, args)) orelse return;
    const hmac_key = try deriveDefaultHmacKey(cli.hmac_key_hex);

    // Pre-compute config hash (if config.json exists) so `--load-cls` validates fail-closed
    // BEFORE allocating GPU engine buffers.
    const cfg_path = try std.fs.path.join(a, &.{ cli.checkpoint, "config.json" });
    const cfg_hash_opt: ?u64 = if (adapter_mod.readFileAlloc(a, cfg_path, 16 * 1024 * 1024)) |cb|
        std.hash.Wyhash.hash(0, cb)
    else |_|
        null;

    // Load tokenizer once (transferred into `OpenedAdapter` below).
    var tok_owned: ?tokenizer_mod.Tokenizer = try adapter_mod.loadTokenizerFromDir(gpa, a, cli.checkpoint);
    errdefer if (tok_owned) |*t| t.deinit();

    // Dispatch multi-session (W6) vs single-context evaluation.
    if (cli.multi_session_jsonl) |ms_path| {
        const tok_val = tok_owned.?;
        tok_owned = null;
        try runMultiSessionMode(gpa, a, cli, hmac_key, ms_path, tok_val);
        return;
    }

    // Build queries list (`--queries-jsonl` or single `--query-file` / `--query`).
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
        q.query_tokens = try tokenizeQuery(a, &tok_owned.?, q.query_text);
        max_query_tokens = @max(max_query_tokens, @as(u32, @intCast(q.query_tokens.len)));
        max_gen_tokens = @max(max_gen_tokens, q.max_tokens);
    }

    // Pre-tokenize context for `full-kv` / `sink-recent`, or preload `--load-cls` for CLS
    // so `MegaAdapter` sizes its O(1) vs O(L) KV cache tightly before allocating Metal buffers.
    var baseline_ctx_tokens: ?[]u32 = null;
    defer if (baseline_ctx_tokens) |bt| gpa.free(bt);

    var reg_opt: ?cartridge.ClsRegister = null;
    defer if (reg_opt) |*r| r.deinit(gpa);

    var full_kv_req_ctx: u32 = cli.context;
    var hippo_cap_for_ctx: u32 = cli.cfg.effectiveHippoCap();

    if (cli.mode == .full_kv) {
        const cf = cli.context_file orelse return error.MissingContextFile;
        const cbytes = try readFileBytes(gpa, cf);
        defer gpa.free(cbytes);
        const enc = try tok_owned.?.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        baseline_ctx_tokens = enc.tokens;
        full_kv_req_ctx = @intCast(@min(
            @as(u64, std.math.maxInt(u32)),
            @as(u64, enc.tokens.len) + @as(u64, max_query_tokens) + @as(u64, max_gen_tokens) + 64,
        ));
    } else if (cli.mode == .sink_recent) {
        const cf = cli.context_file orelse return error.MissingContextFile;
        const cbytes = try readFileBytes(gpa, cf);
        defer gpa.free(cbytes);
        const enc = try tok_owned.?.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        baseline_ctx_tokens = enc.tokens;
    } else {
        if (cli.load_cls) |load_path| {
            reg_opt = try cartridge.loadFromFile(gpa, load_path, hmac_key, cli.expect_repo_id, cfg_hash_opt);
            const loaded_hippo: u32 = @max(
                reg_opt.?.cfg.effectiveHippoCap(),
                @as(u32, @intCast(reg_opt.?.hippocampus.tokens.len)),
            );
            hippo_cap_for_ctx = @max(hippo_cap_for_ctx, loaded_hippo);
        }
    }

    var opened = try registry.open(gpa, a, .{
        .model_dir = cli.checkpoint,
        .explicit_backend = cli.backend,
        .backend_cmd = cli.backend_cmd,
        .backend_args = cli.backend_args.items,
        .knobs_arg = cli.knobs_arg,
        .knob_flags = cli.knob_flags.items,
        .dflash_dir = cli.dflash_dir,
        .is_full_kv = (cli.mode == .full_kv),
        .requested_context = cli.context,
        .hippo_cap = hippo_cap_for_ctx,
        .max_query_tokens = max_query_tokens,
        .max_gen_tokens = max_gen_tokens,
        .full_kv_required_context = full_kv_req_ctx,
    }, tok_owned.?);
    tok_owned = null;
    defer opened.deinit();

    const adp = opened.interface();
    const minfo = adp.info();

    if (cli.warmup) {
        try adp.warmup();
    }

    const idle_mem = adp.memoryStats();
    const metal_idle_bytes: u64 = idle_mem.metal_idle_bytes;
    const metal_recommended_max_bytes: u64 = idle_mem.metal_recommended_max_bytes;

    var context_tokens: u32 = 0;
    var hippo_valid_tokens: u32 = 0;
    var prefill_ms: f64 = 0.0;
    var prefill_tok_s: f64 = 0.0;
    var materialize_ms: f64 = 0.0;
    var diff_ms: f64 = 0.0;
    var metal_prefill_peak_bytes: u64 = idle_mem.metal_current_bytes;
    var metal_post_mat_bytes: u64 = 0;
    var warm_live_bytes: u64 = 0;

    // Prefix tokens kept for stateless subprocess backends (empty for MegaAdapter once materialized).
    var active_prefix_owned: []u32 = &.{};
    defer if (active_prefix_owned.len > 0) gpa.free(active_prefix_owned);

    switch (cli.mode) {
        .full_kv => {
            const toks = baseline_ctx_tokens.?;
            context_tokens = @intCast(toks.len);
            hippo_valid_tokens = context_tokens;
            const prep = try adp.preparePrefix(gpa, toks);
            prefill_ms = prep.materialize_ms;
            prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(context_tokens)) / (prefill_ms / 1000.0) else 0.0;
            metal_prefill_peak_bytes = prep.peak_metal_bytes;
            metal_post_mat_bytes = prep.post_mat_metal_bytes;
            warm_live_bytes = prep.warm_live_bytes;
            if (!minfo.supports_zero_clone_rollback) {
                active_prefix_owned = toks;
                baseline_ctx_tokens = null;
            } else {
                gpa.free(toks);
                baseline_ctx_tokens = null;
            }
        },
        .sink_recent => {
            const toks = baseline_ctx_tokens.?;
            context_tokens = @intCast(toks.len);
            const selected = try selectSinkRecent(gpa, toks, cli.cfg.effectiveHippoCap());
            errdefer gpa.free(selected);
            hippo_valid_tokens = @intCast(selected.len);
            const prep = try adp.preparePrefix(gpa, selected);
            prefill_ms = prep.materialize_ms;
            prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(context_tokens)) / (prefill_ms / 1000.0) else 0.0;
            metal_prefill_peak_bytes = prep.peak_metal_bytes;
            metal_post_mat_bytes = prep.post_mat_metal_bytes;
            warm_live_bytes = prep.warm_live_bytes;
            gpa.free(toks);
            baseline_ctx_tokens = null;
            if (!minfo.supports_zero_clone_rollback) {
                active_prefix_owned = selected;
            } else {
                gpa.free(selected);
            }
        },
        .cls_zero_ttt => {
            if (cli.load_cls != null) {
                context_tokens = reg_opt.?.hippocampus.total_context_tokens;
                metal_prefill_peak_bytes = adp.memoryStats().metal_current_bytes;
            } else {
                const cf = cli.context_file orelse return error.MissingContextFile;
                const cbytes = try readFileBytes(gpa, cf);
                defer gpa.free(cbytes);
                const ing = try adapter_mod.ingestContext(
                    gpa,
                    adp,
                    cli.cfg,
                    cbytes,
                    cli.repo_id,
                    hmac_key,
                    true,
                    1,
                );
                reg_opt = ing.reg;
                context_tokens = ing.context_tokens;
                prefill_ms = ing.prefill_ms;
                prefill_tok_s = ing.prefill_tok_s;
                metal_prefill_peak_bytes = ing.metal_prefill_peak_bytes;
            }

            if (cli.diff_file) |dpath| {
                const diff_bytes = try readFileBytes(gpa, dpath);
                defer gpa.free(diff_bytes);
                const dres = try adapter_mod.applyDiffBytes(gpa, adp, &reg_opt.?, diff_bytes, hmac_key);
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

            const prep = try adp.preparePrefix(gpa, reg.hippocampus.tokens);
            materialize_ms = prep.materialize_ms;
            metal_post_mat_bytes = prep.post_mat_metal_bytes;
            warm_live_bytes = prep.warm_live_bytes;
        },
    }

    // Execute query stream with zero-clone rollback between queries (`hippo_prefill_calls == 1`).
    const vocab = minfo.vocab_size;
    var stacked_logits: std.ArrayList(f32) = .empty;
    defer stacked_logits.deinit(gpa);
    if (cli.dump_logits != null and minfo.supports_logits_dump) {
        try stacked_logits.ensureTotalCapacity(gpa, queries.len * @as(usize, vocab));
    }

    const gen_prefix: []const u32 = if (reg_opt) |*r|
        r.hippocampus.tokens
    else
        active_prefix_owned;

    for (queries, 0..) |q, qi| {
        const rollback_us: f64 = if (qi > 0) try adp.rollback() else 0.0;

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

        const want_logits = ((q.dump_logits != null) or (cli.dump_logits != null)) and minfo.supports_logits_dump;
        var qres = try adp.generate(gpa, .{
            .prefix_tokens = gen_prefix,
            .query_tokens = q.query_tokens,
            .max_tokens = q.max_tokens,
            .capture_first_logits = want_logits,
            .sample = cli.sample,
        });
        defer qres.deinit(gpa);

        if (qres.first_logits) |fl| {
            if (q.dump_logits) |lp| {
                try io.writeFile(a, lp, std.mem.sliceAsBytes(fl));
            }
            if (cli.dump_logits != null) {
                try stacked_logits.appendSlice(gpa, fl);
            }
        }

        const mem_now = adp.memoryStats();
        const eff_warm = if (warm_live_bytes > 0) warm_live_bytes else mem_now.warm_live_bytes;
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
            .warm_live_bytes = eff_warm,
            .metal_idle_bytes = if (metal_idle_bytes > 0) metal_idle_bytes else mem_now.metal_idle_bytes,
            .metal_prefill_peak_bytes = metal_prefill_peak_bytes,
            .metal_post_mat_bytes = metal_post_mat_bytes,
            .metal_post_query_bytes = mem_now.metal_current_bytes,
            .metal_recommended_max_bytes = metal_recommended_max_bytes,
            .phys_footprint_bytes = mem_now.phys_footprint_bytes,
            .prefill_ms = cleanF64(if (is_first) prefill_ms else 0.0),
            .prefill_tok_s = cleanF64(if (is_first) prefill_tok_s else 0.0),
            .ttt_ms = 0.0,
            .ttt_active_chunks = 0,
            .ttt_skipped_chunks = 0,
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
    ms_path: []const u8,
    tok_in: tokenizer_mod.Tokenizer,
) !void {
    var tok_owned: ?tokenizer_mod.Tokenizer = tok_in;
    errdefer if (tok_owned) |*t| t.deinit();

    const sessions = try parseMultiSessionJsonl(a, ms_path, cli.max_tokens);
    var max_query_tokens: u32 = 1;
    var max_gen_tokens: u32 = 1;
    for (sessions) |*s| {
        s.query_tokens = try tokenizeQuery(a, &tok_owned.?, s.query_text);
        max_query_tokens = @max(max_query_tokens, @as(u32, @intCast(s.query_tokens.len)));
        max_gen_tokens = @max(max_gen_tokens, s.max_tokens);
    }

    var full_kv_req_ctx: u32 = @max(cli.context, @as(u32, 4096));
    if (cli.mode == .full_kv) {
        var max_ctx_tokens: u64 = 0;
        for (sessions) |s| {
            const cbytes = try readFileBytes(gpa, s.context_file);
            defer gpa.free(cbytes);
            const enc = try tok_owned.?.encodeWithSpans(gpa, cbytes, true);
            gpa.free(enc.spans);
            const tok_len = enc.tokens.len;
            gpa.free(enc.tokens);
            max_ctx_tokens = @max(max_ctx_tokens, @as(u64, tok_len));
        }
        full_kv_req_ctx = @intCast(@min(
            @as(u64, std.math.maxInt(u32)),
            max_ctx_tokens + @as(u64, max_query_tokens) + @as(u64, max_gen_tokens) + 64,
        ));
    }

    var opened = try registry.open(gpa, a, .{
        .model_dir = cli.checkpoint,
        .explicit_backend = cli.backend,
        .backend_cmd = cli.backend_cmd,
        .backend_args = cli.backend_args.items,
        .knobs_arg = cli.knobs_arg,
        .knob_flags = cli.knob_flags.items,
        .dflash_dir = cli.dflash_dir,
        .is_full_kv = (cli.mode == .full_kv),
        .requested_context = cli.context,
        .hippo_cap = cli.cfg.effectiveHippoCap(),
        .max_query_tokens = max_query_tokens,
        .max_gen_tokens = max_gen_tokens,
        .full_kv_required_context = full_kv_req_ctx,
    }, tok_owned.?);
    tok_owned = null;
    defer opened.deinit();

    const adp = opened.interface();
    if (cli.warmup) {
        try adp.warmup();
    }

    const idle_mem = adp.memoryStats();
    const metal_idle_bytes = idle_mem.metal_idle_bytes;
    const metal_recommended_max_bytes = idle_mem.metal_recommended_max_bytes;

    const IngestMeta = struct {
        context_tokens: u32,
        prefill_ms: f64,
        prefill_tok_s: f64,
        peak_metal: u64,
    };

    if (cli.mode.isCls()) {
        switch (opened) {
            .mega => |mega| {
                var router_srv = serving_router.HybridServingRouter.init(gpa, hmac_key, @max(@as(usize, 64), sessions.len));
                router_srv.cfg = cli.cfg;
                router_srv.model_cfg_hash = mega.model_cfg_hash;
                defer router_srv.deinit(&mega.engine);

                const metas = try gpa.alloc(IngestMeta, sessions.len);
                defer gpa.free(metas);

                // Phase 1: Ingest ALL N sessions into resident cold ClsRegisters inside HybridServingRouter.
                for (sessions, 0..) |s, si| {
                    const cbytes = try readFileBytes(gpa, s.context_file);
                    defer gpa.free(cbytes);
                    var ing = try adapter_mod.ingestContext(
                        gpa,
                        adp,
                        cli.cfg,
                        cbytes,
                        s.repo_id,
                        hmac_key,
                        true,
                        1,
                    );
                    errdefer ing.reg.deinit(gpa);
                    metas[si] = .{
                        .context_tokens = ing.context_tokens,
                        .prefill_ms = ing.prefill_ms,
                        .prefill_tok_s = ing.prefill_tok_s,
                        .peak_metal = ing.metal_prefill_peak_bytes,
                    };
                    try router_srv.putSession(s.session_id, ing.reg, &mega.engine);
                }

                // Phase 2: Query every resident session with strict cross-tenant repo_id isolation!
                for (sessions, 0..) |s, si| {
                    var probe_syms = try buildProbeSymbols(gpa, s.query_symbols, s.query_text);
                    defer probe_syms.deinit(gpa);

                    const rdec = try router_srv.routeQuery(
                        &mega.engine,
                        s.session_id,
                        s.repo_id,
                        probe_syms.slices.items,
                        false,
                        .cls_raw_with_spill_flag,
                    );
                    if (mega.draft) |d| {
                        try d.syncClsState(mega.engine.ctx, mega.engine.position, rdec.materialized);
                    }
                    const post_mat_bytes = mega.ctx.currentAllocatedSize();

                    const reg = router_srv.getSession(s.session_id).?;
                    var qres = try mega.generateTokens(gpa, .{
                        .prefix_tokens = reg.hippocampus.tokens,
                        .query_tokens = s.query_tokens,
                        .max_tokens = s.max_tokens,
                        .capture_first_logits = false,
                        .sample = cli.sample,
                    });
                    defer qres.deinit(gpa);

                    const post_q_bytes = mega.ctx.currentAllocatedSize();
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
                        .warm_live_bytes = mega.engine.warmLiveKvBytes() + router_srv.activeCheckpointBytes(),
                        .metal_idle_bytes = metal_idle_bytes,
                        .metal_prefill_peak_bytes = m.peak_metal,
                        .metal_post_mat_bytes = post_mat_bytes,
                        .metal_post_query_bytes = post_q_bytes,
                        .metal_recommended_max_bytes = metal_recommended_max_bytes,
                        .phys_footprint_bytes = phys_fp,
                        .prefill_ms = cleanF64(m.prefill_ms),
                        .prefill_tok_s = cleanF64(m.prefill_tok_s),
                        .ttt_ms = 0.0,
                        .ttt_active_chunks = 0,
                        .ttt_skipped_chunks = 0,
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
                const total_warm = mega.engine.warmLiveKvBytes() + router_srv.activeCheckpointBytes() + total_cold;
                const summary: MultiSessionSummaryJson = .{
                    .mode = cli.mode.name(),
                    .num_sessions = sessions.len,
                    .warm_live_bytes = total_warm,
                    .total_warm_live_bytes = total_warm,
                    .total_cold_bytes = total_cold,
                    .metal_idle_bytes = metal_idle_bytes,
                    .metal_post_query_bytes = mega.ctx.currentAllocatedSize(),
                    .metal_recommended_max_bytes = metal_recommended_max_bytes,
                    .phys_footprint_bytes = metal.physFootprintBytes(),
                };
                try emitJsonLine(a, summary);
                return;
            },
            .subprocess => {
                // Subprocess backend W6: ingest all N cold registers first, then query each with MAC verification.
                const regs = try gpa.alloc(cartridge.ClsRegister, sessions.len);
                var built: usize = 0;
                defer {
                    for (regs[0..built]) |*r| r.deinit(gpa);
                    gpa.free(regs);
                }
                const metas = try gpa.alloc(IngestMeta, sessions.len);
                defer gpa.free(metas);

                var total_cold: u64 = 0;
                for (sessions, 0..) |s, si| {
                    const cbytes = try readFileBytes(gpa, s.context_file);
                    defer gpa.free(cbytes);
                    const ing = try adapter_mod.ingestContext(gpa, adp, cli.cfg, cbytes, s.repo_id, hmac_key, true, 1);
                    regs[si] = ing.reg;
                    built += 1;
                    total_cold += regs[si].coldBytes();
                    metas[si] = .{
                        .context_tokens = ing.context_tokens,
                        .prefill_ms = ing.prefill_ms,
                        .prefill_tok_s = ing.prefill_tok_s,
                        .peak_metal = ing.metal_prefill_peak_bytes,
                    };
                }

                for (sessions, 0..) |s, si| {
                    const reg = &regs[si];
                    try reg.verify(hmac_key, s.repo_id, null);

                    var probe_syms = try buildProbeSymbols(gpa, s.query_symbols, s.query_text);
                    defer probe_syms.deinit(gpa);
                    const spill_dec = reg.hippocampus.spill.evaluate(reg.cfg, probe_syms.slices.items);

                    const mat = try adp.preparePrefix(gpa, reg.hippocampus.tokens);

                    var qres = try adp.generate(gpa, .{
                        .prefix_tokens = reg.hippocampus.tokens,
                        .query_tokens = s.query_tokens,
                        .max_tokens = s.max_tokens,
                        .capture_first_logits = false,
                        .sample = cli.sample,
                    });
                    defer qres.deinit(gpa);

                    const mem_now = adp.memoryStats();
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
                        .spill_status = @tagName(spill_dec.status),
                        .spill_reason = @tagName(spill_dec.reason),
                        .escalated = spill_dec.should_escalate_to_ol,
                        .cold_bytes = reg.coldBytes(),
                        .neocortex_bytes = 0,
                        .hippo_bytes = reg.hippocampus.exactBytes(),
                        .warm_live_bytes = if (mat.warm_live_bytes > 0) mat.warm_live_bytes else mem_now.warm_live_bytes,
                        .metal_idle_bytes = if (metal_idle_bytes > 0) metal_idle_bytes else mem_now.metal_idle_bytes,
                        .metal_prefill_peak_bytes = m.peak_metal,
                        .metal_post_mat_bytes = if (mat.post_mat_metal_bytes > 0) mat.post_mat_metal_bytes else mem_now.metal_current_bytes,
                        .metal_post_query_bytes = mem_now.metal_current_bytes,
                        .metal_recommended_max_bytes = metal_recommended_max_bytes,
                        .phys_footprint_bytes = mem_now.phys_footprint_bytes,
                        .prefill_ms = cleanF64(m.prefill_ms),
                        .prefill_tok_s = cleanF64(m.prefill_tok_s),
                        .ttt_ms = 0.0,
                        .ttt_active_chunks = 0,
                        .ttt_skipped_chunks = 0,
                        .materialize_ms = cleanF64(mat.materialize_ms),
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

                const mem_end = adp.memoryStats();
                const summary: MultiSessionSummaryJson = .{
                    .mode = cli.mode.name(),
                    .num_sessions = sessions.len,
                    .warm_live_bytes = mem_end.warm_live_bytes + total_cold,
                    .total_warm_live_bytes = mem_end.warm_live_bytes + total_cold,
                    .total_cold_bytes = total_cold,
                    .metal_idle_bytes = if (metal_idle_bytes > 0) metal_idle_bytes else mem_end.metal_idle_bytes,
                    .metal_post_query_bytes = mem_end.metal_current_bytes,
                    .metal_recommended_max_bytes = metal_recommended_max_bytes,
                    .phys_footprint_bytes = mem_end.phys_footprint_bytes,
                };
                try emitJsonLine(a, summary);
                return;
            },
        }
    }

    // Baselines (`full-kv` / `sink-recent`) in W6 on MegaAdapter: hold ALL N sessions' actual KV
    // snapshots concurrently resident in private Metal buffers so memory telemetry is 100% real.
    const mega = switch (opened) {
        .mega => |m| m,
        .subprocess => return error.MultiSessionBaselineRequiresMegaBackend,
    };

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
        const enc = try mega.tok.encodeWithSpans(gpa, cbytes, true);
        gpa.free(enc.spans);
        defer gpa.free(enc.tokens);

        const kept: []u32 = if (cli.mode == .sink_recent)
            try selectSinkRecent(gpa, enc.tokens, cli.cfg.effectiveHippoCap())
        else
            try gpa.dupe(u32, enc.tokens);
        defer gpa.free(kept);

        const pf = try prefillTokensBounded(&mega.engine, kept);
        const pf_tok_s = if (pf.prefill_ms > 0.0) @as(f64, @floatFromInt(enc.tokens.len)) / (pf.prefill_ms / 1000.0) else 0.0;
        snaps[si] = try captureFullKvSnapshot(
            gpa,
            &mega.engine,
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
        const restore_ms = try restoreFullKvSnapshot(&mega.engine, &snaps[si]);
        if (mega.draft) |d| {
            try d.syncClsState(mega.engine.ctx, mega.engine.position, true);
        }
        const post_mat_bytes = mega.ctx.currentAllocatedSize();
        var qres = try mega.generateTokens(gpa, .{
            .query_tokens = s.query_tokens,
            .max_tokens = s.max_tokens,
            .capture_first_logits = false,
            .sample = cli.sample,
        });
        defer qres.deinit(gpa);

        const post_q_bytes = mega.ctx.currentAllocatedSize();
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
        .metal_post_query_bytes = mega.ctx.currentAllocatedSize(),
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

test "CLI parser accepts cls alias, backend flags, dflash, DRY sampling, and rejects cls-ttt loudly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // --mode cls-ttt MUST fail loud with error.OnlineTttRemoved!
    const bad_argv = [_][]const u8{ "eval", "/tmp/model", "--mode", "cls-ttt" };
    try std.testing.expectError(error.OnlineTttRemoved, parseCliArgs(a, &bad_argv));

    const argv = [_][]const u8{
        "eval",
        "/tmp/model",
        "--mode",
        "cls",
        "--backend",
        "cmd",
        "--backend-cmd",
        "/tmp/custom-runner",
        "--backend-arg",
        "--flag-a",
        "--backend-arg",
        "--flag-b",
        "--dflash",
        "/tmp/draft",
        "--salience",
        "intrinsic",
        "--budget",
        "33554432",
        "--hippo-tokens",
        "1024",
        "--tail-tokens",
        "128",
        "--max-tokens",
        "32",
        "--context",
        "133120",
        "--repo-id",
        "w1-L131072",
        "--warmup",
        "1",
        "--dry-multiplier",
        "0.8",
        "--dry-base",
        "1.75",
        "--dry-allowed-length",
        "2",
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
    try std.testing.expectEqual(EvalMode.cls_zero_ttt, parsed.mode);
    try std.testing.expectEqual(adapter_mod.BackendKind.subprocess, parsed.backend.?);
    try std.testing.expectEqualStrings("/tmp/custom-runner", parsed.backend_cmd.?);
    try std.testing.expectEqual(@as(usize, 2), parsed.backend_args.items.len);
    try std.testing.expectEqualStrings("/tmp/draft", parsed.dflash_dir.?);
    try std.testing.expectEqual(config.SalienceMode.intrinsic, parsed.cfg.salience_mode);
    try std.testing.expect(!parsed.cfg.ttt_enabled);
    try std.testing.expectEqual(@as(u32, 1024), parsed.cfg.max_hippo_tokens);
    try std.testing.expectEqual(@as(u32, 128), parsed.cfg.recency_tail_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), parsed.sample.dry_multiplier, 1e-6);
    try std.testing.expect(parsed.warmup);
}

test "sink-recent selects exact 64 sink + remaining tail tokens at cap" {
    const gpa = std.testing.allocator;
    var toks: [500]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i);

    const sel = try selectSinkRecent(gpa, &toks, 256);
    defer gpa.free(sel);
    try std.testing.expectEqual(@as(usize, 256), sel.len);
    for (0..64) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), sel[i]);
    for (0..192) |i| try std.testing.expectEqual(@as(u32, @intCast(500 - 192 + i)), sel[64 + i]);
}

test "Engine.forwardClsTelemetry Stage-1 lean path runs end-to-end on hybrid GDN+GQA" {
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

    try std.testing.expect(ctx.currentAllocatedSize() > 0);
    try std.testing.expect(metal.physFootprintBytes() > 0);
    try std.testing.expect(engine.warmLiveKvBytes() > 0);

    const toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var next_tgts: [12]u32 = undefined;
    for (0..12) |i| next_tgts[i] = if (i + 1 < 12) toks[i + 1] else 0xFFFFFFFF;
    var stats: [12]router_mod.TelemetryRow = undefined;

    const mean_loss = try engine.forwardClsTelemetry(&toks, &next_tgts, null, &stats);
    try std.testing.expect(std.math.isFinite(mean_loss));
    try std.testing.expect(mean_loss > 0.0);
    for (stats[0..11]) |row| {
        try std.testing.expect(std.math.isFinite(row.nll_bits) and row.nll_bits >= 0.0);
        try std.testing.expect(std.math.isFinite(row.entropy_bits) and row.entropy_bits >= 0.0);
    }

    engine.releaseClsTempBuffers();
    engine.reset();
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
