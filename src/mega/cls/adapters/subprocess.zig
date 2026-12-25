//! Generic External Subprocess CLS Backend Adapter (`SubprocessAdapter`).
//!
//! Enables zero-edit CLS O(1) KV-cache integration for standalone model binaries
//! (`nano-glimmer`, `nano-nemochonk`, or any future model via `--backend-cmd <bin>`)
//! speaking the exact binary/CLI wire protocol:
//!
//!   Telemetry:
//!     <backend_bin> <model_dir> --cls-telemetry <in_tokens_u32_le.bin> <out_stats_24b.bin>
//!         --chunk <N> [--max-seq <M>]
//!     - Writes `tokens` as LE u32, reads exact `24 * L` bytes of LE `router.TelemetryRow`,
//!       verifies byte length & finiteness, and parses optional `CLS_TELEMETRY_OK` / JSON stats.
//!
//!   Generation:
//!     <backend_bin> <model_dir> --prompt-tokens-file <in_tokens_u32_le.bin>
//!         --max-tokens <N> --raw-output <out_text.txt> [extra backend args...]
//!     - Writes `packed_hippo_tokens ++ query_tokens` as LE u32, reads generated text from
//!       `<out_text.txt>`, and parses `CLS_GEN_OK prefill_ms=... decode_ms=... gen_tokens=...
//!       decode_tok_s=...` (or JSON) from stdout.
const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("../adapter.zig");
const config = @import("../config.zig");
const router_mod = @import("../router.zig");
const io = @import("../../io.zig");
const tokenizer_mod = @import("../../tokenizer.zig");
const metal = @import("weights").metal;

const Allocator = std.mem.Allocator;

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;
extern "c" fn chmod([*:0]const u8, c_uint) c_int;

pub const telemetry_row_wire_bytes: usize = 24;

// ---------------------------------------------------------------------------
// Wire Serialization / Parsing Helpers (LE u32 tokens & 24-byte TelemetryRow)
// ---------------------------------------------------------------------------

pub fn encodeTokensLe(gpa: Allocator, tokens: []const u32) ![]u8 {
    const out = try gpa.alloc(u8, try std.math.mul(usize, tokens.len, 4));
    for (tokens, 0..) |tok, i| {
        std.mem.writeInt(u32, out[i * 4 ..][0..4], tok, .little);
    }
    return out;
}

pub fn decodeTokensLe(gpa: Allocator, bytes: []const u8) ![]u32 {
    if (bytes.len % 4 != 0) return error.InvalidTokensLength;
    const count = bytes.len / 4;
    const out = try gpa.alloc(u32, count);
    for (0..count) |i| {
        out[i] = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
    }
    return out;
}

pub fn encodeTelemetryRowsLe(gpa: Allocator, rows: []const router_mod.TelemetryRow) ![]u8 {
    const out = try gpa.alloc(u8, try std.math.mul(usize, rows.len, telemetry_row_wire_bytes));
    for (rows, 0..) |row, i| {
        const base = i * telemetry_row_wire_bytes;
        const vals = [6]f32{ row.nll_bits, row.entropy_bits, row.p1, row.p2, row.p3, row.p4 };
        for (vals, 0..) |v, k| {
            std.mem.writeInt(u32, out[base + k * 4 ..][0..4], @bitCast(v), .little);
        }
    }
    return out;
}

/// Parse exact `24 * expected_rows` bytes of LE `router.TelemetryRow` structs and
/// verify that every field of every row is finite.
pub fn decodeTelemetryRowsLe(
    gpa: Allocator,
    bytes: []const u8,
    expected_rows: usize,
) ![]router_mod.TelemetryRow {
    const expected_bytes = try std.math.mul(usize, expected_rows, telemetry_row_wire_bytes);
    if (bytes.len != expected_bytes) return error.InvalidTelemetryLength;

    const out = try gpa.alloc(router_mod.TelemetryRow, expected_rows);
    errdefer gpa.free(out);

    for (0..expected_rows) |i| {
        const base = i * telemetry_row_wire_bytes;
        const nll_bits: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 0 ..][0..4], .little));
        const entropy_bits: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 4 ..][0..4], .little));
        const p1: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 8 ..][0..4], .little));
        const p2: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 12 ..][0..4], .little));
        const p3: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 16 ..][0..4], .little));
        const p4: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 20 ..][0..4], .little));
        if (!std.math.isFinite(nll_bits) or
            !std.math.isFinite(entropy_bits) or
            !std.math.isFinite(p1) or
            !std.math.isFinite(p2) or
            !std.math.isFinite(p3) or
            !std.math.isFinite(p4))
        {
            return error.NonFiniteTelemetry;
        }
        out[i] = .{
            .nll_bits = nll_bits,
            .entropy_bits = entropy_bits,
            .p1 = p1,
            .p2 = p2,
            .p3 = p3,
            .p4 = p4,
        };
    }
    return out;
}

pub const ParsedTelemetryStats = struct {
    prefill_ms: ?f64 = null,
    prefill_tok_s: ?f64 = null,
    peak_metal_bytes: ?u64 = null,
};

pub const ParsedGenStats = struct {
    prefill_ms: ?f64 = null,
    decode_ms: ?f64 = null,
    gen_tokens: ?u32 = null,
    decode_tok_s: ?f64 = null,
    tpot_ms: ?f64 = null,
    ttft_ms: ?f64 = null,
    warm_live_bytes: ?u64 = null,
    metal_current_bytes: ?u64 = null,
    phys_footprint_bytes: ?u64 = null,
};

fn jsonF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f)) f else null,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n),
        .float => |f| if (std.math.isFinite(f) and f >= 0.0) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn parseFiniteF64(s: []const u8) ?f64 {
    const v = std.fmt.parseFloat(f64, s) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

pub fn parseTelemetryStdout(a: Allocator, stdout: []const u8) ParsedTelemetryStats {
    var out: ParsedTelemetryStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "CLS_TELEMETRY_OK")) {
            var it = std.mem.tokenizeAny(u8, line["CLS_TELEMETRY_OK".len..], " \t");
            while (it.next()) |kv| {
                const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
                const k = kv[0..eq];
                const v = kv[eq + 1 ..];
                if (std.mem.eql(u8, k, "prefill_ms") or std.mem.eql(u8, k, "ms")) {
                    if (parseFiniteF64(v)) |f| out.prefill_ms = f;
                } else if (std.mem.eql(u8, k, "prefill_tok_s") or std.mem.eql(u8, k, "tok_s")) {
                    if (parseFiniteF64(v)) |f| out.prefill_tok_s = f;
                } else if (std.mem.eql(u8, k, "peak_metal_bytes") or std.mem.eql(u8, k, "metal_prefill_peak_bytes")) {
                    out.peak_metal_bytes = std.fmt.parseInt(u64, v, 10) catch out.peak_metal_bytes;
                }
            }
        } else if (line[0] == '{') {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch continue;
            if (parsed != .object) continue;
            const o = parsed.object;
            if (jsonF64(o, "prefill_ms") orelse jsonF64(o, "ms")) |v| out.prefill_ms = v;
            if (jsonF64(o, "prefill_tok_s") orelse jsonF64(o, "tok_s")) |v| out.prefill_tok_s = v;
            if (jsonU64(o, "peak_metal_bytes") orelse jsonU64(o, "metal_prefill_peak_bytes")) |v| out.peak_metal_bytes = v;
        }
    }
    return out;
}

pub fn parseGenStdout(a: Allocator, stdout: []const u8) ParsedGenStats {
    var out: ParsedGenStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "CLS_GEN_OK")) {
            var it = std.mem.tokenizeAny(u8, line["CLS_GEN_OK".len..], " \t");
            while (it.next()) |kv| {
                const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
                const k = kv[0..eq];
                const v = kv[eq + 1 ..];
                if (std.mem.eql(u8, k, "prefill_ms")) {
                    if (parseFiniteF64(v)) |f| out.prefill_ms = f;
                } else if (std.mem.eql(u8, k, "decode_ms")) {
                    if (parseFiniteF64(v)) |f| out.decode_ms = f;
                } else if (std.mem.eql(u8, k, "gen_tokens")) {
                    out.gen_tokens = std.fmt.parseInt(u32, v, 10) catch out.gen_tokens;
                } else if (std.mem.eql(u8, k, "decode_tok_s")) {
                    if (parseFiniteF64(v)) |f| out.decode_tok_s = f;
                } else if (std.mem.eql(u8, k, "tpot_ms")) {
                    if (parseFiniteF64(v)) |f| out.tpot_ms = f;
                } else if (std.mem.eql(u8, k, "ttft_ms")) {
                    if (parseFiniteF64(v)) |f| out.ttft_ms = f;
                } else if (std.mem.eql(u8, k, "warm_live_bytes")) {
                    out.warm_live_bytes = std.fmt.parseInt(u64, v, 10) catch out.warm_live_bytes;
                } else if (std.mem.eql(u8, k, "metal_bytes") or std.mem.eql(u8, k, "metal_current_bytes")) {
                    out.metal_current_bytes = std.fmt.parseInt(u64, v, 10) catch out.metal_current_bytes;
                } else if (std.mem.eql(u8, k, "phys_footprint_bytes")) {
                    out.phys_footprint_bytes = std.fmt.parseInt(u64, v, 10) catch out.phys_footprint_bytes;
                }
            }
        } else if (line[0] == '{') {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch continue;
            if (parsed != .object) continue;
            const o = parsed.object;
            if (jsonF64(o, "prefill_ms") orelse jsonF64(o, "query_prefill_ms")) |v| out.prefill_ms = v;
            if (jsonF64(o, "decode_ms")) |v| out.decode_ms = v;
            if (jsonU32(o, "gen_tokens")) |v| out.gen_tokens = v;
            if (jsonF64(o, "decode_tok_s")) |v| out.decode_tok_s = v;
            if (jsonF64(o, "tpot_ms")) |v| out.tpot_ms = v;
            if (jsonF64(o, "ttft_ms")) |v| out.ttft_ms = v;
            if (jsonU64(o, "warm_live_bytes")) |v| out.warm_live_bytes = v;
            if (jsonU64(o, "metal_current_bytes") orelse jsonU64(o, "metal_bytes")) |v| out.metal_current_bytes = v;
            if (jsonU64(o, "phys_footprint_bytes")) |v| out.phys_footprint_bytes = v;
        }
    }
    return out;
}

fn runSubprocess(gpa: Allocator, argv: []const []const u8) !std.process.RunResult {
    if (comptime builtin.os.tag == .ios) {
        return error.SubprocessUnsupported;
    } else {
        const env: std.process.Environ = .{
            .block = .{ .slice = std.mem.span(std.c.environ) },
        };
        var threaded = std.Io.Threaded.init(gpa, .{ .environ = env });
        defer threaded.deinit();
        const res = try std.process.run(gpa, threaded.io(), .{
            .argv = argv,
            .stdout_limit = .limited(16 * 1024 * 1024),
            .stderr_limit = .limited(4 * 1024 * 1024),
        });
        errdefer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        if (!res.term.success()) {
            const tail_len = @min(res.stderr.len, 1024);
            const stderr_tail = res.stderr[res.stderr.len - tail_len ..];
            std.debug.print(
                "nano cls subprocess failed ({s}): {s}\n",
                .{ argv[0], stderr_tail },
            );
            return error.SubprocessFailed;
        }
        return res;
    }
}

fn readConfigMetadata(a: Allocator, model_dir: []const u8, fallback_vocab: u32) struct {
    model_type: []const u8,
    vocab_size: u32,
    max_context: u32,
    model_cfg_hash: u64,
} {
    const cfg_path = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = 0,
    };
    const cfg_bytes = adapter_mod.readFileAlloc(a, cfg_path, 16 * 1024 * 1024) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = 0,
    };
    const hash = std.hash.Wyhash.hash(0, cfg_bytes);
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_bytes, .{}) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = hash,
    };
    if (parsed != .object) {
        return .{ .model_type = "unknown", .vocab_size = fallback_vocab, .max_context = 131072, .model_cfg_hash = hash };
    }
    const root = parsed.object;
    const tcfg_opt: ?std.json.ObjectMap = if (root.get("text_config")) |tc| switch (tc) {
        .object => |o| o,
        else => null,
    } else null;

    const mt: []const u8 = blk: {
        if (root.get("model_type")) |v| if (v == .string) break :blk v.string;
        if (tcfg_opt) |tc| if (tc.get("model_type")) |v| if (v == .string) break :blk v.string;
        break :blk "unknown";
    };
    const vocab: u32 = blk: {
        if (tcfg_opt) |tc| if (jsonU32(tc, "vocab_size")) |v| break :blk v;
        if (jsonU32(root, "vocab_size")) |v| break :blk v;
        break :blk fallback_vocab;
    };
    const max_ctx: u32 = blk: {
        if (tcfg_opt) |tc| if (jsonU32(tc, "max_position_embeddings")) |v| break :blk v;
        if (jsonU32(root, "max_position_embeddings")) |v| break :blk v;
        break :blk 131072;
    };

    return .{
        .model_type = mt,
        .vocab_size = vocab,
        .max_context = max_ctx,
        .model_cfg_hash = hash,
    };
}

pub const Options = struct {
    backend_kind: adapter_mod.BackendKind = .subprocess,
    backend_bin: []const u8,
    model_dir: []const u8,
    extra_args: []const []const u8 = &.{},
    max_seq: ?u32 = null,
    /// When true, pass `--model <model_dir>` (required by `nano-glimmer` / `nano-nemochonk`);
    /// when false, pass positional `<model_dir>` for generic `--backend-cmd` runners.
    use_model_flag: bool = false,
};

pub const SubprocessAdapter = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    backend_kind: adapter_mod.BackendKind,
    backend_bin: []const u8,
    model_dir: []const u8,
    extra_args: []const []const u8,
    max_seq: ?u32,
    use_model_flag: bool,
    model_type: []const u8,
    vocab_size: u32,
    max_context: u32,
    model_cfg_hash: u64,
    tok: tokenizer_mod.Tokenizer,
    prefix_tokens: []u32 = &.{},
    last_warm_live_bytes: u64 = 0,
    last_metal_current_bytes: u64 = 0,
    last_phys_footprint_bytes: u64 = 0,

    pub fn create(
        gpa: Allocator,
        opts: Options,
        tok_opt: ?tokenizer_mod.Tokenizer,
    ) !*SubprocessAdapter {
        const self = try gpa.create(SubprocessAdapter);
        errdefer gpa.destroy(self);

        const bin_base = std.fs.path.basename(opts.backend_bin);
        const auto_model_flag = opts.use_model_flag or
            opts.backend_kind == .glimmer or
            opts.backend_kind == .nemochonk or
            std.mem.eql(u8, bin_base, "nano-glimmer") or
            std.mem.eql(u8, bin_base, "nano-nemochonk");

        self.* = .{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .backend_kind = opts.backend_kind,
            .backend_bin = "",
            .model_dir = "",
            .extra_args = &.{},
            .max_seq = opts.max_seq,
            .use_model_flag = auto_model_flag,
            .model_type = "unknown",
            .vocab_size = 0,
            .max_context = 131072,
            .model_cfg_hash = 0,
            .tok = undefined,
        };
        errdefer self.arena.deinit();

        const a = self.arena.allocator();
        self.backend_bin = try a.dupe(u8, opts.backend_bin);
        self.model_dir = try a.dupe(u8, opts.model_dir);

        if (opts.extra_args.len > 0) {
            const args_copy = try a.alloc([]const u8, opts.extra_args.len);
            for (opts.extra_args, 0..) |arg, i| {
                args_copy[i] = try a.dupe(u8, arg);
            }
            self.extra_args = args_copy;
        }

        self.tok = if (tok_opt) |t| t else try adapter_mod.loadTokenizerFromDir(gpa, a, opts.model_dir);
        errdefer if (tok_opt == null) self.tok.deinit();

        const meta = readConfigMetadata(a, opts.model_dir, self.tok.size());
        self.model_type = meta.model_type;
        self.vocab_size = if (meta.vocab_size > 0) meta.vocab_size else self.tok.size();
        self.max_context = meta.max_context;
        self.model_cfg_hash = meta.model_cfg_hash;
        return self;
    }

    pub fn destroy(self: *SubprocessAdapter) void {
        if (self.prefix_tokens.len > 0) {
            self.gpa.free(self.prefix_tokens);
            self.prefix_tokens = &.{};
        }
        self.tok.deinit();
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    pub fn adapter(self: *SubprocessAdapter) adapter_mod.ClsAdapter {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    pub fn modelInfo(self: *const SubprocessAdapter) adapter_mod.ModelInfo {
        return .{
            .model_type = self.model_type,
            .backend = self.backend_kind,
            .vocab_size = self.vocab_size,
            .max_context = self.max_context,
            .model_cfg_hash = self.model_cfg_hash,
            .supports_zero_clone_rollback = false,
            .supports_logits_dump = false,
            .dflash_enabled = false,
        };
    }

    pub fn runTelemetryPass(
        self: *SubprocessAdapter,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) !adapter_mod.TelemetryPassResult {
        _ = spans;
        _ = source_bytes;
        const L = tokens.len;
        if (L == 0) {
            return .{
                .telemetry = &.{},
                .prefill_ms = 0.0,
                .prefill_tok_s = 0.0,
                .peak_metal_bytes = 0,
            };
        }

        var call_arena = std.heap.ArenaAllocator.init(gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        var tmp_tmpl = "/tmp/nano-cls-sub-XXXXXX".*;
        const tmp_dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(tmp_dir);

        const in_path = try std.fmt.allocPrintSentinel(a, "{s}/in_tokens.bin", .{tmp_dir}, 0);
        defer _ = unlink(in_path);
        const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_stats.bin", .{tmp_dir}, 0);
        defer _ = unlink(out_path);

        const in_bytes = try encodeTokensLe(gpa, tokens);
        defer gpa.free(in_bytes);
        try io.writeFile(a, in_path, in_bytes);

        const chunk_str = try std.fmt.allocPrint(a, "{d}", .{cls_cfg.chunk_size});
        var argv_list: std.ArrayList([]const u8) = .empty;
        try argv_list.append(a, self.backend_bin);
        if (self.use_model_flag) {
            try argv_list.appendSlice(a, &.{ "--model", self.model_dir });
        } else {
            try argv_list.append(a, self.model_dir);
        }
        try argv_list.appendSlice(a, &.{
            "--cls-telemetry",
            in_path,
            out_path,
            "--chunk",
            chunk_str,
        });
        if (self.max_seq) |ms| {
            const ms_str = try std.fmt.allocPrint(a, "{d}", .{ms});
            try argv_list.appendSlice(a, &.{ "--max-seq", ms_str });
        }
        for (self.extra_args) |extra| {
            try argv_list.append(a, extra);
        }

        const t0 = try io.now();
        const res = try runSubprocess(gpa, argv_list.items);
        defer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        const wall_ms = ((try io.now()) - t0) * 1000.0;

        const max_stats_bytes = try std.math.mul(usize, L, telemetry_row_wire_bytes);
        const raw_stats = try adapter_mod.readFileAlloc(gpa, out_path, max_stats_bytes + 4096);
        defer gpa.free(raw_stats);

        const telemetry = try decodeTelemetryRowsLe(gpa, raw_stats, L);
        errdefer gpa.free(telemetry);

        const parsed = parseTelemetryStdout(a, res.stdout);
        const prefill_ms = parsed.prefill_ms orelse wall_ms;
        const prefill_tok_s = parsed.prefill_tok_s orelse (if (prefill_ms > 0.0)
            @as(f64, @floatFromInt(L)) / (prefill_ms / 1000.0)
        else
            0.0);

        return .{
            .telemetry = telemetry,
            .prefill_ms = prefill_ms,
            .prefill_tok_s = prefill_tok_s,
            .peak_metal_bytes = parsed.peak_metal_bytes orelse 0,
        };
    }

    pub fn preparePrefix(
        self: *SubprocessAdapter,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) !adapter_mod.PreparePrefixResult {
        _ = gpa;
        if (self.prefix_tokens.len > 0) {
            self.gpa.free(self.prefix_tokens);
            self.prefix_tokens = &.{};
        }
        if (prefix_tokens.len > 0) {
            self.prefix_tokens = try self.gpa.dupe(u32, prefix_tokens);
        }
        return .{
            .materialize_ms = 0.0,
            .peak_metal_bytes = 0,
            .warm_live_bytes = self.last_warm_live_bytes,
            .post_mat_metal_bytes = self.last_metal_current_bytes,
        };
    }

    pub fn generateTokens(
        self: *SubprocessAdapter,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) !adapter_mod.GenerateResult {
        if (!req.sample.greedy()) return error.SamplingUnsupportedBySubprocess;

        var call_arena = std.heap.ArenaAllocator.init(gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        var tmp_tmpl = "/tmp/nano-cls-gen-XXXXXX".*;
        const tmp_dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(tmp_dir);

        const in_path = try std.fmt.allocPrintSentinel(a, "{s}/prompt_tokens.bin", .{tmp_dir}, 0);
        defer _ = unlink(in_path);
        const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_text.txt", .{tmp_dir}, 0);
        defer _ = unlink(out_path);

        const pfx = if (req.prefix_tokens.len > 0) req.prefix_tokens else self.prefix_tokens;
        const combined = try gpa.alloc(u32, pfx.len + req.query_tokens.len);
        defer gpa.free(combined);
        if (pfx.len > 0) @memcpy(combined[0..pfx.len], pfx);
        if (req.query_tokens.len > 0) @memcpy(combined[pfx.len..], req.query_tokens);

        const in_bytes = try encodeTokensLe(gpa, combined);
        defer gpa.free(in_bytes);
        try io.writeFile(a, in_path, in_bytes);

        const max_tok_str = try std.fmt.allocPrint(a, "{d}", .{req.max_tokens});
        var argv_list: std.ArrayList([]const u8) = .empty;
        try argv_list.append(a, self.backend_bin);
        if (self.use_model_flag) {
            try argv_list.appendSlice(a, &.{ "--model", self.model_dir });
        } else {
            try argv_list.append(a, self.model_dir);
        }
        try argv_list.appendSlice(a, &.{
            "--prompt-tokens-file",
            in_path,
            "--max-tokens",
            max_tok_str,
            "--raw-output",
            out_path,
        });
        for (self.extra_args) |extra| {
            try argv_list.append(a, extra);
        }

        const t0 = try io.now();
        const res = try runSubprocess(gpa, argv_list.items);
        defer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        const wall_ms = ((try io.now()) - t0) * 1000.0;

        const gen_text = try adapter_mod.readFileAlloc(gpa, out_path, 16 * 1024 * 1024);
        errdefer gpa.free(gen_text);

        const parsed = parseGenStdout(a, res.stdout);
        if (parsed.warm_live_bytes) |v| self.last_warm_live_bytes = v;
        if (parsed.metal_current_bytes) |v| self.last_metal_current_bytes = v;
        if (parsed.phys_footprint_bytes) |v| self.last_phys_footprint_bytes = v;

        const gen_tokens: u32 = if (parsed.gen_tokens) |gt| gt else blk: {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(gpa);
            self.tok.encode(gpa, gen_text, &ids) catch break :blk 0;
            break :blk @intCast(ids.items.len);
        };

        const prefill_ms = parsed.prefill_ms orelse 0.0;
        const decode_ms = parsed.decode_ms orelse @max(0.0, wall_ms - prefill_ms);
        const decode_steps: u32 = if (gen_tokens > 1) gen_tokens - 1 else 1;
        const decode_tok_s = parsed.decode_tok_s orelse (if (gen_tokens > 0 and decode_ms > 0.0)
            @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
        else
            0.0);
        const tpot_ms = parsed.tpot_ms orelse (if (gen_tokens > 0 and decode_ms > 0.0)
            decode_ms / @as(f64, @floatFromInt(decode_steps))
        else
            0.0);
        const ttft_ms = parsed.ttft_ms orelse prefill_ms;

        return .{
            .query_prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .decode_tok_s = decode_tok_s,
            .tpot_ms = tpot_ms,
            .ttft_ms = ttft_ms,
            .gen_tokens = gen_tokens,
            .gen_text = gen_text,
            .first_logits = null,
        };
    }

    pub fn memoryStats(self: *const SubprocessAdapter) adapter_mod.MemoryStats {
        const phys = if (self.last_phys_footprint_bytes > 0)
            self.last_phys_footprint_bytes
        else
            metal.physFootprintBytes();
        return .{
            .warm_live_bytes = self.last_warm_live_bytes,
            .metal_idle_bytes = 0,
            .metal_current_bytes = self.last_metal_current_bytes,
            .metal_recommended_max_bytes = 0,
            .phys_footprint_bytes = phys,
        };
    }

    // ---- ClsAdapter VTable thunks ----

    fn vtInfo(ptr: *anyopaque) adapter_mod.ModelInfo {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn vtTokenizer(ptr: *anyopaque) *const tokenizer_mod.Tokenizer {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return &self.tok;
    }

    fn vtWarmup(_: *anyopaque) anyerror!void {}

    fn vtRunTelemetry(
        ptr: *anyopaque,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) anyerror!adapter_mod.TelemetryPassResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.runTelemetryPass(gpa, cls_cfg, tokens, spans, source_bytes);
    }

    fn vtPreparePrefix(
        ptr: *anyopaque,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) anyerror!adapter_mod.PreparePrefixResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.preparePrefix(gpa, prefix_tokens);
    }

    fn vtRollback(_: *anyopaque) anyerror!f64 {
        return 0.0;
    }

    fn vtGenerate(
        ptr: *anyopaque,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) anyerror!adapter_mod.GenerateResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.generateTokens(gpa, req);
    }

    fn vtMemoryStats(ptr: *anyopaque) adapter_mod.MemoryStats {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.memoryStats();
    }

    fn vtDeinit(ptr: *anyopaque) void {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        self.destroy();
    }

    const vtable: adapter_mod.ClsAdapter.VTable = .{
        .info = vtInfo,
        .tokenizer = vtTokenizer,
        .warmup = vtWarmup,
        .runTelemetry = vtRunTelemetry,
        .preparePrefix = vtPreparePrefix,
        .rollback = vtRollback,
        .generate = vtGenerate,
        .memoryStats = vtMemoryStats,
        .deinit = vtDeinit,
    };
};

// ---------------------------------------------------------------------------
// Unit Tests (Binary Wire Format, Stdout Parsing & Mock Subprocess Round-Trip)
// ---------------------------------------------------------------------------

test "LE u32 token and 24-byte TelemetryRow wire round-trip and validation" {
    const gpa = std.testing.allocator;

    const toks = [_]u32{ 0, 1, 42, 65535, 151935 };
    const tok_bytes = try encodeTokensLe(gpa, &toks);
    defer gpa.free(tok_bytes);
    try std.testing.expectEqual(@as(usize, toks.len * 4), tok_bytes.len);

    const decoded_toks = try decodeTokensLe(gpa, tok_bytes);
    defer gpa.free(decoded_toks);
    try std.testing.expectEqualSlices(u32, &toks, decoded_toks);
    try std.testing.expectError(error.InvalidTokensLength, decodeTokensLe(gpa, tok_bytes[0..3]));

    const rows = [_]router_mod.TelemetryRow{
        .{ .nll_bits = 0.0, .entropy_bits = 2.5, .p1 = 0.6, .p2 = 0.2, .p3 = 0.1, .p4 = 0.05 },
        .{ .nll_bits = 9.25, .entropy_bits = 6.75, .p1 = 0.25, .p2 = 0.20, .p3 = 0.15, .p4 = 0.10 },
    };
    const wire = try encodeTelemetryRowsLe(gpa, &rows);
    defer gpa.free(wire);
    try std.testing.expectEqual(@as(usize, 48), wire.len);

    const parsed_rows = try decodeTelemetryRowsLe(gpa, wire, rows.len);
    defer gpa.free(parsed_rows);
    for (rows, parsed_rows) |a, b| {
        try std.testing.expectEqual(a.nll_bits, b.nll_bits);
        try std.testing.expectEqual(a.entropy_bits, b.entropy_bits);
        try std.testing.expectEqual(a.p1, b.p1);
        try std.testing.expectEqual(a.p2, b.p2);
        try std.testing.expectEqual(a.p3, b.p3);
        try std.testing.expectEqual(a.p4, b.p4);
    }

    // Wrong length fails loud.
    try std.testing.expectError(error.InvalidTelemetryLength, decodeTelemetryRowsLe(gpa, wire, 3));
    try std.testing.expectError(error.InvalidTelemetryLength, decodeTelemetryRowsLe(gpa, wire[0..44], 2));

    // Non-finite telemetry fails loud.
    var bad_wire = try gpa.dupe(u8, wire);
    defer gpa.free(bad_wire);
    std.mem.writeInt(u32, bad_wire[0..4], @bitCast(std.math.nan(f32)), .little);
    try std.testing.expectError(error.NonFiniteTelemetry, decodeTelemetryRowsLe(gpa, bad_wire, 2));
}

test "Subprocess stdout parsers handle CLS_TELEMETRY_OK, CLS_GEN_OK, and JSON lines" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t1 = parseTelemetryStdout(a, "loading weights...\nCLS_TELEMETRY_OK prefill_ms=42.5 tok_s=1200.0 peak_metal_bytes=12345678\n");
    try std.testing.expectApproxEqAbs(@as(f64, 42.5), t1.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1200.0), t1.prefill_tok_s.?, 1e-6);
    try std.testing.expectEqual(@as(u64, 12345678), t1.peak_metal_bytes.?);

    const g1 = parseGenStdout(a, "CLS_GEN_OK prefill_ms=11.2 decode_ms=125.0 gen_tokens=20 decode_tok_s=160.0 warm_live_bytes=999999\n");
    try std.testing.expectApproxEqAbs(@as(f64, 11.2), g1.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 125.0), g1.decode_ms.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 20), g1.gen_tokens.?);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), g1.decode_tok_s.?, 1e-6);
    try std.testing.expectEqual(@as(u64, 999999), g1.warm_live_bytes.?);

    const g2 = parseGenStdout(a, "{\"prefill_ms\": 8.5, \"decode_ms\": 50.0, \"gen_tokens\": 10, \"decode_tok_s\": 200.0}\n");
    try std.testing.expectApproxEqAbs(@as(f64, 8.5), g2.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), g2.decode_ms.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 10), g2.gen_tokens.?);
    try std.testing.expectApproxEqAbs(@as(f64, 200.0), g2.decode_tok_s.?, 1e-6);

    // Non-finite stdout floats (nan / inf) are rejected cleanly.
    const t_nan = parseTelemetryStdout(a, "CLS_TELEMETRY_OK prefill_ms=nan tok_s=inf\n");
    try std.testing.expect(t_nan.prefill_ms == null);
    try std.testing.expect(t_nan.prefill_tok_s == null);
    const g_nan = parseGenStdout(a, "CLS_GEN_OK prefill_ms=inf decode_ms=-inf decode_tok_s=nan tpot_ms=nan ttft_ms=inf\n");
    try std.testing.expect(g_nan.prefill_ms == null);
    try std.testing.expect(g_nan.decode_ms == null);
    try std.testing.expect(g_nan.decode_tok_s == null);
    try std.testing.expect(g_nan.tpot_ms == null);
    try std.testing.expect(g_nan.ttft_ms == null);
}

test "SubprocessAdapter round-trips telemetry and generation against a mock binary" {
    if (comptime builtin.os.tag == .ios) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp_tmpl = "/tmp/nano-cls-mock-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);

    const cfg_path = try std.fmt.allocPrintSentinel(a, "{s}/config.json", .{dir}, 0);
    defer _ = unlink(cfg_path);
    try io.writeFile(a, cfg_path, "{\"model_type\":\"mock_external\",\"vocab_size\":16,\"max_position_embeddings\":4096}");

    const tok_path = try std.fmt.allocPrintSentinel(a, "{s}/tokenizer.json", .{dir}, 0);
    defer _ = unlink(tok_path);
    const mini_tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [{"id": 0, "content": "<bos>", "special": true}],
        \\  "normalizer": null,
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
        \\      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        \\    ]
        \\  },
        \\  "post_processor": null,
        \\  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"<bos>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "O": 5, "K": 6},
        \\    "merges": []
        \\  }
        \\}
    ;
    try io.writeFile(a, tok_path, mini_tok_json);

    const mock_bin = try std.fmt.allocPrintSentinel(a, "{s}/mock_backend.py", .{dir}, 0);
    defer _ = unlink(mock_bin);
    const mock_script =
        \\#!/usr/bin/env python3
        \\import struct, sys
        \\args = sys.argv[2:]
        \\if "--cls-telemetry" in args:
        \\    if "--custom-flag" not in args:
        \\        sys.exit(3)
        \\    idx = args.index("--cls-telemetry")
        \\    in_p, out_p = args[idx + 1], args[idx + 2]
        \\    raw = open(in_p, "rb").read()
        \\    n = len(raw) // 4
        \\    toks = struct.unpack(f"<{n}I", raw)
        \\    out = bytearray()
        \\    for i, t in enumerate(toks):
        \\        out += struct.pack("<6f", float(i) + 0.5, 2.0, 0.5, 0.25, 0.15, 0.10)
        \\    open(out_p, "wb").write(out)
        \\    print(f"CLS_TELEMETRY_OK prefill_ms=12.5 tok_s=800.0 peak_metal_bytes=4096")
        \\elif "--prompt-tokens-file" in args:
        \\    in_p = args[args.index("--prompt-tokens-file") + 1]
        \\    out_p = args[args.index("--raw-output") + 1]
        \\    raw = open(in_p, "rb").read()
        \\    n = len(raw) // 4
        \\    toks = list(struct.unpack(f"<{n}I", raw))
        \\    extra = "EXTRA" if "--custom-flag" in args else "NOEXTRA"
        \\    open(out_p, "w").write(f"OK:{len(toks)}:{extra}")
        \\    print("CLS_GEN_OK prefill_ms=3.5 decode_ms=10.0 gen_tokens=4 decode_tok_s=400.0")
        \\else:
        \\    sys.exit(2)
        \\
    ;
    try io.writeFile(a, mock_bin, mock_script);
    try std.testing.expectEqual(@as(c_int, 0), chmod(mock_bin, 0o755));

    const extra = [_][]const u8{"--custom-flag"};
    const sub = try SubprocessAdapter.create(gpa, .{
        .backend_kind = .subprocess,
        .backend_bin = mock_bin,
        .model_dir = dir,
        .extra_args = &extra,
    }, null);
    const adp = sub.adapter();
    defer adp.deinit();

    try std.testing.expectEqualStrings("mock_external", adp.info().model_type);
    try std.testing.expectEqual(@as(u32, 16), adp.info().vocab_size);

    const toks = [_]u32{ 1, 2, 3, 4 };
    const spans = [_]tokenizer_mod.ByteSpan{
        .{ .start = 0, .end = 1 },
        .{ .start = 1, .end = 2 },
        .{ .start = 2, .end = 3 },
        .{ .start = 3, .end = 4 },
    };
    var tel = try adp.runTelemetry(gpa, .{}, &toks, &spans, "abcd");
    defer tel.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), tel.telemetry.len);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), tel.telemetry[2].nll_bits, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), tel.prefill_ms, 1e-6);

    _ = try adp.preparePrefix(gpa, &.{ 1, 2 });
    var gen = try adp.generate(gpa, .{
        .query_tokens = &.{ 3, 4 },
        .max_tokens = 8,
    });
    defer gen.deinit(gpa);
    try std.testing.expectEqualStrings("OK:4:EXTRA", gen.gen_text);
    try std.testing.expectEqual(@as(u32, 4), gen.gen_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 400.0), gen.decode_tok_s, 1e-6);

    // Non-greedy sampling fails loud instead of silently running greedy.
    try std.testing.expectError(
        error.SamplingUnsupportedBySubprocess,
        adp.generate(gpa, .{
            .query_tokens = &.{ 3, 4 },
            .max_tokens = 8,
            .sample = .{ .temperature = 0.7 },
        }),
    );
}
