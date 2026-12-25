//! Pluggable Model Adapter Interface (`ClsAdapter`) for CLS O(1) Constant-Memory KV-Cache.
//!
//! Decouples ALL Stage-1 (3-regime ambient noise gate + 3-channel salience),
//! Stage-3 (bounded O(1) Hippocampus), Stage-4 (whole-symbol Bloom SPILL boundary),
//! `NANOCLS1` cartridge serialization, and O(|diff|) CoW diff updates from any
//! specific inference engine (`src/mega/` megakernel, Glimmer, NemoChonk, or any
//! external `--backend-cmd` subprocess backend).
const std = @import("std");
const config = @import("config.zig");
const router_mod = @import("router.zig");
const hippocampus_mod = @import("hippocampus.zig");
const cartridge = @import("cartridge.zig");
const diff_mod = @import("diff.zig");
const io = @import("../io.zig");
const sample_mod = @import("../sample.zig");
const tokenizer_mod = @import("../tokenizer.zig");

const Allocator = std.mem.Allocator;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn read(c_int, [*]u8, usize) isize;
extern "c" fn close(c_int) c_int;

pub const BackendKind = enum {
    mega,
    glimmer,
    nemochonk,
    subprocess,

    pub fn parse(s: []const u8) ?BackendKind {
        if (std.mem.eql(u8, s, "mega")) return .mega;
        if (std.mem.eql(u8, s, "glimmer")) return .glimmer;
        if (std.mem.eql(u8, s, "nemochonk")) return .nemochonk;
        if (std.mem.eql(u8, s, "cmd") or std.mem.eql(u8, s, "subprocess")) return .subprocess;
        return null;
    }

    pub fn name(self: BackendKind) []const u8 {
        return switch (self) {
            .mega => "mega",
            .glimmer => "glimmer",
            .nemochonk => "nemochonk",
            .subprocess => "subprocess",
        };
    }
};

pub const ModelInfo = struct {
    model_type: []const u8,
    backend: BackendKind,
    vocab_size: u32,
    max_context: u32,
    model_cfg_hash: u64,
    supports_zero_clone_rollback: bool = false,
    supports_logits_dump: bool = false,
    dflash_enabled: bool = false,
};

pub const MemoryStats = struct {
    warm_live_bytes: u64 = 0,
    metal_idle_bytes: u64 = 0,
    metal_current_bytes: u64 = 0,
    metal_recommended_max_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
};

pub const TelemetryPassResult = struct {
    telemetry: []router_mod.TelemetryRow,
    prefill_ms: f64,
    prefill_tok_s: f64,
    peak_metal_bytes: u64,

    pub fn deinit(self: *TelemetryPassResult, gpa: Allocator) void {
        if (self.telemetry.len > 0) gpa.free(self.telemetry);
        self.telemetry = &.{};
    }
};

pub const PreparePrefixResult = struct {
    materialize_ms: f64 = 0.0,
    peak_metal_bytes: u64 = 0,
    warm_live_bytes: u64 = 0,
    post_mat_metal_bytes: u64 = 0,
};

pub const GenerateRequest = struct {
    /// Prefix tokens (packed Hippocampus / full context / sink-recent).
    /// Stateful engines (`MegaAdapter`) materialize once via `preparePrefix` and roll back
    /// across queries; stateless subprocess engines pass `prefix_tokens ++ query_tokens`.
    prefix_tokens: []const u32 = &.{},
    query_tokens: []const u32,
    max_tokens: u32 = 32,
    capture_first_logits: bool = false,
    /// Full host sampling configuration (greedy when `sample.greedy()`; supports temperature,
    /// top_k, top_p, min_p, repetition/presence/frequency penalties, DRY, and loop breaker).
    sample: sample_mod.Params = .{},
};

pub const GenerateResult = struct {
    query_prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_tok_s: f64 = 0.0,
    tpot_ms: f64 = 0.0,
    ttft_ms: f64 = 0.0,
    gen_tokens: u32 = 0,
    gen_text: []u8 = &.{},
    first_logits: ?[]f32 = null,

    pub fn deinit(self: *GenerateResult, gpa: Allocator) void {
        if (self.gen_text.len > 0) gpa.free(self.gen_text);
        if (self.first_logits) |fl| gpa.free(fl);
        self.gen_text = &.{};
        self.first_logits = null;
    }
};

pub const ClsAdapter = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        info: *const fn (ptr: *anyopaque) ModelInfo,
        tokenizer: *const fn (ptr: *anyopaque) *const tokenizer_mod.Tokenizer,
        warmup: *const fn (ptr: *anyopaque) anyerror!void,
        runTelemetry: *const fn (
            ptr: *anyopaque,
            gpa: Allocator,
            cfg: config.Config,
            tokens: []const u32,
            spans: []const tokenizer_mod.ByteSpan,
            source_bytes: []const u8,
        ) anyerror!TelemetryPassResult,
        preparePrefix: *const fn (
            ptr: *anyopaque,
            gpa: Allocator,
            prefix_tokens: []const u32,
        ) anyerror!PreparePrefixResult,
        rollback: *const fn (ptr: *anyopaque) anyerror!f64,
        generate: *const fn (
            ptr: *anyopaque,
            gpa: Allocator,
            req: GenerateRequest,
        ) anyerror!GenerateResult,
        memoryStats: *const fn (ptr: *anyopaque) MemoryStats,
        deinit: *const fn (ptr: *anyopaque) void,
    };

    pub fn info(self: ClsAdapter) ModelInfo {
        return self.vtable.info(self.ptr);
    }

    pub fn tokenizer(self: ClsAdapter) *const tokenizer_mod.Tokenizer {
        return self.vtable.tokenizer(self.ptr);
    }

    pub fn warmup(self: ClsAdapter) !void {
        return self.vtable.warmup(self.ptr);
    }

    pub fn runTelemetry(
        self: ClsAdapter,
        gpa: Allocator,
        cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) !TelemetryPassResult {
        return self.vtable.runTelemetry(self.ptr, gpa, cfg, tokens, spans, source_bytes);
    }

    pub fn preparePrefix(self: ClsAdapter, gpa: Allocator, prefix_tokens: []const u32) !PreparePrefixResult {
        return self.vtable.preparePrefix(self.ptr, gpa, prefix_tokens);
    }

    pub fn rollback(self: ClsAdapter) !f64 {
        return self.vtable.rollback(self.ptr);
    }

    pub fn generate(self: ClsAdapter, gpa: Allocator, req: GenerateRequest) !GenerateResult {
        return self.vtable.generate(self.ptr, gpa, req);
    }

    pub fn memoryStats(self: ClsAdapter) MemoryStats {
        return self.vtable.memoryStats(self.ptr);
    }

    pub fn deinit(self: ClsAdapter) void {
        self.vtable.deinit(self.ptr);
    }
};

// ---------------------------------------------------------------------------
// Engine-Agnostic Stage-1/3/4 CLS Orchestration Helpers
// ---------------------------------------------------------------------------

pub fn deriveRepoSalt(repo_id: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("NANOCLS1:REPO_SALT:v1:");
    h.update(repo_id);
    return h.finalResult();
}

pub const IngestContextResult = struct {
    reg: cartridge.ClsRegister,
    context_tokens: u32,
    prefill_ms: f64,
    prefill_tok_s: f64,
    metal_prefill_peak_bytes: u64,
};

/// Run engine-agnostic Stage 1 (telemetry + 3-regime noise gate + salience),
/// Stage 3 (bounded O(1) Hippocampus pack), and Stage 4 (SPILL Bloom boundary)
/// over any `ClsAdapter`, returning a signed `ClsRegister` with an empty
/// `PackedNeocortexBlob` (wire-compatible with `NANOCLS1`).
pub fn ingestContext(
    gpa: Allocator,
    adapter: ClsAdapter,
    cls_cfg: config.Config,
    context_bytes: []const u8,
    repo_id: []const u8,
    hmac_key: [32]u8,
    add_bos: bool,
    generation: u32,
) !IngestContextResult {
    const minfo = adapter.info();
    const tok = adapter.tokenizer();

    const enc = try tok.encodeWithSpans(gpa, context_bytes, add_bos);
    defer {
        gpa.free(enc.tokens);
        gpa.free(enc.spans);
    }
    const L = enc.tokens.len;

    var tel = try adapter.runTelemetry(gpa, cls_cfg, enc.tokens, enc.spans, context_bytes);
    defer tel.deinit(gpa);

    var stage1 = try router_mod.runStage1(gpa, cls_cfg, enc.tokens, tel.telemetry, enc.spans, context_bytes, minfo.vocab_size);
    defer stage1.deinit(gpa);

    var hippo = try hippocampus_mod.pack(gpa, cls_cfg, enc.tokens, &stage1, generation);
    errdefer hippo.deinit(gpa);

    const repo_owned = try gpa.dupe(u8, repo_id);
    errdefer gpa.free(repo_owned);

    var reg: cartridge.ClsRegister = .{
        .cfg = cls_cfg,
        .model_cfg_hash = minfo.model_cfg_hash,
        .vocab_size = minfo.vocab_size,
        .generation = generation,
        .diff_updates_applied = 0,
        .repo_id = repo_owned,
        .repo_hmac_salt = deriveRepoSalt(repo_id),
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = .{},
        .hippocampus = hippo,
    };
    reg.sign(hmac_key);

    return .{
        .reg = reg,
        .context_tokens = @intCast(L),
        .prefill_ms = tel.prefill_ms,
        .prefill_tok_s = tel.prefill_tok_s,
        .metal_prefill_peak_bytes = tel.peak_metal_bytes,
    };
}

pub const ApplyDiffResult = struct {
    reg: cartridge.ClsRegister,
    diff_tokens: u32,
    diff_ms: f64,
    metal_peak: u64,
};

/// Run engine-agnostic O(|diff|) Stage-1 telemetry + CoW diff merge over any `ClsAdapter`.
pub fn applyDiffBytes(
    gpa: Allocator,
    adapter: ClsAdapter,
    base: *const cartridge.ClsRegister,
    diff_bytes: []const u8,
    hmac_key: [32]u8,
) !ApplyDiffResult {
    const t0 = try io.now();
    const minfo = adapter.info();
    const tok = adapter.tokenizer();

    const enc = try tok.encodeWithSpans(gpa, diff_bytes, false);
    defer {
        gpa.free(enc.tokens);
        gpa.free(enc.spans);
    }

    var tel = try adapter.runTelemetry(gpa, base.cfg, enc.tokens, enc.spans, diff_bytes);
    defer tel.deinit(gpa);

    var diff_stage1 = try router_mod.runStage1(gpa, base.cfg, enc.tokens, tel.telemetry, enc.spans, diff_bytes, minfo.vocab_size);
    defer diff_stage1.deinit(gpa);

    const updated = try diff_mod.applyDiff(gpa, base, enc.tokens, &diff_stage1, hmac_key);
    const diff_ms = ((try io.now()) - t0) * 1000.0;

    return .{
        .reg = updated,
        .diff_tokens = @intCast(enc.tokens.len),
        .diff_ms = diff_ms,
        .metal_peak = tel.peak_metal_bytes,
    };
}

// ---------------------------------------------------------------------------
// Portable File & Tokenizer Helpers (CPU-safe, zero Metal dependency)
// ---------------------------------------------------------------------------

pub fn fileExists(a: Allocator, path: []const u8) bool {
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const fd = open(z, 0);
    if (fd < 0) return false;
    _ = close(fd);
    return true;
}

pub fn readFileAlloc(gpa: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(path_z);

    const fd = open(path_z, 0);
    if (fd < 0) return error.CannotOpenFile;
    defer _ = close(fd);

    var raw: std.ArrayList(u8) = .empty;
    errdefer raw.deinit(gpa);

    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = read(fd, &chunk, chunk.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const count: usize = @intCast(n);
        if (raw.items.len + count > max_bytes) return error.FileTooLarge;
        try raw.appendSlice(gpa, chunk[0..count]);
    }
    return raw.toOwnedSlice(gpa);
}

pub fn loadTokenizerFromDir(gpa: Allocator, a: Allocator, dir: []const u8) !tokenizer_mod.Tokenizer {
    const primary = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    const compat = try std.fs.path.join(a, &.{ dir, "tokenizer-compat", "tokenizer.json" });
    const path = if (fileExists(a, primary)) primary else if (fileExists(a, compat)) compat else return error.MissingTokenizer;

    const bytes = try readFileAlloc(gpa, path, 256 * 1024 * 1024);
    defer gpa.free(bytes);

    var diag: tokenizer_mod.Diagnostic = .{};
    return tokenizer_mod.Tokenizer.init(gpa, bytes, &diag) catch |err| switch (err) {
        error.UnsupportedTokenizer => {
            std.debug.print("nano cls: tokenizer error in {s}: {s}\n", .{ path, diag.message() });
            return err;
        },
        else => return err,
    };
}

test "BackendKind parses all canonical names and aliases" {
    try std.testing.expectEqual(BackendKind.mega, BackendKind.parse("mega").?);
    try std.testing.expectEqual(BackendKind.glimmer, BackendKind.parse("glimmer").?);
    try std.testing.expectEqual(BackendKind.nemochonk, BackendKind.parse("nemochonk").?);
    try std.testing.expectEqual(BackendKind.subprocess, BackendKind.parse("cmd").?);
    try std.testing.expectEqual(BackendKind.subprocess, BackendKind.parse("subprocess").?);
    try std.testing.expect(BackendKind.parse("unknown") == null);
}
