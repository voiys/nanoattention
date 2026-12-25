//! Bounded LRU Hybrid CLS Serving Router (`HybridServingRouter`).
//!
//! Manages resident cold `ClsRegister` sessions (`O(1)` bytes each, zero LoRA),
//! a single active warm `ClsSessionCheckpoint` on the live `Engine`, `< 1 µs`
//! pre-decode SPILL gating, fail-closed cross-tenant `repo_id` MAC verification,
//! O(1) zero-clone Hippocampus rollback, `NANOCLS1` save/load, O(|diff|) CoW
//! updates, and explicit escalation routing to native `O(L)` KV.
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router_mod = @import("router.zig");
const hippocampus_mod = @import("hippocampus.zig");
const cartridge = @import("cartridge.zig");
const diff_mod = @import("diff.zig");
const session_mod = @import("session.zig");
const adapter_mod = @import("adapter.zig");
const exec = @import("../exec.zig");
const io = @import("../io.zig");
const kv_cartridge = @import("../kv_cartridge.zig");
const tokenizer_mod = @import("../tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const EscalationPolicy = enum {
    /// Strict production fail-closed: escalate to O(L) KV on SPILL hit, or return
    /// `error.EscalationRequiresRawContext` if no raw context is available.
    strict_fail_closed,
    /// Evaluation / benchmark mode: still materializes CLS and executes raw CLS
    /// generation while faithfully reporting `escalated = spill.should_escalate_to_ol`.
    cls_raw_with_spill_flag,
};
pub const EscalatePolicy = EscalationPolicy;

pub const RouteTarget = enum {
    cls_warm,
    escalate_ol,
};

pub const ActivateResult = struct {
    materialized: bool,
    materialize_ms: f64,
    rollback_us: f64,
    hippo_pos: u32,
};

pub const RouteDecision = struct {
    route: RouteTarget,
    spill: plan.SpillDecision,
    escalated: bool,
    spill_eval_us: f64,
    materialized: bool,
    materialize_ms: f64,
    rollback_us: f64,
};

pub const IngestSummary = struct {
    context_tokens: u32,
    hippo_tokens: u32,
    spans_retained: u32,
    spans_evicted: u32,
    noise_shed_ratio: f32,
    cold_bytes: u64,
    bloom_popcount: u32,
    prefill_ms: f64,
};

pub const DiffSummary = struct {
    diff_tokens: u32,
    hippo_tokens: u32,
    spans_retained: u32,
    spans_evicted: u32,
    cold_bytes: u64,
    bloom_popcount: u32,
    diff_ms: f64,
    generation: u32,
};

pub const SessionEntry = struct {
    session_key: []u8,
    register: cartridge.ClsRegister,
    last_used_tick: u64,

    pub fn deinit(self: *SessionEntry, gpa: Allocator) void {
        if (self.session_key.len > 0) gpa.free(self.session_key);
        self.register.deinit(gpa);
    }
};

fn engineModelHash(engine: *const exec.Engine) u64 {
    var h = std.hash.Wyhash.init(0xC150_4A54);
    h.update(engine.program.meta.model_type);
    var buf: [20]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], engine.program.meta.vocab, .little);
    std.mem.writeInt(u32, buf[4..8], engine.program.meta.max_context, .little);
    std.mem.writeInt(u32, buf[8..12], @intCast(engine.program.states.len), .little);
    std.mem.writeInt(u32, buf[12..16], @intCast(engine.program.ops.len), .little);
    std.mem.writeInt(u32, buf[16..20], @intCast(engine.program.weights.len), .little);
    h.update(&buf);
    return h.final();
}

/// Run bounded O(1)-memory Stage-1 telemetry directly on `engine` (with noise-chunk skipping).
fn runEngineStage1Telemetry(
    gpa: Allocator,
    engine: *exec.Engine,
    cls_cfg: config.Config,
    tokens: []const u32,
    spans: []const tokenizer_mod.ByteSpan,
    source_bytes: []const u8,
) ![]router_mod.TelemetryRow {
    const L = tokens.len;
    const vocab = engine.program.meta.vocab;

    const telemetry = try gpa.alloc(router_mod.TelemetryRow, L);
    errdefer gpa.free(telemetry);
    @memset(telemetry, .{
        .nll_bits = 0.0,
        .entropy_bits = 0.0,
        .p1 = 0.0,
        .p2 = 0.0,
        .p3 = 0.0,
        .p4 = 0.0,
    });
    if (L == 0) return telemetry;

    const noise_chunks = try router_mod.precheckNoiseChunks(gpa, cls_cfg, spans, source_bytes);
    defer gpa.free(noise_chunks);

    const cs: usize = @max(@as(usize, 1), @as(usize, cls_cfg.chunk_size));
    const step_cap: usize = @max(@as(usize, 1), @min(@as(usize, engine.context), @min(@as(usize, engine.batch), cs)));

    const next_targets = try gpa.alloc(u32, step_cap);
    defer gpa.free(next_targets);
    const chunk_stats = try gpa.alloc(router_mod.TelemetryRow, step_cap);
    defer gpa.free(chunk_stats);

    const max_ent_bits: f32 = @floatCast(@log2(@as(f64, @floatFromInt(@max(vocab, 2)))));

    try engine.d2Settle();
    engine.reset();

    var last_clean_start: usize = 0;
    var just_skipped_noise = false;
    var pos: usize = 0;
    while (pos < L) {
        const ci = pos / cs;
        if (ci < noise_chunks.len and noise_chunks[ci]) {
            const end = @min(L, (ci + 1) * cs);
            var t = @max(@as(usize, 1), pos);
            while (t < end) : (t += 1) {
                const sp = spans[t];
                const b0 = @min(@as(usize, sp.start), source_bytes.len);
                const b1 = @min(@max(@as(usize, sp.end), b0), source_bytes.len);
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
            var pfx_tgt = [1]u32{tokens[pos]};
            var pfx_stat: [1]router_mod.TelemetryRow = undefined;
            _ = try engine.forwardClsTelemetry(tokens[pos - 1 ..][0..1], &pfx_tgt, null, &pfx_stat);
            telemetry[pos] = pfx_stat[0];
            just_skipped_noise = false;
        }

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
                try engine.forward(tokens[pos - overlap + ov_off ..][0..ov_n], @intCast(ov_n));
                ov_off += ov_n;
            }
        }

        for (0..n) |r| {
            next_targets[r] = if (pos + r + 1 < L) tokens[pos + r + 1] else 0xFFFFFFFF;
        }

        _ = try engine.forwardClsTelemetry(tokens[pos..][0..n], next_targets[0..n], null, chunk_stats[0..n]);
        for (0..n) |r| {
            if (pos + r + 1 < L) telemetry[pos + r + 1] = chunk_stats[r];
        }
        pos += n;
    }

    engine.releaseClsTempBuffers();
    return telemetry;
}

pub const HybridServingRouter = struct {
    gpa: Allocator,
    hmac_key: [32]u8,
    max_resident_sessions: usize,
    cfg: config.Config = .{},
    model_cfg_hash: u64 = 0,
    sessions: std.StringHashMap(SessionEntry),
    tick: u64 = 0,
    active_key: ?[]u8 = null,
    active_ckpt: ?session_mod.ClsSessionCheckpoint = null,
    total_materializations: u64 = 0,
    total_rollbacks: u64 = 0,
    total_escalations: u64 = 0,
    total_evictions: u64 = 0,

    pub fn init(gpa: Allocator, hmac_key: [32]u8, max_resident_sessions: usize) HybridServingRouter {
        return .{
            .gpa = gpa,
            .hmac_key = hmac_key,
            .max_resident_sessions = @max(@as(usize, 1), max_resident_sessions),
            .sessions = std.StringHashMap(SessionEntry).init(gpa),
        };
    }

    pub fn deinit(self: *HybridServingRouter, engine: ?*exec.Engine) void {
        self.clearActive(engine);
        var it = self.sessions.valueIterator();
        while (it.next()) |entry| {
            entry.deinit(self.gpa);
        }
        self.sessions.deinit();
    }

    pub fn clearActive(self: *HybridServingRouter, engine: ?*exec.Engine) void {
        if (engine) |eng| {
            eng.d2Settle() catch {};
        }
        if (self.active_ckpt) |*ckpt| {
            ckpt.deinit();
            self.active_ckpt = null;
        }
        if (self.active_key) |k| {
            self.gpa.free(k);
            self.active_key = null;
        }
    }

    pub fn activeCheckpointBytes(self: *const HybridServingRouter) u64 {
        return if (self.active_ckpt) |ckpt| ckpt.saved_bytes else 0;
    }

    pub fn residentCount(self: *const HybridServingRouter) usize {
        return self.sessions.count();
    }

    /// Total cold-register bytes across all resident sessions.
    pub fn totalColdBytes(self: *const HybridServingRouter) u64 {
        var total: u64 = 0;
        var it = self.sessions.valueIterator();
        while (it.next()) |entry| {
            total += entry.register.coldBytes();
        }
        return total;
    }

    /// Authenticate and admit `reg` (taking ownership under `self.gpa` on success) under `session_key`.
    /// Evicts the least-recently-used cold entry if resident count reaches `max_resident_sessions`.
    pub fn putSession(
        self: *HybridServingRouter,
        session_key: []const u8,
        reg: cartridge.ClsRegister,
        engine: ?*exec.Engine,
    ) !void {
        // Fail-closed cryptographic verification before admitting into the router.
        try reg.verify(self.hmac_key, null, null);

        // If replacing an existing key, clean up old entry and invalidate active state if matched.
        if (self.sessions.fetchRemove(session_key)) |old_kv| {
            if (self.active_key) |ak| {
                if (std.mem.eql(u8, ak, session_key)) self.clearActive(engine);
            }
            var old_entry = old_kv.value;
            old_entry.deinit(self.gpa);
        }

        // Enforce bounded LRU capacity.
        while (self.sessions.count() >= self.max_resident_sessions) {
            self.evictOneLru(engine);
        }

        const key_copy = try self.gpa.dupe(u8, session_key);
        errdefer self.gpa.free(key_copy);

        self.tick += 1;
        try self.sessions.put(key_copy, .{
            .session_key = key_copy,
            .register = reg,
            .last_used_tick = self.tick,
        });
    }

    fn evictOneLru(self: *HybridServingRouter, engine: ?*exec.Engine) void {
        var victim_key: ?[]const u8 = null;
        var victim_tick: u64 = std.math.maxInt(u64);

        var it = self.sessions.valueIterator();
        while (it.next()) |entry| {
            const is_active = if (self.active_key) |ak| std.mem.eql(u8, ak, entry.session_key) else false;
            if (is_active and self.sessions.count() > 1) continue;
            if (entry.last_used_tick < victim_tick) {
                victim_tick = entry.last_used_tick;
                victim_key = entry.session_key;
            }
        }
        if (victim_key == null) {
            var it2 = self.sessions.valueIterator();
            if (it2.next()) |entry| victim_key = entry.session_key;
        }
        if (victim_key) |vk| {
            if (self.active_key) |ak| {
                if (std.mem.eql(u8, ak, vk)) self.clearActive(engine);
            }
            if (self.sessions.fetchRemove(vk)) |kv| {
                var e = kv.value;
                e.deinit(self.gpa);
                self.total_evictions += 1;
            }
        }
    }

    pub fn getSession(self: *HybridServingRouter, session_key: []const u8) ?*const cartridge.ClsRegister {
        const ptr = self.sessions.getPtr(session_key) orelse return null;
        self.tick += 1;
        ptr.last_used_tick = self.tick;
        return &ptr.register;
    }

    /// Stage-1/3/4 ingest of `context_bytes` on `engine` + store signed O(1) cold
    /// `ClsRegister` under `session_id` / `repo_id`.
    pub fn ingestAndStore(
        self: *HybridServingRouter,
        gpa: Allocator,
        engine: *exec.Engine,
        tok: *const tokenizer_mod.Tokenizer,
        session_id: []const u8,
        repo_id: []const u8,
        context_bytes: []const u8,
    ) !IngestSummary {
        try self.cfg.validate();
        // Stage-1 telemetry resets `engine`, so invalidate any active `.sequence` checkpoint first!
        self.clearActive(engine);

        const t0 = try io.now();
        const vocab = engine.program.meta.vocab;

        const enc = try tok.encodeWithSpans(gpa, context_bytes, true);
        defer {
            gpa.free(enc.tokens);
            gpa.free(enc.spans);
        }

        const telemetry = try runEngineStage1Telemetry(gpa, engine, self.cfg, enc.tokens, enc.spans, context_bytes);
        defer gpa.free(telemetry);

        var stage1 = try router_mod.runStage1(gpa, self.cfg, enc.tokens, telemetry, enc.spans, context_bytes, vocab);
        defer stage1.deinit(gpa);

        // Allocate persistent ClsRegister fields with `self.gpa` so `HybridServingRouter.deinit` frees cleanly.
        var hippo = try hippocampus_mod.pack(self.gpa, self.cfg, enc.tokens, &stage1, 1);
        errdefer hippo.deinit(self.gpa);

        const repo_owned = try self.gpa.dupe(u8, repo_id);
        errdefer self.gpa.free(repo_owned);

        var reg: cartridge.ClsRegister = .{
            .cfg = self.cfg,
            .model_cfg_hash = if (self.model_cfg_hash != 0) self.model_cfg_hash else engineModelHash(engine),
            .vocab_size = vocab,
            .generation = 1,
            .diff_updates_applied = 0,
            .repo_id = repo_owned,
            .repo_hmac_salt = adapter_mod.deriveRepoSalt(repo_id),
            .repo_id_mac = @splat(0),
            .cartridge_hmac = @splat(0),
            .neocortex = .{},
            .hippocampus = hippo,
        };
        reg.sign(self.hmac_key);

        const prefill_ms = ((try io.now()) - t0) * 1000.0;
        const summary: IngestSummary = .{
            .context_tokens = @intCast(enc.tokens.len),
            .hippo_tokens = @intCast(reg.hippocampus.tokens.len),
            .spans_retained = @intCast(reg.hippocampus.spans.len),
            .spans_evicted = reg.hippocampus.spill.evicted_critical_count,
            .noise_shed_ratio = reg.hippocampus.spill.noise_shed_ratio,
            .cold_bytes = reg.coldBytes(),
            .bloom_popcount = reg.hippocampus.spill.popcount,
            .prefill_ms = prefill_ms,
        };

        try self.putSession(session_id, reg, engine);
        return summary;
    }

    /// Load and authenticate a `NANOCLS1` cartridge from `path`, verify `expected_repo_id`
    /// and vocab compatibility, and admit it under `session_id`.
    pub fn loadAndStore(
        self: *HybridServingRouter,
        gpa: Allocator,
        engine: *exec.Engine,
        session_id: []const u8,
        path: []const u8,
        expected_repo_id: ?[]const u8,
    ) !IngestSummary {
        _ = gpa;
        const expected_mh: ?u64 = if (self.model_cfg_hash != 0) self.model_cfg_hash else null;
        var reg = try cartridge.loadFromFile(
            self.gpa,
            path,
            self.hmac_key,
            expected_repo_id,
            expected_mh,
        );
        errdefer reg.deinit(self.gpa);

        if (reg.vocab_size != engine.program.meta.vocab) {
            return error.ModelHashMismatch;
        }

        const summary: IngestSummary = .{
            .context_tokens = reg.hippocampus.total_context_tokens,
            .hippo_tokens = @intCast(reg.hippocampus.tokens.len),
            .spans_retained = @intCast(reg.hippocampus.spans.len),
            .spans_evicted = reg.hippocampus.spill.evicted_critical_count,
            .noise_shed_ratio = reg.hippocampus.spill.noise_shed_ratio,
            .cold_bytes = reg.coldBytes(),
            .bloom_popcount = reg.hippocampus.spill.popcount,
            .prefill_ms = 0.0,
        };

        try self.putSession(session_id, reg, engine);
        return summary;
    }

    /// Atomically serialize and save resident `session_id` to `path` as an authenticated
    /// `NANOCLS1` cartridge, returning the exact written file size in bytes.
    pub fn saveSession(
        self: *const HybridServingRouter,
        gpa: Allocator,
        session_id: []const u8,
        path: []const u8,
    ) !u64 {
        const entry = self.sessions.getPtr(session_id) orelse return error.SessionNotFound;
        const bytes = try cartridge.serialize(gpa, &entry.register, self.hmac_key);
        defer gpa.free(bytes);
        try kv_cartridge.writeFileAtomic(gpa, path, bytes);
        return @intCast(bytes.len);
    }

    /// Run O(|diff|) Stage-1 telemetry + CoW diff merge onto `session_id`, enforcing
    /// fail-closed `repo_id` MAC isolation before touching `engine`.
    pub fn applyDiffToSession(
        self: *HybridServingRouter,
        gpa: Allocator,
        engine: *exec.Engine,
        tok: *const tokenizer_mod.Tokenizer,
        session_id: []const u8,
        repo_id: []const u8,
        diff_bytes: []const u8,
    ) !DiffSummary {
        const entry = self.sessions.getPtr(session_id) orelse return error.SessionNotFound;
        try entry.register.verify(self.hmac_key, repo_id, null);

        // Stage-1 telemetry resets `engine`, so invalidate any active `.sequence` checkpoint first!
        self.clearActive(engine);

        const t0 = try io.now();
        const vocab = engine.program.meta.vocab;

        const enc = try tok.encodeWithSpans(gpa, diff_bytes, false);
        defer {
            gpa.free(enc.tokens);
            gpa.free(enc.spans);
        }

        const telemetry = try runEngineStage1Telemetry(gpa, engine, entry.register.cfg, enc.tokens, enc.spans, diff_bytes);
        defer gpa.free(telemetry);

        var diff_stage1 = try router_mod.runStage1(gpa, entry.register.cfg, enc.tokens, telemetry, enc.spans, diff_bytes, vocab);
        defer diff_stage1.deinit(gpa);

        var updated = try diff_mod.applyDiff(self.gpa, &entry.register, enc.tokens, &diff_stage1, self.hmac_key);
        errdefer updated.deinit(self.gpa);

        const diff_ms = ((try io.now()) - t0) * 1000.0;
        const summary: DiffSummary = .{
            .diff_tokens = @intCast(enc.tokens.len),
            .hippo_tokens = @intCast(updated.hippocampus.tokens.len),
            .spans_retained = @intCast(updated.hippocampus.spans.len),
            .spans_evicted = updated.hippocampus.spill.evicted_critical_count,
            .cold_bytes = updated.coldBytes(),
            .bloom_popcount = updated.hippocampus.spill.popcount,
            .diff_ms = diff_ms,
            .generation = updated.generation,
        };

        try self.putSession(session_id, updated, engine);
        return summary;
    }

    /// Zero-clone rollback of the currently active warm CLS session back to its
    /// Hippocampus boundary (returns rollback time in microseconds).
    pub fn rollbackActive(self: *HybridServingRouter, engine: *exec.Engine) !f64 {
        if (self.active_ckpt == null) return error.NoActiveSession;
        const rb_us = try session_mod.rollbackToHippocampus(engine, &self.active_ckpt.?);
        self.total_rollbacks += 1;
        return rb_us;
    }

    /// Pure `< 1 µs` pre-decode SPILL gate without touching the GPU.
    pub fn checkSpill(
        self: *const HybridServingRouter,
        session_key: []const u8,
        expected_repo_id: ?[]const u8,
        query_symbols: []const []const u8,
    ) !plan.SpillDecision {
        const entry = self.sessions.getPtr(session_key) orelse return error.SessionNotFound;
        try entry.register.verify(self.hmac_key, expected_repo_id, null);
        return entry.register.hippocampus.spill.evaluate(entry.register.cfg, query_symbols);
    }

    /// Materialize `session_key` onto `engine` (or run O(1) zero-clone rollback if already active).
    /// Enforces fail-closed HMAC & `expected_repo_id` isolation before touching `engine`.
    pub fn activateSession(
        self: *HybridServingRouter,
        engine: *exec.Engine,
        session_key: []const u8,
        expected_repo_id: ?[]const u8,
    ) !ActivateResult {
        const entry = self.sessions.getPtr(session_key) orelse return error.SessionNotFound;
        try entry.register.verify(self.hmac_key, expected_repo_id, null);
        self.tick += 1;
        entry.last_used_tick = self.tick;

        // Fast path: already materialized on `engine` -> zero-clone Hippocampus rollback!
        if (self.active_key) |ak| {
            if (std.mem.eql(u8, ak, session_key) and self.active_ckpt != null) {
                const rb_us = try session_mod.rollbackToHippocampus(engine, &self.active_ckpt.?);
                self.total_rollbacks += 1;
                return .{
                    .materialized = false,
                    .materialize_ms = 0.0,
                    .rollback_us = rb_us,
                    .hippo_pos = self.active_ckpt.?.hippo_pos,
                };
            }
        }

        // Cold-to-warm switch: wipe previous active checkpoint and materialize cleanly.
        self.clearActive(engine);

        var ckpt = try session_mod.materializeSession(self.gpa, engine, &entry.register);
        errdefer ckpt.deinit();

        const active_key_copy = try self.gpa.dupe(u8, session_key);
        errdefer self.gpa.free(active_key_copy);

        const mat_ms = ckpt.last_materialize_ms;
        const hippo_pos = ckpt.hippo_pos;
        self.active_key = active_key_copy;
        self.active_ckpt = ckpt;
        self.total_materializations += 1;

        return .{
            .materialized = true,
            .materialize_ms = mat_ms,
            .rollback_us = 0.0,
            .hippo_pos = hippo_pos,
        };
    }

    /// Execute the `< 1 µs` pre-decode SPILL gate and route the query either to warm CLS
    /// or fail-closed `O(L)` escalation (loudly failing with `error.EscalationRequiresRawContext`
    /// under `.strict_fail_closed` if `allow_full_kv_fallback` is false).
    pub fn routeQuery(
        self: *HybridServingRouter,
        engine: *exec.Engine,
        session_id: []const u8,
        repo_id: ?[]const u8,
        query_symbols: []const []const u8,
        allow_full_kv_fallback: bool,
        policy: EscalationPolicy,
    ) !RouteDecision {
        const entry = self.sessions.getPtr(session_id) orelse return error.SessionNotFound;
        try entry.register.verify(self.hmac_key, repo_id, null);

        const t_spill0 = io.now() catch 0.0;
        const spill_dec = entry.register.hippocampus.spill.evaluate(entry.register.cfg, query_symbols);
        const spill_us = ((io.now() catch t_spill0) - t_spill0) * 1_000_000.0;

        if (spill_dec.should_escalate_to_ol) {
            self.total_escalations += 1;
            if (policy == .strict_fail_closed) {
                if (!allow_full_kv_fallback) return error.EscalationRequiresRawContext;
                engine.d2Settle() catch {};
                return .{
                    .route = .escalate_ol,
                    .spill = spill_dec,
                    .escalated = true,
                    .spill_eval_us = spill_us,
                    .materialized = false,
                    .materialize_ms = 0.0,
                    .rollback_us = 0.0,
                };
            }
        }

        const act = try self.activateSession(engine, session_id, repo_id);
        return .{
            .route = .cls_warm,
            .spill = spill_dec,
            .escalated = spill_dec.should_escalate_to_ol,
            .spill_eval_us = spill_us,
            .materialized = act.materialized,
            .materialize_ms = act.materialize_ms,
            .rollback_us = act.rollback_us,
        };
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

fn makeTestColdReg(
    gpa: Allocator,
    repo_id: []const u8,
    hmac_key: [32]u8,
    evicted_sym: ?[]const u8,
) !cartridge.ClsRegister {
    var sb = @import("spill.zig").SpillBoundary{};
    if (evicted_sym) |es| {
        sb.recordRawEviction(&.{es}, 72.0, true, true);
    }
    var reg: cartridge.ClsRegister = .{
        .cfg = config.Config{},
        .model_cfg_hash = 0xDEAD_BEEF_1234_5678,
        .vocab_size = 32000,
        .repo_id = try gpa.dupe(u8, repo_id),
        .repo_hmac_salt = @splat(0x42),
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = .{},
        .hippocampus = .{
            .tokens = try gpa.dupe(u32, &.{ 1, 2, 3, 4 }),
            .episodic_end_pos = 2,
            .spans = &.{},
            .spill = sb,
            .total_context_tokens = 128,
        },
    };
    reg.sign(hmac_key);
    return reg;
}

test "HybridServingRouter enforces bounded LRU, cross-tenant repo_id isolation, saveSession, and fail-closed SPILL gate" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x9A);

    var router = HybridServingRouter.init(gpa, key, 2);
    defer router.deinit(null);

    try router.putSession("s1", try makeTestColdReg(gpa, "tenant-alpha", key, "EVICTED_ALPHA_KEY"), null);
    try router.putSession("s2", try makeTestColdReg(gpa, "tenant-beta", key, null), null);
    try std.testing.expectEqual(@as(usize, 2), router.residentCount());

    // Touch s1 so s2 becomes LRU, then insert s3 -> s2 evicted cleanly!
    try std.testing.expect(router.getSession("s1") != null);
    try router.putSession("s3", try makeTestColdReg(gpa, "tenant-gamma", key, null), null);
    try std.testing.expectEqual(@as(usize, 2), router.residentCount());
    try std.testing.expectEqual(@as(u64, 1), router.total_evictions);
    try std.testing.expect(router.getSession("s2") == null);
    try std.testing.expect(router.getSession("s1") != null);
    try std.testing.expect(router.getSession("s3") != null);

    // saveSession atomically writes a valid NANOCLS1 cartridge.
    var tmp_tmpl = "/tmp/nano-cls-srv-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const save_path = try std.fmt.allocPrintSentinel(gpa, "{s}/s1.ncls", .{dir}, 0);
    defer gpa.free(save_path);
    defer _ = unlink(save_path);

    const written = try router.saveSession(gpa, "s1", save_path);
    try std.testing.expect(written > 0);
    try std.testing.expectError(error.SessionNotFound, router.saveSession(gpa, "missing", save_path));

    // Cross-tenant repo_id mismatch MUST fail closed with error.RepoIdMismatch!
    try std.testing.expectError(
        error.RepoIdMismatch,
        router.checkSpill("s1", "tenant-gamma", &.{"ANY_KEY"}),
    );

    // SPILL gate catches evicted symbol on s1 and passes clean retained symbol.
    const hit = try router.checkSpill("s1", "tenant-alpha", &.{"EVICTED_ALPHA_KEY"});
    try std.testing.expectEqual(plan.SpillStatus.capacity_exceeded, hit.status);
    try std.testing.expectEqual(plan.SpillReason.evicted_symbol_bloom_hit, hit.reason);
    try std.testing.expect(hit.should_escalate_to_ol);

    const miss = try router.checkSpill("s1", "tenant-alpha", &.{"RETAINED_KEY"});
    try std.testing.expectEqual(plan.SpillStatus.within_capacity, miss.status);
    try std.testing.expect(!miss.should_escalate_to_ol);

    // Tampered cold register is rejected on putSession before admission!
    var tampered = try makeTestColdReg(gpa, "tenant-evil", key, null);
    defer tampered.deinit(gpa);
    tampered.cartridge_hmac[0] ^= 0xFF;
    try std.testing.expectError(
        error.InvalidCartridgeHmac,
        router.putSession("s_evil", tampered, null),
    );
}
