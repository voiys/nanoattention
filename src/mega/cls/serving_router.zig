//! Bounded LRU Hybrid CLS Serving Router (`HybridServingRouter`).
//!
//! Manages resident cold `ClsRegister` sessions (`O(1)` bytes each), a single
//! active warm `ClsSessionCheckpoint` + `ClsLoraBinding` on the live `Engine`,
//! `< 1 µs` pre-decode SPILL gating, fail-closed cross-tenant `repo_id` MAC
//! verification, and explicit escalation routing to native `O(L)` KV.
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const cartridge = @import("cartridge.zig");
const neocortex = @import("neocortex.zig");
const session_mod = @import("session.zig");
const exec = @import("../exec.zig");
const io = @import("../io.zig");

pub const EscalatePolicy = enum {
    /// Strict production fail-closed: escalate to O(L) KV on SPILL hit, or return
    /// `error.EscalationRequiresRawContext` if no raw context is available.
    strict_fail_closed,
    /// Evaluation / benchmark mode: still materializes CLS and executes raw CLS
    /// generation while faithfully reporting `escalated = spill.should_escalate_to_ol`.
    cls_raw_with_spill_flag,
};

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

pub const SessionEntry = struct {
    session_key: []u8,
    register: cartridge.ClsRegister,
    last_used_tick: u64,

    pub fn deinit(self: *SessionEntry, gpa: std.mem.Allocator) void {
        if (self.session_key.len > 0) gpa.free(self.session_key);
        self.register.deinit(gpa);
    }
};

pub const HybridServingRouter = struct {
    gpa: std.mem.Allocator,
    hmac_key: [32]u8,
    max_resident_sessions: usize,
    sessions: std.StringHashMap(SessionEntry),
    tick: u64 = 0,
    active_key: ?[]u8 = null,
    active_ckpt: ?session_mod.ClsSessionCheckpoint = null,
    active_lora: ?neocortex.ClsLoraBinding = null,
    total_materializations: u64 = 0,
    total_rollbacks: u64 = 0,
    total_escalations: u64 = 0,
    total_evictions: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, hmac_key: [32]u8, max_resident_sessions: usize) HybridServingRouter {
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
            eng.cls_lora = null;
        }
        if (self.active_ckpt) |*ckpt| {
            ckpt.deinit();
            self.active_ckpt = null;
        }
        if (self.active_lora) |*lb| {
            lb.deinit();
            self.active_lora = null;
        }
        if (self.active_key) |k| {
            self.gpa.free(k);
            self.active_key = null;
        }
    }

    pub fn activeLoraGpuBytes(self: *const HybridServingRouter) u64 {
        if (self.active_lora) |lb| {
            return if (lb.active_count > 0) @as(u64, lb.buf_weights.len) + @as(u64, lb.buf_mid.len) else 0;
        }
        return 0;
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

    /// Authenticate and admit `reg` (taking ownership on success) under `session_key`.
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

        // Cold-to-warm switch: wipe previous active checkpoint/LoRA and materialize cleanly.
        self.clearActive(engine);

        var new_lora: ?neocortex.ClsLoraBinding = null;
        errdefer if (new_lora) |*lb| lb.deinit();
        if (entry.register.neocortex.target_count > 0) {
            new_lora = try neocortex.ClsLoraBinding.initFromBlob(
                self.gpa,
                engine.ctx,
                &entry.register.neocortex,
                engine.program.ops.len,
                engine.batch,
            );
        }

        // Move `new_lora` into `self.active_lora` BEFORE taking a stable pointer for `engine.cls_lora`!
        self.active_lora = new_lora;
        new_lora = null;
        errdefer {
            engine.d2Settle() catch {};
            engine.cls_lora = null;
            if (self.active_lora) |*lb| {
                lb.deinit();
                self.active_lora = null;
            }
        }
        const lora_ptr: ?*const neocortex.ClsLoraBinding = if (self.active_lora) |*lb| lb else null;

        var ckpt = try session_mod.materializeSession(self.gpa, engine, &entry.register, lora_ptr);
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
    /// under `.strict_fail_closed` if no raw context is provided).
    pub fn routeQuery(
        self: *HybridServingRouter,
        engine: *exec.Engine,
        session_key: []const u8,
        expected_repo_id: ?[]const u8,
        query_symbols: []const []const u8,
        raw_context_available: bool,
        policy: EscalatePolicy,
    ) !RouteDecision {
        const entry = self.sessions.getPtr(session_key) orelse return error.SessionNotFound;
        try entry.register.verify(self.hmac_key, expected_repo_id, null);

        const t_spill0 = io.now() catch 0.0;
        const spill_dec = entry.register.hippocampus.spill.evaluate(entry.register.cfg, query_symbols);
        const spill_us = ((io.now() catch t_spill0) - t_spill0) * 1_000_000.0;

        if (spill_dec.should_escalate_to_ol) {
            self.total_escalations += 1;
            if (policy == .strict_fail_closed) {
                if (!raw_context_available) return error.EscalationRequiresRawContext;
                // Settle any in-flight gated work before detaching CLS LoRA so escalated native O(L) KV runs cleanly on base model.
                engine.d2Settle() catch {};
                engine.cls_lora = null;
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

        const act = try self.activateSession(engine, session_key, expected_repo_id);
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

fn makeTestColdReg(
    gpa: std.mem.Allocator,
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

test "HybridServingRouter enforces bounded LRU, cross-tenant repo_id isolation, and fail-closed SPILL gate" {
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
