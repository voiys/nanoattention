//! Configuration and strict validation for CLS O(1) Constant-Memory KV-Cache.
const std = @import("std");
const plan = @import("plan.zig");

pub const SalienceMode = enum(u8) {
    intrinsic = 0,
    hybrid = 1,
    plugins = 2,

    pub fn parse(s: []const u8) ?SalienceMode {
        if (std.mem.eql(u8, s, "intrinsic")) return .intrinsic;
        if (std.mem.eql(u8, s, "hybrid")) return .hybrid;
        if (std.mem.eql(u8, s, "plugins")) return .plugins;
        return null;
    }

    pub fn name(self: SalienceMode) []const u8 {
        return switch (self) {
            .intrinsic => "intrinsic",
            .hybrid => "hybrid",
            .plugins => "plugins",
        };
    }
};

pub const ValidationError = error{
    InvalidBudgetBytes,
    InvalidHippoCapacity,
    InvalidRecencyTail,
    InvalidEpisodicSpans,
    InvalidTauNoiseBpb,
    InvalidChunkSize,
    InvalidTttConfig,
    InvalidSpillThreshold,
};

pub const Config = struct {
    budget_bytes: u64 = plan.default_budget_bytes,
    salience_mode: SalienceMode = .hybrid,
    max_hippo_tokens: u32 = plan.default_max_hippo_tokens,
    recency_tail_tokens: u32 = 256,
    max_episodic_spans: u32 = plan.max_episodic_spans,
    tau_noise_bpb: f32 = 5.5,
    chunk_size: u32 = 512,
    ttt_enabled: bool = false,
    ttt_layers: u32 = 4,
    ttt_rank: u32 = 16,
    ttt_lr: f32 = 8e-4,
    ttt_alpha: f32 = 1.0,
    ttt_frob_clamp: f32 = 0.05,
    ttt_novelty_min: f32 = 0.08,
    ttt_loss_min: f32 = 0.85,
    global_overflow_bits: f32 = 4096.0,
    evicted_critical_cap: u32 = 128,
    untargeted_bits_threshold: f32 = 256.0,
    unindexed_bits_threshold: f32 = 64.0,
    noise_shed_ratio_threshold: f32 = 0.80,

    pub fn effectiveHippoCap(self: Config) u32 {
        return @min(self.max_hippo_tokens, plan.maxHippoTokenCap(self.budget_bytes, 4, 4 + plan.bloom_bytes + 64));
    }

    pub fn validate(self: Config) ValidationError!void {
        if (self.budget_bytes < 1024) return error.InvalidBudgetBytes;
        if (self.max_hippo_tokens < 64) return error.InvalidHippoCapacity;
        const eff_cap = self.effectiveHippoCap();
        if (eff_cap == 0) return error.InvalidHippoCapacity;
        if (self.recency_tail_tokens >= eff_cap) return error.InvalidRecencyTail;
        if (self.max_episodic_spans == 0 or self.max_episodic_spans > plan.max_episodic_spans) {
            return error.InvalidEpisodicSpans;
        }
        if (!isFinitePositive(self.tau_noise_bpb)) return error.InvalidTauNoiseBpb;
        if (self.chunk_size < 16) return error.InvalidChunkSize;

        if (self.ttt_layers == 0 or self.ttt_layers > 256) return error.InvalidTttConfig;
        if (self.ttt_rank < 1 or self.ttt_rank > 64) return error.InvalidTttConfig;
        if (!isFinitePositive(self.ttt_lr)) return error.InvalidTttConfig;
        if (!isFinitePositive(self.ttt_alpha)) return error.InvalidTttConfig;
        if (!isFinitePositive(self.ttt_frob_clamp)) return error.InvalidTttConfig;
        if (!isFinitePositive(self.ttt_novelty_min)) return error.InvalidTttConfig;
        if (!isFinitePositive(self.ttt_loss_min)) return error.InvalidTttConfig;

        if (!isFinitePositive(self.global_overflow_bits)) return error.InvalidSpillThreshold;
        if (self.evicted_critical_cap == 0) return error.InvalidSpillThreshold;
        if (!isFinitePositive(self.untargeted_bits_threshold)) return error.InvalidSpillThreshold;
        if (!isFinitePositive(self.unindexed_bits_threshold)) return error.InvalidSpillThreshold;
        if (!isFinitePositive(self.noise_shed_ratio_threshold) or self.noise_shed_ratio_threshold > 1.0) {
            return error.InvalidSpillThreshold;
        }
    }
};

fn isFinitePositive(v: f32) bool {
    return std.math.isFinite(v) and v > 0.0;
}

test "default config validates and honors Lean budget cap" {
    const cfg: Config = .{};
    try cfg.validate();
    try std.testing.expectEqual(plan.default_max_hippo_tokens, cfg.effectiveHippoCap());
    try std.testing.expectEqual(SalienceMode.hybrid, cfg.salience_mode);
}

test "config rejects out-of-range and non-finite fields" {
    var bad_budget: Config = .{ .budget_bytes = 512 };
    try std.testing.expectError(error.InvalidBudgetBytes, bad_budget.validate());

    var bad_hippo: Config = .{ .max_hippo_tokens = 32 };
    try std.testing.expectError(error.InvalidHippoCapacity, bad_hippo.validate());

    var bad_tail: Config = .{ .max_hippo_tokens = 256, .recency_tail_tokens = 256 };
    try std.testing.expectError(error.InvalidRecencyTail, bad_tail.validate());

    var tight_budget: Config = .{ .budget_bytes = 4096, .recency_tail_tokens = 64 };
    try std.testing.expectError(error.InvalidRecencyTail, tight_budget.validate());

    var bad_spans: Config = .{ .max_episodic_spans = plan.max_episodic_spans + 1 };
    try std.testing.expectError(error.InvalidEpisodicSpans, bad_spans.validate());

    var bad_rank: Config = .{ .ttt_rank = 0 };
    try std.testing.expectError(error.InvalidTttConfig, bad_rank.validate());

    var bad_rank_hi: Config = .{ .ttt_rank = 65 };
    try std.testing.expectError(error.InvalidTttConfig, bad_rank_hi.validate());

    var bad_clamp: Config = .{ .ttt_frob_clamp = 0.0 };
    try std.testing.expectError(error.InvalidTttConfig, bad_clamp.validate());

    var bad_nan: Config = .{ .tau_noise_bpb = std.math.nan(f32) };
    try std.testing.expectError(error.InvalidTauNoiseBpb, bad_nan.validate());

    var bad_ratio: Config = .{ .noise_shed_ratio_threshold = 1.5 };
    try std.testing.expectError(error.InvalidSpillThreshold, bad_ratio.validate());
}
