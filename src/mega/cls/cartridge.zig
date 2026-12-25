//! Binary persistent CLS O(1) Cold-Register Cartridge (`NANOCLS1`).
//!
//! Stores the complete O(1) `ClsRegister` (config, Neocortex opaque packed blob,
//! bounded Hippocampus tokens + `RetainedSpanMeta` + `SpillBoundary`, and per-repo
//! cryptographic isolation tags) in an 8-byte-aligned little-endian binary container.
//!
//! Security invariant: `deserialize()` verifies the full-file HMAC-SHA256 in constant
//! time (`std.crypto.timing_safe.eql`) **before** parsing any section offsets, lengths,
//! or counts, and before allocating any payload buffers.
const std = @import("std");
const plan = @import("plan.zig");
const config = @import("config.zig");
const router = @import("router.zig");
const spill_mod = @import("spill.zig");
const hippocampus_mod = @import("hippocampus.zig");
const kv_cartridge = @import("../kv_cartridge.zig");

const HmacSha256 = std.crypto.auth.hmac.sha2.HmacSha256;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn read(c_int, [*]u8, usize) isize;
extern "c" fn close(c_int) c_int;
extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

pub const magic = "NANOCLS1";
pub const format_version: u32 = 1;

const header_bytes: usize = 168;
const cfg_wire_bytes: usize = 80;
const neo_header_bytes: usize = 24;
const hippo_header_bytes: usize = 16;
const spill_wire_bytes: usize = plan.bloom_bytes + 32; // 128 + 32 = 160 B (8-byte aligned)
const span_wire_bytes: usize = 184;
const file_hmac_bytes: usize = 32;
const max_cartridge_file_bytes: usize = 512 * 1024 * 1024;
const max_repo_id_bytes: usize = 4096;

pub const PackedNeocortexBlob = struct {
    rank: u32 = 0,
    alpha: f32 = 1.0,
    target_count: u32 = 0,
    payload: []u8 = &.{},

    pub fn deinit(self: *PackedNeocortexBlob, a: std.mem.Allocator) void {
        if (self.payload.len > 0) a.free(self.payload);
        self.payload = &.{};
    }

    pub fn clone(self: *const PackedNeocortexBlob, a: std.mem.Allocator) !PackedNeocortexBlob {
        const dup: []u8 = if (self.payload.len > 0) try a.dupe(u8, self.payload) else &.{};
        return .{
            .rank = self.rank,
            .alpha = self.alpha,
            .target_count = self.target_count,
            .payload = dup,
        };
    }
};

pub const ClsRegister = struct {
    cfg: config.Config,
    model_cfg_hash: u64,
    vocab_size: u32,
    generation: u32 = 1,
    diff_updates_applied: u32 = 0,
    repo_id: []u8,
    repo_hmac_salt: [32]u8,
    repo_id_mac: [32]u8,
    cartridge_hmac: [32]u8,
    neocortex: PackedNeocortexBlob,
    hippocampus: hippocampus_mod.PackedHippocampus,

    /// Exact cold-register byte footprint (`neocortex.payload.len + hippocampus.exactBytes()`).
    pub fn coldBytes(self: *const ClsRegister) u64 {
        return @as(u64, self.neocortex.payload.len) + self.hippocampus.exactBytes();
    }

    /// Compute and stamp domain-separated `repo_id_mac` and `cartridge_hmac` using `hmac_key`.
    pub fn sign(self: *ClsRegister, hmac_key: [32]u8) void {
        self.repo_id_mac = computeRepoIdMac(hmac_key, self.repo_hmac_salt, self.repo_id);
        self.cartridge_hmac = computeRegisterMac(hmac_key, self, self.repo_id_mac);
    }

    /// Verify cryptographic integrity, optional `expected_repo_id`, and optional `expected_model_hash`
    /// using constant-time MAC comparisons (`std.crypto.timing_safe.eql`).
    pub fn verify(
        self: *const ClsRegister,
        hmac_key: [32]u8,
        expected_repo_id: ?[]const u8,
        expected_model_hash: ?u64,
    ) !void {
        if (expected_model_hash) |want_hash| {
            if (self.model_cfg_hash != want_hash) return error.ModelHashMismatch;
        }

        const expected_repo_mac = computeRepoIdMac(hmac_key, self.repo_hmac_salt, self.repo_id);
        if (!std.crypto.timing_safe.eql([32]u8, self.repo_id_mac, expected_repo_mac)) {
            return error.InvalidRepoMac;
        }

        if (expected_repo_id) |want_repo| {
            const want_repo_mac = computeRepoIdMac(hmac_key, self.repo_hmac_salt, want_repo);
            if (!std.crypto.timing_safe.eql([32]u8, self.repo_id_mac, want_repo_mac) or
                !std.mem.eql(u8, self.repo_id, want_repo))
            {
                return error.RepoIdMismatch;
            }
        }

        const expected_reg_mac = computeRegisterMac(hmac_key, self, self.repo_id_mac);
        if (!std.crypto.timing_safe.eql([32]u8, self.cartridge_hmac, expected_reg_mac)) {
            return error.InvalidCartridgeHmac;
        }
    }

    pub fn clone(self: *const ClsRegister, a: std.mem.Allocator) !ClsRegister {
        const repo_copy: []u8 = if (self.repo_id.len > 0) try a.dupe(u8, self.repo_id) else &.{};
        errdefer if (repo_copy.len > 0) a.free(repo_copy);

        var neo_copy = try self.neocortex.clone(a);
        errdefer neo_copy.deinit(a);

        const hippo_copy = try self.hippocampus.clone(a);
        return .{
            .cfg = self.cfg,
            .model_cfg_hash = self.model_cfg_hash,
            .vocab_size = self.vocab_size,
            .generation = self.generation,
            .diff_updates_applied = self.diff_updates_applied,
            .repo_id = repo_copy,
            .repo_hmac_salt = self.repo_hmac_salt,
            .repo_id_mac = self.repo_id_mac,
            .cartridge_hmac = self.cartridge_hmac,
            .neocortex = neo_copy,
            .hippocampus = hippo_copy,
        };
    }

    pub fn deinit(self: *ClsRegister, a: std.mem.Allocator) void {
        if (self.repo_id.len > 0) a.free(self.repo_id);
        self.repo_id = &.{};
        self.neocortex.deinit(a);
        self.hippocampus.deinit(a);
    }
};

fn align8(v: usize) usize {
    return (v + 7) & ~@as(usize, 7);
}

fn writeU32(dst: []u8, v: u32) void {
    std.mem.writeInt(u32, dst[0..4], v, .little);
}

fn writeU64(dst: []u8, v: u64) void {
    std.mem.writeInt(u64, dst[0..8], v, .little);
}

fn writeF32(dst: []u8, v: f32) void {
    std.mem.writeInt(u32, dst[0..4], @bitCast(v), .little);
}

fn readU32(src: []const u8) u32 {
    return std.mem.readInt(u32, src[0..4], .little);
}

fn readU64(src: []const u8) u64 {
    return std.mem.readInt(u64, src[0..8], .little);
}

fn readF32(src: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, src[0..4], .little));
}

fn hmacU32(h: *HmacSha256, v: u32) void {
    var b: [4]u8 = undefined;
    writeU32(&b, v);
    h.update(&b);
}

fn hmacU64(h: *HmacSha256, v: u64) void {
    var b: [8]u8 = undefined;
    writeU64(&b, v);
    h.update(&b);
}

fn hmacF32(h: *HmacSha256, v: f32) void {
    var b: [4]u8 = undefined;
    writeF32(&b, v);
    h.update(&b);
}

fn encodeConfig(cfg: config.Config) [cfg_wire_bytes]u8 {
    var out: [cfg_wire_bytes]u8 = @splat(0);
    writeU64(out[0..8], cfg.budget_bytes);
    out[8] = @intFromEnum(cfg.salience_mode);
    out[9] = @intFromBool(cfg.ttt_enabled);
    writeU32(out[12..16], cfg.max_hippo_tokens);
    writeU32(out[16..20], cfg.recency_tail_tokens);
    writeU32(out[20..24], cfg.max_episodic_spans);
    writeF32(out[24..28], cfg.tau_noise_bpb);
    writeU32(out[28..32], cfg.chunk_size);
    writeU32(out[32..36], cfg.ttt_layers);
    writeU32(out[36..40], cfg.ttt_rank);
    writeF32(out[40..44], cfg.ttt_lr);
    writeF32(out[44..48], cfg.ttt_alpha);
    writeF32(out[48..52], cfg.ttt_frob_clamp);
    writeF32(out[52..56], cfg.ttt_novelty_min);
    writeF32(out[56..60], cfg.ttt_loss_min);
    writeF32(out[60..64], cfg.global_overflow_bits);
    writeU32(out[64..68], cfg.evicted_critical_cap);
    writeF32(out[68..72], cfg.untargeted_bits_threshold);
    writeF32(out[72..76], cfg.unindexed_bits_threshold);
    writeF32(out[76..80], cfg.noise_shed_ratio_threshold);
    return out;
}

fn decodeConfig(raw: []const u8) !config.Config {
    if (raw.len != cfg_wire_bytes) return error.CorruptCartridge;
    const mode: config.SalienceMode = switch (raw[8]) {
        0 => .intrinsic,
        1 => .hybrid,
        2 => .plugins,
        else => return error.CorruptCartridge,
    };
    const ttt_enabled: bool = switch (raw[9]) {
        0 => false,
        1 => true,
        else => return error.CorruptCartridge,
    };
    const cfg: config.Config = .{
        .budget_bytes = readU64(raw[0..8]),
        .salience_mode = mode,
        .max_hippo_tokens = readU32(raw[12..16]),
        .recency_tail_tokens = readU32(raw[16..20]),
        .max_episodic_spans = readU32(raw[20..24]),
        .tau_noise_bpb = readF32(raw[24..28]),
        .chunk_size = readU32(raw[28..32]),
        .ttt_enabled = ttt_enabled,
        .ttt_layers = readU32(raw[32..36]),
        .ttt_rank = readU32(raw[36..40]),
        .ttt_lr = readF32(raw[40..44]),
        .ttt_alpha = readF32(raw[44..48]),
        .ttt_frob_clamp = readF32(raw[48..52]),
        .ttt_novelty_min = readF32(raw[52..56]),
        .ttt_loss_min = readF32(raw[56..60]),
        .global_overflow_bits = readF32(raw[60..64]),
        .evicted_critical_cap = readU32(raw[64..68]),
        .untargeted_bits_threshold = readF32(raw[68..72]),
        .unindexed_bits_threshold = readF32(raw[72..76]),
        .noise_shed_ratio_threshold = readF32(raw[76..80]),
    };
    cfg.validate() catch return error.CorruptCartridge;
    return cfg;
}

fn parseSpanKind(raw: u8) !router.SpanKind {
    return std.enums.fromInt(router.SpanKind, raw) orelse error.CorruptCartridge;
}

fn encodeSpill(s: *const spill_mod.SpillBoundary) [spill_wire_bytes]u8 {
    var out: [spill_wire_bytes]u8 = @splat(0);
    @memcpy(out[0..plan.bloom_bytes], &s.bloom);
    const base: usize = plan.bloom_bytes;
    writeU32(out[base + 0 .. base + 4], s.evicted_symbol_count);
    writeU32(out[base + 4 .. base + 8], s.evicted_critical_count);
    writeF32(out[base + 8 .. base + 12], s.excess_dropped_bits);
    writeF32(out[base + 12 .. base + 16], s.unindexed_evicted_bits);
    writeF32(out[base + 16 .. base + 20], s.noise_shed_ratio);
    writeU32(out[base + 20 .. base + 24], s.popcount);
    out[base + 24] = s.bloom_saturated_fuse;
    return out;
}

fn decodeSpill(raw: []const u8) !spill_mod.SpillBoundary {
    if (raw.len != spill_wire_bytes) return error.CorruptCartridge;
    var s: spill_mod.SpillBoundary = .{};
    @memcpy(&s.bloom, raw[0..plan.bloom_bytes]);
    const base: usize = plan.bloom_bytes;
    s.evicted_symbol_count = readU32(raw[base + 0 .. base + 4]);
    s.evicted_critical_count = readU32(raw[base + 4 .. base + 8]);
    s.excess_dropped_bits = readF32(raw[base + 8 .. base + 12]);
    s.unindexed_evicted_bits = readF32(raw[base + 12 .. base + 16]);
    s.noise_shed_ratio = readF32(raw[base + 16 .. base + 20]);
    const stored_pop = readU32(raw[base + 20 .. base + 24]);
    const fuse = raw[base + 24];
    if (fuse > 1) return error.CorruptCartridge;
    if (!std.math.isFinite(s.excess_dropped_bits) or s.excess_dropped_bits < 0.0) return error.CorruptCartridge;
    if (!std.math.isFinite(s.unindexed_evicted_bits) or s.unindexed_evicted_bits < 0.0) return error.CorruptCartridge;
    if (!std.math.isFinite(s.noise_shed_ratio) or s.noise_shed_ratio < 0.0 or s.noise_shed_ratio > 1.0) {
        return error.CorruptCartridge;
    }
    s.bloom_saturated_fuse = fuse;
    const actual_pop = s.recomputePopcount();
    if (actual_pop != stored_pop) return error.CorruptCartridge;
    return s;
}

fn encodeSpan(sp: *const hippocampus_mod.RetainedSpanMeta) [span_wire_bytes]u8 {
    var out: [span_wire_bytes]u8 = @splat(0);
    writeU32(out[0..4], sp.orig_tok_start);
    writeU32(out[4..8], sp.orig_tok_end);
    writeU32(out[8..12], sp.packed_start);
    writeU32(out[12..16], sp.packed_end);
    writeF32(out[16..20], sp.score);
    writeF32(out[20..24], sp.excess_bits);
    writeU32(out[24..28], sp.generation);
    out[28] = @intCast(@intFromEnum(sp.kind));
    out[29] = @intFromBool(sp.is_critical);
    out[30] = sp.symbol_count;
    out[32] = sp.symbol_lens[0];
    out[33] = sp.symbol_lens[1];
    @memcpy(out[36..52], &sp.digest);
    @memcpy(out[52..116], &sp.symbols[0]);
    @memcpy(out[116..180], &sp.symbols[1]);
    return out;
}

fn decodeSpan(raw: []const u8) !hippocampus_mod.RetainedSpanMeta {
    if (raw.len != span_wire_bytes) return error.CorruptCartridge;
    const kind = try parseSpanKind(raw[28]);
    const is_critical: bool = switch (raw[29]) {
        0 => false,
        1 => true,
        else => return error.CorruptCartridge,
    };
    const sym_count = raw[30];
    if (sym_count > 2) return error.CorruptCartridge;
    const len0 = raw[32];
    const len1 = raw[33];
    if (len0 > 64 or len1 > 64) return error.CorruptCartridge;

    var sp: hippocampus_mod.RetainedSpanMeta = .{
        .orig_tok_start = readU32(raw[0..4]),
        .orig_tok_end = readU32(raw[4..8]),
        .packed_start = readU32(raw[8..12]),
        .packed_end = readU32(raw[12..16]),
        .score = readF32(raw[16..20]),
        .excess_bits = readF32(raw[20..24]),
        .kind = kind,
        .is_critical = is_critical,
        .symbol_count = sym_count,
        .symbols = .{ @splat(0), @splat(0) },
        .symbol_lens = .{ len0, len1 },
        .digest = undefined,
        .generation = readU32(raw[24..28]),
    };
    if (!std.math.isFinite(sp.score) or !std.math.isFinite(sp.excess_bits)) return error.CorruptCartridge;
    @memcpy(&sp.digest, raw[36..52]);
    @memcpy(&sp.symbols[0], raw[52..116]);
    @memcpy(&sp.symbols[1], raw[116..180]);
    return sp;
}

pub fn computeRepoIdMac(hmac_key: [32]u8, salt: [32]u8, repo_id: []const u8) [32]u8 {
    var h = HmacSha256.init(&hmac_key);
    h.update("NANOCLS1:REPO_ID:v1");
    h.update(&salt);
    hmacU32(&h, @intCast(repo_id.len));
    h.update(repo_id);
    return h.finalResult();
}

fn computeRegisterMac(hmac_key: [32]u8, reg: *const ClsRegister, repo_id_mac: [32]u8) [32]u8 {
    var h = HmacSha256.init(&hmac_key);
    h.update("NANOCLS1:REGISTER:v1");
    hmacU32(&h, format_version);
    hmacU64(&h, reg.model_cfg_hash);
    hmacU32(&h, reg.vocab_size);
    hmacU32(&h, reg.generation);
    hmacU32(&h, reg.diff_updates_applied);

    const cfg_bytes = encodeConfig(reg.cfg);
    h.update(&cfg_bytes);

    h.update(&reg.repo_hmac_salt);
    h.update(&repo_id_mac);
    hmacU32(&h, @intCast(reg.repo_id.len));
    h.update(reg.repo_id);

    hmacU32(&h, reg.neocortex.rank);
    hmacF32(&h, reg.neocortex.alpha);
    hmacU32(&h, reg.neocortex.target_count);
    hmacU64(&h, reg.neocortex.payload.len);
    h.update(reg.neocortex.payload);

    hmacU32(&h, reg.hippocampus.episodic_end_pos);
    hmacU32(&h, reg.hippocampus.total_context_tokens);
    hmacU32(&h, @intCast(reg.hippocampus.tokens.len));
    for (reg.hippocampus.tokens) |tok| {
        hmacU32(&h, tok);
    }
    hmacU32(&h, @intCast(reg.hippocampus.spans.len));
    for (reg.hippocampus.spans) |*sp| {
        const sp_bytes = encodeSpan(sp);
        h.update(&sp_bytes);
    }
    const spill_bytes = encodeSpill(&reg.hippocampus.spill);
    h.update(&spill_bytes);
    return h.finalResult();
}

fn computeFileHmac(hmac_key: [32]u8, body: []const u8) [32]u8 {
    var h = HmacSha256.init(&hmac_key);
    h.update("NANOCLS1:FILE:v1");
    h.update(body);
    return h.finalResult();
}

/// Serialize a `ClsRegister` into an authenticated `NANOCLS1` binary cartridge buffer.
pub fn serialize(
    a: std.mem.Allocator,
    reg: *const ClsRegister,
    hmac_key: [32]u8,
) ![]u8 {
    if (reg.repo_id.len > max_repo_id_bytes) return error.RepoIdTooLong;
    try reg.cfg.validate();

    const repo_mac = computeRepoIdMac(hmac_key, reg.repo_hmac_salt, reg.repo_id);
    const reg_mac = computeRegisterMac(hmac_key, reg, repo_mac);

    const repo_padded = align8(reg.repo_id.len);
    const cfg_padded = align8(cfg_wire_bytes);

    const neo_len = try std.math.add(usize, neo_header_bytes, reg.neocortex.payload.len);
    const neo_padded = align8(neo_len);

    const tok_bytes = try std.math.mul(usize, reg.hippocampus.tokens.len, 4);
    const span_bytes = try std.math.mul(usize, reg.hippocampus.spans.len, span_wire_bytes);
    const hippo_len = try std.math.add(
        usize,
        try std.math.add(usize, hippo_header_bytes + spill_wire_bytes, tok_bytes),
        span_bytes,
    );
    const hippo_padded = align8(hippo_len);

    const neo_offset = header_bytes + repo_padded + cfg_padded;
    const hippo_offset = try std.math.add(usize, neo_offset, neo_padded);
    const body_len = try std.math.add(usize, hippo_offset, hippo_padded);
    const total_len = try std.math.add(usize, body_len, file_hmac_bytes);

    const out = try a.alloc(u8, total_len);
    errdefer a.free(out);
    @memset(out, 0);

    // Fixed header (168 B).
    @memcpy(out[0..8], magic);
    writeU32(out[8..12], format_version);
    writeU32(out[12..16], reg.vocab_size);
    writeU64(out[16..24], reg.model_cfg_hash);
    writeU32(out[24..28], reg.generation);
    writeU32(out[28..32], reg.diff_updates_applied);
    @memcpy(out[32..64], &reg.repo_hmac_salt);
    @memcpy(out[64..96], &repo_mac);
    @memcpy(out[96..128], &reg_mac);
    writeU32(out[128..132], @intCast(reg.repo_id.len));
    writeU32(out[132..136], cfg_wire_bytes);
    writeU64(out[136..144], @intCast(neo_offset));
    writeU64(out[144..152], @intCast(neo_len));
    writeU64(out[152..160], @intCast(hippo_offset));
    writeU64(out[160..168], @intCast(hippo_len));

    // Repo ID + Config sections.
    var cur: usize = header_bytes;
    if (reg.repo_id.len > 0) @memcpy(out[cur..][0..reg.repo_id.len], reg.repo_id);
    cur += repo_padded;
    const cfg_raw = encodeConfig(reg.cfg);
    @memcpy(out[cur..][0..cfg_wire_bytes], &cfg_raw);
    cur += cfg_padded;
    std.debug.assert(cur == neo_offset);

    // Neocortex section.
    writeU32(out[cur + 0 .. cur + 4], reg.neocortex.rank);
    writeF32(out[cur + 4 .. cur + 8], reg.neocortex.alpha);
    writeU32(out[cur + 8 .. cur + 12], reg.neocortex.target_count);
    writeU64(out[cur + 16 .. cur + 24], reg.neocortex.payload.len);
    if (reg.neocortex.payload.len > 0) {
        @memcpy(out[cur + neo_header_bytes ..][0..reg.neocortex.payload.len], reg.neocortex.payload);
    }
    cur += neo_padded;
    std.debug.assert(cur == hippo_offset);

    // Hippocampus section.
    writeU32(out[cur + 0 .. cur + 4], reg.hippocampus.episodic_end_pos);
    writeU32(out[cur + 4 .. cur + 8], reg.hippocampus.total_context_tokens);
    writeU32(out[cur + 8 .. cur + 12], @intCast(reg.hippocampus.tokens.len));
    writeU32(out[cur + 12 .. cur + 16], @intCast(reg.hippocampus.spans.len));
    var hcur: usize = cur + hippo_header_bytes;

    const spill_raw = encodeSpill(&reg.hippocampus.spill);
    @memcpy(out[hcur..][0..spill_wire_bytes], &spill_raw);
    hcur += spill_wire_bytes;

    for (reg.hippocampus.tokens) |tok| {
        writeU32(out[hcur..][0..4], tok);
        hcur += 4;
    }
    for (reg.hippocampus.spans) |*sp| {
        const sp_raw = encodeSpan(sp);
        @memcpy(out[hcur..][0..span_wire_bytes], &sp_raw);
        hcur += span_wire_bytes;
    }
    std.debug.assert(hcur == hippo_offset + hippo_len);

    // Trailing full-file HMAC-SHA256 covering bytes[0 .. body_len].
    const file_mac = computeFileHmac(hmac_key, out[0..body_len]);
    @memcpy(out[body_len..total_len], &file_mac);
    return out;
}

/// Deserialize a `NANOCLS1` cartridge image.
/// Verifies full-file HMAC-SHA256 in constant time **before** parsing any section offsets/lengths!
pub fn deserialize(
    a: std.mem.Allocator,
    bytes: []const u8,
    hmac_key: [32]u8,
    expected_repo_id: ?[]const u8,
    expected_model_hash: ?u64,
) !ClsRegister {
    if (bytes.len < header_bytes + file_hmac_bytes) return error.TruncatedCartridge;
    if (!std.mem.eql(u8, bytes[0..8], magic)) return error.InvalidCartridgeMagic;
    if (readU32(bytes[8..12]) != format_version) return error.UnsupportedCartridgeVersion;

    // 1. Authenticate-before-parse: verify full-file HMAC-SHA256 BEFORE touching ANY offsets/lengths!
    const body_len = bytes.len - file_hmac_bytes;
    const body = bytes[0..body_len];
    var stored_file_hmac: [32]u8 = undefined;
    @memcpy(&stored_file_hmac, bytes[body_len..]);
    const expected_file_hmac = computeFileHmac(hmac_key, body);
    if (!std.crypto.timing_safe.eql([32]u8, stored_file_hmac, expected_file_hmac)) {
        return error.InvalidCartridgeHmac;
    }

    // 2. Parse fixed header after authentication succeeds.
    const vocab_size = readU32(body[12..16]);
    const model_cfg_hash = readU64(body[16..24]);
    const generation = readU32(body[24..28]);
    const diff_updates_applied = readU32(body[28..32]);

    if (expected_model_hash) |want_hash| {
        if (model_cfg_hash != want_hash) return error.ModelHashMismatch;
    }

    var repo_hmac_salt: [32]u8 = undefined;
    var repo_id_mac: [32]u8 = undefined;
    var cartridge_hmac: [32]u8 = undefined;
    @memcpy(&repo_hmac_salt, body[32..64]);
    @memcpy(&repo_id_mac, body[64..96]);
    @memcpy(&cartridge_hmac, body[96..128]);

    const repo_id_len: usize = readU32(body[128..132]);
    const cfg_len: usize = readU32(body[132..136]);
    const neo_offset_u64 = readU64(body[136..144]);
    const neo_len_u64 = readU64(body[144..152]);
    const hippo_offset_u64 = readU64(body[152..160]);
    const hippo_len_u64 = readU64(body[160..168]);

    if (repo_id_len > max_repo_id_bytes or cfg_len != cfg_wire_bytes) return error.CorruptCartridge;

    const repo_padded = align8(repo_id_len);
    const cfg_padded = align8(cfg_len);
    const expected_neo_off = header_bytes + repo_padded + cfg_padded;
    if (expected_neo_off > body_len) return error.TruncatedCartridge;

    const repo_raw = body[header_bytes..][0..repo_id_len];
    const cfg_raw = body[header_bytes + repo_padded ..][0..cfg_len];
    const cfg = try decodeConfig(cfg_raw);

    // Check repo MAC & expected_repo_id before allocating payload buffers.
    const calc_repo_mac = computeRepoIdMac(hmac_key, repo_hmac_salt, repo_raw);
    if (!std.crypto.timing_safe.eql([32]u8, repo_id_mac, calc_repo_mac)) {
        return error.InvalidRepoMac;
    }
    if (expected_repo_id) |want_repo| {
        const want_mac = computeRepoIdMac(hmac_key, repo_hmac_salt, want_repo);
        if (!std.crypto.timing_safe.eql([32]u8, repo_id_mac, want_mac) or
            !std.mem.eql(u8, repo_raw, want_repo))
        {
            return error.RepoIdMismatch;
        }
    }

    if (neo_offset_u64 != expected_neo_off or neo_len_u64 < neo_header_bytes) return error.CorruptCartridge;
    if (neo_offset_u64 > body_len or neo_len_u64 > body_len - neo_offset_u64) return error.TruncatedCartridge;
    const neo_offset: usize = @intCast(neo_offset_u64);
    const neo_len: usize = @intCast(neo_len_u64);

    if (hippo_offset_u64 > body_len or hippo_len_u64 > body_len - hippo_offset_u64) return error.TruncatedCartridge;
    if (hippo_len_u64 < hippo_header_bytes + spill_wire_bytes) return error.CorruptCartridge;
    const hippo_offset: usize = @intCast(hippo_offset_u64);
    const hippo_len: usize = @intCast(hippo_len_u64);
    if (hippo_offset < neo_offset + align8(neo_len)) return error.CorruptCartridge;

    // 3. Parse Neocortex section.
    const neo_sec = body[neo_offset..][0..neo_len];
    const neo_rank = readU32(neo_sec[0..4]);
    const neo_alpha = readF32(neo_sec[4..8]);
    const neo_target_count = readU32(neo_sec[8..12]);
    const neo_payload_len_u64 = readU64(neo_sec[16..24]);
    if (!std.math.isFinite(neo_alpha)) return error.CorruptCartridge;
    if (neo_payload_len_u64 != neo_len - neo_header_bytes) return error.CorruptCartridge;
    const neo_payload_len: usize = @intCast(neo_payload_len_u64);

    // 4. Parse Hippocampus section.
    const hippo_sec = body[hippo_offset..][0..hippo_len];
    const episodic_end_pos = readU32(hippo_sec[0..4]);
    const total_context_tokens = readU32(hippo_sec[4..8]);
    const token_count: usize = readU32(hippo_sec[8..12]);
    const span_count: usize = readU32(hippo_sec[12..16]);

    if (episodic_end_pos > token_count) return error.CorruptCartridge;
    if (token_count > cfg.effectiveHippoCap()) return error.BudgetExceeded;
    if (span_count > plan.max_episodic_spans) return error.CorruptCartridge;

    const tok_bytes = std.math.mul(usize, token_count, 4) catch return error.CorruptCartridge;
    const span_bytes = std.math.mul(usize, span_count, span_wire_bytes) catch return error.CorruptCartridge;
    const expected_hippo_len = std.math.add(
        usize,
        std.math.add(usize, hippo_header_bytes + spill_wire_bytes, tok_bytes) catch return error.CorruptCartridge,
        span_bytes,
    ) catch return error.CorruptCartridge;
    if (hippo_len != expected_hippo_len) return error.CorruptCartridge;

    const spill = try decodeSpill(hippo_sec[hippo_header_bytes..][0..spill_wire_bytes]);

    // 5. Allocate owned register buffers with full errdefer rollback.
    const repo_owned: []u8 = if (repo_id_len > 0) try a.dupe(u8, repo_raw) else &.{};
    errdefer if (repo_owned.len > 0) a.free(repo_owned);

    const neo_payload: []u8 = if (neo_payload_len > 0)
        try a.dupe(u8, neo_sec[neo_header_bytes..][0..neo_payload_len])
    else
        &.{};
    errdefer if (neo_payload.len > 0) a.free(neo_payload);

    const tokens: []u32 = if (token_count > 0) try a.alloc(u32, token_count) else &.{};
    errdefer if (tokens.len > 0) a.free(tokens);

    var hcur: usize = hippo_header_bytes + spill_wire_bytes;
    for (0..token_count) |i| {
        tokens[i] = readU32(hippo_sec[hcur..][0..4]);
        hcur += 4;
    }

    const spans: []hippocampus_mod.RetainedSpanMeta = if (span_count > 0)
        try a.alloc(hippocampus_mod.RetainedSpanMeta, span_count)
    else
        &.{};
    errdefer if (spans.len > 0) a.free(spans);

    var prev_packed_end: u32 = 0;
    for (0..span_count) |i| {
        const sp = try decodeSpan(hippo_sec[hcur..][0..span_wire_bytes]);
        if (sp.packed_start < prev_packed_end or sp.packed_start >= sp.packed_end or sp.packed_end > episodic_end_pos) {
            return error.CorruptCartridge;
        }
        prev_packed_end = sp.packed_end;
        spans[i] = sp;
        hcur += span_wire_bytes;
    }

    const reg: ClsRegister = .{
        .cfg = cfg,
        .model_cfg_hash = model_cfg_hash,
        .vocab_size = vocab_size,
        .generation = generation,
        .diff_updates_applied = diff_updates_applied,
        .repo_id = repo_owned,
        .repo_hmac_salt = repo_hmac_salt,
        .repo_id_mac = repo_id_mac,
        .cartridge_hmac = cartridge_hmac,
        .neocortex = .{
            .rank = neo_rank,
            .alpha = neo_alpha,
            .target_count = neo_target_count,
            .payload = neo_payload,
        },
        .hippocampus = .{
            .tokens = tokens,
            .episodic_end_pos = episodic_end_pos,
            .spans = spans,
            .spill = spill,
            .total_context_tokens = total_context_tokens,
        },
    };

    if (reg.hippocampus.exactBytes() > plan.hippBudgetBytes(cfg.budget_bytes)) return error.BudgetExceeded;
    if (reg.coldBytes() > cfg.budget_bytes) return error.BudgetExceeded;

    // 6. Final constant-time verification of register-level MACs and identity bindings.
    try reg.verify(hmac_key, expected_repo_id, expected_model_hash);
    return reg;
}

/// Atomically serialize and write a `NANOCLS1` cartridge to `path` via `kv_cartridge.writeFileAtomic`.
pub fn saveAtomic(
    a: std.mem.Allocator,
    path: []const u8,
    reg: *const ClsRegister,
    hmac_key: [32]u8,
) !void {
    const bytes = try serialize(a, reg, hmac_key);
    defer a.free(bytes);
    try kv_cartridge.writeFileAtomic(a, path, bytes);
}

/// Read a `NANOCLS1` cartridge file from disk and verify HMAC + repo/model bindings fail-closed.
pub fn loadFromFile(
    a: std.mem.Allocator,
    path: []const u8,
    hmac_key: [32]u8,
    expected_repo_id: ?[]const u8,
    expected_model_hash: ?u64,
) !ClsRegister {
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);

    // O_RDONLY is 0 on both Darwin and Linux.
    const fd = open(path_z, 0);
    if (fd < 0) return error.CannotOpenFile;
    defer _ = close(fd);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);

    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = read(fd, &chunk, chunk.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const count: usize = @intCast(n);
        if (raw.items.len + count > max_cartridge_file_bytes) return error.CartridgeTooLarge;
        try raw.appendSlice(a, chunk[0..count]);
    }

    return deserialize(a, raw.items, hmac_key, expected_repo_id, expected_model_hash);
}

fn makeTestRegister(
    a: std.mem.Allocator,
    repo_id: []const u8,
    hmac_key: [32]u8,
) !ClsRegister {
    var cfg: config.Config = .{};
    cfg.budget_bytes = 64 * 1024;
    cfg.recency_tail_tokens = 16;

    const repo_owned = try a.dupe(u8, repo_id);
    errdefer a.free(repo_owned);

    const neo_payload = try a.dupe(u8, "neocortex-int8-lora-payload-v1");
    errdefer a.free(neo_payload);

    const toks = try a.alloc(u32, 24);
    errdefer a.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(500 + i);

    const spans = try a.alloc(hippocampus_mod.RetainedSpanMeta, 1);
    errdefer a.free(spans);
    var syms: [2][64]u8 = .{ @splat(0), @splat(0) };
    const sym0 = "CTR-8841";
    @memcpy(syms[0][0..sym0.len], sym0);
    spans[0] = .{
        .orig_tok_start = 10,
        .orig_tok_end = 18,
        .packed_start = 0,
        .packed_end = 8,
        .score = 225.0,
        .excess_bits = 64.0,
        .kind = .document_id,
        .is_critical = true,
        .symbol_count = 1,
        .symbols = syms,
        .symbol_lens = .{ @intCast(sym0.len), 0 },
        .digest = hippocampus_mod.computeTokensDigest(toks[0..8]),
        .generation = 1,
    };

    var sb: spill_mod.SpillBoundary = .{};
    sb.insertSymbol("EVICTED_OLD_KEY");
    sb.evicted_symbol_count = 1;
    sb.evicted_critical_count = 1;
    sb.excess_dropped_bits = 72.0;

    var salt: [32]u8 = @splat(0x5A);
    salt[0] = 0x11;
    salt[31] = 0xEE;

    var reg: ClsRegister = .{
        .cfg = cfg,
        .model_cfg_hash = 0xCAFE_BABE_1234_5678,
        .vocab_size = 151936,
        .generation = 3,
        .diff_updates_applied = 2,
        .repo_id = repo_owned,
        .repo_hmac_salt = salt,
        .repo_id_mac = @splat(0),
        .cartridge_hmac = @splat(0),
        .neocortex = .{
            .rank = 16,
            .alpha = 1.0,
            .target_count = 7,
            .payload = neo_payload,
        },
        .hippocampus = .{
            .tokens = toks,
            .episodic_end_pos = 8,
            .spans = spans,
            .spill = sb,
            .total_context_tokens = 4096,
        },
    };
    reg.sign(hmac_key);
    return reg;
}

test "NANOCLS1 cartridge serialize/deserialize round-trip and atomic file persistence" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x42);

    var reg = try makeTestRegister(gpa, "tenant-alpha/repo-1", key);
    defer reg.deinit(gpa);

    try reg.verify(key, "tenant-alpha/repo-1", 0xCAFE_BABE_1234_5678);
    try std.testing.expectEqual(
        @as(u64, reg.neocortex.payload.len) + reg.hippocampus.exactBytes(),
        reg.coldBytes(),
    );

    const blob = try serialize(gpa, &reg, key);
    defer gpa.free(blob);
    try std.testing.expectEqualStrings(magic, blob[0..8]);

    var restored = try deserialize(gpa, blob, key, "tenant-alpha/repo-1", 0xCAFE_BABE_1234_5678);
    defer restored.deinit(gpa);

    try std.testing.expectEqual(reg.model_cfg_hash, restored.model_cfg_hash);
    try std.testing.expectEqual(reg.vocab_size, restored.vocab_size);
    try std.testing.expectEqual(reg.generation, restored.generation);
    try std.testing.expectEqual(reg.diff_updates_applied, restored.diff_updates_applied);
    try std.testing.expectEqualStrings(reg.repo_id, restored.repo_id);
    try std.testing.expectEqualSlices(u8, reg.neocortex.payload, restored.neocortex.payload);
    try std.testing.expectEqualSlices(u32, reg.hippocampus.tokens, restored.hippocampus.tokens);
    try std.testing.expectEqual(reg.hippocampus.episodic_end_pos, restored.hippocampus.episodic_end_pos);
    try std.testing.expectEqual(reg.hippocampus.spans.len, restored.hippocampus.spans.len);
    try std.testing.expectEqualStrings("CTR-8841", restored.hippocampus.spans[0].symbolSlice(0));
    try std.testing.expect(restored.hippocampus.spill.containsSymbol("EVICTED_OLD_KEY"));
    try std.testing.expectEqual(reg.coldBytes(), restored.coldBytes());

    // Atomic save + load round-trip on disk.
    var tmp = "/tmp/nano-cls-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/reg.ncls", .{dir}, 0);
    defer {
        _ = unlink(path);
        gpa.free(path);
    }

    try saveAtomic(gpa, path, &reg, key);
    var from_disk = try loadFromFile(gpa, path, key, "tenant-alpha/repo-1", 0xCAFE_BABE_1234_5678);
    defer from_disk.deinit(gpa);
    try std.testing.expectEqualSlices(u32, reg.hippocampus.tokens, from_disk.hippocampus.tokens);
}

test "NANOCLS1 rejects tampered bytes, wrong key, cross-repo mismatch, and model hash mismatch" {
    const gpa = std.testing.allocator;
    const key: [32]u8 = @splat(0x7F);
    const wrong_key: [32]u8 = @splat(0x80);

    var reg = try makeTestRegister(gpa, "tenant-alpha/repo-1", key);
    defer reg.deinit(gpa);

    const blob = try serialize(gpa, &reg, key);
    defer gpa.free(blob);

    // 1. Wrong HMAC key fails closed before parsing sections.
    try std.testing.expectError(
        error.InvalidCartridgeHmac,
        deserialize(gpa, blob, wrong_key, "tenant-alpha/repo-1", reg.model_cfg_hash),
    );

    // 2. Single-bit tamper in header section offsets MUST fail HMAC before any offset parsing!
    {
        const tampered = try gpa.dupe(u8, blob);
        defer gpa.free(tampered);
        tampered[136] ^= 0xFF; // corrupt neo_offset
        try std.testing.expectError(
            error.InvalidCartridgeHmac,
            deserialize(gpa, tampered, key, "tenant-alpha/repo-1", reg.model_cfg_hash),
        );
    }

    // 3. Single-bit tamper in payload or trailing MAC fails closed.
    {
        const tampered = try gpa.dupe(u8, blob);
        defer gpa.free(tampered);
        tampered[tampered.len - 1] ^= 0x01;
        try std.testing.expectError(
            error.InvalidCartridgeHmac,
            deserialize(gpa, tampered, key, "tenant-alpha/repo-1", reg.model_cfg_hash),
        );
    }

    // 4. Cross-repo isolation mismatch fails closed!
    try std.testing.expectError(
        error.RepoIdMismatch,
        deserialize(gpa, blob, key, "tenant-beta/repo-2", reg.model_cfg_hash),
    );

    // 5. Model config hash mismatch fails closed!
    try std.testing.expectError(
        error.ModelHashMismatch,
        deserialize(gpa, blob, key, "tenant-alpha/repo-1", 0xDEAD_BEEF_0000_0001),
    );

    // 6. In-memory register tamper fails verify()!
    reg.hippocampus.tokens[0] ^= 0x1;
    try std.testing.expectError(
        error.InvalidCartridgeHmac,
        reg.verify(key, "tenant-alpha/repo-1", reg.model_cfg_hash),
    );
}
