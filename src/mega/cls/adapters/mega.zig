//! Native `src/mega/` Megakernel CLS Adapter (`MegaAdapter`).
//!
//! Wraps `exec.Engine` + optional `dflash2.Draft` (`--dflash <draft_dir>`) +
//! `sample.Sampler` (supporting zero-overhead GPU greedy decode as well as full
//! host sampling with temperature/top-k/top-p/min-p/penalties/DRY/loop-breaker).
//!
//! Supports all 6 native `src/mega/` model families (`lfm3`, `lfm2`, `qwen3_5`,
//! `qwen4_moe`, `nanbeige`, `inkling2_loop`) with tight CLS batch (`<= 512`) and
//! `engine_context` sizing (`>= 2048` instead of `4096`) and O(1) zero-clone
//! horizon-only `.ring` checkpoint rollback.
const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("../adapter.zig");
const config = @import("../config.zig");
const plan = @import("../plan.zig");
const router_mod = @import("../router.zig");
const session_mod = @import("../session.zig");

const exec = @import("../../exec.zig");
const gpu = @import("../../gpu.zig");
const io = @import("../../io.zig");
const ir = @import("../../ir.zig");
const loader = @import("../../loader.zig");
const presets = @import("../../presets.zig");
const Knobs = @import("../../knobs.zig").Knobs;
const tokenizer_mod = @import("../../tokenizer.zig");
const dflash2 = @import("../../dflash2.zig");
const sample_mod = @import("../../sample.zig");
const weights = @import("weights");
const metal = weights.metal;

const Allocator = std.mem.Allocator;

/// Tight default batch cap for CLS / sink-recent modes when `--knobs` is not overridden.
/// Still drives full `mlx_prefill` MMA kernels at 512-row chunks while cutting LFM3's
/// 18 `.ring` buffers from ~265 MiB down to ~66 MiB!
pub const cls_default_batch_cap: u32 = 512;

/// Compute tight O(1) `engine_context` for CLS / sink-recent modes.
pub fn computeClsEngineContext(
    max_context: u32,
    hippo_cap: u32,
    max_query_tokens: u32,
    max_gen_tokens: u32,
) u32 {
    const bounded: u32 = @max(@as(u32, 2048), hippo_cap +| max_query_tokens +| max_gen_tokens +| 128);
    return @min(max_context, bounded);
}

pub const Options = struct {
    model_dir: []const u8,
    knobs_arg: ?[]const u8 = null,
    knob_flags: []const []const u8 = &.{},
    dflash_dir: ?[]const u8 = null,
    is_full_kv: bool = false,
    requested_context: u32 = 4096,
    hippo_cap: u32 = plan.default_max_hippo_tokens,
    max_query_tokens: u32 = 512,
    max_gen_tokens: u32 = 32,
    full_kv_required_context: u32 = 0,
    explicit_context: ?u32 = null,
};

pub const MegaAdapter = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    model_type: []const u8,
    model_cfg_hash: u64,
    ctx: metal.Context,
    store: weights.Store,
    program: ir.Program,
    engine: exec.Engine,
    tok: tokenizer_mod.Tokenizer,
    draft: ?*dflash2.Draft = null,
    active_ckpt: ?session_mod.ClsSessionCheckpoint = null,
    active_draft_ckpt: []u8 = &.{},
    active_prefix_tokens: []u32 = &.{},
    metal_idle_bytes: u64,
    metal_recommended_max_bytes: u64,

    pub fn create(
        gpa: Allocator,
        opts: Options,
        tok_opt: ?tokenizer_mod.Tokenizer,
    ) !*MegaAdapter {
        const self = try gpa.create(MegaAdapter);
        errdefer gpa.destroy(self);

        self.* = .{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .model_type = "",
            .model_cfg_hash = 0,
            .ctx = undefined,
            .store = undefined,
            .program = undefined,
            .engine = undefined,
            .tok = undefined,
            .draft = null,
            .active_ckpt = null,
            .active_draft_ckpt = &.{},
            .active_prefix_tokens = &.{},
            .metal_idle_bytes = 0,
            .metal_recommended_max_bytes = 0,
        };
        errdefer self.arena.deinit();

        const a = self.arena.allocator();

        const cfg_path = try std.fs.path.join(a, &.{ opts.model_dir, "config.json" });
        const cfg_bytes = try loader.readFile(a, cfg_path);
        const model_type = try exec.modelType(a, cfg_bytes);
        self.model_type = model_type;
        self.model_cfg_hash = std.hash.Wyhash.hash(0, cfg_bytes);

        var knobs: Knobs = blk: {
            const json_bytes = if (opts.knobs_arg) |arg|
                presets.byName(arg) orelse try loader.readFile(a, arg)
            else if (builtin.os.tag != .ios and (std.mem.eql(u8, model_type, "lfm3") or std.mem.eql(u8, model_type, "lfm2")))
                presets.mlx_prefill
            else
                presets.defaultJsonForModel(model_type);
            break :blk try Knobs.parseJson(a, json_bytes);
        };
        // Tight batch cap for CLS / sink-recent when user did not explicitly override `--knobs`.
        if (!opts.is_full_kv and opts.knobs_arg == null) {
            knobs.batch = @min(knobs.batch, cls_default_batch_cap);
        }
        for (opts.knob_flags) |kv| {
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return error.InvalidKnob;
            try knobs.set(kv[0..eq], kv[eq + 1 ..]);
        }
        try knobs.validate();

        // Use `gpu.open()` so full kernel library (including `m1_opt.metal` for LFM3 and DFlash2)
        // is always available across all `src/mega/` frontends.
        self.ctx = try gpu.open();
        errdefer self.ctx.deinit();

        self.store = try weights.Store.init(a, self.ctx, opts.model_dir, try exec.quantGroup(a, cfg_bytes));
        errdefer self.store.deinit();

        self.program = try loader.buildProgram(gpa, a, opts.model_dir, &self.store, .{});
        errdefer self.program.deinit();

        // Baseline idle Metal allocation: model weights mapped/resident, ZERO KV allocated yet.
        self.metal_idle_bytes = self.ctx.currentAllocatedSize();
        self.metal_recommended_max_bytes = self.ctx.recommendedWorkingSetSize();

        const engine_context: u32 = if (opts.explicit_context) |ec|
            @min(self.program.meta.max_context, ec)
        else if (opts.is_full_kv)
            @min(self.program.meta.max_context, @max(opts.requested_context, opts.full_kv_required_context))
        else
            computeClsEngineContext(
                self.program.meta.max_context,
                opts.hippo_cap,
                opts.max_query_tokens,
                opts.max_gen_tokens,
            );

        self.engine = try exec.Engine.init(gpa, &self.program, self.ctx, &self.store, knobs, engine_context);
        errdefer self.engine.deinit();

        if (opts.dflash_dir) |dd| {
            self.draft = try dflash2.Draft.init(gpa, &self.engine, dd);
        }
        errdefer if (self.draft) |d| d.deinit();

        self.tok = if (tok_opt) |t| t else try adapter_mod.loadTokenizerFromDir(gpa, a, opts.model_dir);
        return self;
    }

    pub fn destroy(self: *MegaAdapter) void {
        if (self.active_ckpt) |*ck| {
            ck.deinit();
            self.active_ckpt = null;
        }
        if (self.active_draft_ckpt.len > 0) {
            self.gpa.free(self.active_draft_ckpt);
            self.active_draft_ckpt = &.{};
        }
        if (self.active_prefix_tokens.len > 0) {
            self.gpa.free(self.active_prefix_tokens);
            self.active_prefix_tokens = &.{};
        }
        if (self.draft) |d| {
            d.deinit();
            self.draft = null;
        }
        self.engine.d2Settle() catch {};
        self.engine.deinit();
        self.tok.deinit();
        self.program.deinit();
        self.store.deinit();
        self.ctx.deinit();
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    pub fn adapter(self: *MegaAdapter) adapter_mod.ClsAdapter {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    pub fn modelInfo(self: *const MegaAdapter) adapter_mod.ModelInfo {
        return .{
            .model_type = self.model_type,
            .backend = .mega,
            .vocab_size = self.program.meta.vocab,
            .max_context = self.program.meta.max_context,
            .model_cfg_hash = self.model_cfg_hash,
            .supports_zero_clone_rollback = true,
            .supports_logits_dump = true,
            .dflash_enabled = self.draft != null,
        };
    }

    pub fn runWarmup(self: *MegaAdapter) !void {
        const warm_len: usize = @min(@as(usize, 16), @as(usize, self.engine.batch));
        if (warm_len == 0 or warm_len + 1 > @as(usize, self.engine.context)) return;
        var buf: [16]u32 = @splat(0);
        self.engine.reset();
        if (self.draft) |d| try d.syncClsState(self.engine.ctx, 0, true);
        try self.engine.forward(buf[0..warm_len], @intCast(warm_len - 1));
        const tok0 = try self.engine.next(@intCast(warm_len - 1));
        try self.engine.forward(&.{tok0}, 0);
        _ = try self.engine.next(0);
        self.engine.reset();
    }

    pub fn runTelemetryPass(
        self: *MegaAdapter,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) !adapter_mod.TelemetryPassResult {
        const L = tokens.len;
        const vocab = self.program.meta.vocab;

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
        if (L == 0) {
            return .{
                .telemetry = telemetry,
                .prefill_ms = 0.0,
                .prefill_tok_s = 0.0,
                .peak_metal_bytes = self.ctx.currentAllocatedSize(),
            };
        }

        const noise_chunks = try router_mod.precheckNoiseChunks(gpa, cls_cfg, spans, source_bytes);
        defer gpa.free(noise_chunks);

        const cs: usize = @max(@as(usize, 1), @as(usize, cls_cfg.chunk_size));
        const step_cap: usize = @max(@as(usize, 1), @min(@as(usize, self.engine.context), @min(@as(usize, self.engine.batch), cs)));

        const next_targets = try gpa.alloc(u32, step_cap);
        defer gpa.free(next_targets);
        const chunk_stats = try gpa.alloc(router_mod.TelemetryRow, step_cap);
        defer gpa.free(chunk_stats);

        const max_ent_bits: f32 = @floatCast(@log2(@as(f64, @floatFromInt(@max(vocab, 2)))));

        try self.engine.d2Settle();
        self.engine.reset();

        const t_pre0 = try io.now();
        var peak_metal: u64 = self.ctx.currentAllocatedSize();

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

            // Evaluate the exact noise->clean boundary token `pos` via 1 prefix token `pos - 1`
            // so `telemetry[pos]` is NEVER left at 0.0.
            if (just_skipped_noise and pos > 0) {
                if (@as(u64, self.engine.position) + 1 > @as(u64, self.engine.context)) {
                    self.engine.reset();
                }
                var pfx_tgt = [1]u32{tokens[pos]};
                var pfx_stat: [1]router_mod.TelemetryRow = undefined;
                _ = try self.engine.forwardClsTelemetry(
                    tokens[pos - 1 ..][0..1],
                    &pfx_tgt,
                    null,
                    &pfx_stat,
                );
                telemetry[pos] = pfx_stat[0];
                peak_metal = @max(peak_metal, self.ctx.currentAllocatedSize());
                just_skipped_noise = false;
            }

            // Stop before the next pure-noise chunk boundary so clean & pure-noise never mix.
            var run_end: usize = L;
            var scan_ci = ci + 1;
            while (scan_ci < noise_chunks.len) : (scan_ci += 1) {
                if (noise_chunks[scan_ci]) {
                    run_end = @min(L, scan_ci * cs);
                    break;
                }
            }

            const n = @min(step_cap, run_end - pos);
            // Bounded O(1) rolling KV window during Stage-1 prefill so peak Metal memory stays O(1).
            if (@as(u64, self.engine.position) + @as(u64, n) > @as(u64, self.engine.context)) {
                self.engine.reset();
                const max_ov = @as(usize, self.engine.context) - n;
                const overlap_start = @max(last_clean_start, pos -| 256);
                const clean_avail = pos -| overlap_start;
                const overlap: usize = @min(clean_avail, max_ov);
                var ov_off: usize = 0;
                while (ov_off < overlap) {
                    const ov_n = @min(@as(usize, self.engine.batch), overlap - ov_off);
                    try self.engine.forward(tokens[pos - overlap + ov_off ..][0..ov_n], @intCast(ov_n));
                    ov_off += ov_n;
                }
            }

            for (0..n) |r| {
                next_targets[r] = if (pos + r + 1 < L) tokens[pos + r + 1] else 0xFFFFFFFF;
            }

            _ = try self.engine.forwardClsTelemetry(
                tokens[pos..][0..n],
                next_targets[0..n],
                null,
                chunk_stats[0..n],
            );
            for (0..n) |r| {
                if (pos + r + 1 < L) {
                    telemetry[pos + r + 1] = chunk_stats[r];
                }
            }
            peak_metal = @max(peak_metal, self.ctx.currentAllocatedSize());
            pos += n;
        }

        // Release temporary Stage-1 GPU scratch buffers immediately!
        self.engine.releaseClsTempBuffers();

        const prefill_ms = ((try io.now()) - t_pre0) * 1000.0;
        const prefill_tok_s = if (prefill_ms > 0.0)
            @as(f64, @floatFromInt(L)) / (prefill_ms / 1000.0)
        else
            0.0;

        return .{
            .telemetry = telemetry,
            .prefill_ms = prefill_ms,
            .prefill_tok_s = prefill_tok_s,
            .peak_metal_bytes = peak_metal,
        };
    }

    pub fn preparePrefix(
        self: *MegaAdapter,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) !adapter_mod.PreparePrefixResult {
        _ = gpa;
        if (prefix_tokens.len > self.engine.context) return error.ContextExhausted;

        if (self.active_ckpt) |*ck| {
            ck.deinit();
            self.active_ckpt = null;
        }
        if (self.active_draft_ckpt.len > 0) {
            self.gpa.free(self.active_draft_ckpt);
            self.active_draft_ckpt = &.{};
        }
        if (self.active_prefix_tokens.len > 0) {
            self.gpa.free(self.active_prefix_tokens);
            self.active_prefix_tokens = &.{};
        }

        const t0 = try io.now();
        try self.engine.d2Settle();
        self.engine.reset();

        var peak_metal: u64 = self.ctx.currentAllocatedSize();
        if (self.draft) |d| {
            try d.syncClsState(self.engine.ctx, 0, true);
            if (prefix_tokens.len > 0) {
                _ = try d.prefill(&self.engine, prefix_tokens);
            }
            peak_metal = @max(peak_metal, self.ctx.currentAllocatedSize());
            if (!metal.is_cuda) {
                self.active_draft_ckpt = try d.serializeCartridge(self.gpa);
            }
        } else {
            var off: usize = 0;
            while (off < prefix_tokens.len) {
                const n = @min(@as(usize, self.engine.batch), prefix_tokens.len - off);
                try self.engine.forward(prefix_tokens[off..][0..n], @intCast(n));
                peak_metal = @max(peak_metal, self.ctx.currentAllocatedSize());
                off += n;
            }
        }

        var ckpt = try session_mod.captureCheckpoint(self.gpa, &self.engine);
        ckpt.hippo_prefill_calls = 1;
        ckpt.last_materialize_ms = ((try io.now()) - t0) * 1000.0;
        self.active_ckpt = ckpt;

        if (prefix_tokens.len > 0) {
            self.active_prefix_tokens = try self.gpa.dupe(u32, prefix_tokens);
        }

        const post_mat = self.ctx.currentAllocatedSize();
        return .{
            .materialize_ms = ckpt.last_materialize_ms,
            .peak_metal_bytes = peak_metal,
            .warm_live_bytes = self.engine.warmLiveKvBytes() + ckpt.saved_bytes,
            .post_mat_metal_bytes = post_mat,
        };
    }

    pub fn clearActiveCheckpoint(self: *MegaAdapter) void {
        if (self.active_ckpt) |*ck| {
            ck.deinit();
            self.active_ckpt = null;
        }
        if (self.active_draft_ckpt.len > 0) {
            self.gpa.free(self.active_draft_ckpt);
            self.active_draft_ckpt = &.{};
        }
        if (self.active_prefix_tokens.len > 0) {
            self.gpa.free(self.active_prefix_tokens);
            self.active_prefix_tokens = &.{};
        }
    }

    pub fn rollbackPrefix(self: *MegaAdapter) !f64 {
        if (self.active_ckpt == null) return error.NoActiveCheckpoint;
        const rb_us = try session_mod.rollbackToHippocampus(&self.engine, &self.active_ckpt.?);
        if (self.draft) |d| {
            const hippo_pos = self.active_ckpt.?.hippo_pos;
            if (self.active_draft_ckpt.len > 0) {
                try self.engine.ctx.finish();
                try d.loadCartridgeFromBytes(self.active_draft_ckpt, hippo_pos);
            } else {
                try d.syncClsState(self.engine.ctx, hippo_pos, true);
            }
        }
        return rb_us;
    }

    fn isEos(self: *const MegaAdapter, token: u32) bool {
        return std.mem.indexOfScalar(u32, self.program.meta.eos, token) != null;
    }

    pub fn generateTokens(
        self: *MegaAdapter,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) !adapter_mod.GenerateResult {
        try req.sample.validate();
        const vocab = self.program.meta.vocab;
        const q_in: []const u32 = if (req.query_tokens.len > 0) req.query_tokens else &[_]u32{0};

        if (@as(u64, self.engine.position) + @as(u64, q_in.len) > @as(u64, self.engine.context)) {
            return error.ContextExhausted;
        }

        // 1. Query prefill (computing logits on final query row).
        const t_qp0 = try io.now();
        var last_row: u32 = 0;
        if (self.draft) |d| {
            const pf = try d.prefill(&self.engine, q_in);
            last_row = pf.last_row;
        } else {
            var off: usize = 0;
            while (off < q_in.len) {
                const n = @min(@as(usize, self.engine.batch), q_in.len - off);
                const is_last = off + n == q_in.len;
                try self.engine.forward(q_in[off..][0..n], if (is_last) @intCast(n - 1) else @intCast(n));
                last_row = @intCast(n - 1);
                off += n;
            }
        }
        const query_prefill_ms = ((try io.now()) - t_qp0) * 1000.0;

        // Capture exact first-step logits before decode mutates the arena.
        var first_logits: ?[]f32 = null;
        errdefer if (first_logits) |fl| gpa.free(fl);
        if (req.capture_first_logits) {
            const raw_logits = try self.engine.logits(last_row);
            if (raw_logits.len < vocab) return error.InvalidLogitsLength;
            first_logits = try gpa.dupe(f32, raw_logits[0..vocab]);
        }

        // 2. Decode up to `req.max_tokens` (DFlash2 speculative, GPU greedy, or Sampler + DRY).
        var gen_ids: std.ArrayList(u32) = .empty;
        defer gen_ids.deinit(gpa);

        const use_sampler = !req.sample.greedy();
        var sampler_opt: ?sample_mod.Sampler = null;
        defer if (sampler_opt) |*s| s.deinit(gpa);
        if (use_sampler) {
            var smp = try sample_mod.Sampler.init(gpa, req.sample, vocab);
            const prefix_obs = if (req.prefix_tokens.len > 0) req.prefix_tokens else self.active_prefix_tokens;
            if (prefix_obs.len > 0) smp.observe(prefix_obs);
            smp.observe(q_in);
            sampler_opt = smp;
        }

        const t_dec0 = try io.now();
        var decode_steps: u32 = 0;
        if (req.max_tokens > 0) {
            if (self.draft) |d| {
                const first_tok: u32 = if (sampler_opt) |*smp| blk: {
                    const raw_l = try self.engine.logits(last_row);
                    break :blk try smp.sample(gpa, raw_l[0..vocab]);
                } else try self.engine.next(last_row);

                if (!self.isEos(first_tok)) {
                    const out_buf = try gpa.alloc(u32, req.max_tokens);
                    defer gpa.free(out_buf);
                    const dres = try d.decodeGreedy(&self.engine, first_tok, out_buf, .{
                        .stop_on_eos = true,
                        .commit_all = false,
                        .sampler = if (sampler_opt) |*smp| smp else null,
                        .sampler_gpa = if (sampler_opt != null) gpa else null,
                    });
                    var keep_n = dres.count;
                    if (keep_n > 0 and self.isEos(out_buf[keep_n - 1])) keep_n -= 1;
                    try gen_ids.appendSlice(gpa, out_buf[0..keep_n]);
                    decode_steps = if (keep_n > 1) @intCast(keep_n - 1) else 0;
                }
            } else if (sampler_opt) |*smp| {
                const first_logits_row = try self.engine.logits(last_row);
                const first_tok = try smp.sample(gpa, first_logits_row[0..vocab]);
                if (!self.isEos(first_tok)) {
                    smp.observeGenerated(&.{first_tok});
                    try gen_ids.append(gpa, first_tok);
                    var step: u32 = 1;
                    var cur_tok = first_tok;
                    while (step < req.max_tokens) : (step += 1) {
                        if (self.engine.position >= self.engine.context) break;
                        try self.engine.forward(&.{cur_tok}, 0);
                        decode_steps += 1;
                        const row_logits = try self.engine.logits(0);
                        const next_tok = try smp.sample(gpa, row_logits[0..vocab]);
                        if (self.isEos(next_tok)) break;
                        smp.observeGenerated(&.{next_tok});
                        try gen_ids.append(gpa, next_tok);
                        cur_tok = next_tok;
                    }
                }
            } else {
                const first_tok = try self.engine.next(last_row);
                if (!self.isEos(first_tok)) {
                    try gen_ids.append(gpa, first_tok);
                    var step: u32 = 1;
                    var cur_tok = first_tok;
                    while (step < req.max_tokens) : (step += 1) {
                        if (self.engine.position >= self.engine.context) break;
                        try self.engine.forward(&.{cur_tok}, 0);
                        decode_steps += 1;
                        const next_tok = try self.engine.next(0);
                        if (self.isEos(next_tok)) break;
                        try gen_ids.append(gpa, next_tok);
                        cur_tok = next_tok;
                    }
                }
            }
        }
        const decode_ms = ((try io.now()) - t_dec0) * 1000.0;
        try self.engine.d2DiscardAhead();

        var decoded_text: std.ArrayList(u8) = .empty;
        errdefer decoded_text.deinit(gpa);
        if (gen_ids.items.len > 0) {
            try self.tok.decode(gpa, gen_ids.items, true, &decoded_text);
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

    pub fn memoryStats(self: *const MegaAdapter) adapter_mod.MemoryStats {
        const saved: u64 = if (self.active_ckpt) |ck| ck.saved_bytes else 0;
        return .{
            .warm_live_bytes = self.engine.warmLiveKvBytes() + saved,
            .metal_idle_bytes = self.metal_idle_bytes,
            .metal_current_bytes = self.ctx.currentAllocatedSize(),
            .metal_recommended_max_bytes = self.metal_recommended_max_bytes,
            .phys_footprint_bytes = metal.physFootprintBytes(),
        };
    }

    // ---- ClsAdapter VTable thunks ----

    fn vtInfo(ptr: *anyopaque) adapter_mod.ModelInfo {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn vtTokenizer(ptr: *anyopaque) *const tokenizer_mod.Tokenizer {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return &self.tok;
    }

    fn vtWarmup(ptr: *anyopaque) anyerror!void {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.runWarmup();
    }

    fn vtRunTelemetry(
        ptr: *anyopaque,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) anyerror!adapter_mod.TelemetryPassResult {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.runTelemetryPass(gpa, cls_cfg, tokens, spans, source_bytes);
    }

    fn vtPreparePrefix(
        ptr: *anyopaque,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) anyerror!adapter_mod.PreparePrefixResult {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.preparePrefix(gpa, prefix_tokens);
    }

    fn vtRollback(ptr: *anyopaque) anyerror!f64 {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.rollbackPrefix();
    }

    fn vtGenerate(
        ptr: *anyopaque,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) anyerror!adapter_mod.GenerateResult {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.generateTokens(gpa, req);
    }

    fn vtMemoryStats(ptr: *anyopaque) adapter_mod.MemoryStats {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
        return self.memoryStats();
    }

    fn vtDeinit(ptr: *anyopaque) void {
        const self: *MegaAdapter = @ptrCast(@alignCast(ptr));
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
// Unit & Headless Metal Tests
// ---------------------------------------------------------------------------

test "computeClsEngineContext tightly bounds CLS context at 2048 minimum" {
    try std.testing.expectEqual(@as(u32, 2048), computeClsEngineContext(131072, 1536, 128, 32));
    try std.testing.expectEqual(@as(u32, 2560), computeClsEngineContext(131072, 2048, 352, 32));
    try std.testing.expectEqual(@as(u32, 1024), computeClsEngineContext(1024, 1536, 128, 32));
}

test "Metal mk_cls_stage1_telemetry matches exact CPU f64 (nll_bits, entropy_bits, p1..p4)" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    const M: u32 = 5;
    const V: u32 = 1031;
    const stride: u32 = 1040;
    const x_off: u32 = 7;

    const logits_buf = try ctx.alloc(x_off + M * stride);
    defer logits_buf.deinit();
    const targets_buf = try ctx.alloc(M);
    defer targets_buf.deinit();
    const out_buf = try ctx.alloc(M * 6);
    defer out_buf.deinit();

    var prng = std.Random.DefaultPrng.init(314159);
    const lf = logits_buf.floats();
    @memset(lf, 0.0);
    for (0..M) |row| {
        const base = x_off + row * stride;
        for (0..V) |v| {
            lf[base + v] = prng.random().floatNorm(f32) * 2.5 - 1.0;
        }
        if (row == 1) {
            lf[base + 11] = 9.5;
            lf[base + 777] = 9.5;
            lf[base + 500] = 8.25;
        } else if (row == 2) {
            lf[base + 42] = 25.0;
        }
    }

    const targets = targets_buf.structs(u32);
    targets[0] = 0;
    targets[1] = 777;
    targets[2] = 42;
    targets[3] = V - 1;
    targets[4] = 0xFFFFFFFF;

    try exec.Engine.dispatchClsStage1Telemetry(ctx, logits_buf, targets_buf, out_buf, M, V, x_off, stride, 0, 6, 0);
    try ctx.finish();

    const gpu_out = out_buf.floats();
    const log2e: f64 = 1.44269504088896340736;
    const sorted = try gpa.alloc(f64, V);
    defer gpa.free(sorted);

    for (0..M) |row| {
        const base = x_off + row * stride;
        var max_v: f64 = -std.math.inf(f64);
        for (0..V) |v| {
            const val: f64 = lf[base + v];
            sorted[v] = val;
            if (val > max_v) max_v = val;
        }
        std.mem.sort(f64, sorted, {}, std.sort.desc(f64));

        var sum_exp: f64 = 0.0;
        var sum_ve: f64 = 0.0;
        for (0..V) |v| {
            const diff = @as(f64, lf[base + v]) - max_v;
            const e = @exp(diff);
            sum_exp += e;
            sum_ve += diff * e;
        }
        const log_se = @log(sum_exp);
        const h_bits = @max(0.0, (log_se - sum_ve / sum_exp) * log2e);
        const tgt = targets[row];
        const nll_bits: f64 = if (tgt < V)
            @max(0.0, (max_v + log_se - @as(f64, lf[base + tgt])) * log2e)
        else
            0.0;

        const expected = [6]f64{
            nll_bits,
            h_bits,
            @exp(sorted[0] - max_v) / sum_exp,
            @exp(sorted[1] - max_v) / sum_exp,
            @exp(sorted[2] - max_v) / sum_exp,
            @exp(sorted[3] - max_v) / sum_exp,
        };
        for (0..6) |k| {
            const diff = @abs(expected[k] - @as(f64, gpu_out[row * 6 + k]));
            try std.testing.expect(diff < 1e-4);
        }
    }
}
