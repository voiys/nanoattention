//! End-to-end Ideogram 4.6 dev inference pipeline matching `pipeline_ideogram4_6.py` verbatim.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const image = @import("image.zig");
const scheduler = @import("scheduler.zig");
const text_encoder = @import("text_encoder.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vae = @import("vae.zig");
const weights = @import("weights.zig");
const metal = weights.metal;

extern "c" fn mkdir([*:0]const u8, u16) c_int;

pub fn monoMs() f64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0.0;
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}

pub const LoadOptions = struct {
    unpack_fp8: ?bool = null,
};

pub const Options = struct {
    width: ?u32 = null,
    height: ?u32 = null,
    num_steps: u32 = 12,
    mu: f64 = 1.25,
    std: f64 = 2.25,
    alpha: f64 = 0.25,
    seed: u64 = 0,
    snapback: bool = true,
    z0_file: ?[]const u8 = null,
    dump_dir: ?[]const u8 = null,
    override_tokens_file: ?[]const u8 = null,
    override_llm_file: ?[]const u8 = null,
    teacache: f32 = 0.0,
    strength: f32 = 1.0,
    init_image: ?image.ImageRGB = null,
    mask: ?image.MaskGray = null,
    num_images: u32 = 1,
    hires_width: ?u32 = null,
    hires_height: ?u32 = null,
    hires_steps: u32 = 6,
    hires_strength: f32 = 0.45,
    profile: bool = false,
};

pub const Timings = struct {
    text_ms: f64 = 0.0,
    ref_vae_ms: f64 = 0.0,
    dit_ms: f64 = 0.0,
    vae_decode_ms: f64 = 0.0,
    snapback_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    num_steps: u32 = 0,
    teacache_skipped: u32 = 0,
};

pub const Result = struct {
    image: image.ImageRGB,
    timings: Timings,

    pub fn deinit(self: *Result, gpa: std.mem.Allocator) void {
        self.image.deinit(gpa);
        self.* = undefined;
    }
};

pub const BatchResult = struct {
    images: []image.ImageRGB,
    timings: Timings,

    pub fn deinit(self: *BatchResult, gpa: std.mem.Allocator) void {
        for (self.images) |*img| img.deinit(gpa);
        gpa.free(self.images);
        self.* = undefined;
    }
};

const RefGrid = struct {
    grid_h: u32,
    grid_w: u32,
};

pub const Ideogram4_6Pipeline = struct {
    allocator: std.mem.Allocator,
    ctx: metal.Context,
    pipe_cfg: config.PipelineConfig,
    dit_cfg: config.Ideogram4_6Config,
    vae_cfg: config.AutoEncoderParams,
    text_cfg: config.Qwen3VLTextConfig,
    dit_store: weights.Store,
    vae_store: weights.Store,
    text_store: weights.Store,
    transformer: dit.Ideogram4_6Transformer,
    autoencoder: vae.Flux2VAE,
    encoder: text_encoder.Qwen3VLTextEncoder,
    tokenizer: tokenizer_mod.Tokenizer,
    ws: ?dit.ForwardWorkspace = null,

    /// Loads transformer, VAE, Qwen3-VL text encoder, and tokenizer from `model_dir`.
    /// Caller owns `ctx` and must keep it alive until after `deinit()`.
    pub fn load(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        model_dir: []const u8,
        pipe_cfg: config.PipelineConfig,
    ) !Ideogram4_6Pipeline {
        return loadWithOptions(gpa, ctx, model_dir, pipe_cfg, .{});
    }

    /// Loads the pipeline with explicit transformer load options (e.g. FP8 unpacking override).
    pub fn loadWithOptions(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        model_dir: []const u8,
        pipe_cfg: config.PipelineConfig,
        load_opts: LoadOptions,
    ) !Ideogram4_6Pipeline {
        const dit_dir = try std.fs.path.join(gpa, &.{ model_dir, "transformer" });
        defer gpa.free(dit_dir);
        const vae_dir = try std.fs.path.join(gpa, &.{ model_dir, "vae" });
        defer gpa.free(vae_dir);
        const text_dir = try std.fs.path.join(gpa, &.{ model_dir, "text_encoder" });
        defer gpa.free(text_dir);
        const tok_path = try std.fs.path.join(gpa, &.{ model_dir, "tokenizer", "tokenizer.json" });
        defer gpa.free(tok_path);

        const dit_cfg = try loadConfig(config.Ideogram4_6Config, gpa, dit_dir, config.parseTransformerConfig);
        const vae_cfg = try loadConfig(config.AutoEncoderParams, gpa, vae_dir, config.parseAutoEncoderConfig);
        const text_cfg = try loadConfig(config.Qwen3VLTextConfig, gpa, text_dir, config.parseQwen3VLTextConfig);

        var dit_store = try weights.Store.openIndexedOrSingle(
            gpa,
            ctx,
            dit_dir,
            "diffusion_pytorch_model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors",
        );
        errdefer dit_store.deinit();
        try dit_store.resident(ctx);

        var vae_store = try weights.Store.openIndexedOrSingle(
            gpa,
            ctx,
            vae_dir,
            "diffusion_pytorch_model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors",
        );
        errdefer vae_store.deinit();
        try vae_store.resident(ctx);

        var text_store = try weights.Store.openIndexedOrSingle(
            gpa,
            ctx,
            text_dir,
            "model.safetensors.index.json",
            "model.safetensors",
        );
        errdefer text_store.deinit();
        try text_store.resident(ctx);

        var transformer = try dit.Ideogram4_6Transformer.loadWithOptions(
            gpa,
            ctx,
            dit_cfg,
            &dit_store,
            .{ .unpack_fp8 = load_opts.unpack_fp8 },
        );
        errdefer transformer.deinit();

        var autoencoder = try vae.Flux2VAE.load(gpa, ctx, vae_cfg, &vae_store);
        errdefer autoencoder.deinit();

        var encoder = try text_encoder.Qwen3VLTextEncoder.load(gpa, ctx, text_cfg, &text_store);
        errdefer encoder.deinit();

        const tok_map = try metal.Mapping.open(gpa, tok_path);
        defer tok_map.deinit();
        var tokenizer = try tokenizer_mod.Tokenizer.init(gpa, tok_map.bytes);
        errdefer tokenizer.deinit();

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .pipe_cfg = pipe_cfg,
            .dit_cfg = dit_cfg,
            .vae_cfg = vae_cfg,
            .text_cfg = text_cfg,
            .dit_store = dit_store,
            .vae_store = vae_store,
            .text_store = text_store,
            .transformer = transformer,
            .autoencoder = autoencoder,
            .encoder = encoder,
            .tokenizer = tokenizer,
            .ws = null,
        };
    }

    /// Returns a persistent DiT workspace large enough for `total_seq_len`, growing lazily.
    pub fn ensureWorkspace(self: *Ideogram4_6Pipeline, total_seq_len: u32) !*dit.ForwardWorkspace {
        if (self.ws) |*w| {
            if (total_seq_len <= w.max_seq_len) return w;
            try gpu.finish(self.ctx);
            w.deinit();
            self.ws = null;
        }
        self.ws = try self.transformer.createWorkspace(self.ctx, total_seq_len);
        return &self.ws.?;
    }

    /// Finishes GPU work before releasing workspace, model buffers, and unmapping weight stores.
    pub fn deinit(self: *Ideogram4_6Pipeline) void {
        gpu.finish(self.ctx) catch {};
        if (self.ws) |*w| {
            w.deinit();
            self.ws = null;
        }
        self.tokenizer.deinit();
        self.encoder.deinit();
        self.autoencoder.deinit();
        self.transformer.deinit();
        self.text_store.deinit();
        self.vae_store.deinit();
        self.dit_store.deinit();
        self.* = undefined;
    }

    pub fn generate(
        self: *Ideogram4_6Pipeline,
        gpa: std.mem.Allocator,
        prompt: []const u8,
        ref_images: []const image.ImageRGB,
        opts: Options,
    ) !Result {
        if (opts.num_images != 1) return error.InvalidNumImages;
        const batch = try self.generateBatch(gpa, prompt, ref_images, opts);
        const img = batch.images[0];
        const timings = batch.timings;
        gpa.free(batch.images);
        return .{ .image = img, .timings = timings };
    }

    pub fn generateBatch(
        self: *Ideogram4_6Pipeline,
        gpa: std.mem.Allocator,
        prompt: []const u8,
        ref_images: []const image.ImageRGB,
        opts: Options,
    ) !BatchResult {
        if (opts.num_steps == 0) return error.InvalidNumSteps;
        if (opts.num_images < 1 or opts.num_images > 4) return error.InvalidNumImages;
        if (!std.math.isFinite(opts.mu) or !std.math.isFinite(opts.std) or !std.math.isFinite(opts.alpha) or opts.std <= 0.0) {
            return error.InvalidSamplerParams;
        }
        if (!std.math.isFinite(opts.teacache) or opts.teacache < 0.0) return error.InvalidTeaCache;
        if (!std.math.isFinite(opts.strength) or !(opts.strength > 0.0 and opts.strength <= 1.0)) {
            return error.InvalidStrength;
        }
        if (opts.strength < 1.0 and opts.init_image == null) return error.MissingInitImage;
        if (opts.z0_file != null and opts.num_images > 1) return error.UnsupportedZ0Batch;

        if (opts.hires_width != null or opts.hires_height != null) {
            if ((opts.hires_width == null) != (opts.hires_height == null)) return error.IncompleteSize;
            if (opts.hires_steps == 0) return error.InvalidNumSteps;
            if (!std.math.isFinite(opts.hires_strength) or !(opts.hires_strength > 0.0 and opts.hires_strength <= 1.0)) {
                return error.InvalidStrength;
            }
            const ref_sizes = try gpa.alloc(config.Size, ref_images.len);
            defer gpa.free(ref_sizes);
            for (ref_images, 0..) |ref, i| {
                ref_sizes[i] = .{ .width = ref.width, .height = ref.height };
            }
            _ = try config.checkSizes(self.pipe_cfg, ref_sizes, opts.hires_width, opts.hires_height);

            const t_all0 = monoMs();
            var s1_opts = opts;
            s1_opts.hires_width = null;
            s1_opts.hires_height = null;
            var stage1 = try self.generateSingleStage(gpa, prompt, ref_images, s1_opts);
            defer stage1.deinit(gpa);

            const b_count = stage1.images.len;
            const out_imgs = try gpa.alloc(image.ImageRGB, b_count);
            var built: usize = 0;
            errdefer {
                for (out_imgs[0..built]) |*img| img.deinit(gpa);
                gpa.free(out_imgs);
            }

            var acc = stage1.timings;
            for (stage1.images, 0..) |s1_img, b| {
                var s2_opts = opts;
                s2_opts.width = opts.hires_width;
                s2_opts.height = opts.hires_height;
                s2_opts.num_steps = opts.hires_steps;
                s2_opts.strength = opts.hires_strength;
                s2_opts.seed = opts.seed +% 0x9E3779B97F4A7C15 +% @as(u64, @intCast(b));
                s2_opts.init_image = s1_img;
                s2_opts.num_images = 1;
                s2_opts.z0_file = null;
                s2_opts.dump_dir = null;
                s2_opts.hires_width = null;
                s2_opts.hires_height = null;

                const s2 = try self.generateSingleStage(gpa, prompt, ref_images, s2_opts);
                out_imgs[b] = s2.images[0];
                gpa.free(s2.images);
                built += 1;

                acc.text_ms += s2.timings.text_ms;
                acc.ref_vae_ms += s2.timings.ref_vae_ms;
                acc.dit_ms += s2.timings.dit_ms;
                acc.vae_decode_ms += s2.timings.vae_decode_ms;
                acc.snapback_ms += s2.timings.snapback_ms;
                acc.num_steps += s2.timings.num_steps;
                acc.teacache_skipped += s2.timings.teacache_skipped;
            }
            acc.total_ms = monoMs() - t_all0;
            return .{ .images = out_imgs, .timings = acc };
        }

        return self.generateSingleStage(gpa, prompt, ref_images, opts);
    }

    fn generateSingleStage(
        self: *Ideogram4_6Pipeline,
        gpa: std.mem.Allocator,
        prompt: []const u8,
        ref_images: []const image.ImageRGB,
        opts: Options,
    ) !BatchResult {
        if (opts.dump_dir) |dd| try ensureDirExists(gpa, dd);

        const t_total0 = monoMs();
        const b_count: usize = opts.num_images;
        const start_step: u32 = if (opts.init_image != null)
            @max(@as(u32, 1), @min(opts.num_steps, @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(opts.num_steps)) * @as(f64, opts.strength))))))
        else
            opts.num_steps;
        var timings: Timings = .{ .num_steps = start_step };

        // 1. Validate requested output & reference sizes matching pipeline_ideogram4_6.py.
        const ref_sizes = try gpa.alloc(config.Size, ref_images.len);
        defer gpa.free(ref_sizes);
        for (ref_images, 0..) |ref, i| {
            ref_sizes[i] = .{ .width = ref.width, .height = ref.height };
        }
        const gen_size = try config.checkSizes(self.pipe_cfg, ref_sizes, opts.width, opts.height);
        const out_size: config.Size = if (opts.width == null and opts.height == null and ref_images.len > 0)
            ref_sizes[0]
        else
            gen_size;
        const img_pps = self.pipe_cfg.ae_scale_factor * self.pipe_cfg.patch_size;
        const ref_pps = self.pipe_cfg.ae_scale_factor * self.pipe_cfg.reference_patch_size;
        const img_grid_h = gen_size.height / img_pps;
        const img_grid_w = gen_size.width / img_pps;
        const num_img: usize = try std.math.mul(usize, img_grid_h, img_grid_w);

        // 2. Tokenize prompt (`add_generation_prompt = ref_images.len == 0`).
        const t_text0 = monoMs();
        const has_refs = ref_images.len > 0;
        const token_ids: []u32 = if (opts.override_tokens_file) |tp| blk: {
            const map = try metal.Mapping.open(gpa, tp);
            defer map.deinit();
            const parsed = try parseTokensJson(gpa, map.bytes);
            errdefer gpa.free(parsed);
            for (parsed) |tid| {
                if (tid >= self.text_cfg.vocab_size) return error.InvalidTokenId;
            }
            break :blk parsed;
        } else try self.tokenizer.encodeChatPrompt(gpa, prompt, !has_refs);
        defer gpa.free(token_ids);

        if (token_ids.len == 0) return error.EmptyPrompt;
        if (token_ids.len > self.pipe_cfg.max_text_tokens) return error.TooManyTextTokens;
        const num_text: usize = token_ids.len;

        // 3. Pre-compute reference grids & text-first packed sequence length:
        //    [text_0..text_{B-1}, ref_0..ref_{B-1}, img_0..img_{B-1}].
        const ref_grids = try gpa.alloc(RefGrid, ref_images.len);
        defer gpa.free(ref_grids);
        var num_ref: usize = 0;
        for (ref_images, 0..) |ref, i| {
            const snapped = config.snapReferenceSize(self.pipe_cfg, ref.width, ref.height);
            try config.checkImageSize(self.pipe_cfg, snapped.width, snapped.height);
            const gh = snapped.height / ref_pps;
            const gw = snapped.width / ref_pps;
            ref_grids[i] = .{ .grid_h = gh, .grid_w = gw };
            num_ref = try std.math.add(usize, num_ref, try std.math.mul(usize, gh, gw));
        }
        if (num_ref > self.pipe_cfg.max_reference_tokens) return error.TooManyReferenceTokens;

        const sum_text: usize = try std.math.mul(usize, b_count, num_text);
        const sum_ref: usize = try std.math.mul(usize, b_count, num_ref);
        const sum_img: usize = try std.math.mul(usize, b_count, num_img);
        const cond_len: usize = try std.math.add(usize, sum_text, sum_ref);
        const total_seq_len_usize: usize = try std.math.add(usize, cond_len, sum_img);
        const total_seq_len: u32 = std.math.cast(u32, total_seq_len_usize) orelse return error.SequenceTooLong;

        // 4. Encode text ONCE into [0..num_text) of `llm_buf` ([sum_text, llm_dim] f32), then replicate B times.
        const llm_dim: usize = self.dit_cfg.llm_features_dim;
        const llm_one_elems = try std.math.mul(usize, num_text, llm_dim);
        const llm_one_bytes = try std.math.mul(usize, llm_one_elems, 4);
        const llm_total_bytes = try std.math.mul(usize, llm_one_bytes, b_count);
        const llm_buf = try self.ctx.allocBytes(llm_total_bytes);
        defer llm_buf.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.residentWrite(llm_buf);

        if (opts.override_llm_file) |lp| {
            const map = try metal.Mapping.open(gpa, lp);
            defer map.deinit();
            if (map.bytes.len != llm_one_bytes) {
                std.debug.print("LLM override size mismatch: got {d} bytes, expected {d} ({d}x{d} f32)\n", .{
                    map.bytes.len, llm_one_bytes, num_text, llm_dim,
                });
                return error.LlmOverrideSizeMismatch;
            }
            @memcpy(llm_buf.structs(u8)[0..llm_one_bytes], map.bytes);
        } else {
            try self.encoder.encode(gpa, self.ctx, token_ids, null, null, llm_buf, 0);
        }
        try gpu.finish(self.ctx);
        if (b_count > 1) {
            const llm_bytes = llm_buf.structs(u8);
            for (1..b_count) |b| {
                @memcpy(llm_bytes[b * llm_one_bytes ..][0..llm_one_bytes], llm_bytes[0..llm_one_bytes]);
            }
        }
        timings.text_ms = monoMs() - t_text0;

        if (opts.dump_dir) |dd| {
            try dumpFile(gpa, dd, "llm_features.f32", llm_buf.structs(u8)[0..llm_one_bytes]);
        }

        // 5. Preprocess & VAE-encode reference images ONCE into [sum_text..sum_text+num_ref), then replicate B times.
        const t_ref0 = monoMs();
        const ref_ch: usize = self.dit_cfg.ref_in_channels;
        const packed_ref_bytes: usize = if (has_refs)
            try std.math.mul(usize, try std.math.mul(usize, total_seq_len_usize, ref_ch), 4)
        else
            16;
        const packed_ref = try self.ctx.allocBytes(packed_ref_bytes);
        defer packed_ref.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.residentWrite(packed_ref);
        try packed_ref.zero(self.ctx);

        if (has_refs) {
            var cur_ref_tok: usize = 0;
            for (ref_images, ref_grids) |ref, grid| {
                const snapped = config.snapReferenceSize(self.pipe_cfg, ref.width, ref.height);
                var resized: ?image.ImageRGB = null;
                defer if (resized) |*r| r.deinit(gpa);
                const img_for_vae: image.ImageRGB = if (snapped.width != ref.width or snapped.height != ref.height) blk: {
                    resized = try image.resizeBicubic(gpa, ref, snapped.width, snapped.height);
                    break :blk resized.?;
                } else ref;

                const row_off_bytes = (sum_text + cur_ref_tok) * ref_ch * 4;
                try self.autoencoder.encode(self.ctx, img_for_vae.pixels, snapped.height, snapped.width, packed_ref, row_off_bytes);
                cur_ref_tok += @as(usize, grid.grid_h) * @as(usize, grid.grid_w);
            }
            try gpu.finish(self.ctx);
            const ref_start_bytes = sum_text * ref_ch * 4;
            const ref_one_bytes = num_ref * ref_ch * 4;
            if (b_count > 1) {
                const ref_bytes = packed_ref.structs(u8);
                for (1..b_count) |b| {
                    @memcpy(ref_bytes[ref_start_bytes + b * ref_one_bytes ..][0..ref_one_bytes], ref_bytes[ref_start_bytes..][0..ref_one_bytes]);
                }
            }
            if (opts.dump_dir) |dd| {
                try dumpFile(gpa, dd, "ref_latents.f32", packed_ref.structs(u8)[ref_start_bytes..][0..ref_one_bytes]);
            }
        }
        timings.ref_vae_ms = monoMs() - t_ref0;

        // 6. Build position_ids [total_seq_len, 3] i32, indicator [total_seq_len] i32, and segment_ids (when B > 1).
        const pos_bytes = try std.math.mul(usize, total_seq_len_usize, 3 * @sizeOf(i32));
        const pos_buf = try self.ctx.allocBytes(pos_bytes);
        defer pos_buf.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.resident(pos_buf);

        const ind_bytes = try std.math.mul(usize, total_seq_len_usize, @sizeOf(i32));
        const ind_buf = try self.ctx.allocBytes(ind_bytes);
        defer ind_buf.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.resident(ind_buf);

        var seg_buf_opt: ?metal.Buffer = null;
        defer if (seg_buf_opt) |sb| sb.deinit();
        if (b_count > 1) {
            const sb = try self.ctx.allocBytes(ind_bytes);
            seg_buf_opt = sb;
            if (!gpu.isMetal4(self.ctx)) try self.ctx.resident(sb);
        }

        const pos_ids = pos_buf.structs(i32);
        const indicator = ind_buf.structs(i32);

        // Text replica 0: (i, i, i), indicator = 3; replicate to 1..B.
        for (0..num_text) |i| {
            const p: i32 = @intCast(i);
            pos_ids[i * 3 + 0] = p;
            pos_ids[i * 3 + 1] = p;
            pos_ids[i * 3 + 2] = p;
            indicator[i] = config.LLM_TOKEN_INDICATOR;
        }
        for (1..b_count) |b| {
            @memcpy(pos_ids[b * num_text * 3 ..][0 .. num_text * 3], pos_ids[0 .. num_text * 3]);
            @memcpy(indicator[b * num_text ..][0..num_text], indicator[0..num_text]);
        }

        // References replica 0: translated so global min == num_text, indicator = 5; replicate to 1..B.
        if (num_ref > 0) {
            var next_start: i32 = 0;
            var cursor: usize = sum_text;
            var min_pos: i32 = std.math.maxInt(i32);
            for (ref_grids) |grid| {
                const offset: i32 = next_start + 1;
                for (0..grid.grid_h) |h| {
                    const hi: i32 = @intCast(h);
                    for (0..grid.grid_w) |w| {
                        const wi: i32 = @intCast(w);
                        const pt = offset;
                        const ph = offset + hi;
                        const pw = offset + wi;
                        pos_ids[cursor * 3 + 0] = pt;
                        pos_ids[cursor * 3 + 1] = ph;
                        pos_ids[cursor * 3 + 2] = pw;
                        indicator[cursor] = config.INPUT_IMAGE_LATENT_INDICATOR;
                        min_pos = @min(min_pos, @min(pt, @min(ph, pw)));
                        cursor += 1;
                    }
                }
                const max_side: i32 = @intCast(@max(grid.grid_h, grid.grid_w));
                next_start = offset + max_side;
            }
            const shift: i32 = @as(i32, @intCast(num_text)) - min_pos;
            for (sum_text .. sum_text + num_ref) |i| {
                pos_ids[i * 3 + 0] += shift;
                pos_ids[i * 3 + 1] += shift;
                pos_ids[i * 3 + 2] += shift;
            }
            for (1..b_count) |b| {
                @memcpy(
                    pos_ids[(sum_text + b * num_ref) * 3 ..][0 .. num_ref * 3],
                    pos_ids[sum_text * 3 ..][0 .. num_ref * 3],
                );
                @memcpy(
                    indicator[sum_text + b * num_ref ..][0..num_ref],
                    indicator[sum_text..][0..num_ref],
                );
            }
        }

        // Output image replica 0: (65536, 65536 + h, 65536 + w) row-major, indicator = 2; replicate to 1..B.
        {
            var cursor: usize = cond_len;
            for (0..img_grid_h) |h| {
                const ph = config.IMAGE_POSITION_OFFSET + @as(i32, @intCast(h));
                for (0..img_grid_w) |w| {
                    const pw = config.IMAGE_POSITION_OFFSET + @as(i32, @intCast(w));
                    pos_ids[cursor * 3 + 0] = config.IMAGE_POSITION_OFFSET;
                    pos_ids[cursor * 3 + 1] = ph;
                    pos_ids[cursor * 3 + 2] = pw;
                    indicator[cursor] = config.OUTPUT_IMAGE_INDICATOR;
                    cursor += 1;
                }
            }
            for (1..b_count) |b| {
                @memcpy(
                    pos_ids[(cond_len + b * num_img) * 3 ..][0 .. num_img * 3],
                    pos_ids[cond_len * 3 ..][0 .. num_img * 3],
                );
                @memcpy(
                    indicator[cond_len + b * num_img ..][0..num_img],
                    indicator[cond_len..][0..num_img],
                );
            }
        }

        if (seg_buf_opt) |sb| {
            const seg = sb.structs(i32);
            for (0..b_count) |b| {
                const bi: i32 = @intCast(b);
                @memset(seg[b * num_text ..][0..num_text], bi);
                if (num_ref > 0) @memset(seg[sum_text + b * num_ref ..][0..num_ref], bi);
                @memset(seg[cond_len + b * num_img ..][0..num_img], bi);
            }
        }

        if (opts.dump_dir) |dd| {
            try dumpFile(gpa, dd, "position_ids.i32", pos_buf.structs(u8)[0..pos_bytes]);
            try dumpFile(gpa, dd, "indicator.i32", ind_buf.structs(u8)[0..ind_bytes]);
        }

        // 7. Allocate `packed_z` (cond padding zeroed forever, image noise at cond_len..) and `dit_out`.
        const in_ch: usize = self.dit_cfg.in_channels;
        const z_one_elems = try std.math.mul(usize, num_img, in_ch);
        const z_one_bytes = try std.math.mul(usize, z_one_elems, 4);
        const z_total_elems_usize = try std.math.mul(usize, sum_img, in_ch);
        const z_total_elems: u32 = std.math.cast(u32, z_total_elems_usize) orelse return error.SequenceTooLong;
        const z_total_bytes = try std.math.mul(usize, z_total_elems_usize, 4);
        const cond_z_bytes = try std.math.mul(usize, try std.math.mul(usize, cond_len, in_ch), 4);
        const total_z_bytes = try std.math.mul(usize, try std.math.mul(usize, total_seq_len_usize, in_ch), 4);

        const packed_z = try self.ctx.allocBytes(total_z_bytes);
        defer packed_z.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.residentWrite(packed_z);
        try packed_z.zeroRange(self.ctx, 0, cond_z_bytes);

        const dit_out = try self.ctx.allocBytes(total_z_bytes);
        defer dit_out.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.residentWrite(dit_out);

        // Ensure all queued GPU work completes before any local buffer defer runs.
        defer gpu.finish(self.ctx) catch {};

        const sched = scheduler.getScheduleForResolution(
            gen_size.height,
            gen_size.width,
            512,
            512,
            opts.mu,
            opts.std,
            opts.alpha,
        );
        const intervals = try scheduler.makeStepIntervals(gpa, opts.num_steps);
        defer gpa.free(intervals);

        // Optional img2img init latent encoding.
        var init_z_buf_opt: ?metal.Buffer = null;
        defer if (init_z_buf_opt) |ib| ib.deinit();
        if (opts.init_image) |init_img| {
            const t_init0 = monoMs();
            var init_resized: ?image.ImageRGB = null;
            defer if (init_resized) |*r| r.deinit(gpa);
            const img_for_init: image.ImageRGB = if (init_img.width != gen_size.width or init_img.height != gen_size.height) blk: {
                init_resized = try image.resizeBicubic(gpa, init_img, gen_size.width, gen_size.height);
                break :blk init_resized.?;
            } else init_img;

            const ib = try self.ctx.allocBytes(z_one_bytes);
            init_z_buf_opt = ib;
            if (!gpu.isMetal4(self.ctx)) try self.ctx.residentWrite(ib);
            try self.autoencoder.encodeInitLatent(self.ctx, img_for_init.pixels, gen_size.height, gen_size.width, ib, 0);
            try gpu.finish(self.ctx);
            timings.ref_vae_ms += monoMs() - t_init0;
        }

        if (opts.z0_file) |zp| {
            const map = try metal.Mapping.open(gpa, zp);
            defer map.deinit();
            if (map.bytes.len != z_one_bytes) {
                std.debug.print("z0 file size mismatch: got {d} bytes, expected {d} ({d}x{d} f32)\n", .{
                    map.bytes.len, z_one_bytes, num_img, in_ch,
                });
                return error.Z0SizeMismatch;
            }
            @memcpy(packed_z.structs(u8)[cond_z_bytes..][0..z_one_bytes], map.bytes);
            if (init_z_buf_opt) |ib| {
                const t_start = sched.eval(@as(f64, intervals[start_step]));
                const z_dst = packed_z.structs(f32)[cond_len * in_ch ..][0..z_one_elems];
                const x_init = ib.structs(f32)[0..z_one_elems];
                // Ideogram 4.6 schedule runs t=0 (noise) -> t=1 (clean data): z(t) = t * x_init + (1 - t) * noise.
                for (z_dst, x_init) |*zv, xv| {
                    zv.* = t_start * xv + (1.0 - t_start) * zv.*;
                }
            }
        } else {
            const t_start: f32 = if (init_z_buf_opt != null) sched.eval(@as(f64, intervals[start_step])) else 0.0;
            const x_init_opt: ?[]const f32 = if (init_z_buf_opt) |ib| ib.structs(f32)[0..z_one_elems] else null;
            for (0..b_count) |b| {
                const z_dst = packed_z.structs(f32)[(cond_len + b * num_img) * in_ch ..][0..z_one_elems];
                fillGaussianSplitMix64(z_dst, opts.seed +% @as(u64, @intCast(b)));
                if (x_init_opt) |x_init| {
                    for (z_dst, x_init) |*zv, xv| {
                        zv.* = t_start * xv + (1.0 - t_start) * zv.*;
                    }
                }
            }
        }

        // 8. Flow-matching Euler loop using persistent workspace.
        const t_dit0 = monoMs();
        const ws = try self.ensureWorkspace(total_seq_len);
        const use_tc = opts.teacache > 0.0;
        var prof_acc: dit.Profile = .{};

        const step_groups: usize = (@as(usize, z_total_elems) + 255) / 256;
        var step_idx: usize = start_step;
        while (step_idx > 0) {
            step_idx -= 1;
            const t_val = sched.eval(@as(f64, intervals[step_idx + 1]));
            const s_val = sched.eval(@as(f64, intervals[step_idx]));
            const delta = s_val - t_val;
            const is_first_step = (step_idx == start_step - 1);
            const is_last_step = (step_idx == 0);

            const fwd_in: dit.ForwardInputs = .{
                .x_buf = packed_z,
                .llm_buf = llm_buf,
                .ref_buf = if (has_refs) packed_ref else null,
                .ind_buf = ind_buf,
                .pos_buf = pos_buf,
                .segment_ids_buf = seg_buf_opt,
                .out_f32_buf = dit_out,
                .seq_len = total_seq_len,
                .t_val = t_val,
                .has_refs = has_refs,
                .text_rows = @intCast(sum_text),
                .reuse_cond = !is_first_step,
                .out_row_start = @intCast(cond_len),
                .teacache_thresh = if (use_tc) opts.teacache else 0.0,
                // Keep a 2-step warmup when start_step >= 4 so global layout settles before TeaCache skips.
                .teacache_allow_skip = use_tc and !is_first_step and !is_last_step and (start_step < 4 or step_idx + 2 < start_step),
                .teacache_reset = use_tc and is_first_step,
            };

            if (opts.profile) {
                const pf = try self.transformer.forwardProfile(self.ctx, ws, fwd_in);
                prof_acc.pack_ms += pf.pack_ms;
                prof_acc.cond_ms += pf.cond_ms;
                prof_acc.qkv_ms += pf.qkv_ms;
                prof_acc.attn_ms += pf.attn_ms;
                prof_acc.mlp_ms += pf.mlp_ms;
                prof_acc.final_ms += pf.final_ms;
                prof_acc.total_ms += pf.total_ms;
            } else {
                try self.transformer.forward(self.ctx, ws, fwd_in);
            }

            if (is_first_step and opts.dump_dir != null) {
                try gpu.finish(self.ctx);
                try dumpFile(gpa, opts.dump_dir.?, "dit_step0_v.f32", dit_out.structs(u8)[cond_z_bytes..][0..z_total_bytes]);
            }

            const step_p: gpu.IdParams = .{
                .a_off = cond_z_bytes,
                .b_off = cond_z_bytes,
                .m = z_total_elems,
                .scale = delta,
                .flags = 0,
            };
            try gpu.dispatchGroups(self.ctx, "id_euler_step", &.{ packed_z, dit_out }, &step_p, step_groups, 256);
        }
        try gpu.finish(self.ctx);
        timings.dit_ms = monoMs() - t_dit0;
        timings.teacache_skipped = if (use_tc) ws.tc_skipped_steps else 0;

        if (opts.profile) {
            std.debug.print(
                "ideogram profile ({d} steps): pack={d:.1}ms cond={d:.1}ms qkv={d:.1}ms attn={d:.1}ms mlp={d:.1}ms final={d:.1}ms total={d:.1}ms\n",
                .{ start_step, prof_acc.pack_ms, prof_acc.cond_ms, prof_acc.qkv_ms, prof_acc.attn_ms, prof_acc.mlp_ms, prof_acc.final_ms, prof_acc.total_ms },
            );
        }

        if (opts.dump_dir) |dd| {
            try dumpFile(gpa, dd, "final_latents.f32", packed_z.structs(u8)[cond_z_bytes..][0..z_total_bytes]);
        }

        // 9. Decode each image slice via Flux2 KL VAE, resize if needed, and optionally apply snapback.
        const raw_len = try std.math.mul(usize, try std.math.mul(usize, gen_size.width, gen_size.height), 3);
        const images = try gpa.alloc(image.ImageRGB, b_count);
        var decoded_count: usize = 0;
        errdefer {
            for (images[0..decoded_count]) |*img| img.deinit(gpa);
            gpa.free(images);
        }

        for (0..b_count) |b| {
            const t_vae0 = monoMs();
            const raw_pixels = try gpa.alloc(u8, raw_len);
            var cur_img: image.ImageRGB = .{ .width = gen_size.width, .height = gen_size.height, .pixels = raw_pixels };
            errdefer cur_img.deinit(gpa);

            const z_off_bytes = (cond_len + b * num_img) * in_ch * 4;
            try self.autoencoder.decode(self.ctx, packed_z, z_off_bytes, img_grid_h, img_grid_w, cur_img.pixels);
            try gpu.finish(self.ctx);
            timings.vae_decode_ms += monoMs() - t_vae0;

            if (opts.dump_dir) |dd| {
                if (b_count == 1) {
                    try dumpFile(gpa, dd, "decoded_rgb.u8", cur_img.pixels);
                } else {
                    const name = try std.fmt.allocPrint(gpa, "decoded_rgb_{d}.u8", .{b});
                    defer gpa.free(name);
                    try dumpFile(gpa, dd, name, cur_img.pixels);
                }
            }

            if (cur_img.width != out_size.width or cur_img.height != out_size.height) {
                const resized = try image.resizeBicubic(gpa, cur_img, out_size.width, out_size.height);
                cur_img.deinit(gpa);
                cur_img = resized;
            }

            const t_sb0 = monoMs();
            if (opts.snapback and has_refs and cur_img.width == ref_images[0].width and cur_img.height == ref_images[0].height) {
                const snapped = try image.diffSnapback(gpa, cur_img, ref_images[0], opts.mask, .{});
                cur_img.deinit(gpa);
                cur_img = snapped;
            }
            timings.snapback_ms += monoMs() - t_sb0;

            images[b] = cur_img;
            decoded_count += 1;
        }
        timings.total_ms = monoMs() - t_total0;

        const per_step = timings.dit_ms / @as(f64, @floatFromInt(start_step));
        std.debug.print(
            "ideogram: {d}x{d} x{d} ({d} steps, tc_skip={d}, seq={d} [text={d}, ref={d}, img={d}]) | text={d:.1}ms ref_vae={d:.1}ms dit={d:.1}ms ({d:.1}ms/step) vae_dec={d:.1}ms snapback={d:.1}ms total={d:.1}ms\n",
            .{
                images[0].width,
                images[0].height,
                b_count,
                start_step,
                timings.teacache_skipped,
                total_seq_len,
                sum_text,
                sum_ref,
                sum_img,
                timings.text_ms,
                timings.ref_vae_ms,
                timings.dit_ms,
                per_step,
                timings.vae_decode_ms,
                timings.snapback_ms,
                timings.total_ms,
            },
        );

        return .{ .images = images, .timings = timings };
    }
};

fn loadConfig(
    comptime T: type,
    gpa: std.mem.Allocator,
    dir: []const u8,
    comptime parse_fn: anytype,
) !T {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const map = try metal.Mapping.open(gpa, cfg_path);
    defer map.deinit();
    return try parse_fn(gpa, map.bytes);
}

pub fn parseTokensJson(gpa: std.mem.Allocator, bytes: []const u8) ![]u32 {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidTokensJson;
    const items = parsed.value.array.items;
    const out = try gpa.alloc(u32, items.len);
    errdefer gpa.free(out);
    for (items, 0..) |v, i| {
        if (v != .integer) return error.InvalidTokensJson;
        out[i] = std.math.cast(u32, v.integer) orelse return error.InvalidTokensJson;
    }
    return out;
}

/// Deterministic Box-Muller standard Gaussian generator seeded by SplitMix64.
pub fn fillGaussianSplitMix64(out: []f32, seed: u64) void {
    var state: u64 = seed;
    const inv_2p53: f64 = 1.0 / 9007199254740992.0; // 2^-53
    var i: usize = 0;
    while (i < out.len) : (i += 2) {
        const u_raw = @as(f64, @floatFromInt(splitMix64Next(&state) >> 11)) * inv_2p53;
        const r_u2 = @as(f64, @floatFromInt(splitMix64Next(&state) >> 11)) * inv_2p53;
        const r_u1 = @max(u_raw, 1e-12);
        const r = @sqrt(-2.0 * @log(r_u1));
        const theta = 2.0 * std.math.pi * r_u2;
        out[i] = @floatCast(r * @cos(theta));
        if (i + 1 < out.len) {
            out[i + 1] = @floatCast(r * @sin(theta));
        }
    }
}

inline fn splitMix64Next(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn ensureDirExists(gpa: std.mem.Allocator, dir: []const u8) !void {
    const z = try gpa.dupeSentinel(u8, dir, 0);
    defer gpa.free(z);
    const rc = mkdir(z.ptr, 0o755);
    if (rc == 0) return;
    if (std.c.errno(rc) == .EXIST) return;
    return error.DumpDirCreateFailed;
}

fn dumpFile(gpa: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, name }, 0);
    defer gpa.free(path);
    const f = std.c.fopen(path.ptr, "wb") orelse return error.DumpFailed;
    defer _ = std.c.fclose(f);
    if (bytes.len == 0) return;
    if (std.c.fwrite(@ptrCast(bytes.ptr), 1, bytes.len, f) != bytes.len) return error.DumpFailed;
}
