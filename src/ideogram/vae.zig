//! Flux2 KL AutoEncoder (VAE) encoder/decoder for Ideogram 4.6 over Metal 3/4 hybrid kernels.
//! Uses NHWC-native activations with strip-tiled `im2col_3x3_nhwc` (128 MB scratch) and parallel Welford GroupNorm.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const weights = @import("weights.zig");

pub const metal = weights.metal;
pub const st = weights.st;

const num_groups: u32 = 32;
const gn_eps: f32 = 1e-6;
const gn_max_chunks: u32 = 64;
const max_col_bytes: usize = 128 * 1024 * 1024;
const num_resolutions: usize = 4;

fn convColK(in_c: u32, k: u32) u32 {
    if (k == 1) return in_c;
    const raw = in_c * k * k;
    return (raw + 31) & ~@as(u32, 31);
}

pub const ConvWeight = struct {
    w: weights.TensorRef,
    bias: ?weights.TensorRef = null,
    out_c: u32,
    in_c: u32,
    k: u32,
    col_k: u32,

    fn asLinear(self: ConvWeight) weights.LinearWeight {
        return .{
            .w = self.w,
            .bias = self.bias,
        };
    }
};

pub const GroupNormWeight = struct {
    gamma: weights.TensorRef,
    beta: weights.TensorRef,
    bf16: bool,
};

pub const ResnetBlock = struct {
    norm1: GroupNormWeight,
    conv1: ConvWeight,
    norm2: GroupNormWeight,
    conv2: ConvWeight,
    nin_shortcut: ?ConvWeight = null,
    in_c: u32,
    out_c: u32,
};

pub const AttnBlock = struct {
    norm: GroupNormWeight,
    q: ConvWeight,
    k: ConvWeight,
    v: ConvWeight,
    proj_out: ConvWeight,
    c: u32,
};

pub const DownLevel = struct {
    blocks: []ResnetBlock,
    downsample: ?ConvWeight = null,
};

pub const UpLevel = struct {
    blocks: []ResnetBlock,
    upsample: ?ConvWeight = null,
};

pub const EncoderWeights = struct {
    conv_in: ConvWeight,
    down: [num_resolutions]DownLevel,
    mid_block_1: ResnetBlock,
    mid_attn_1: AttnBlock,
    mid_block_2: ResnetBlock,
    norm_out: GroupNormWeight,
    conv_out: ConvWeight,
    quant_conv: ConvWeight,
};

pub const DecoderWeights = struct {
    post_quant_conv: ConvWeight,
    conv_in: ConvWeight,
    mid_block_1: ResnetBlock,
    mid_attn_1: AttnBlock,
    mid_block_2: ResnetBlock,
    up: [num_resolutions]UpLevel,
    norm_out: GroupNormWeight,
    conv_out: ConvWeight,
};

const KeyMap = struct {
    store: *const weights.Store,
    rewritten: ?std.StringHashMapUnmanaged(weights.TensorRef) = null,

    fn get(self: *const KeyMap, key: []const u8) ?weights.TensorRef {
        if (self.rewritten) |*map| return map.get(key);
        return self.store.get(key);
    }

    fn require(self: *const KeyMap, key: []const u8) !weights.TensorRef {
        return self.get(key) orelse {
            std.debug.print("Missing VAE checkpoint tensor: {s}\n", .{key});
            return error.MissingWeight;
        };
    }
};

const Scratch = struct {
    ctx: metal.Context,
    act_bf16: bool,
    dummy: metal.Buffer,
    col_buf: metal.Buffer,
    tmp1: metal.Buffer,
    tmp2: metal.Buffer,
    gn_stats: metal.Buffer,
    gn_mean_inv: metal.Buffer,
    col_cap_bytes: usize,

    fn init(ctx: metal.Context, act_bf16: bool, dummy: metal.Buffer, max_act_bytes: usize) !Scratch {
        const col_buf = try allocRes(ctx, max_col_bytes);
        errdefer col_buf.deinit();
        const tmp1 = try allocRes(ctx, @max(max_act_bytes, 16));
        errdefer tmp1.deinit();
        const tmp2 = try allocRes(ctx, @max(max_act_bytes, 16));
        errdefer tmp2.deinit();
        const gn_stats = try allocRes(ctx, @as(usize, num_groups) * @as(usize, gn_max_chunks) * 3 * 4);
        errdefer gn_stats.deinit();
        const gn_mean_inv = try allocRes(ctx, @as(usize, num_groups) * 2 * 4);
        errdefer gn_mean_inv.deinit();
        return .{
            .ctx = ctx,
            .act_bf16 = act_bf16,
            .dummy = dummy,
            .col_buf = col_buf,
            .tmp1 = tmp1,
            .tmp2 = tmp2,
            .gn_stats = gn_stats,
            .gn_mean_inv = gn_mean_inv,
            .col_cap_bytes = max_col_bytes,
        };
    }

    fn deinit(self: *Scratch) void {
        gpu.finish(self.ctx) catch {};
        self.gn_mean_inv.deinit();
        self.gn_stats.deinit();
        self.tmp2.deinit();
        self.tmp1.deinit();
        self.col_buf.deinit();
        self.* = undefined;
    }

    fn stripPixels(self: *const Scratch, out_pixels: u32, col_k: u32) !u32 {
        const eb = dit.elemBytes(self.act_bf16);
        const col_row_bytes = try dit.checkedMulBytes(&.{ @as(usize, col_k), eb });
        const cap = self.col_cap_bytes / col_row_bytes;
        if (cap == 0) return error.ScratchBufferTooSmall;
        return @intCast(@min(@as(usize, out_pixels), cap));
    }
};

pub const Flux2VAE = struct {
    allocator: std.mem.Allocator,
    ctx: metal.Context,
    cfg: config.AutoEncoderParams,
    act_bf16: bool,
    encoder: EncoderWeights,
    decoder: DecoderWeights,
    shift_buf: metal.Buffer,
    scale_buf: metal.Buffer,
    dummy: metal.Buffer,
    owned_bufs: std.ArrayList(metal.Buffer) = .empty,

    pub fn load(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.AutoEncoderParams,
        store: *const weights.Store,
    ) !Flux2VAE {
        try cfg.validate();
        if (cfg.z_channels * 4 != config.LATENT_SHIFT.len or config.LATENT_SCALE.len != config.LATENT_SHIFT.len) {
            return error.InvalidConfig;
        }
        if (cfg.ch % num_groups != 0) return error.InvalidChannelCount;

        var rewritten_map: ?std.StringHashMapUnmanaged(weights.TensorRef) = null;
        var owned_keys: std.ArrayList([]u8) = .empty;
        defer {
            if (rewritten_map) |*m| m.deinit(gpa);
            for (owned_keys.items) |k| gpa.free(k);
            owned_keys.deinit(gpa);
        }

        if (store.get("encoder.down.0.block.0.norm1.weight") == null) {
            var map: std.StringHashMapUnmanaged(weights.TensorRef) = .empty;
            errdefer map.deinit(gpa);
            var rewrite_buf: [512]u8 = undefined;
            var it = store.index.iterator();
            while (it.next()) |entry| {
                const orig_key = entry.key_ptr.*;
                const rewritten = weights.rewriteDiffusersVaeKey(&rewrite_buf, orig_key) orelse continue;
                const key_copy = try gpa.dupe(u8, rewritten);
                errdefer gpa.free(key_copy);
                const gop = try map.getOrPut(gpa, key_copy);
                if (gop.found_existing) {
                    std.debug.print("Duplicate rewritten VAE key: {s}\n", .{key_copy});
                    return error.DuplicateWeight;
                }
                gop.value_ptr.* = store.get(orig_key).?;
                try owned_keys.append(gpa, key_copy);
            }
            rewritten_map = map;
        }

        const km: KeyMap = .{ .store = store, .rewritten = rewritten_map };
        const dummy = try allocZeroed(ctx, 16);
        errdefer dummy.deinit();
        if (!gpu.isMetal4(ctx)) try store.resident(ctx);

        const shift_buf = try uploadF32Const(ctx, &config.LATENT_SHIFT);
        errdefer shift_buf.deinit();
        const scale_buf = try uploadF32Const(ctx, &config.LATENT_SCALE);
        errdefer scale_buf.deinit();

        const dec_conv_in_w = try km.require("decoder.conv_in.weight");
        const act_bf16 = try dit.checkDtype(dec_conv_in_w.dtype);

        var encoder = try loadEncoder(gpa, cfg, &km);
        errdefer freeEncoder(gpa, &encoder);
        var decoder = try loadDecoder(gpa, cfg, &km);
        errdefer freeDecoder(gpa, &decoder);

        // Repack all 3x3 conv weights OIHW [O, I, 3, 3] -> OHWI [O, align32(I*9)] into one contiguous buffer
        // so NHWC im2col reads contiguous channels and even encoder.conv_in (K=27->32) hits Metal 4 NAX.
        var owned_bufs: std.ArrayList(metal.Buffer) = .empty;
        errdefer {
            gpu.finish(ctx) catch {};
            for (owned_bufs.items) |b| b.deinit();
            owned_bufs.deinit(gpa);
        }
        const repack_bytes = try calcRepackBytes(&encoder, &decoder);
        if (repack_bytes > 0) {
            try owned_bufs.ensureTotalCapacity(gpa, 1);
            const rbuf = try allocRes(ctx, repack_bytes);
            owned_bufs.appendAssumeCapacity(rbuf);
            var cur: usize = 0;
            try repackEncoder(ctx, &encoder, rbuf, &cur);
            try repackDecoder(ctx, &decoder, rbuf, &cur);
            try gpu.finish(ctx);
        }

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .act_bf16 = act_bf16,
            .encoder = encoder,
            .decoder = decoder,
            .shift_buf = shift_buf,
            .scale_buf = scale_buf,
            .dummy = dummy,
            .owned_bufs = owned_bufs,
        };
    }

    /// Allocates deterministic synthetic VAE weights (BF16 or F32) for benchmarking decode/encode.
    pub fn initSynthetic(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.AutoEncoderParams,
        bf16: bool,
    ) !Flux2VAE {
        try cfg.validate();
        if (cfg.z_channels * 4 != config.LATENT_SHIFT.len or config.LATENT_SCALE.len != config.LATENT_SHIFT.len) {
            return error.InvalidConfig;
        }
        if (cfg.ch % num_groups != 0) return error.InvalidChannelCount;

        var owned_bufs: std.ArrayList(metal.Buffer) = .empty;
        errdefer {
            gpu.finish(ctx) catch {};
            for (owned_bufs.items) |b| b.deinit();
            owned_bufs.deinit(gpa);
        }

        const dummy = try allocZeroed(ctx, 16);
        errdefer dummy.deinit();
        const shift_buf = try uploadF32Const(ctx, &config.LATENT_SHIFT);
        errdefer shift_buf.deinit();
        const scale_buf = try uploadF32Const(ctx, &config.LATENT_SCALE);
        errdefer scale_buf.deinit();

        const eb = dit.elemBytes(bf16);
        const dtype: st.DType = if (bf16) .bf16 else .f32;
        const w_f32: f32 = 0.01;
        const g_f32: f32 = 1.0;

        // First pass computes exact byte footprint; second pass assigns views.
        const total_bytes = try calcSynthBytes(cfg, eb);
        try owned_bufs.ensureTotalCapacity(gpa, 1);
        const buf = try allocRes(ctx, total_bytes);
        owned_bufs.appendAssumeCapacity(buf);
        try buf.zero(ctx);

        var cur: usize = 0;
        const encoder = try buildSynthEncoder(gpa, cfg, buf, &cur, dtype, w_f32, g_f32);
        errdefer freeEncoder(gpa, &encoder);
        const decoder = try buildSynthDecoder(gpa, cfg, buf, &cur, dtype, w_f32, g_f32);
        errdefer freeDecoder(gpa, &decoder);

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .act_bf16 = bf16,
            .encoder = encoder,
            .decoder = decoder,
            .shift_buf = shift_buf,
            .scale_buf = scale_buf,
            .dummy = dummy,
            .owned_bufs = owned_bufs,
        };
    }

    pub fn deinit(self: *Flux2VAE) void {
        gpu.finish(self.ctx) catch {};
        freeEncoder(self.allocator, &self.encoder);
        freeDecoder(self.allocator, &self.decoder);
        for (self.owned_bufs.items) |b| b.deinit();
        self.owned_bufs.deinit(self.allocator);
        self.scale_buf.deinit();
        self.shift_buf.deinit();
        self.dummy.deinit();
        self.* = undefined;
    }

    /// Decodes DiT latents `[grid_h * grid_w, 4 * z_channels]` F32 to interleaved RGB u8 `[H * W * 3]`.
    pub fn decode(
        self: *const Flux2VAE,
        ctx: metal.Context,
        z_in_buf: metal.Buffer,
        z_in_off_bytes: usize,
        grid_h: u32,
        grid_w: u32,
        out_rgb_u8: []u8,
    ) !void {
        if (grid_h == 0 or grid_w == 0) return error.InvalidSpatialSize;
        const lh = std.math.mul(u32, grid_h, 2) catch return error.ShapeOverflow;
        const lw = std.math.mul(u32, grid_w, 2) catch return error.ShapeOverflow;
        const out_h = std.math.mul(u32, lh, 8) catch return error.ShapeOverflow;
        const out_w = std.math.mul(u32, lw, 8) catch return error.ShapeOverflow;
        const expected_rgb = try dit.checkedMulBytes(&.{ out_h, out_w, self.cfg.out_ch });
        if (out_rgb_u8.len != expected_rgb) return error.InvalidOutputSize;

        const z_bytes = try dit.checkedMulBytes(&.{ grid_h, grid_w, 4 * self.cfg.z_channels, 4 });
        try dit.checkedEndOffset(z_in_off_bytes, z_bytes, z_in_buf.len);

        const eb = dit.elemBytes(self.act_bf16);
        const max_nchw_bytes = try maxDecodeNchwBytes(self.cfg, lh, lw, eb);

        var sc = try Scratch.init(ctx, self.act_bf16, self.dummy, max_nchw_bytes);
        defer sc.deinit();

        const x_buf = try allocRes(ctx, max_nchw_bytes);
        defer x_buf.deinit();
        const alt_buf = try allocRes(ctx, max_nchw_bytes);
        defer alt_buf.deinit();
        const rgb_buf = try allocRes(ctx, expected_rgb);
        defer rgb_buf.deinit();

        // Ensure all scratch/activation buffers stay alive until GPU completes even on error.
        defer gpu.finish(ctx) catch {};

        var cur_x = x_buf;
        var cur_alt = alt_buf;
        var h = lh;
        var w = lw;

        // Unpatch + denormalize -> NHWC [lh, lw, z_channels] into cur_alt.
        const unpatch_total = try dit.checkedMulBytes(&.{ grid_h, grid_w, 4 * self.cfg.z_channels });
        const unpatch_p: gpu.IdParams = .{
            .a_off = @intCast(z_in_off_bytes),
            .b_off = 0,
            .c_off = 0,
            .d_off = 0,
            .m = grid_h,
            .n = grid_w,
            .k = self.cfg.z_channels,
            .extra0 = 2,
            .flags = if (self.act_bf16) 1 else 0,
        };
        try gpu.dispatch(ctx, "id_unpatch_denorm_nhwc", &.{ z_in_buf, self.shift_buf, self.scale_buf, cur_alt }, &unpatch_p, try dit.grid1d(unpatch_total, 256), 256);

        // post_quant_conv (1x1 NHWC): cur_alt -> cur_x.
        try conv1x1(&sc, cur_alt, self.decoder.post_quant_conv, cur_x, h, w);
        // conv_in (3x3 NHWC): cur_x -> cur_alt.
        try conv3x3(&sc, cur_x, self.decoder.conv_in, cur_alt, h, w, 1, 0, false);
        std.mem.swap(metal.Buffer, &cur_x, &cur_alt);

        // mid: block_1 -> attn_1 -> block_2
        try resnetBlock(&sc, &self.decoder.mid_block_1, &cur_x, &cur_alt, h, w);
        try attnBlock(&sc, &self.decoder.mid_attn_1, cur_x, h, w);
        try resnetBlock(&sc, &self.decoder.mid_block_2, &cur_x, &cur_alt, h, w);

        // up levels: 3, 2, 1, 0
        var lvl: usize = num_resolutions;
        while (lvl > 0) {
            lvl -= 1;
            const ul = &self.decoder.up[lvl];
            for (ul.blocks) |*blk| {
                try resnetBlock(&sc, blk, &cur_x, &cur_alt, h, w);
            }
            if (ul.upsample) |up_conv| {
                const vec4_ok = self.act_bf16 and (up_conv.in_c & 3) == 0;
                const up_threads = if (vec4_ok)
                    try dit.checkedMulBytes(&.{ up_conv.in_c / 4, h * 2, w * 2 })
                else
                    try dit.checkedMulBytes(&.{ up_conv.in_c, h * 2, w * 2 });
                const up_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = 0,
                    .m = up_conv.in_c,
                    .n = h,
                    .k = w,
                    .flags = (if (self.act_bf16) @as(u32, 1 | 2) else 0) | (if (vec4_ok) @as(u32, 4) else 0),
                };
                try gpu.dispatch(ctx, "id_upsample2x_nearest_nhwc", &.{ cur_x, cur_alt }, &up_p, try dit.grid1d(up_threads, 256), 256);
                h = std.math.mul(u32, h, 2) catch return error.ShapeOverflow;
                w = std.math.mul(u32, w, 2) catch return error.ShapeOverflow;
                try conv3x3(&sc, cur_alt, up_conv, cur_x, h, w, 1, 0, false);
            }
        }

        // norm_out + silu -> fused conv_out (3x3) -> rgb u8 (skips 2.4 GB im2col at 1024x1024!)
        try groupNorm(&sc, cur_x, self.decoder.norm_out, cur_alt, self.decoder.conv_out.in_c, h * w, true);
        if (self.cfg.out_ch == 3) {
            const cw = self.decoder.conv_out;
            const w_bf16 = try dit.checkDtype(cw.w.dtype);
            const bias_buf = if (cw.bias) |b| b.buffer else self.dummy;
            const bias_off: u64 = if (cw.bias) |b| @intCast(b.offset) else 0;
            const bias_bf16 = if (cw.bias) |b| try dit.checkDtype(b.dtype) else false;
            const flags: u32 = (if (self.act_bf16) @as(u32, 1) else 0) |
                (if (w_bf16) @as(u32, 2) else 0) |
                (if (cw.bias != null) @as(u32, 4) else 0) |
                (if (bias_bf16) @as(u32, 8) else 0);
            const conv_rgb_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(cw.w.offset),
                .c_off = bias_off,
                .d_off = 0,
                .m = h,
                .n = w,
                .k = cw.in_c,
                .extra0 = cw.col_k,
                .flags = flags,
            };
            const tiles_x: usize = (@as(usize, w) + 15) / 16;
            const tiles_y: usize = (@as(usize, h) + 15) / 16;
            const groups = std.math.mul(usize, tiles_x, tiles_y) catch return error.InvalidDispatch;
            try gpu.dispatchGroups(ctx, "id_conv3x3_nhwc_to_rgb_u8", &.{ cur_alt, cw.w.buffer, bias_buf, rgb_buf }, &conv_rgb_p, groups, 256);
        } else {
            try conv3x3(&sc, cur_alt, self.decoder.conv_out, cur_x, h, w, 1, 0, false);
            const rgb_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = 0,
                .m = h,
                .n = w,
                .flags = if (self.act_bf16) 1 else 0,
            };
            try gpu.dispatch(ctx, "id_nhwc_to_rgb_u8", &.{ cur_x, rgb_buf }, &rgb_p, try dit.grid1d(expected_rgb, 256), 256);
        }

        try gpu.finish(ctx);
        try rgb_buf.download(ctx, 0, out_rgb_u8);
    }

    const PatchMode = enum { patch2, patch4 };

    fn encodeMoments(
        self: *const Flux2VAE,
        ctx: metal.Context,
        rgb_u8: []const u8,
        height: u32,
        width: u32,
        mode: PatchMode,
        out_buf: metal.Buffer,
        out_off_bytes: usize,
    ) !void {
        const expected_rgb = rgb_u8.len;
        const eb = dit.elemBytes(self.act_bf16);
        const max_nchw_bytes = try maxEncodeNchwBytes(self.cfg, height, width, eb);

        var sc = try Scratch.init(ctx, self.act_bf16, self.dummy, max_nchw_bytes);
        defer sc.deinit();

        const x_buf = try allocRes(ctx, max_nchw_bytes);
        defer x_buf.deinit();
        const alt_buf = try allocRes(ctx, max_nchw_bytes);
        defer alt_buf.deinit();
        const rgb_buf = try allocRes(ctx, expected_rgb);
        defer rgb_buf.deinit();
        try rgb_buf.upload(ctx, 0, rgb_u8);

        defer gpu.finish(ctx) catch {};

        var cur_x = x_buf;
        var cur_alt = alt_buf;
        var h = height;
        var w = width;

        // RGB u8 -> NHWC [H, W, 3] in [-1, 1] (zero transpose!)
        const in_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .m = h,
            .n = w,
            .flags = if (self.act_bf16) 1 else 0,
        };
        try gpu.dispatch(ctx, "id_rgb_u8_to_nhwc", &.{ rgb_buf, cur_alt }, &in_p, try dit.grid1d(expected_rgb, 256), 256);

        // conv_in (3x3 NHWC): cur_alt -> cur_x
        try conv3x3(&sc, cur_alt, self.encoder.conv_in, cur_x, h, w, 1, 0, false);

        // down levels: 0, 1, 2, 3
        for (&self.encoder.down) |*dl| {
            for (dl.blocks) |*blk| {
                try resnetBlock(&sc, blk, &cur_x, &cur_alt, h, w);
            }
            if (dl.downsample) |ds_conv| {
                if (h < 2 or w < 2) return error.InvalidSpatialSize;
                try conv3x3(&sc, cur_x, ds_conv, cur_alt, h, w, 2, 1, false);
                h /= 2;
                w /= 2;
                std.mem.swap(metal.Buffer, &cur_x, &cur_alt);
            }
        }

        // mid: block_1 -> attn_1 -> block_2
        try resnetBlock(&sc, &self.encoder.mid_block_1, &cur_x, &cur_alt, h, w);
        try attnBlock(&sc, &self.encoder.mid_attn_1, cur_x, h, w);
        try resnetBlock(&sc, &self.encoder.mid_block_2, &cur_x, &cur_alt, h, w);

        // norm_out + silu -> conv_out (3x3) -> quant_conv (1x1) -> norm + patch
        try groupNorm(&sc, cur_x, self.encoder.norm_out, cur_alt, self.encoder.conv_out.in_c, h * w, true);
        try conv3x3(&sc, cur_alt, self.encoder.conv_out, cur_x, h, w, 1, 0, false);
        try conv1x1(&sc, cur_x, self.encoder.quant_conv, cur_alt, h, w);

        const norm_total = try dit.checkedMulBytes(&.{ self.cfg.z_channels, h, w });
        const norm_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .c_off = 0,
            .d_off = @intCast(out_off_bytes),
            .m = h,
            .n = w,
            .k = self.cfg.z_channels,
            .extra0 = 2 * self.cfg.z_channels,
            .flags = if (self.act_bf16) 1 else 0,
        };
        const kernel_name: [:0]const u8 = switch (mode) {
            .patch2 => "id_norm_patch2_nhwc",
            .patch4 => "id_norm_patch4_nhwc",
        };
        try gpu.dispatch(ctx, kernel_name, &.{ cur_alt, self.shift_buf, self.scale_buf, out_buf }, &norm_p, try dit.grid1d(norm_total, 256), 256);

        try gpu.finish(ctx);
    }

    /// Encodes interleaved RGB u8 `[height * width * 3]` (multiples of 32) to normalized 4x4-patched
    /// reference latents `[(lh/4)*(lw/4), 16*z_channels]` F32 at `out_ref_buf + out_ref_off_bytes`.
    pub fn encode(
        self: *const Flux2VAE,
        ctx: metal.Context,
        rgb_u8: []const u8,
        height: u32,
        width: u32,
        out_ref_buf: metal.Buffer,
        out_ref_off_bytes: usize,
    ) !void {
        if (height == 0 or width == 0 or (height % 32) != 0 or (width % 32) != 0) {
            return error.InvalidSpatialSize;
        }
        const expected_rgb = try dit.checkedMulBytes(&.{ height, width, self.cfg.in_channels });
        if (rgb_u8.len != expected_rgb) return error.InvalidInputSize;

        const lh = height / 8;
        const lw = width / 8;
        const gh = lh / 4;
        const gw = lw / 4;
        const ref_bytes = try dit.checkedMulBytes(&.{ gh, gw, 16 * self.cfg.z_channels, 4 });
        try dit.checkedEndOffset(out_ref_off_bytes, ref_bytes, out_ref_buf.len);

        try self.encodeMoments(ctx, rgb_u8, height, width, .patch4, out_ref_buf, out_ref_off_bytes);
    }

    /// Encodes interleaved RGB u8 `[height * width * 3]` (multiples of 16) to normalized 2x2-patched
    /// init latents `[(height/16)*(width/16), 4*z_channels]` F32 at `out_z_buf + out_z_off_bytes`.
    pub fn encodeInitLatent(
        self: *const Flux2VAE,
        ctx: metal.Context,
        rgb_u8: []const u8,
        height: u32,
        width: u32,
        out_z_buf: metal.Buffer,
        out_z_off_bytes: usize,
    ) !void {
        if (height == 0 or width == 0 or (height % 16) != 0 or (width % 16) != 0) {
            return error.InvalidSpatialSize;
        }
        const expected_rgb = try dit.checkedMulBytes(&.{ height, width, self.cfg.in_channels });
        if (rgb_u8.len != expected_rgb) return error.InvalidInputSize;

        const gh = height / 16;
        const gw = width / 16;
        const z_bytes = try dit.checkedMulBytes(&.{ gh, gw, 4 * self.cfg.z_channels, 4 });
        try dit.checkedEndOffset(out_z_off_bytes, z_bytes, out_z_buf.len);

        try self.encodeMoments(ctx, rgb_u8, height, width, .patch2, out_z_buf, out_z_off_bytes);
    }
};

fn groupNorm(sc: *const Scratch, x: metal.Buffer, gn: GroupNormWeight, out: metal.Buffer, c: u32, spatial: u32, apply_silu: bool) !void {
    if (c == 0 or (c % num_groups) != 0) return error.InvalidChannelCount;
    const chunks: u32 = @min(gn_max_chunks, @max(@as(u32, 1), (spatial + 1023) / 1024));
    const stats_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = 0,
        .m = spatial,
        .n = c,
        .extra0 = num_groups,
        .extra1 = chunks,
        .flags = if (sc.act_bf16) 1 else 0,
    };
    const stat_groups = std.math.mul(usize, @as(usize, num_groups), @as(usize, chunks)) catch return error.InvalidDispatch;
    try gpu.dispatchGroups(sc.ctx, "id_groupnorm_nhwc_stats", &.{ x, sc.gn_stats }, &stats_p, stat_groups, 256);

    const red_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = 0,
        .extra0 = num_groups,
        .extra1 = chunks,
        .eps = gn_eps,
    };
    try gpu.dispatchGroups(sc.ctx, "id_groupnorm_nhwc_reduce", &.{ sc.gn_stats, sc.gn_mean_inv }, &red_p, num_groups, 64);

    const g_ch = c / num_groups;
    const vec4_ok = sc.act_bf16 and (g_ch & 3) == 0 and (c & 3) == 0;
    const flags: u32 = (if (sc.act_bf16) @as(u32, 1 | 4) else 0) |
        (if (gn.bf16) @as(u32, 2) else 0) |
        (if (apply_silu) @as(u32, 8) else 0) |
        (if (vec4_ok) @as(u32, 16) else 0);
    const apply_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = @intCast(gn.gamma.offset),
        .c_off = @intCast(gn.beta.offset),
        .d_off = 0,
        .m = spatial,
        .n = c,
        .extra0 = num_groups,
        .extra1 = 0,
        .extra2 = 0,
        .flags = flags,
    };
    const apply_threads = if (vec4_ok)
        try dit.checkedMulBytes(&.{ spatial, c / 4 })
    else
        try dit.checkedMulBytes(&.{ spatial, c });
    try gpu.dispatch(sc.ctx, "id_groupnorm_nhwc_apply", &.{ x, gn.gamma.buffer, gn.beta.buffer, sc.gn_mean_inv, out }, &apply_p, try dit.grid1d(apply_threads, 256), 256);
}

fn conv1x1(sc: *const Scratch, x: metal.Buffer, cw: ConvWeight, out: metal.Buffer, h: u32, w: u32) !void {
    const spatial = std.math.mul(u32, h, w) catch return error.ShapeOverflow;
    try dit.dispatchLinear(sc.ctx, .{
        .x_buf = x,
        .x_bf16 = sc.act_bf16,
        .w = cw.asLinear(),
        .m = spatial,
        .n = cw.out_c,
        .k = cw.in_c,
        .dst_buf = out,
        .dst_bf16 = sc.act_bf16,
        .dummy_buf = sc.dummy,
    });
}

fn conv3x3(sc: *const Scratch, x: metal.Buffer, cw: ConvWeight, out: metal.Buffer, h: u32, w: u32, stride: u32, pad_mode: u32, add_dst: bool) !void {
    const out_h: u32 = if (stride == 1) h else if (stride == 2 and pad_mode == 1) blk: {
        if (h < 2) return error.InvalidSpatialSize;
        break :blk h / 2;
    } else return error.InvalidConvParams;
    const out_w: u32 = if (stride == 1) w else if (stride == 2 and pad_mode == 1) blk: {
        if (w < 2) return error.InvalidSpatialSize;
        break :blk w / 2;
    } else return error.InvalidConvParams;

    const out_pixels = std.math.mul(u32, out_h, out_w) catch return error.ShapeOverflow;
    const col_k = cw.col_k;
    const strip_pix = try sc.stripPixels(out_pixels, col_k);
    const eb = dit.elemBytes(sc.act_bf16);
    const vec4_ok = sc.act_bf16 and (cw.in_c & 3) == 0 and col_k == cw.in_c * 9;
    const im2col_flags: u32 = (if (sc.act_bf16) @as(u32, 1 | 2) else 0) | (if (vec4_ok) @as(u32, 4) else 0);

    var pix_start: u32 = 0;
    while (pix_start < out_pixels) {
        const pix_count = @min(strip_pix, out_pixels - pix_start);
        const im2col_threads = if (vec4_ok)
            try dit.checkedMulBytes(&.{ pix_count, col_k / 4 })
        else
            try dit.checkedMulBytes(&.{ pix_count, col_k });

        const im2col_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .m = cw.in_c,
            .n = h,
            .k = w,
            .extra0 = stride,
            .extra1 = pad_mode,
            .extra2 = out_h,
            .extra3 = out_w,
            .extra4 = pix_start,
            .extra5 = pix_count,
            .extra6 = col_k,
            .flags = im2col_flags,
        };
        try gpu.dispatch(sc.ctx, "id_im2col_3x3_nhwc", &.{ x, sc.col_buf }, &im2col_p, try dit.grid1d(im2col_threads, 256), 256);

        const dst_off = try dit.checkedMulBytes(&.{ pix_start, cw.out_c, eb });
        try dit.dispatchLinear(sc.ctx, .{
            .x_buf = sc.col_buf,
            .x_bf16 = sc.act_bf16,
            .w = cw.asLinear(),
            .m = pix_count,
            .n = cw.out_c,
            .k = col_k,
            .dst_buf = out,
            .dst_off = dst_off,
            .dst_bf16 = sc.act_bf16,
            .add_dst = add_dst,
            .dummy_buf = sc.dummy,
        });

        pix_start += pix_count;
    }
}

/// Runs an NHWC ResnetBlock updating `cur_x` (and swapping with `cur_alt` when `in_c != out_c`).
/// Fuses the residual add directly into `conv2` (`add_dst = true`), eliminating `id_residual_add`.
fn resnetBlock(sc: *const Scratch, blk: *const ResnetBlock, cur_x: *metal.Buffer, cur_alt: *metal.Buffer, h: u32, w: u32) !void {
    const spatial = std.math.mul(u32, h, w) catch return error.ShapeOverflow;

    if (blk.nin_shortcut) |skip| {
        try conv1x1(sc, cur_x.*, skip, cur_alt.*, h, w);
    }

    try groupNorm(sc, cur_x.*, blk.norm1, sc.tmp1, blk.in_c, spatial, true);
    try conv3x3(sc, sc.tmp1, blk.conv1, sc.tmp2, h, w, 1, 0, false);
    try groupNorm(sc, sc.tmp2, blk.norm2, sc.tmp1, blk.out_c, spatial, true);
    if (blk.nin_shortcut != null) {
        try conv3x3(sc, sc.tmp1, blk.conv2, cur_alt.*, h, w, 1, 0, true);
        std.mem.swap(metal.Buffer, cur_x, cur_alt);
    } else {
        try conv3x3(sc, sc.tmp1, blk.conv2, cur_x.*, h, w, 1, 0, true);
    }
}

/// Runs single-head mid-block spatial self-attention in-place on NHWC `x` (`x += proj_out(attn(norm(x)))`).
/// Reuses `sc.col_buf` for Q/K/V/attn_out when <= 128 MB, avoiding per-call allocs and mid-decode `gpu.finish`.
fn attnBlock(sc: *const Scratch, attn: *const AttnBlock, x: metal.Buffer, h: u32, w: u32) !void {
    const c = attn.c;
    const spatial = std.math.mul(u32, h, w) catch return error.ShapeOverflow;
    const total = try dit.checkedMulBytes(&.{ c, spatial });
    const eb = dit.elemBytes(sc.act_bf16);
    const nhwc_bytes = try dit.checkedMulBytes(&.{ total, eb });
    const stride_bytes = alignUp(nhwc_bytes, 256);

    try groupNorm(sc, x, attn.norm, sc.tmp1, c, spatial, false);

    const fits_col = (stride_bytes <= sc.col_cap_bytes / 4);
    var own_qkv: ?metal.Buffer = null;
    defer if (own_qkv) |b| {
        gpu.finish(sc.ctx) catch {};
        b.deinit();
    };
    const work_buf: metal.Buffer = if (fits_col) sc.col_buf else blk: {
        const b = try allocRes(sc.ctx, try dit.checkedMulBytes(&.{ stride_bytes, 4 }));
        own_qkv = b;
        break :blk b;
    };

    const q_off: usize = 0;
    const k_off: usize = stride_bytes;
    const v_off: usize = stride_bytes * 2;
    const o_off: usize = stride_bytes * 3;

    try dit.dispatchLinear(sc.ctx, .{ .x_buf = sc.tmp1, .x_bf16 = sc.act_bf16, .w = attn.q.asLinear(), .m = spatial, .n = c, .k = c, .dst_buf = work_buf, .dst_off = q_off, .dst_bf16 = sc.act_bf16, .dummy_buf = sc.dummy });
    try dit.dispatchLinear(sc.ctx, .{ .x_buf = sc.tmp1, .x_bf16 = sc.act_bf16, .w = attn.k.asLinear(), .m = spatial, .n = c, .k = c, .dst_buf = work_buf, .dst_off = k_off, .dst_bf16 = sc.act_bf16, .no_barrier = true, .dummy_buf = sc.dummy });
    try dit.dispatchLinear(sc.ctx, .{ .x_buf = sc.tmp1, .x_bf16 = sc.act_bf16, .w = attn.v.asLinear(), .m = spatial, .n = c, .k = c, .dst_buf = work_buf, .dst_off = v_off, .dst_bf16 = sc.act_bf16, .no_barrier = true, .dummy_buf = sc.dummy });

    try dit.dispatchAttention(sc.ctx, .{
        .q_buf = work_buf,
        .q_off = q_off,
        .k_buf = work_buf,
        .k_off = k_off,
        .v_buf = work_buf,
        .v_off = v_off,
        .out_buf = work_buf,
        .out_off = o_off,
        .m = spatial,
        .n = spatial,
        .heads = 1,
        .kv_heads = 1,
        .dim = c,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c))),
        .qkv_bf16 = sc.act_bf16,
        .out_bf16 = sc.act_bf16,
        .dummy_buf = sc.dummy,
    });

    try dit.dispatchLinear(sc.ctx, .{
        .x_buf = work_buf,
        .x_off = o_off,
        .x_bf16 = sc.act_bf16,
        .w = attn.proj_out.asLinear(),
        .m = spatial,
        .n = c,
        .k = c,
        .dst_buf = x,
        .dst_bf16 = sc.act_bf16,
        .add_dst = true,
        .dummy_buf = sc.dummy,
    });
}

fn loadEncoder(gpa: std.mem.Allocator, cfg: config.AutoEncoderParams, km: *const KeyMap) !EncoderWeights {
    const ch = cfg.ch;
    const mid_ch = ch * cfg.ch_mult[num_resolutions - 1];
    var buf: [256]u8 = undefined;

    const conv_in = try loadConv(km, "encoder.conv_in", ch, cfg.in_channels, 3, false);

    var down: [num_resolutions]DownLevel = undefined;
    var init_levels: usize = 0;
    errdefer for (down[0..init_levels]) |*dl| gpa.free(dl.blocks);

    var cur_in: u32 = ch;
    for (0..num_resolutions) |i| {
        const cur_out = ch * cfg.ch_mult[i];
        const blocks = try gpa.alloc(ResnetBlock, cfg.num_res_blocks);
        down[i] = .{ .blocks = blocks, .downsample = null };
        init_levels += 1;
        for (0..cfg.num_res_blocks) |j| {
            const prefix = std.fmt.bufPrint(&buf, "encoder.down.{d}.block.{d}", .{ i, j }) catch return error.KeyTooLong;
            blocks[j] = try loadResnet(km, prefix, cur_in, cur_out);
            cur_in = cur_out;
        }
        if (i + 1 < num_resolutions) {
            const ds_prefix = std.fmt.bufPrint(&buf, "encoder.down.{d}.downsample.conv", .{i}) catch return error.KeyTooLong;
            down[i].downsample = try loadConv(km, ds_prefix, cur_out, cur_out, 3, false);
        }
    }

    const mid_block_1 = try loadResnet(km, "encoder.mid.block_1", mid_ch, mid_ch);
    const mid_attn_1 = try loadAttn(km, "encoder.mid.attn_1", mid_ch);
    const mid_block_2 = try loadResnet(km, "encoder.mid.block_2", mid_ch, mid_ch);
    const norm_out = try loadGroupNorm(km, "encoder.norm_out", mid_ch);
    const conv_out = try loadConv(km, "encoder.conv_out", 2 * cfg.z_channels, mid_ch, 3, false);
    const quant_conv = try loadConv(km, "encoder.quant_conv", 2 * cfg.z_channels, 2 * cfg.z_channels, 1, false);

    return .{
        .conv_in = conv_in,
        .down = down,
        .mid_block_1 = mid_block_1,
        .mid_attn_1 = mid_attn_1,
        .mid_block_2 = mid_block_2,
        .norm_out = norm_out,
        .conv_out = conv_out,
        .quant_conv = quant_conv,
    };
}

fn loadDecoder(gpa: std.mem.Allocator, cfg: config.AutoEncoderParams, km: *const KeyMap) !DecoderWeights {
    const ch = cfg.ch;
    const mid_ch = ch * cfg.ch_mult[num_resolutions - 1];
    var buf: [256]u8 = undefined;

    const post_quant_conv = try loadConv(km, "decoder.post_quant_conv", cfg.z_channels, cfg.z_channels, 1, false);
    const conv_in = try loadConv(km, "decoder.conv_in", mid_ch, cfg.z_channels, 3, false);
    const mid_block_1 = try loadResnet(km, "decoder.mid.block_1", mid_ch, mid_ch);
    const mid_attn_1 = try loadAttn(km, "decoder.mid.attn_1", mid_ch);
    const mid_block_2 = try loadResnet(km, "decoder.mid.block_2", mid_ch, mid_ch);

    var up: [num_resolutions]UpLevel = undefined;
    var init_mask: [num_resolutions]bool = .{ false, false, false, false };
    errdefer for (0..num_resolutions) |i| {
        if (init_mask[i]) gpa.free(up[i].blocks);
    };

    var cur_in: u32 = mid_ch;
    var lvl: usize = num_resolutions;
    while (lvl > 0) {
        lvl -= 1;
        const cur_out = ch * cfg.ch_mult[lvl];
        const blocks = try gpa.alloc(ResnetBlock, cfg.num_res_blocks + 1);
        up[lvl] = .{ .blocks = blocks, .upsample = null };
        init_mask[lvl] = true;
        for (0..cfg.num_res_blocks + 1) |j| {
            const prefix = std.fmt.bufPrint(&buf, "decoder.up.{d}.block.{d}", .{ lvl, j }) catch return error.KeyTooLong;
            blocks[j] = try loadResnet(km, prefix, cur_in, cur_out);
            cur_in = cur_out;
        }
        if (lvl != 0) {
            const up_prefix = std.fmt.bufPrint(&buf, "decoder.up.{d}.upsample.conv", .{lvl}) catch return error.KeyTooLong;
            up[lvl].upsample = try loadConv(km, up_prefix, cur_out, cur_out, 3, false);
        }
    }

    const norm_out = try loadGroupNorm(km, "decoder.norm_out", cur_in);
    const conv_out = try loadConv(km, "decoder.conv_out", cfg.out_ch, cur_in, 3, false);

    return .{
        .post_quant_conv = post_quant_conv,
        .conv_in = conv_in,
        .mid_block_1 = mid_block_1,
        .mid_attn_1 = mid_attn_1,
        .mid_block_2 = mid_block_2,
        .up = up,
        .norm_out = norm_out,
        .conv_out = conv_out,
    };
}

fn freeEncoder(gpa: std.mem.Allocator, enc: *const EncoderWeights) void {
    for (enc.down) |dl| gpa.free(dl.blocks);
}

fn freeDecoder(gpa: std.mem.Allocator, dec: *const DecoderWeights) void {
    for (dec.up) |ul| gpa.free(ul.blocks);
}

fn loadGroupNorm(km: *const KeyMap, prefix: []const u8, c: u32) !GroupNormWeight {
    if (c % num_groups != 0) return error.InvalidChannelCount;
    var buf: [256]u8 = undefined;
    const wk = std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}) catch return error.KeyTooLong;
    const gamma = try km.require(wk);
    const bk = std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}) catch return error.KeyTooLong;
    const beta = try km.require(bk);
    if (gamma.shape.len != 1 or gamma.shape[0] != c or beta.shape.len != 1 or beta.shape[0] != c) {
        return error.WeightShapeMismatch;
    }
    const g_bf16 = try dit.checkDtype(gamma.dtype);
    const b_bf16 = try dit.checkDtype(beta.dtype);
    if (g_bf16 != b_bf16) return error.WeightDTypeMismatch;
    return .{ .gamma = gamma, .beta = beta, .bf16 = g_bf16 };
}

fn loadConv(km: *const KeyMap, prefix: []const u8, out_c: u32, in_c: u32, k: u32, allow_2d: bool) !ConvWeight {
    var buf: [256]u8 = undefined;
    const wk = std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}) catch return error.KeyTooLong;
    const w = try km.require(wk);
    _ = try dit.checkDtype(w.dtype);

    const ok_4d = w.shape.len == 4 and w.shape[0] == out_c and w.shape[1] == in_c and w.shape[2] == k and w.shape[3] == k;
    const ok_2d = allow_2d and k == 1 and w.shape.len == 2 and w.shape[0] == out_c and w.shape[1] == in_c;
    if (!ok_4d and !ok_2d) return error.WeightShapeMismatch;

    const bk = std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}) catch return error.KeyTooLong;
    const bias = km.get(bk);
    if (bias) |b| {
        if (b.shape.len != 1 or b.shape[0] != out_c) return error.WeightShapeMismatch;
        _ = try dit.checkDtype(b.dtype);
    }
    return .{ .w = w, .bias = bias, .out_c = out_c, .in_c = in_c, .k = k, .col_k = convColK(in_c, k) };
}

fn addRepackConvBytes(cur: *usize, cw: ConvWeight) !void {
    if (cw.k != 3) return;
    const eb = dit.elemBytes(try dit.checkDtype(cw.w.dtype));
    cur.* = alignUp(cur.*, 16);
    cur.* = std.math.add(usize, cur.*, try dit.checkedMulBytes(&.{ cw.out_c, cw.col_k, eb })) catch return error.ShapeOverflow;
}

fn addRepackResnetBytes(cur: *usize, blk: ResnetBlock) !void {
    try addRepackConvBytes(cur, blk.conv1);
    try addRepackConvBytes(cur, blk.conv2);
}

fn calcRepackBytes(enc: *const EncoderWeights, dec: *const DecoderWeights) !usize {
    var cur: usize = 0;
    try addRepackConvBytes(&cur, enc.conv_in);
    for (enc.down) |dl| {
        for (dl.blocks) |blk| try addRepackResnetBytes(&cur, blk);
        if (dl.downsample) |ds| try addRepackConvBytes(&cur, ds);
    }
    try addRepackResnetBytes(&cur, enc.mid_block_1);
    try addRepackResnetBytes(&cur, enc.mid_block_2);
    try addRepackConvBytes(&cur, enc.conv_out);

    try addRepackConvBytes(&cur, dec.conv_in);
    try addRepackResnetBytes(&cur, dec.mid_block_1);
    try addRepackResnetBytes(&cur, dec.mid_block_2);
    for (dec.up) |ul| {
        for (ul.blocks) |blk| try addRepackResnetBytes(&cur, blk);
        if (ul.upsample) |up| try addRepackConvBytes(&cur, up);
    }
    try addRepackConvBytes(&cur, dec.conv_out);
    return cur;
}

fn repackConv3x3(ctx: metal.Context, cw: *ConvWeight, dst_buf: metal.Buffer, cur: *usize) !void {
    if (cw.k != 3) return;
    const is_bf16 = try dit.checkDtype(cw.w.dtype);
    const eb = dit.elemBytes(is_bf16);
    const off = alignUp(cur.*, 16);
    const len = try dit.checkedMulBytes(&.{ cw.out_c, cw.col_k, eb });
    cur.* = off + len;

    const total = try dit.checkedMulBytes(&.{ cw.out_c, cw.col_k });
    const p: gpu.IdParams = .{
        .a_off = @intCast(cw.w.offset),
        .b_off = @intCast(off),
        .m = cw.out_c,
        .n = cw.in_c,
        .k = cw.col_k,
        .flags = if (is_bf16) 1 else 0,
    };
    try gpu.dispatch(ctx, "id_repack_conv3x3_oihw_to_ohwi", &.{ cw.w.buffer, dst_buf }, &p, try dit.grid1d(total, 256), 256);

    cw.w = .{
        .buffer = dst_buf,
        .host_bytes = dst_buf.structs(u8),
        .offset = off,
        .len = len,
        .dtype = cw.w.dtype,
        .shape = cw.w.shape,
    };
}

fn repackResnet(ctx: metal.Context, blk: *ResnetBlock, dst_buf: metal.Buffer, cur: *usize) !void {
    try repackConv3x3(ctx, &blk.conv1, dst_buf, cur);
    try repackConv3x3(ctx, &blk.conv2, dst_buf, cur);
}

fn repackEncoder(ctx: metal.Context, enc: *EncoderWeights, dst_buf: metal.Buffer, cur: *usize) !void {
    try repackConv3x3(ctx, &enc.conv_in, dst_buf, cur);
    for (&enc.down) |*dl| {
        for (dl.blocks) |*blk| try repackResnet(ctx, blk, dst_buf, cur);
        if (dl.downsample) |*ds| try repackConv3x3(ctx, ds, dst_buf, cur);
    }
    try repackResnet(ctx, &enc.mid_block_1, dst_buf, cur);
    try repackResnet(ctx, &enc.mid_block_2, dst_buf, cur);
    try repackConv3x3(ctx, &enc.conv_out, dst_buf, cur);
}

fn repackDecoder(ctx: metal.Context, dec: *DecoderWeights, dst_buf: metal.Buffer, cur: *usize) !void {
    try repackConv3x3(ctx, &dec.conv_in, dst_buf, cur);
    try repackResnet(ctx, &dec.mid_block_1, dst_buf, cur);
    try repackResnet(ctx, &dec.mid_block_2, dst_buf, cur);
    for (&dec.up) |*ul| {
        for (ul.blocks) |*blk| try repackResnet(ctx, blk, dst_buf, cur);
        if (ul.upsample) |*up| try repackConv3x3(ctx, up, dst_buf, cur);
    }
    try repackConv3x3(ctx, &dec.conv_out, dst_buf, cur);
}

fn loadResnet(km: *const KeyMap, prefix: []const u8, in_c: u32, out_c: u32) !ResnetBlock {
    var buf: [256]u8 = undefined;
    const n1k = std.fmt.bufPrint(&buf, "{s}.norm1", .{prefix}) catch return error.KeyTooLong;
    const norm1 = try loadGroupNorm(km, n1k, in_c);
    const c1k = std.fmt.bufPrint(&buf, "{s}.conv1", .{prefix}) catch return error.KeyTooLong;
    const conv1 = try loadConv(km, c1k, out_c, in_c, 3, false);
    const n2k = std.fmt.bufPrint(&buf, "{s}.norm2", .{prefix}) catch return error.KeyTooLong;
    const norm2 = try loadGroupNorm(km, n2k, out_c);
    const c2k = std.fmt.bufPrint(&buf, "{s}.conv2", .{prefix}) catch return error.KeyTooLong;
    const conv2 = try loadConv(km, c2k, out_c, out_c, 3, false);
    const nin_shortcut: ?ConvWeight = if (in_c != out_c) blk: {
        const sk = std.fmt.bufPrint(&buf, "{s}.nin_shortcut", .{prefix}) catch return error.KeyTooLong;
        break :blk try loadConv(km, sk, out_c, in_c, 1, false);
    } else null;
    return .{
        .norm1 = norm1,
        .conv1 = conv1,
        .norm2 = norm2,
        .conv2 = conv2,
        .nin_shortcut = nin_shortcut,
        .in_c = in_c,
        .out_c = out_c,
    };
}

fn loadAttn(km: *const KeyMap, prefix: []const u8, c: u32) !AttnBlock {
    var buf: [256]u8 = undefined;
    const nk = std.fmt.bufPrint(&buf, "{s}.norm", .{prefix}) catch return error.KeyTooLong;
    const norm = try loadGroupNorm(km, nk, c);
    const qk = std.fmt.bufPrint(&buf, "{s}.q", .{prefix}) catch return error.KeyTooLong;
    const q = try loadConv(km, qk, c, c, 1, true);
    const kk = std.fmt.bufPrint(&buf, "{s}.k", .{prefix}) catch return error.KeyTooLong;
    const k = try loadConv(km, kk, c, c, 1, true);
    const vk = std.fmt.bufPrint(&buf, "{s}.v", .{prefix}) catch return error.KeyTooLong;
    const v = try loadConv(km, vk, c, c, 1, true);
    const pk = std.fmt.bufPrint(&buf, "{s}.proj_out", .{prefix}) catch return error.KeyTooLong;
    const proj_out = try loadConv(km, pk, c, c, 1, true);
    return .{ .norm = norm, .q = q, .k = k, .v = v, .proj_out = proj_out, .c = c };
}

fn maxDecodeNchwBytes(cfg: config.AutoEncoderParams, lh: u32, lw: u32, eb: usize) !usize {
    var max_bytes: usize = 0;
    var h: usize = lh;
    var w: usize = lw;
    const mid_ch: usize = cfg.ch * cfg.ch_mult[num_resolutions - 1];
    max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ cfg.z_channels, h, w, eb }));
    max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ mid_ch, h, w, eb }));
    var lvl: usize = num_resolutions;
    while (lvl > 0) {
        lvl -= 1;
        const c: usize = cfg.ch * cfg.ch_mult[lvl];
        max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ c, h, w, eb }));
        if (lvl != 0) {
            h = std.math.mul(usize, h, 2) catch return error.ShapeOverflow;
            w = std.math.mul(usize, w, 2) catch return error.ShapeOverflow;
            max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ c, h, w, eb }));
        }
    }
    max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ cfg.out_ch, h, w, eb }));
    return max_bytes;
}

fn maxEncodeNchwBytes(cfg: config.AutoEncoderParams, height: u32, width: u32, eb: usize) !usize {
    var max_bytes: usize = try dit.checkedMulBytes(&.{ cfg.in_channels, height, width, eb });
    var h: usize = height;
    var w: usize = width;
    for (0..num_resolutions) |i| {
        const c: usize = cfg.ch * cfg.ch_mult[i];
        max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ c, h, w, eb }));
        if (i + 1 < num_resolutions) {
            h /= 2;
            w /= 2;
        }
    }
    max_bytes = @max(max_bytes, try dit.checkedMulBytes(&.{ 2 * cfg.z_channels, h, w, eb }));
    return max_bytes;
}

fn allocRes(ctx: metal.Context, bytes: usize) !metal.Buffer {
    const buf = try ctx.allocBytes(bytes);
    errdefer buf.deinit();
    if (!gpu.isMetal4(ctx)) try ctx.resident(buf);
    return buf;
}

fn allocZeroed(ctx: metal.Context, bytes: usize) !metal.Buffer {
    const buf = try allocRes(ctx, bytes);
    errdefer buf.deinit();
    try buf.zero(ctx);
    return buf;
}

fn uploadF32Const(ctx: metal.Context, vals: []const f32) !metal.Buffer {
    const bytes = std.mem.sliceAsBytes(vals);
    const buf = try allocRes(ctx, bytes.len);
    errdefer buf.deinit();
    try buf.upload(ctx, 0, bytes);
    return buf;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn addConvBytes(cur: *usize, out_c: u32, in_c: u32, k: u32, eb: usize) !void {
    const col_k = convColK(in_c, k);
    cur.* = alignUp(cur.*, 16);
    cur.* = std.math.add(usize, cur.*, try dit.checkedMulBytes(&.{ out_c, col_k, eb })) catch return error.ShapeOverflow;
    cur.* = alignUp(cur.*, 16);
    cur.* = std.math.add(usize, cur.*, try dit.checkedMulBytes(&.{ out_c, eb })) catch return error.ShapeOverflow;
}

fn addGnBytes(cur: *usize, c: u32, eb: usize) !void {
    cur.* = alignUp(cur.*, 16);
    cur.* = std.math.add(usize, cur.*, try dit.checkedMulBytes(&.{ c, eb })) catch return error.ShapeOverflow;
    cur.* = alignUp(cur.*, 16);
    cur.* = std.math.add(usize, cur.*, try dit.checkedMulBytes(&.{ c, eb })) catch return error.ShapeOverflow;
}

fn addResnetBytes(cur: *usize, in_c: u32, out_c: u32, eb: usize) !void {
    try addGnBytes(cur, in_c, eb);
    try addConvBytes(cur, out_c, in_c, 3, eb);
    try addGnBytes(cur, out_c, eb);
    try addConvBytes(cur, out_c, out_c, 3, eb);
    if (in_c != out_c) try addConvBytes(cur, out_c, in_c, 1, eb);
}

fn addAttnBytes(cur: *usize, c: u32, eb: usize) !void {
    try addGnBytes(cur, c, eb);
    try addConvBytes(cur, c, c, 1, eb);
    try addConvBytes(cur, c, c, 1, eb);
    try addConvBytes(cur, c, c, 1, eb);
    try addConvBytes(cur, c, c, 1, eb);
}

fn calcSynthBytes(cfg: config.AutoEncoderParams, eb: usize) !usize {
    const ch = cfg.ch;
    const mid_ch = ch * cfg.ch_mult[num_resolutions - 1];
    var cur: usize = 0;

    // Encoder
    try addConvBytes(&cur, ch, cfg.in_channels, 3, eb);
    var cur_in: u32 = ch;
    for (0..num_resolutions) |i| {
        const cur_out = ch * cfg.ch_mult[i];
        for (0..cfg.num_res_blocks) |_| {
            try addResnetBytes(&cur, cur_in, cur_out, eb);
            cur_in = cur_out;
        }
        if (i + 1 < num_resolutions) try addConvBytes(&cur, cur_out, cur_out, 3, eb);
    }
    try addResnetBytes(&cur, mid_ch, mid_ch, eb);
    try addAttnBytes(&cur, mid_ch, eb);
    try addResnetBytes(&cur, mid_ch, mid_ch, eb);
    try addGnBytes(&cur, mid_ch, eb);
    try addConvBytes(&cur, 2 * cfg.z_channels, mid_ch, 3, eb);
    try addConvBytes(&cur, 2 * cfg.z_channels, 2 * cfg.z_channels, 1, eb);

    // Decoder
    try addConvBytes(&cur, cfg.z_channels, cfg.z_channels, 1, eb);
    try addConvBytes(&cur, mid_ch, cfg.z_channels, 3, eb);
    try addResnetBytes(&cur, mid_ch, mid_ch, eb);
    try addAttnBytes(&cur, mid_ch, eb);
    try addResnetBytes(&cur, mid_ch, mid_ch, eb);
    cur_in = mid_ch;
    var lvl: usize = num_resolutions;
    while (lvl > 0) {
        lvl -= 1;
        const cur_out = ch * cfg.ch_mult[lvl];
        for (0..cfg.num_res_blocks + 1) |_| {
            try addResnetBytes(&cur, cur_in, cur_out, eb);
            cur_in = cur_out;
        }
        if (lvl != 0) try addConvBytes(&cur, cur_out, cur_out, 3, eb);
    }
    try addGnBytes(&cur, cur_in, eb);
    try addConvBytes(&cur, cfg.out_ch, cur_in, 3, eb);
    return cur;
}

fn fillRef(buf: metal.Buffer, cur: *usize, count: usize, dtype: st.DType, val: f32) weights.TensorRef {
    const off = alignUp(cur.*, 16);
    const eb: usize = if (dtype == .bf16) 2 else 4;
    const len = count * eb;
    cur.* = off + len;
    const host = buf.structs(u8);
    if (dtype == .bf16) {
        const bval = gpu.f32ToBf16(val);
        const dst: [*]u16 = @ptrCast(@alignCast(host[off..].ptr));
        @memset(dst[0..count], bval);
    } else {
        const dst: [*]f32 = @ptrCast(@alignCast(host[off..].ptr));
        @memset(dst[0..count], val);
    }
    return .{
        .buffer = buf,
        .host_bytes = host,
        .offset = off,
        .len = len,
        .dtype = dtype,
        .shape = &.{},
    };
}

fn synthConv(buf: metal.Buffer, cur: *usize, out_c: u32, in_c: u32, k: u32, dtype: st.DType, w_val: f32) ConvWeight {
    const col_k = convColK(in_c, k);
    const w = fillRef(buf, cur, @as(usize, out_c) * @as(usize, col_k), dtype, w_val);
    const valid_k: usize = @as(usize, in_c) * @as(usize, k) * @as(usize, k);
    if (col_k > valid_k) {
        const host = buf.structs(u8);
        if (dtype == .bf16) {
            const dst: [*]u16 = @ptrCast(@alignCast(host[w.offset..].ptr));
            for (0..out_c) |o| @memset(dst[o * col_k + valid_k .. (o + 1) * col_k], 0);
        } else {
            const dst: [*]f32 = @ptrCast(@alignCast(host[w.offset..].ptr));
            for (0..out_c) |o| @memset(dst[o * col_k + valid_k .. (o + 1) * col_k], 0.0);
        }
    }
    const bias = fillRef(buf, cur, out_c, dtype, 0.0);
    return .{ .w = w, .bias = bias, .out_c = out_c, .in_c = in_c, .k = k, .col_k = col_k };
}

fn synthGn(buf: metal.Buffer, cur: *usize, c: u32, dtype: st.DType, g_val: f32) GroupNormWeight {
    const gamma = fillRef(buf, cur, c, dtype, g_val);
    const beta = fillRef(buf, cur, c, dtype, 0.0);
    return .{ .gamma = gamma, .beta = beta, .bf16 = dtype == .bf16 };
}

fn synthResnet(buf: metal.Buffer, cur: *usize, in_c: u32, out_c: u32, dtype: st.DType, w_val: f32, g_val: f32) ResnetBlock {
    return .{
        .norm1 = synthGn(buf, cur, in_c, dtype, g_val),
        .conv1 = synthConv(buf, cur, out_c, in_c, 3, dtype, w_val),
        .norm2 = synthGn(buf, cur, out_c, dtype, g_val),
        .conv2 = synthConv(buf, cur, out_c, out_c, 3, dtype, w_val),
        .nin_shortcut = if (in_c != out_c) synthConv(buf, cur, out_c, in_c, 1, dtype, w_val) else null,
        .in_c = in_c,
        .out_c = out_c,
    };
}

fn synthAttn(buf: metal.Buffer, cur: *usize, c: u32, dtype: st.DType, w_val: f32, g_val: f32) AttnBlock {
    return .{
        .norm = synthGn(buf, cur, c, dtype, g_val),
        .q = synthConv(buf, cur, c, c, 1, dtype, w_val),
        .k = synthConv(buf, cur, c, c, 1, dtype, w_val),
        .v = synthConv(buf, cur, c, c, 1, dtype, w_val),
        .proj_out = synthConv(buf, cur, c, c, 1, dtype, w_val),
        .c = c,
    };
}

fn buildSynthEncoder(
    gpa: std.mem.Allocator,
    cfg: config.AutoEncoderParams,
    buf: metal.Buffer,
    cur: *usize,
    dtype: st.DType,
    w_val: f32,
    g_val: f32,
) !EncoderWeights {
    const ch = cfg.ch;
    const mid_ch = ch * cfg.ch_mult[num_resolutions - 1];
    const conv_in = synthConv(buf, cur, ch, cfg.in_channels, 3, dtype, w_val);
    var down: [num_resolutions]DownLevel = undefined;
    var init_levels: usize = 0;
    errdefer for (down[0..init_levels]) |*dl| gpa.free(dl.blocks);

    var cur_in: u32 = ch;
    for (0..num_resolutions) |i| {
        const cur_out = ch * cfg.ch_mult[i];
        const blocks = try gpa.alloc(ResnetBlock, cfg.num_res_blocks);
        down[i] = .{ .blocks = blocks, .downsample = null };
        init_levels += 1;
        for (0..cfg.num_res_blocks) |j| {
            blocks[j] = synthResnet(buf, cur, cur_in, cur_out, dtype, w_val, g_val);
            cur_in = cur_out;
        }
        if (i + 1 < num_resolutions) down[i].downsample = synthConv(buf, cur, cur_out, cur_out, 3, dtype, w_val);
    }
    return .{
        .conv_in = conv_in,
        .down = down,
        .mid_block_1 = synthResnet(buf, cur, mid_ch, mid_ch, dtype, w_val, g_val),
        .mid_attn_1 = synthAttn(buf, cur, mid_ch, dtype, w_val, g_val),
        .mid_block_2 = synthResnet(buf, cur, mid_ch, mid_ch, dtype, w_val, g_val),
        .norm_out = synthGn(buf, cur, mid_ch, dtype, g_val),
        .conv_out = synthConv(buf, cur, 2 * cfg.z_channels, mid_ch, 3, dtype, w_val),
        .quant_conv = synthConv(buf, cur, 2 * cfg.z_channels, 2 * cfg.z_channels, 1, dtype, w_val),
    };
}

fn buildSynthDecoder(
    gpa: std.mem.Allocator,
    cfg: config.AutoEncoderParams,
    buf: metal.Buffer,
    cur: *usize,
    dtype: st.DType,
    w_val: f32,
    g_val: f32,
) !DecoderWeights {
    const ch = cfg.ch;
    const mid_ch = ch * cfg.ch_mult[num_resolutions - 1];
    const post_quant_conv = synthConv(buf, cur, cfg.z_channels, cfg.z_channels, 1, dtype, w_val);
    const conv_in = synthConv(buf, cur, mid_ch, cfg.z_channels, 3, dtype, w_val);
    const mid_block_1 = synthResnet(buf, cur, mid_ch, mid_ch, dtype, w_val, g_val);
    const mid_attn_1 = synthAttn(buf, cur, mid_ch, dtype, w_val, g_val);
    const mid_block_2 = synthResnet(buf, cur, mid_ch, mid_ch, dtype, w_val, g_val);

    var up: [num_resolutions]UpLevel = undefined;
    var init_mask: [num_resolutions]bool = .{ false, false, false, false };
    errdefer for (0..num_resolutions) |i| {
        if (init_mask[i]) gpa.free(up[i].blocks);
    };

    var cur_in: u32 = mid_ch;
    var lvl: usize = num_resolutions;
    while (lvl > 0) {
        lvl -= 1;
        const cur_out = ch * cfg.ch_mult[lvl];
        const blocks = try gpa.alloc(ResnetBlock, cfg.num_res_blocks + 1);
        up[lvl] = .{ .blocks = blocks, .upsample = null };
        init_mask[lvl] = true;
        for (0..cfg.num_res_blocks + 1) |j| {
            blocks[j] = synthResnet(buf, cur, cur_in, cur_out, dtype, w_val, g_val);
            cur_in = cur_out;
        }
        if (lvl != 0) up[lvl].upsample = synthConv(buf, cur, cur_out, cur_out, 3, dtype, w_val);
    }
    return .{
        .post_quant_conv = post_quant_conv,
        .conv_in = conv_in,
        .mid_block_1 = mid_block_1,
        .mid_attn_1 = mid_attn_1,
        .mid_block_2 = mid_block_2,
        .up = up,
        .norm_out = synthGn(buf, cur, cur_in, dtype, g_val),
        .conv_out = synthConv(buf, cur, cfg.out_ch, cur_in, 3, dtype, w_val),
    };
}
