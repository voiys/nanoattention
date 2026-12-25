//! Native LFM3-VL / d1-2B Vision encoder (`lfm3_vl_vision`):
//! ImageIO RGB decode -> antialiased bicubic resize (factor 32, a=-0.5) ->
//! merge-block [C=3, T=2, pH=16, pW=16] patchify (frame duplicated) ->
//! linear patchifier + RMSNorm -> 14-layer hybrid conv/full_attention ViT
//! (pre-norm only, 2D axial RoPE, bidirectional GQA FlashAttention D=64, SwiGLU) ->
//! LayerNorm + 2x2 spatial-merge GELU MLP projector.
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("weights");
const metal = weights.metal;
const iv = @import("inkling_vision.zig");
const Allocator = std.mem.Allocator;

pub const default_image_token_id: u32 = 125030;
pub const default_max_image_tokens: u32 = iv.default_max_image_tokens;
pub const default_min_pixels: u64 = 65536;
pub const default_max_pixels: u64 = 16777216;

pub const LayerType = enum { conv, full_attention };

pub const default_layer_types: [14]LayerType = .{
    .conv,           .conv,           .full_attention,
    .conv,           .full_attention, .conv,
    .full_attention, .conv,           .full_attention,
    .conv,           .full_attention, .conv,
    .full_attention, .conv,
};

pub const Config = struct {
    image_token_id: u32 = default_image_token_id,
    downsample_factor: u32 = 2,
    projector_bias: bool = true,
    projector_hidden_act: []const u8 = "gelu",
    projector_hidden_size: u32 = 4096,
    projector_layer_norm_eps: f32 = 1e-6,
    min_pixels: u64 = default_min_pixels,
    max_pixels: u64 = default_max_pixels,

    hidden_size: u32 = 1024,
    intermediate_size: u32 = 2560,
    num_hidden_layers: u32 = 14,
    layer_types: []const LayerType = &default_layer_types,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 8,
    norm_eps: f32 = 1e-5,
    in_channels: u32 = 3,
    patch_size: u32 = 16,
    spatial_merge_size: u32 = 2,
    temporal_patch_size: u32 = 2,
    conv_kernel_size: u32 = 3,
    rope_theta: f32 = 1e6,
    text_hidden_size: u32 = 2048,

    pub fn headDim(self: Config) u32 {
        return self.hidden_size / self.num_attention_heads;
    }
    pub fn kvHiddenSize(self: Config) u32 {
        return self.num_key_value_heads * self.headDim();
    }
    pub fn patchRawPixels(self: Config) u32 {
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
    }
    pub fn factor(self: Config) u32 {
        return self.patch_size * self.spatial_merge_size;
    }
    pub fn mergeDim(self: Config) u32 {
        return self.spatial_merge_size * self.spatial_merge_size * self.hidden_size;
    }
};

fn jsonObj(v: ?std.json.Value) !std.json.ObjectMap {
    const val = v orelse return error.MissingVisionConfig;
    return switch (val) {
        .object => |o| o,
        else => error.InvalidVisionConfig,
    };
}
fn jsonU32(v: ?std.json.Value, default: u32) !u32 {
    const val = v orelse return default;
    return switch (val) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidVisionConfig,
        else => error.InvalidVisionConfig,
    };
}
fn jsonU64(v: ?std.json.Value, default: u64) !u64 {
    const val = v orelse return default;
    return switch (val) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidVisionConfig,
        else => error.InvalidVisionConfig,
    };
}
fn jsonF32(v: ?std.json.Value, default: f32) !f32 {
    const val = v orelse return default;
    return switch (val) {
        .integer => |n| @floatFromInt(n),
        .float => |n| @floatCast(n),
        else => error.InvalidVisionConfig,
    };
}
fn jsonBool(v: ?std.json.Value, default: bool) !bool {
    const val = v orelse return default;
    return switch (val) {
        .bool => |b| b,
        else => error.InvalidVisionConfig,
    };
}
fn jsonStr(v: ?std.json.Value, default: []const u8) ![]const u8 {
    const val = v orelse return default;
    return switch (val) {
        .string => |s| s,
        else => error.InvalidVisionConfig,
    };
}

pub fn parseConfig(a: Allocator, config_bytes: []const u8) !Config {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{});
    const root = try jsonObj(parsed);
    const vc = try jsonObj(root.get("vision_config"));
    if (vc.get("model_type")) |mt| {
        if (mt != .string or !std.mem.eql(u8, mt.string, "lfm3_vl_vision")) {
            return error.UnsupportedVisionModelType;
        }
    } else return error.MissingVisionConfigField;

    const num_layers = try jsonU32(vc.get("num_hidden_layers"), 14);
    const layer_types: []const LayerType = if (vc.get("layer_types")) |lt_val| blk: {
        if (lt_val != .array or lt_val.array.items.len != num_layers) return error.InvalidVisionConfig;
        const arr = try a.alloc(LayerType, num_layers);
        for (lt_val.array.items, arr) |item, *dst| {
            if (item != .string) return error.InvalidVisionConfig;
            dst.* = std.meta.stringToEnum(LayerType, item.string) orelse return error.UnsupportedVisionLayerType;
        }
        break :blk arr;
    } else blk: {
        if (num_layers != default_layer_types.len) return error.MissingVisionConfigField;
        break :blk &default_layer_types;
    };

    var rope_theta: f32 = try jsonF32(vc.get("rope_theta"), 1e6);
    if (vc.get("rope_parameters")) |rp_val| {
        if (rp_val != .object) return error.InvalidVisionConfig;
        const rp = rp_val.object;
        if (rp.get("rope_type")) |rt| {
            if (rt != .string or !std.mem.eql(u8, rt.string, "axial")) {
                return error.UnsupportedVisionRopeType;
            }
        }
        rope_theta = try jsonF32(rp.get("rope_theta"), rope_theta);
    }

    const text_hidden_size: u32 = if (root.get("text_config")) |tc_val| blk: {
        if (tc_val != .object) return error.InvalidVisionConfig;
        break :blk try jsonU32(tc_val.object.get("hidden_size"), 2048);
    } else 2048;

    const cfg: Config = .{
        .image_token_id = try jsonU32(root.get("image_token_id"), default_image_token_id),
        .downsample_factor = try jsonU32(root.get("downsample_factor"), 2),
        .projector_bias = try jsonBool(root.get("projector_bias"), true),
        .projector_hidden_act = try jsonStr(root.get("projector_hidden_act"), "gelu"),
        .projector_hidden_size = try jsonU32(root.get("projector_hidden_size"), 4096),
        .projector_layer_norm_eps = try jsonF32(root.get("projector_layer_norm_eps"), 1e-6),
        .min_pixels = default_min_pixels,
        .max_pixels = try jsonU64(root.get("d1_vision_max_pixels"), default_max_pixels),

        .hidden_size = try jsonU32(vc.get("hidden_size"), 1024),
        .intermediate_size = try jsonU32(vc.get("intermediate_size"), 2560),
        .num_hidden_layers = num_layers,
        .layer_types = layer_types,
        .num_attention_heads = try jsonU32(vc.get("num_attention_heads"), 16),
        .num_key_value_heads = try jsonU32(vc.get("num_key_value_heads"), 8),
        .norm_eps = try jsonF32(vc.get("norm_eps") orelse vc.get("rms_norm_eps"), 1e-5),
        .in_channels = try jsonU32(vc.get("in_channels"), 3),
        .patch_size = try jsonU32(vc.get("patch_size"), 16),
        .spatial_merge_size = try jsonU32(vc.get("spatial_merge_size"), 2),
        .temporal_patch_size = try jsonU32(vc.get("temporal_patch_size"), 2),
        .conv_kernel_size = try jsonU32(vc.get("conv_kernel_size"), 3),
        .rope_theta = rope_theta,
        .text_hidden_size = text_hidden_size,
    };

    if (vc.get("head_dim")) |hd_val| {
        const hd_cfg = try jsonU32(hd_val, 0);
        if (cfg.num_attention_heads == 0 or hd_cfg != cfg.hidden_size / cfg.num_attention_heads) {
            return error.UnsupportedVisionConfig;
        }
    }

    if (cfg.hidden_size == 0 or cfg.intermediate_size == 0 or cfg.num_hidden_layers == 0 or
        cfg.num_attention_heads == 0 or cfg.num_key_value_heads == 0 or
        cfg.num_attention_heads % cfg.num_key_value_heads != 0 or
        cfg.hidden_size % cfg.num_attention_heads != 0 or
        cfg.headDim() == 0 or cfg.headDim() % 4 != 0 or
        cfg.in_channels != 3 or cfg.patch_size == 0 or
        cfg.spatial_merge_size == 0 or cfg.temporal_patch_size != 2 or
        cfg.conv_kernel_size != 3 or
        cfg.downsample_factor != cfg.spatial_merge_size or
        cfg.projector_hidden_size == 0 or cfg.text_hidden_size == 0 or
        cfg.layer_types.len != cfg.num_hidden_layers or
        cfg.headDim() == 0 or cfg.headDim() > 128 or
        !std.mem.eql(u8, cfg.projector_hidden_act, "gelu") or
        !(cfg.rope_theta > 0))
    {
        return error.UnsupportedVisionConfig;
    }
    return cfg;
}

// ---- smart_resize (factor = patch_size * spatial_merge_size = 32) -----------

pub const TargetDims = struct {
    resized_w: u32,
    resized_h: u32,
    grid_h: u32,
    grid_w: u32,
    llm_grid_h: u32,
    llm_grid_w: u32,
    visual_tokens: u32,
};

pub fn smartResizeWithMaxPixels(
    w: u32,
    h: u32,
    cfg: Config,
    max_image_tokens: u32,
    max_pixels_override: ?u64,
) !TargetDims {
    if (w == 0 or h == 0) return error.InvalidImageDimensions;
    const rw0: u64 = w;
    const rh0: u64 = h;
    if (@max(rw0, rh0) > 200 * @min(rw0, rh0)) return error.InvalidImageAspectRatio;
    const f_u64: u64 = cfg.factor();
    if (f_u64 == 0) return error.UnsupportedVisionConfig;
    const factor: f64 = @floatFromInt(f_u64);
    const min_tile_area: u64 = try std.math.mul(u64, f_u64, f_u64);
    const base_max = max_pixels_override orelse cfg.max_pixels;
    const eff_max_u64 = if (max_image_tokens > 0)
        @min(base_max, try std.math.mul(u64, @as(u64, max_image_tokens), min_tile_area))
    else
        base_max;
    const eff_max_clamped: u64 = @max(eff_max_u64, min_tile_area);
    const eff_min: f64 = @floatFromInt(@min(cfg.min_pixels, eff_max_u64));
    const eff_max: f64 = @floatFromInt(eff_max_clamped);

    var h_bar: u64 = @max(f_u64, @as(u64, @intFromFloat(@round(@as(f64, @floatFromInt(rh0)) / factor))) * f_u64);
    var w_bar: u64 = @max(f_u64, @as(u64, @intFromFloat(@round(@as(f64, @floatFromInt(rw0)) / factor))) * f_u64);

    const area: f64 = @as(f64, @floatFromInt(h_bar)) * @as(f64, @floatFromInt(w_bar));
    const src_area: f64 = @as(f64, @floatFromInt(rh0)) * @as(f64, @floatFromInt(rw0));
    if (area > eff_max) {
        const beta = @sqrt(src_area / eff_max);
        h_bar = @max(f_u64, @as(u64, @intFromFloat(@floor(@as(f64, @floatFromInt(rh0)) / beta / factor))) * f_u64);
        w_bar = @max(f_u64, @as(u64, @intFromFloat(@floor(@as(f64, @floatFromInt(rw0)) / beta / factor))) * f_u64);
        if (h_bar > eff_max_clamped / w_bar) {
            if (w_bar >= h_bar) {
                const max_w = ((eff_max_clamped / h_bar) / f_u64) * f_u64;
                w_bar = @max(f_u64, max_w);
            } else {
                const max_h = ((eff_max_clamped / w_bar) / f_u64) * f_u64;
                h_bar = @max(f_u64, max_h);
            }
        }
    } else if (area < eff_min) {
        const beta = @sqrt(eff_min / src_area);
        h_bar = @max(f_u64, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(rh0)) * beta / factor))) * f_u64);
        w_bar = @max(f_u64, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(rw0)) * beta / factor))) * f_u64);
    }

    if (h_bar > std.math.maxInt(u32) or w_bar > std.math.maxInt(u32)) return error.InvalidImageDimensions;
    const h_u32: u32 = @intCast(h_bar);
    const w_u32: u32 = @intCast(w_bar);
    const gh = h_u32 / cfg.patch_size;
    const gw = w_u32 / cfg.patch_size;
    const lh = gh / cfg.spatial_merge_size;
    const lw = gw / cfg.spatial_merge_size;
    const vis_tok = std.math.mul(u32, lh, lw) catch return error.InvalidImageDimensions;
    return .{
        .resized_w = w_u32,
        .resized_h = h_u32,
        .grid_h = gh,
        .grid_w = gw,
        .llm_grid_h = lh,
        .llm_grid_w = lw,
        .visual_tokens = vis_tok,
    };
}

pub fn smartResize(w: u32, h: u32, cfg: Config, max_image_tokens: u32) !TargetDims {
    return smartResizeWithMaxPixels(w, h, cfg, max_image_tokens, null);
}

// ---- 2D Axial RoPE table ----------------------------------------------------

/// Populates [gh + gw, hd/4, 2] (cos, sin) floats:
/// - rows 0..gh-1 hold h_pos * inv_freq[0..axis_pairs-1]
/// - rows gh..gh+gw-1 hold w_pos * inv_freq[0..axis_pairs-1]
/// where spatial_dim = hd / 2 and inv_freq[j] = 1 / theta^(2j / spatial_dim).
pub fn fillRopeTable(dst: []f32, gh: u32, gw: u32, hd: u32, theta: f32) void {
    const axis_pairs = hd / 4;
    const spatial_dim: f64 = @floatFromInt(hd / 2);
    const theta_f: f64 = @floatCast(theta);
    for (0..axis_pairs) |j| {
        const inv_freq = 1.0 / std.math.pow(f64, theta_f, @as(f64, @floatFromInt(2 * j)) / spatial_dim);
        for (0..gh) |py| {
            const angle = @as(f64, @floatFromInt(py)) * inv_freq;
            const off = (py * axis_pairs + j) * 2;
            dst[off + 0] = @floatCast(@cos(angle));
            dst[off + 1] = @floatCast(@sin(angle));
        }
        for (0..gw) |px| {
            const angle = @as(f64, @floatFromInt(px)) * inv_freq;
            const off = ((@as(usize, gh) + px) * axis_pairs + j) * 2;
            dst[off + 0] = @floatCast(@cos(angle));
            dst[off + 1] = @floatCast(@sin(angle));
        }
    }
}

// ---- Public output types ----------------------------------------------------

pub const EncodedImage = struct {
    buffer: metal.Buffer,
    tokens: u32,
    llm_grid_h: u32,
    llm_grid_w: u32,
    width: u32,

    pub fn deinit(self: EncodedImage) void {
        self.buffer.deinit();
    }
};

var next_batch_id = std.atomic.Value(u64).init(1);

pub const EncodedBatch = struct {
    id: u64 = 0,
    buffer: metal.Buffer,
    counts: []u32,
    grids: [][2]u32,
    total_tokens: u32,
    width: u32,

    pub fn deinit(self: *EncodedBatch, gpa: Allocator) void {
        self.buffer.deinit();
        gpa.free(self.counts);
        gpa.free(self.grids);
    }
};

// ---- Internal weight / scratch structures -----------------------------------

const ConvLayerWeights = struct {
    in_proj_w: weights.Weight,
    spatial_conv_w: weights.Weight,
    out_proj_w: weights.Weight,
};

const AttnLayerWeights = struct {
    q_proj_w: weights.Weight,
    k_proj_w: weights.Weight,
    v_proj_w: weights.Weight,
    out_proj_w: weights.Weight,
    q_norm_w: weights.Weight,
    k_norm_w: weights.Weight,
};

const LayerOpWeights = union(LayerType) {
    conv: ConvLayerWeights,
    full_attention: AttnLayerWeights,
};

const LayerWeights = struct {
    operator_norm_w: weights.Weight,
    ffn_norm_w: weights.Weight,
    op: LayerOpWeights,
    w1_w: weights.Weight,
    w3_w: weights.Weight,
    w2_w: weights.Weight,
};

const PackedLayerOffs = struct {
    // For conv: op0=in_proj, op1=out_proj, op2=0, op3=0
    // For attn: op0=q_proj, op1=k_proj, op2=v_proj, op3=out_proj
    op0: u32 = 0,
    op1: u32 = 0,
    op2: u32 = 0,
    op3: u32 = 0,
    w1: u32 = 0,
    w3: u32 = 0,
    w2: u32 = 0,
};

const Scratch = struct {
    buf: ?metal.Buffer = null,
    words: usize = 0,
    rope_buf: ?metal.Buffer = null,
    rope_words: usize = 0,
    img_buf: ?metal.Buffer = null,
    img_words: usize = 0,
    tmp_buf: ?metal.Buffer = null,
    tmp_words: usize = 0,
    pending_gpu: bool = false,
    packed_w_buf: ?metal.Buffer = null,
    packed_patchifier_off: u32 = 0,
    packed_layers: ?[]PackedLayerOffs = null,
    packed_proj1_off: u32 = 0,
    packed_proj2_off: u32 = 0,

    fn deinit(self: *Scratch, gpa: Allocator) void {
        if (self.buf) |b| b.deinit();
        if (self.rope_buf) |b| b.deinit();
        if (self.img_buf) |b| b.deinit();
        if (self.tmp_buf) |b| b.deinit();
        if (self.packed_w_buf) |b| b.deinit();
        if (self.packed_layers) |pl| gpa.free(pl);
    }

    fn ensureMetalBuf(ctx: metal.Context, slot: *?metal.Buffer, cap: *usize, need: usize) !metal.Buffer {
        if (slot.* != null and cap.* >= need) return slot.*.?;
        const new_buf = try ctx.alloc(need);
        if (slot.*) |old| old.deinit();
        slot.* = new_buf;
        cap.* = need;
        return new_buf;
    }

    fn ensureBuf(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.buf, &self.words, need);
    }
    fn ensureRope(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.rope_buf, &self.rope_words, need);
    }
    fn ensureImg(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.img_buf, &self.img_words, need);
    }
    fn ensureTmp(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.tmp_buf, &self.tmp_words, need);
    }
};

fn getFloatTensorAnyShape(store: *const weights.Store, name: []const u8, shapes: []const []const usize) !weights.Weight {
    const w = (try store.find(name)) orelse {
        std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
        return error.MissingWeight;
    };
    if (!w.tensor.dtype.isFloat()) return error.WeightDTypeMismatch;
    for (shapes) |s| {
        if (std.mem.eql(usize, s, w.tensor.shape)) return w;
    }
    return error.WeightShapeMismatch;
}

fn flatElems(shape: []const usize) usize {
    var total: usize = 1;
    for (shape) |d| total *= d;
    return total;
}

// ---- GPU LFM3-VL Vision Encoder ---------------------------------------------

pub const VisionEncoder = struct {
    gpa: Allocator,
    ctx: metal.Context,
    cfg: Config,
    layer_types_owned: []LayerType,
    scratch: *Scratch,

    patchifier_w: weights.Weight,
    embedding_norm_w: weights.Weight,
    layers: []LayerWeights,
    proj_ln_w: weights.Weight,
    proj_ln_b: weights.Weight,
    proj_l1_w: weights.Weight,
    proj_l1_b: ?weights.Weight,
    proj_l2_w: weights.Weight,
    proj_l2_b: ?weights.Weight,

    pub fn init(gpa: Allocator, ctx: metal.Context, store: *const weights.Store, config_bytes: []const u8) !VisionEncoder {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const sa = arena.allocator();

        var cfg = try parseConfig(sa, config_bytes);
        const layer_types_owned = try gpa.dupe(LayerType, cfg.layer_types);
        errdefer gpa.free(layer_types_owned);
        cfg.layer_types = layer_types_owned;

        const D = cfg.hidden_size;
        const M = cfg.intermediate_size;
        const KVD = cfg.kvHiddenSize();
        const hd = cfg.headDim();
        const P = cfg.patchRawPixels();
        const k = cfg.conv_kernel_size;
        const merge_dim = cfg.mergeDim();
        const proj_h = cfg.projector_hidden_size;
        const out_h = cfg.text_hidden_size;

        const patch_s2 = [_]usize{ D, P };
        const patch_s5 = [_]usize{ D, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size };
        const patch_shapes = [_][]const usize{ &patch_s2, &patch_s5 };
        const patchifier_w = try getFloatTensorAnyShape(store, "vision_tower.patchifier.weight", &patch_shapes);
        const embedding_norm_w = try store.get("vision_tower.embedding_norm.weight", &.{D});

        const conv_nhwc = [_]usize{ D, k, k, 1 };
        const conv_nchw = [_]usize{ D, 1, k, k };
        const conv_shapes = [_][]const usize{ &conv_nhwc, &conv_nchw };

        const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer gpa.free(layers);
        for (layers, cfg.layer_types, 0..) |*lw, lt, l| {
            const pfx = try std.fmt.allocPrint(sa, "vision_tower.layers.{d}", .{l});
            const op: LayerOpWeights = switch (lt) {
                .conv => .{ .conv = .{
                    .in_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.conv.in_proj.weight", .{pfx}), &.{ 3 * D, D }),
                    .spatial_conv_w = try getFloatTensorAnyShape(store, try std.fmt.allocPrint(sa, "{s}.conv.spatial_conv.weight", .{pfx}), &conv_shapes),
                    .out_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.conv.out_proj.weight", .{pfx}), &.{ D, D }),
                } },
                .full_attention => .{ .full_attention = .{
                    .q_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.q_proj.weight", .{pfx}), &.{ D, D }),
                    .k_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.k_proj.weight", .{pfx}), &.{ KVD, D }),
                    .v_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.v_proj.weight", .{pfx}), &.{ KVD, D }),
                    .out_proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.out_proj.weight", .{pfx}), &.{ D, D }),
                    .q_norm_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.q_layernorm.weight", .{pfx}), &.{hd}),
                    .k_norm_w = try store.get(try std.fmt.allocPrint(sa, "{s}.self_attn.k_layernorm.weight", .{pfx}), &.{hd}),
                } },
            };
            lw.* = .{
                .operator_norm_w = try store.get(try std.fmt.allocPrint(sa, "{s}.operator_norm.weight", .{pfx}), &.{D}),
                .ffn_norm_w = try store.get(try std.fmt.allocPrint(sa, "{s}.ffn_norm.weight", .{pfx}), &.{D}),
                .op = op,
                .w1_w = try store.get(try std.fmt.allocPrint(sa, "{s}.feed_forward.w1.weight", .{pfx}), &.{ M, D }),
                .w3_w = try store.get(try std.fmt.allocPrint(sa, "{s}.feed_forward.w3.weight", .{pfx}), &.{ M, D }),
                .w2_w = try store.get(try std.fmt.allocPrint(sa, "{s}.feed_forward.w2.weight", .{pfx}), &.{ D, M }),
            };
        }

        const proj_ln_w = try store.get("multi_modal_projector.layer_norm.weight", &.{D});
        const proj_ln_b = try store.get("multi_modal_projector.layer_norm.bias", &.{D});
        const proj_l1_w = try store.get("multi_modal_projector.linear_1.weight", &.{ proj_h, merge_dim });
        const proj_l1_b = if (cfg.projector_bias) try store.get("multi_modal_projector.linear_1.bias", &.{proj_h}) else null;
        const proj_l2_w = try store.get("multi_modal_projector.linear_2.weight", &.{ out_h, proj_h });
        const proj_l2_b = if (cfg.projector_bias) try store.get("multi_modal_projector.linear_2.bias", &.{out_h}) else null;

        const gpu_scratch = try gpa.create(Scratch);
        gpu_scratch.* = .{};

        return .{
            .gpa = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .layer_types_owned = layer_types_owned,
            .scratch = gpu_scratch,
            .patchifier_w = patchifier_w,
            .embedding_norm_w = embedding_norm_w,
            .layers = layers,
            .proj_ln_w = proj_ln_w,
            .proj_ln_b = proj_ln_b,
            .proj_l1_w = proj_l1_w,
            .proj_l1_b = proj_l1_b,
            .proj_l2_w = proj_l2_w,
            .proj_l2_b = proj_l2_b,
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        if (self.scratch.pending_gpu) {
            self.ctx.finish() catch {};
            self.scratch.pending_gpu = false;
        }
        self.scratch.deinit(self.gpa);
        self.gpa.destroy(self.scratch);
        self.gpa.free(self.layers);
        self.gpa.free(self.layer_types_owned);
    }

    fn align8(n: usize) usize {
        return ((n + 7) / 8) * 8;
    }

    fn align4Words(n: usize) usize {
        return ((n + 3) / 4) * 4;
    }

    fn packWeightMatrix(self: *const VisionEncoder, w: weights.Weight, dst: metal.Buffer, dst_half_off: u32) !u32 {
        const elems = flatElems(w.tensor.shape);
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .y = dst_half_off,
            .rows = @intCast(elems),
            .dtype = @backingInt(w.tensor.dtype),
        };
        try gpu.dispatch(self.ctx, "mk_lfm3vis_to_f16", &.{ w.buffer, dst }, &p, elems, 256);
        return @intCast(align8(elems));
    }

    fn ensurePackedWeights(self: *const VisionEncoder) !metal.Buffer {
        if (self.scratch.packed_w_buf) |b| return b;
        const c = self.cfg;
        const D: usize = c.hidden_size;
        const M: usize = c.intermediate_size;
        const KVD: usize = c.kvHiddenSize();
        const P: usize = c.patchRawPixels();
        const merge_dim: usize = c.mergeDim();
        const proj_h: usize = c.projector_hidden_size;
        const out_h: usize = c.text_hidden_size;

        var total_halves: usize = align8(D * P);
        for (self.layers) |lw| {
            total_halves += switch (lw.op) {
                .conv => align8(3 * D * D) + align8(D * D),
                .full_attention => align8(D * D) + align8(KVD * D) + align8(KVD * D) + align8(D * D),
            };
            total_halves += align8(M * D) + align8(M * D) + align8(D * M);
        }
        total_halves += align8(proj_h * merge_dim) + align8(out_h * proj_h);

        const buf = try self.ctx.alloc((total_halves + 1) / 2);
        errdefer buf.deinit();

        const pl = try self.gpa.alloc(PackedLayerOffs, self.layers.len);
        errdefer self.gpa.free(pl);

        var cur: u32 = 0;
        self.scratch.packed_patchifier_off = cur;
        cur += try self.packWeightMatrix(self.patchifier_w, buf, cur);

        for (self.layers, pl) |lw, *dst_l| {
            dst_l.* = .{};
            switch (lw.op) {
                .conv => |cw| {
                    dst_l.op0 = cur;
                    cur += try self.packWeightMatrix(cw.in_proj_w, buf, cur);
                    dst_l.op1 = cur;
                    cur += try self.packWeightMatrix(cw.out_proj_w, buf, cur);
                },
                .full_attention => |aw| {
                    dst_l.op0 = cur;
                    cur += try self.packWeightMatrix(aw.q_proj_w, buf, cur);
                    dst_l.op1 = cur;
                    cur += try self.packWeightMatrix(aw.k_proj_w, buf, cur);
                    dst_l.op2 = cur;
                    cur += try self.packWeightMatrix(aw.v_proj_w, buf, cur);
                    dst_l.op3 = cur;
                    cur += try self.packWeightMatrix(aw.out_proj_w, buf, cur);
                },
            }
            dst_l.w1 = cur;
            cur += try self.packWeightMatrix(lw.w1_w, buf, cur);
            dst_l.w3 = cur;
            cur += try self.packWeightMatrix(lw.w3_w, buf, cur);
            dst_l.w2 = cur;
            cur += try self.packWeightMatrix(lw.w2_w, buf, cur);
        }

        self.scratch.packed_proj1_off = cur;
        cur += try self.packWeightMatrix(self.proj_l1_w, buf, cur);
        self.scratch.packed_proj2_off = cur;
        cur += try self.packWeightMatrix(self.proj_l2_w, buf, cur);

        self.scratch.packed_layers = pl;
        self.scratch.packed_w_buf = buf;
        return buf;
    }

    fn dispatchLinearHalf64x128(
        self: *const VisionEncoder,
        x_buf: metal.Buffer,
        x_off: u32,
        w_buf: metal.Buffer,
        w_half_off: u32,
        bias_opt: ?weights.Weight,
        y_buf: metal.Buffer,
        y_off: u32,
        rows: u32,
        m: u32,
        n: u32,
        x_is_f32: bool,
        act_a: u32,
        out_f32: bool,
        round_out: bool,
    ) !void {
        const b_w = bias_opt orelse self.embedding_norm_w;
        var p: gpu.Params = .{
            .w = w_half_off,
            .b = if (bias_opt) |bw| bw.tensor.offset else 0,
            .x = x_off,
            .xs = n,
            .y = y_off,
            .ys = m,
            .rows = rows,
            .n = n,
            .m = m,
            .bdtype = if (bias_opt) |bw| @backingInt(bw.tensor.dtype) else 0,
            .kind = if (out_f32) 1 else 0,
            .flags = (if (bias_opt != null) gpu.flag_has_weight else 0) |
                (if (round_out) gpu.flag_round_out else 0) |
                (if (x_is_f32) @as(u32, 64) else 0),
            .act_a = act_a,
        };
        const tgs: usize = ((@as(usize, m) + 127) / 128) * ((@as(usize, rows) + 63) / 64);
        try gpu.dispatch(
            self.ctx,
            "mk_lfm3vis_linear_f16_64x128",
            &.{ x_buf, w_buf, b_w.buffer, y_buf },
            &p,
            tgs * 256,
            256,
        );
    }

    fn dispatchRmsNorm(
        self: *const VisionEncoder,
        x_buf: metal.Buffer,
        x_off: u32,
        w: weights.Weight,
        y_buf: metal.Buffer,
        y_off: u32,
        rows: u32,
        dim: u32,
        in_half: bool,
        out_half: bool,
    ) !void {
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .x = x_off,
            .xs = dim,
            .y = y_off,
            .ys = dim,
            .rows = rows,
            .n = dim,
            .dtype = @backingInt(w.tensor.dtype),
            .kind = if (out_half) 1 else 0,
            .flags = gpu.flag_has_weight | (if (in_half) @as(u32, 64) else 0),
            .eps = self.cfg.norm_eps,
        };
        try gpu.dispatch(
            self.ctx,
            "mk_lfm3vis_rmsnorm",
            &.{ x_buf, w.buffer, y_buf },
            &p,
            @as(usize, rows) * 256,
            256,
        );
    }

    fn dispatchLayerNorm(
        self: *const VisionEncoder,
        x_buf: metal.Buffer,
        x_off: u32,
        w: weights.Weight,
        b: weights.Weight,
        y_buf: metal.Buffer,
        y_off: u32,
        rows: u32,
        dim: u32,
        in_half: bool,
        out_half: bool,
    ) !void {
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .b = b.tensor.offset,
            .x = x_off,
            .xs = dim,
            .y = y_off,
            .ys = dim,
            .rows = rows,
            .n = dim,
            .dtype = @backingInt(w.tensor.dtype),
            .bdtype = @backingInt(b.tensor.dtype),
            .kind = if (out_half) 1 else 0,
            .flags = if (in_half) @as(u32, 64) else 0,
            .eps = self.cfg.projector_layer_norm_eps,
        };
        try gpu.dispatch(
            self.ctx,
            "mk_lfm3vis_layernorm",
            &.{ x_buf, w.buffer, b.buffer, y_buf },
            &p,
            @as(usize, rows) * 256,
            256,
        );
    }

    fn scratchLayout(self: *const VisionEncoder, dims: TargetDims) struct {
        h_off: u32,
        norm_off: u32,
        work_off: u32,
        total_words: usize,
        n_patches: u32,
    } {
        const c = self.cfg;
        const D: usize = c.hidden_size;
        const M: usize = c.intermediate_size;
        const KVD: usize = c.kvHiddenSize();
        const P: usize = c.patchRawPixels();
        const n_patches: usize = @as(usize, dims.grid_h) * dims.grid_w;
        const n_vis: usize = dims.visual_tokens;
        const proj_h: usize = c.projector_hidden_size;

        const seq_d_f32 = align4Words(n_patches * D);
        const seq_d_h = align4Words((n_patches * D + 1) / 2);
        const seq_kvd_h = align4Words((n_patches * KVD + 1) / 2);
        const seq_m_h = align4Words((n_patches * M + 1) / 2);

        const h_off: usize = 0;
        const norm_off: usize = seq_d_f32;
        const work_off: usize = seq_d_f32 + seq_d_h;

        const patches_w = align4Words((n_patches * P + 1) / 2);
        const patch_words = patches_w + seq_d_h;
        const conv_words = 4 * seq_d_h;
        const attn_words = 2 * seq_d_h + 4 * seq_kvd_h;
        const ffn_words = 2 * seq_m_h;
        const proj_words = align4Words((n_vis * proj_h + 1) / 2);

        const work_words = @max(@max(patch_words, conv_words), @max(attn_words, @max(ffn_words, proj_words)));
        return .{
            .h_off = @intCast(h_off),
            .norm_off = @intCast(norm_off),
            .work_off = @intCast(work_off),
            .total_words = work_off + work_words,
            .n_patches = @intCast(n_patches),
        };
    }

    fn encodeFromScratch(self: *const VisionEncoder, dims: TargetDims, scratch_buf: metal.Buffer, sync: bool) !EncodedImage {
        const packed_w_buf = try self.ensurePackedWeights();
        const pl_offs = self.scratch.packed_layers.?;

        const c = self.cfg;
        const D = c.hidden_size;
        const M = c.intermediate_size;
        const KVD = c.kvHiddenSize();
        const hd = c.headDim();
        const P = c.patchRawPixels();
        const gh = dims.grid_h;
        const gw = dims.grid_w;
        const n_vis = dims.visual_tokens;
        const merge_dim = c.mergeDim();
        const proj_h = c.projector_hidden_size;
        const lay = self.scratchLayout(dims);
        const S = lay.n_patches;

        const seq_d_h: u32 = @intCast(align4Words((@as(usize, S) * D + 1) / 2));
        const seq_kvd_h: u32 = @intCast(align4Words((@as(usize, S) * KVD + 1) / 2));
        const seq_m_h: u32 = @intCast(align4Words((@as(usize, S) * M + 1) / 2));
        const patches_w: u32 = @intCast(align4Words((@as(usize, S) * P + 1) / 2));

        // Half-element offsets (word_off * 2) and float-element offsets (word_off)
        const patches_h_off = lay.work_off * 2;
        const patch_proj_h_off = (lay.work_off + patches_w) * 2;
        const norm_h_off = lay.norm_off * 2;

        const bcx_h_off = lay.work_off * 2;
        const conv_out_h_off = (lay.work_off + 3 * seq_d_h) * 2;

        const q_in_h_off = lay.work_off * 2;
        const k_in_h_off = (lay.work_off + seq_d_h) * 2;
        const v_in_h_off = (lay.work_off + seq_d_h + seq_kvd_h) * 2;
        const q_hm_h_off = (lay.work_off + seq_d_h + 2 * seq_kvd_h) * 2;
        const k_hm_h_off = q_hm_h_off + 2 * seq_d_h;
        const v_hm_h_off = k_hm_h_off + 2 * seq_kvd_h;
        const att_h_off = lay.work_off * 2;

        const gate_h_off = lay.work_off * 2;
        const up_h_off = (lay.work_off + seq_m_h) * 2;
        const proj_mid_h_off = lay.work_off * 2;

        const rope_words = (@as(usize, gh) + gw) * (hd / 4) * 2;
        const rope_buf = try self.scratch.ensureRope(self.ctx, rope_words);
        if (self.scratch.pending_gpu) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        }
        fillRopeTable(rope_buf.floats()[0..rope_words], gh, gw, hd, c.rope_theta);

        const out_buf = try self.ctx.alloc(@as(usize, n_vis) * c.text_hidden_size);
        errdefer out_buf.deinit();

        // 1. Patchifier [S, 1536] -> [S, 1024] -> embedding_norm (RMSNorm) -> float h_off
        try self.dispatchLinearHalf64x128(
            scratch_buf,
            patches_h_off,
            packed_w_buf,
            self.scratch.packed_patchifier_off,
            null,
            scratch_buf,
            patch_proj_h_off,
            S,
            D,
            P,
            false,
            0,
            false,
            false,
        );
        try self.dispatchRmsNorm(
            scratch_buf,
            patch_proj_h_off,
            self.embedding_norm_w,
            scratch_buf,
            lay.h_off,
            S,
            D,
            true,
            false,
        );

        // 2. 14-layer hybrid conv/full_attention ViT (pre-norm only, no sandwich norm)
        const att_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const use_flash64 = (hd == 64);

        for (self.layers, pl_offs) |lw, po| {
            // Operator pre-norm: float h -> half norm
            try self.dispatchRmsNorm(scratch_buf, lay.h_off, lw.operator_norm_w, scratch_buf, norm_h_off, S, D, false, true);

            switch (lw.op) {
                .conv => |cw| {
                    try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.op0, null, scratch_buf, bcx_h_off, S, 3 * D, D, false, 0, false, false);
                    var cp: gpu.Params = .{
                        .w = cw.spatial_conv_w.tensor.offset,
                        .x = bcx_h_off,
                        .y = conv_out_h_off,
                        .rows = S,
                        .n = D,
                        .heads = gh,
                        .kv_heads = gw,
                        .dim = c.spatial_merge_size,
                        .dtype = @backingInt(cw.spatial_conv_w.tensor.dtype),
                    };
                    try gpu.dispatch(
                        self.ctx,
                        "mk_lfm3vis_gated_dwconv3x3",
                        &.{ scratch_buf, cw.spatial_conv_w.buffer, scratch_buf },
                        &cp,
                        @as(usize, S) * D,
                        256,
                    );
                    try self.dispatchLinearHalf64x128(scratch_buf, conv_out_h_off, packed_w_buf, po.op1, null, scratch_buf, lay.h_off, S, D, D, false, 7, true, false);
                },
                .full_attention => |aw| {
                    try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.op0, null, scratch_buf, q_in_h_off, S, D, D, false, 0, false, false);
                    try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.op1, null, scratch_buf, k_in_h_off, S, KVD, D, false, 0, false, false);
                    try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.op2, null, scratch_buf, v_in_h_off, S, KVD, D, false, 0, false, false);

                    // Q per-head RMSNorm + 2D axial RoPE + transpose to head-major [H, S, hd]
                    var qp: gpu.Params = .{
                        .w = aw.q_norm_w.tensor.offset,
                        .x = q_in_h_off,
                        .xs = D,
                        .y = q_hm_h_off,
                        .rows = S,
                        .heads = c.num_attention_heads,
                        .dim = hd,
                        .window = gh,
                        .capacity = gw,
                        .taps = c.spatial_merge_size,
                        .dtype = @backingInt(aw.q_norm_w.tensor.dtype),
                        .eps = c.norm_eps,
                    };
                    try gpu.dispatch(
                        self.ctx,
                        "mk_lfm3vis_rmsnorm_rope_hm",
                        &.{ scratch_buf, aw.q_norm_w.buffer, rope_buf, scratch_buf },
                        &qp,
                        @as(usize, S) * c.num_attention_heads * 32,
                        128,
                    );

                    // K per-head RMSNorm + 2D axial RoPE + transpose to head-major [KVH, S, hd]
                    var kp: gpu.Params = .{
                        .w = aw.k_norm_w.tensor.offset,
                        .x = k_in_h_off,
                        .xs = KVD,
                        .y = k_hm_h_off,
                        .rows = S,
                        .heads = c.num_key_value_heads,
                        .dim = hd,
                        .window = gh,
                        .capacity = gw,
                        .taps = c.spatial_merge_size,
                        .dtype = @backingInt(aw.k_norm_w.tensor.dtype),
                        .eps = c.norm_eps,
                    };
                    try gpu.dispatch(
                        self.ctx,
                        "mk_lfm3vis_rmsnorm_rope_hm",
                        &.{ scratch_buf, aw.k_norm_w.buffer, rope_buf, scratch_buf },
                        &kp,
                        @as(usize, S) * c.num_key_value_heads * 32,
                        128,
                    );

                    // V transpose [S, KVH, hd] -> [KVH, S, hd]
                    var vp: gpu.Params = .{
                        .x = v_in_h_off,
                        .xs = KVD,
                        .y = v_hm_h_off,
                        .rows = S,
                        .heads = c.num_key_value_heads,
                        .dim = hd,
                    };
                    try gpu.dispatch(
                        self.ctx,
                        "mk_lfm3vis_transpose_hm_h",
                        &.{ scratch_buf, scratch_buf },
                        &vp,
                        @as(usize, S) * KVD,
                        256,
                    );

                    // Bidirectional GQA attention -> [S, D] half (overlaps q_in at att_h_off)
                    var ap: gpu.Params = .{
                        .rows = S,
                        .x = q_hm_h_off,
                        .y = k_hm_h_off,
                        .z = v_hm_h_off,
                        .pos = att_h_off,
                        .window = D,
                        .heads = c.num_attention_heads,
                        .kv_heads = c.num_key_value_heads,
                        .dim = hd,
                        .scale = att_scale,
                    };
                    if (use_flash64 and (q_hm_h_off % 2 == 0) and (k_hm_h_off % 8 == 0) and (v_hm_h_off % 8 == 0) and (att_h_off % 2 == 0) and (D % 2 == 0)) {
                        const q_blocks: usize = (S + 31) / 32;
                        try gpu.dispatch(
                            self.ctx,
                            "mk_lfm3vis_attention_gqa_flash64_h",
                            &.{ scratch_buf, scratch_buf, scratch_buf, scratch_buf },
                            &ap,
                            q_blocks * c.num_attention_heads * 128,
                            128,
                        );
                    } else {
                        try gpu.dispatch(
                            self.ctx,
                            "mk_lfm3vis_attention_gqa_ref_h",
                            &.{ scratch_buf, scratch_buf, scratch_buf, scratch_buf },
                            &ap,
                            @as(usize, S) * c.num_attention_heads * 32,
                            128,
                        );
                    }

                    try self.dispatchLinearHalf64x128(scratch_buf, att_h_off, packed_w_buf, po.op3, null, scratch_buf, lay.h_off, S, D, D, false, 7, true, false);
                },
            }

            // FFN pre-norm + SwiGLU: h = h + w2(silu(w1(m)) * w3(m))
            try self.dispatchRmsNorm(scratch_buf, lay.h_off, lw.ffn_norm_w, scratch_buf, norm_h_off, S, D, false, true);
            try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.w1, null, scratch_buf, gate_h_off, S, M, D, false, 0, false, false);
            try self.dispatchLinearHalf64x128(scratch_buf, norm_h_off, packed_w_buf, po.w3, null, scratch_buf, up_h_off, S, M, D, false, 0, false, false);
            {
                var sp: gpu.Params = .{
                    .x = gate_h_off,
                    .y = up_h_off,
                    .rows = S * M,
                };
                try gpu.dispatch(
                    self.ctx,
                    "mk_lfm3vis_swiglu_h",
                    &.{scratch_buf},
                    &sp,
                    @as(usize, S) * M,
                    256,
                );
            }
            try self.dispatchLinearHalf64x128(scratch_buf, gate_h_off, packed_w_buf, po.w2, null, scratch_buf, lay.h_off, S, D, M, false, 7, true, false);
        }

        // 3. Multimodal projector: LayerNorm [S, D] -> contiguous 2x2 merge [n_vis, 4*D] -> linear_1 + GELU -> linear_2 (f32)
        try self.dispatchLayerNorm(scratch_buf, lay.h_off, self.proj_ln_w, self.proj_ln_b, scratch_buf, norm_h_off, S, D, false, true);
        try self.dispatchLinearHalf64x128(
            scratch_buf,
            norm_h_off,
            packed_w_buf,
            self.scratch.packed_proj1_off,
            self.proj_l1_b,
            scratch_buf,
            proj_mid_h_off,
            n_vis,
            proj_h,
            merge_dim,
            false,
            4,
            false,
            false,
        );
        try self.dispatchLinearHalf64x128(
            scratch_buf,
            proj_mid_h_off,
            packed_w_buf,
            self.scratch.packed_proj2_off,
            self.proj_l2_b,
            out_buf,
            0,
            n_vis,
            c.text_hidden_size,
            proj_h,
            false,
            0,
            true,
            false,
        );

        if (sync) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        } else {
            self.scratch.pending_gpu = true;
        }

        return .{
            .buffer = out_buf,
            .tokens = n_vis,
            .llm_grid_h = dims.llm_grid_h,
            .llm_grid_w = dims.llm_grid_w,
            .width = c.text_hidden_size,
        };
    }

    fn preprocessPixelsGpu(
        self: *const VisionEncoder,
        pixels: []const u8,
        w: u32,
        h: u32,
        channels: u32,
        dims: TargetDims,
        scratch_buf: metal.Buffer,
        work_off: u32,
    ) !void {
        if (w == 0 or h == 0) return error.InvalidImageDimensions;
        if (channels != 3 and channels != 4) return error.InvalidImageSize;
        if (pixels.len != @as(usize, w) * h * channels) return error.InvalidImageSize;
        if (self.scratch.pending_gpu) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        }
        const img_words = @max(@as(usize, 1), (pixels.len + 3) / 4);
        const img_buf = try self.scratch.ensureImg(self.ctx, img_words);
        @memcpy(img_buf.structs(u8)[0..pixels.len], pixels);

        if (dims.resized_w == w and dims.resized_h == h) {
            var p: gpu.Params = .{
                .n = w,
                .m = h,
                .dim = channels,
                .x = self.cfg.patch_size,
                .window = self.cfg.spatial_merge_size,
                .heads = dims.llm_grid_w,
                .y = work_off * 2,
            };
            try gpu.dispatch(self.ctx, "mk_lfm3vis_patchify_u8_h", &.{ img_buf, scratch_buf }, &p, @as(usize, w) * h, 256);
        } else {
            const tmp_words = @as(usize, h) * dims.resized_w * 4;
            const tmp_buf = try self.scratch.ensureTmp(self.ctx, tmp_words);
            var ph: gpu.Params = .{
                .n = w,
                .m = h,
                .dim = channels,
                .xs = dims.resized_w,
            };
            try gpu.dispatch(self.ctx, "mk_lfm3vis_bicubic_h", &.{ img_buf, tmp_buf }, &ph, @as(usize, dims.resized_w) * h, 256);

            var pv: gpu.Params = .{
                .n = dims.resized_w,
                .m = h,
                .rows = dims.resized_h,
                .x = self.cfg.patch_size,
                .window = self.cfg.spatial_merge_size,
                .heads = dims.llm_grid_w,
                .y = work_off * 2,
            };
            try gpu.dispatch(self.ctx, "mk_lfm3vis_bicubic_v_patchify_h", &.{ tmp_buf, scratch_buf }, &pv, @as(usize, dims.resized_w) * dims.resized_h, 256);
        }
    }

    fn encodePixelsSync(
        self: *const VisionEncoder,
        pixels: []const u8,
        w: u32,
        h: u32,
        channels: u32,
        max_image_tokens: u32,
        max_pixels_override: ?u64,
        sync: bool,
    ) !EncodedImage {
        const dims = try smartResizeWithMaxPixels(w, h, self.cfg, max_image_tokens, max_pixels_override);
        const lay = self.scratchLayout(dims);
        const scratch_buf = try self.scratch.ensureBuf(self.ctx, lay.total_words);
        try self.preprocessPixelsGpu(pixels, w, h, channels, dims, scratch_buf, lay.work_off);
        return self.encodeFromScratch(dims, scratch_buf, sync);
    }

    pub fn encodePixels(self: *const VisionEncoder, a: Allocator, pixels: []const u8, w: u32, h: u32, channels: u32, max_image_tokens: u32) !EncodedImage {
        _ = a;
        return self.encodePixelsSync(pixels, w, h, channels, max_image_tokens, null, true);
    }

    fn encodeBytesSync(self: *const VisionEncoder, bytes: []const u8, max_image_tokens: u32, max_pixels_override: ?u64, sync: bool) !EncodedImage {
        const img = try iv.decodeImageBytes(bytes);
        defer img.deinit();
        return self.encodePixelsSync(img.slice(), img.width, img.height, img.channels, max_image_tokens, max_pixels_override, sync);
    }

    pub fn encodeBytes(self: *const VisionEncoder, a: Allocator, bytes: []const u8, max_image_tokens: u32) !EncodedImage {
        _ = a;
        return self.encodeBytesSync(bytes, max_image_tokens, null, true);
    }

    fn encodeFileSync(self: *const VisionEncoder, a: Allocator, path: []const u8, max_image_tokens: u32, max_pixels_override: ?u64, sync: bool) !EncodedImage {
        const img = try iv.decodeImageFile(a, path);
        defer img.deinit();
        return self.encodePixelsSync(img.slice(), img.width, img.height, img.channels, max_image_tokens, max_pixels_override, sync);
    }

    pub fn encodeFile(self: *const VisionEncoder, a: Allocator, path: []const u8, max_image_tokens: u32) !EncodedImage {
        return self.encodeFileSync(a, path, max_image_tokens, null, true);
    }

    fn encodeInputSync(self: *const VisionEncoder, a: Allocator, input: iv.ImageInput, max_image_tokens: u32, max_pixels_override: ?u64, sync: bool) !EncodedImage {
        return switch (input) {
            .source => |s| self.encodeFileSync(a, s, max_image_tokens, max_pixels_override, sync),
            .bytes => |b| self.encodeBytesSync(b, max_image_tokens, max_pixels_override, sync),
        };
    }

    pub fn encodeInput(self: *const VisionEncoder, a: Allocator, input: iv.ImageInput, max_image_tokens: u32) !EncodedImage {
        return self.encodeInputSync(a, input, max_image_tokens, null, true);
    }

    pub fn encodeInputsWithMaxPixels(
        self: *const VisionEncoder,
        a: Allocator,
        inputs: []const iv.ImageInput,
        max_image_tokens: u32,
        max_pixels_override: ?u64,
    ) !EncodedBatch {
        if (inputs.len == 0) return error.NoImages;
        const counts = try self.gpa.alloc(u32, inputs.len);
        errdefer self.gpa.free(counts);
        const grids = try self.gpa.alloc([2]u32, inputs.len);
        errdefer self.gpa.free(grids);

        if (inputs.len == 1) {
            const e = try self.encodeInputSync(a, inputs[0], max_image_tokens, max_pixels_override, true);
            counts[0] = e.tokens;
            grids[0] = .{ e.llm_grid_h, e.llm_grid_w };
            return .{ .id = next_batch_id.fetchAdd(1, .monotonic), .buffer = e.buffer, .counts = counts, .grids = grids, .total_tokens = e.tokens, .width = e.width };
        }

        const encoded = try a.alloc(EncodedImage, inputs.len);
        var built: usize = 0;
        defer for (encoded[0..built]) |e| e.deinit();

        var total: u32 = 0;
        for (inputs, 0..) |inp, i| {
            encoded[i] = try self.encodeInputSync(a, inp, max_image_tokens, max_pixels_override, true);
            built += 1;
            counts[i] = encoded[i].tokens;
            grids[i] = .{ encoded[i].llm_grid_h, encoded[i].llm_grid_w };
            total = std.math.add(u32, total, encoded[i].tokens) catch return error.TooManyVisualTokens;
        }
        const W = self.cfg.text_hidden_size;
        const buf = try self.ctx.alloc(@as(usize, total) * W);
        errdefer buf.deinit();
        const dst = buf.floats();
        var row: usize = 0;
        for (encoded) |e| {
            const words = @as(usize, e.tokens) * W;
            @memcpy(dst[row * W ..][0..words], e.buffer.floats()[0..words]);
            row += e.tokens;
        }
        return .{ .id = next_batch_id.fetchAdd(1, .monotonic), .buffer = buf, .counts = counts, .grids = grids, .total_tokens = total, .width = W };
    }

    pub fn encodeInputs(self: *const VisionEncoder, a: Allocator, inputs: []const iv.ImageInput, max_image_tokens: u32) !EncodedBatch {
        return self.encodeInputsWithMaxPixels(a, inputs, max_image_tokens, null);
    }
};

// ---- Unit tests -------------------------------------------------------------

test "parseConfig parses LFM3-VL vision config and rejects other model_types" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cfg_json =
        \\{
        \\  "image_token_id": 125030,
        \\  "downsample_factor": 2,
        \\  "projector_bias": true,
        \\  "projector_hidden_act": "gelu",
        \\  "projector_hidden_size": 4096,
        \\  "projector_layer_norm_eps": 1e-6,
        \\  "d1_vision_max_pixels": 1638400,
        \\  "text_config": { "hidden_size": 2048 },
        \\  "vision_config": {
        \\    "model_type": "lfm3_vl_vision",
        \\    "hidden_size": 1024,
        \\    "intermediate_size": 2560,
        \\    "num_hidden_layers": 14,
        \\    "layer_types": [
        \\      "conv", "conv", "full_attention", "conv", "full_attention",
        \\      "conv", "full_attention", "conv", "full_attention", "conv",
        \\      "full_attention", "conv", "full_attention", "conv"
        \\    ],
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 8,
        \\    "norm_eps": 1e-5,
        \\    "in_channels": 3,
        \\    "patch_size": 16,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "conv_kernel_size": 3,
        \\    "rope_parameters": { "rope_theta": 1000000.0, "rope_type": "axial" }
        \\  }
        \\}
    ;
    const cfg = try parseConfig(a, cfg_json);
    try std.testing.expectEqual(@as(u32, 125030), cfg.image_token_id);
    try std.testing.expectEqual(@as(u32, 64), cfg.headDim());
    try std.testing.expectEqual(@as(u32, 512), cfg.kvHiddenSize());
    try std.testing.expectEqual(@as(u32, 1536), cfg.patchRawPixels());
    try std.testing.expectEqual(@as(u32, 32), cfg.factor());
    try std.testing.expectEqual(@as(u32, 4096), cfg.mergeDim());
    try std.testing.expectEqual(@as(u64, 1638400), cfg.max_pixels);
    try std.testing.expectEqual(LayerType.conv, cfg.layer_types[0]);
    try std.testing.expectEqual(LayerType.full_attention, cfg.layer_types[2]);
    try std.testing.expectEqual(LayerType.conv, cfg.layer_types[13]);

    const bad_json =
        \\{ "vision_config": { "model_type": "qwen4_moe_vision" } }
    ;
    try std.testing.expectError(error.UnsupportedVisionModelType, parseConfig(a, bad_json));
}

test "smartResize respects factor 32, min_pixels, and max_image_tokens" {
    const cfg: Config = .{};
    const d512 = try smartResize(512, 512, cfg, 1024);
    try std.testing.expectEqual(@as(u32, 512), d512.resized_w);
    try std.testing.expectEqual(@as(u32, 512), d512.resized_h);
    try std.testing.expectEqual(@as(u32, 32), d512.grid_h);
    try std.testing.expectEqual(@as(u32, 32), d512.grid_w);
    try std.testing.expectEqual(@as(u32, 256), d512.visual_tokens);

    const d1080 = try smartResize(1920, 1080, cfg, 1024);
    try std.testing.expectEqual(@as(u32, 1344), d1080.resized_w);
    try std.testing.expectEqual(@as(u32, 768), d1080.resized_h);
    try std.testing.expectEqual(@as(u32, 1008), d1080.visual_tokens);

    // Tiny image upscaled to min_pixels=65536 (256x256)
    const dtiny = try smartResize(32, 32, cfg, 1024);
    try std.testing.expectEqual(@as(u32, 256), dtiny.resized_w);
    try std.testing.expectEqual(@as(u32, 256), dtiny.resized_h);
    try std.testing.expectEqual(@as(u32, 64), dtiny.visual_tokens);

    // Small token budget clamps eff_min <= eff_max
    const dbudget = try smartResize(32, 32, cfg, 4);
    try std.testing.expect(dbudget.visual_tokens <= 4);
    try std.testing.expect(dbudget.resized_w % 32 == 0);
    try std.testing.expect(dbudget.resized_h % 32 == 0);

    // Override max_pixels (e.g. d1_vision_max_pixels)
    const d_ovr = try smartResizeWithMaxPixels(1920, 1080, cfg, 0, 1638400);
    try std.testing.expect(@as(u64, d_ovr.resized_w) * d_ovr.resized_h <= 1638400);
    try std.testing.expect(d_ovr.resized_w % 32 == 0);
    try std.testing.expect(d_ovr.resized_h % 32 == 0);

    // Bounds & aspect-ratio validation
    try std.testing.expectError(error.InvalidImageDimensions, smartResize(0, 100, cfg, 1024));
    try std.testing.expectError(error.InvalidImageDimensions, smartResize(100, 0, cfg, 1024));
    try std.testing.expectError(error.InvalidImageAspectRatio, smartResize(200000, 100, cfg, 1024));
    const dhuge = try smartResize(std.math.maxInt(u32), std.math.maxInt(u32), cfg, 1024);
    try std.testing.expect(@as(u64, dhuge.resized_w) * dhuge.resized_h <= 1024 * 32 * 32);
    // Extreme aspect ratio just inside 200:1 still fits eff_max after short-side clamp
    const dclamp = try smartResizeWithMaxPixels(20000, 100, cfg, 1024, null);
    try std.testing.expect(@as(u64, dclamp.resized_w) * dclamp.resized_h <= 1024 * 32 * 32);
    try std.testing.expect(dclamp.resized_w % 32 == 0);
    try std.testing.expect(dclamp.resized_h % 32 == 0);
}

test "fillRopeTable produces exact 2D axial RoPE cos/sin frequencies" {
    const gh: u32 = 4;
    const gw: u32 = 6;
    const hd: u32 = 64;
    const theta: f32 = 1e6;
    const axis_pairs = hd / 4; // 16
    var tbl: [(4 + 6) * 16 * 2]f32 = undefined;
    fillRopeTable(&tbl, gh, gw, hd, theta);

    // Position (0, 0) has angle 0 -> cos=1, sin=0 for all pairs
    for (0..axis_pairs) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), tbl[j * 2 + 0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), tbl[j * 2 + 1], 1e-6);
        const w_off = (@as(usize, gh) * axis_pairs + j) * 2;
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), tbl[w_off + 0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), tbl[w_off + 1], 1e-6);
    }

    // Check py=3, j=5 and px=5, j=11 against direct formula
    const inv5 = 1.0 / std.math.pow(f64, 1e6, 10.0 / 32.0);
    const a_y = 3.0 * inv5;
    const y_off = (3 * axis_pairs + 5) * 2;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(a_y))), tbl[y_off + 0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(a_y))), tbl[y_off + 1], 1e-6);

    const inv11 = 1.0 / std.math.pow(f64, 1e6, 22.0 / 32.0);
    const a_x = 5.0 * inv11;
    const x_off = ((@as(usize, gh) + 5) * axis_pairs + 11) * 2;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(a_x))), tbl[x_off + 0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(a_x))), tbl[x_off + 1], 1e-6);
}
