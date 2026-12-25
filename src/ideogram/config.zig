//! Ideogram 4.6 dev configuration types, size validation, and latent normalization tables.
//! Defaults match `ideogram-oss/ideogram4.6` verbatim.
const std = @import("std");

pub const SEQUENCE_PADDING_INDICATOR: i32 = -1;
pub const OUTPUT_IMAGE_INDICATOR: i32 = 2;
pub const LLM_TOKEN_INDICATOR: i32 = 3;
pub const INPUT_IMAGE_LATENT_INDICATOR: i32 = 5;
pub const IMAGE_POSITION_OFFSET: i32 = 65536;

pub const QWEN3_VL_ACTIVATION_LAYERS = [_]u32{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };

pub const Size = struct {
    width: u32,
    height: u32,
};

pub const Ideogram4_6Config = struct {
    emb_dim: u32 = 4608,
    num_layers: u32 = 34,
    num_heads: u32 = 18,
    intermediate_size: u32 = 12288,
    adanln_dim: u32 = 512,
    in_channels: u32 = 128,
    ref_in_channels: u32 = 512,
    llm_features_dim: u32 = 4096 * QWEN3_VL_ACTIVATION_LAYERS.len,
    rope_theta: f32 = 5_000_000.0,
    mrope_section: [3]u32 = .{ 24, 20, 20 },
    norm_eps: f32 = 1e-5,

    pub fn headDim(self: Ideogram4_6Config) u32 {
        return self.emb_dim / self.num_heads;
    }

    pub fn validate(self: Ideogram4_6Config) !void {
        if (self.emb_dim == 0 or self.num_layers == 0 or self.num_heads == 0) return error.InvalidConfig;
        if (self.emb_dim % self.num_heads != 0) return error.InvalidConfig;
        if (self.intermediate_size == 0 or self.adanln_dim == 0) return error.InvalidConfig;
        if (self.in_channels == 0 or self.ref_in_channels == 0 or self.llm_features_dim == 0) return error.InvalidConfig;
        if (!(self.rope_theta > 0.0) or !(self.norm_eps > 0.0)) return error.InvalidConfig;
        const sec_sum = @as(u64, self.mrope_section[0]) + self.mrope_section[1] + self.mrope_section[2];
        if (self.mrope_section[0] == 0 or self.mrope_section[1] == 0 or self.mrope_section[2] == 0) {
            return error.InvalidConfig;
        }
        if (sec_sum * 2 > self.headDim()) return error.InvalidConfig;
    }
};

pub const AutoEncoderParams = struct {
    resolution: u32 = 256,
    in_channels: u32 = 3,
    ch: u32 = 128,
    out_ch: u32 = 3,
    ch_mult: [4]u32 = .{ 1, 2, 4, 4 },
    num_res_blocks: u32 = 2,
    z_channels: u32 = 32,

    pub fn validate(self: AutoEncoderParams) !void {
        if (self.resolution == 0 or self.in_channels == 0 or self.ch == 0 or self.out_ch == 0) {
            return error.InvalidConfig;
        }
        if (self.num_res_blocks == 0 or self.z_channels == 0) return error.InvalidConfig;
        for (self.ch_mult) |m| if (m == 0) return error.InvalidConfig;
    }
};

pub const Qwen3VLTextConfig = struct {
    hidden_size: u32 = 4096,
    num_hidden_layers: u32 = 36,
    num_attention_heads: u32 = 32,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    intermediate_size: u32 = 12288,
    vocab_size: u32 = 151936,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 5_000_000.0,
    activation_layers: []const u32 = &QWEN3_VL_ACTIVATION_LAYERS,

    pub fn validate(self: Qwen3VLTextConfig) !void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_attention_heads == 0) {
            return error.InvalidConfig;
        }
        if (self.num_key_value_heads == 0 or self.num_attention_heads % self.num_key_value_heads != 0) {
            return error.InvalidConfig;
        }
        if (self.head_dim == 0 or self.intermediate_size == 0 or self.vocab_size == 0) {
            return error.InvalidConfig;
        }
        if (!(self.rms_norm_eps > 0.0) or !(self.rope_theta > 0.0)) return error.InvalidConfig;
        for (self.activation_layers) |l| if (l >= self.num_hidden_layers) return error.InvalidConfig;
    }
};

pub const PipelineConfig = struct {
    ae_scale_factor: u32 = 8,
    patch_size: u32 = 2,
    reference_patch_size: u32 = 4,
    min_image_side: u32 = 256,
    max_image_side: u32 = 8192,
    max_image_pixels: u64 = 4096 * 4096,
    max_reference_pixels: u64 = 4096 * 4096,
    max_aspect_ratio: f64 = 6.0,
    max_text_tokens: u32 = 2048,
    max_reference_tokens: u32 = 20480,
};

pub fn checkImageSize(cfg: PipelineConfig, width: u32, height: u32) !void {
    const min_side = @min(width, height);
    const max_side = @max(width, height);
    const pixels = @as(u64, width) * @as(u64, height);
    if (min_side < cfg.min_image_side or
        max_side > cfg.max_image_side or
        pixels > cfg.max_image_pixels or
        @as(f64, @floatFromInt(max_side)) > cfg.max_aspect_ratio * @as(f64, @floatFromInt(min_side)))
    {
        return error.InvalidImageSize;
    }
}

pub fn snapReferenceSize(cfg: PipelineConfig, width: u32, height: u32) Size {
    const pixels_per_side = cfg.ae_scale_factor * cfg.reference_patch_size;
    if (width == 0 or height == 0) {
        return .{ .width = pixels_per_side, .height = pixels_per_side };
    }
    const pixels = @as(f64, @floatFromInt(@as(u64, width) * @as(u64, height)));
    const scale = @min(1.0, @sqrt(@as(f64, @floatFromInt(cfg.max_reference_pixels)) / pixels));
    const new_w_raw: u32 = @intFromFloat(@as(f64, @floatFromInt(width)) * scale);
    const new_h_raw: u32 = @intFromFloat(@as(f64, @floatFromInt(height)) * scale);
    return .{
        .width = @max(pixels_per_side, (new_w_raw / pixels_per_side) * pixels_per_side),
        .height = @max(pixels_per_side, (new_h_raw / pixels_per_side) * pixels_per_side),
    };
}

pub fn checkSizes(cfg: PipelineConfig, ref_sizes: []const Size, req_width: ?u32, req_height: ?u32) !Size {
    if ((req_width == null) != (req_height == null)) return error.IncompleteSize;
    const out: Size = if (req_width) |w|
        .{ .width = w, .height = req_height.? }
    else blk: {
        if (ref_sizes.len == 0) return error.MissingSizeAndReference;
        break :blk snapReferenceSize(cfg, ref_sizes[0].width, ref_sizes[0].height);
    };

    const pixels_per_side = cfg.patch_size * cfg.ae_scale_factor;
    if (out.height % pixels_per_side != 0 or out.width % pixels_per_side != 0) {
        return error.SizeNotAligned;
    }
    try checkImageSize(cfg, out.width, out.height);

    const ref_pps = cfg.ae_scale_factor * cfg.reference_patch_size;
    var num_tokens: u64 = 0;
    for (ref_sizes) |rs| {
        const snapped = snapReferenceSize(cfg, rs.width, rs.height);
        try checkImageSize(cfg, snapped.width, snapped.height);
        num_tokens += @as(u64, snapped.width / ref_pps) * @as(u64, snapped.height / ref_pps);
    }
    if (num_tokens > cfg.max_reference_tokens) return error.TooManyReferenceTokens;
    return out;
}

pub fn parseTransformerConfig(allocator: std.mem.Allocator, json_bytes: []const u8) !Ideogram4_6Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const o = parsed.value.object;

    var cfg: Ideogram4_6Config = .{};
    if (try optU32(o, "num_heads")) |v| {
        cfg.num_heads = v;
    } else if (try optU32(o, "num_attention_heads")) |v| {
        cfg.num_heads = v;
    }

    if (try optU32(o, "emb_dim")) |v| {
        cfg.emb_dim = v;
    } else if (try optU32(o, "hidden_size")) |v| {
        cfg.emb_dim = v;
    } else if (try optU32(o, "attention_head_dim")) |hd| {
        cfg.emb_dim = std.math.mul(u32, cfg.num_heads, hd) catch return error.InvalidConfig;
    }

    if (try optU32(o, "num_layers")) |v| cfg.num_layers = v;
    if (try optU32(o, "intermediate_size")) |v| cfg.intermediate_size = v;
    if (try optU32(o, "adanln_dim")) |v| {
        cfg.adanln_dim = v;
    } else if (try optU32(o, "adaln_dim")) |v| {
        cfg.adanln_dim = v;
    }
    if (try optU32(o, "in_channels")) |v| cfg.in_channels = v;
    if (try optU32(o, "ref_in_channels")) |v| cfg.ref_in_channels = v;
    if (try optU32(o, "llm_features_dim")) |v| cfg.llm_features_dim = v;
    if (try optF32(o, "rope_theta")) |v| {
        cfg.rope_theta = v;
    } else if (o.get("rope_parameters")) |rp| {
        if (rp == .object) if (try optF32(rp.object, "rope_theta")) |v| {
            cfg.rope_theta = v;
        };
    } else if (o.get("rope_scaling")) |rs| {
        if (rs == .object) if (try optF32(rs.object, "rope_theta")) |v| {
            cfg.rope_theta = v;
        };
    }
    if (try optF32(o, "norm_eps")) |v| cfg.norm_eps = v;
    if (o.get("mrope_section")) |v| {
        if (v != .array or v.array.items.len != 3) return error.InvalidConfig;
        for (v.array.items, 0..) |item, i| cfg.mrope_section[i] = try asU32(item);
    }

    try cfg.validate();
    return cfg;
}

pub fn parseAutoEncoderConfig(allocator: std.mem.Allocator, json_bytes: []const u8) !AutoEncoderParams {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const o = parsed.value.object;

    var cfg: AutoEncoderParams = .{};
    if (try optU32(o, "resolution")) |v| {
        cfg.resolution = v;
    } else if (try optU32(o, "sample_size")) |v| {
        cfg.resolution = v;
    }
    if (try optU32(o, "in_channels")) |v| cfg.in_channels = v;
    if (try optU32(o, "out_ch")) |v| {
        cfg.out_ch = v;
    } else if (try optU32(o, "out_channels")) |v| {
        cfg.out_ch = v;
    }
    if (try optU32(o, "num_res_blocks")) |v| {
        cfg.num_res_blocks = v;
    } else if (try optU32(o, "layers_per_block")) |v| {
        cfg.num_res_blocks = v;
    }
    if (try optU32(o, "z_channels")) |v| {
        cfg.z_channels = v;
    } else if (try optU32(o, "latent_channels")) |v| {
        cfg.z_channels = v;
    }

    const explicit_ch = try optU32(o, "ch");
    if (explicit_ch) |v| cfg.ch = v;

    if (o.get("ch_mult")) |v| {
        if (v != .array or v.array.items.len != 4) return error.InvalidConfig;
        for (v.array.items, 0..) |item, i| cfg.ch_mult[i] = try asU32(item);
    } else if (o.get("block_out_channels")) |v| {
        if (v != .array or v.array.items.len != 4) return error.InvalidConfig;
        const first = try asU32(v.array.items[0]);
        if (explicit_ch == null) cfg.ch = first;
        if (cfg.ch == 0) return error.InvalidConfig;
        for (v.array.items, 0..) |item, i| {
            const c = try asU32(item);
            if (c % cfg.ch != 0) return error.InvalidConfig;
            cfg.ch_mult[i] = c / cfg.ch;
        }
    }

    try cfg.validate();
    return cfg;
}

pub fn parseQwen3VLTextConfig(allocator: std.mem.Allocator, json_bytes: []const u8) !Qwen3VLTextConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;

    const o = if (parsed.value.object.get("text_config")) |tc| blk: {
        if (tc != .object) return error.InvalidConfig;
        break :blk tc.object;
    } else parsed.value.object;

    var cfg: Qwen3VLTextConfig = .{};
    if (try optU32(o, "hidden_size")) |v| cfg.hidden_size = v;
    if (try optU32(o, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
    if (try optU32(o, "num_attention_heads")) |v| cfg.num_attention_heads = v;
    if (try optU32(o, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
    if (try optU32(o, "head_dim")) |v| cfg.head_dim = v;
    if (try optU32(o, "intermediate_size")) |v| cfg.intermediate_size = v;
    if (try optU32(o, "vocab_size")) |v| cfg.vocab_size = v;
    if (try optF32(o, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (try optF32(o, "rope_theta")) |v| {
        cfg.rope_theta = v;
    } else if (o.get("rope_parameters")) |rp| {
        if (rp == .object) if (try optF32(rp.object, "rope_theta")) |v| {
            cfg.rope_theta = v;
        };
    } else if (o.get("rope_scaling")) |rs| {
        if (rs == .object) if (try optF32(rs.object, "rope_theta")) |v| {
            cfg.rope_theta = v;
        };
    }

    if (o.get("activation_layers")) |v| {
        if (v != .array or v.array.items.len != QWEN3_VL_ACTIVATION_LAYERS.len) return error.InvalidConfig;
        for (v.array.items, QWEN3_VL_ACTIVATION_LAYERS) |item, expected| {
            if (try asU32(item) != expected) return error.UnsupportedActivationLayers;
        }
    }

    try cfg.validate();
    return cfg;
}

fn asU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i) orelse error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn optU32(o: std.json.ObjectMap, key: []const u8) !?u32 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    return try asU32(v);
}

fn optF32(o: std.json.ObjectMap, key: []const u8) !?f32 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => error.InvalidConfig,
    };
}

/// Verbatim `LATENT_SHIFT` from `ideogram-oss/ideogram4.6/src/ideogram4/latent_norm.py`.
pub const LATENT_SHIFT: [128]f32 = .{
    0.01984364,  0.10149707,  0.29689495,  0.27188619,
    -0.21445648, -0.15979549, 0.05021099,  -0.15083604,
    -0.15360136, -0.20131799, 0.01922352,  0.0622626,
    0.10140969,  -0.06739428, 0.3758261,   -0.233712,
    0.35164491,  -0.02590912, -0.0271935,  -0.10833897,
    -0.1476848,  -0.01130957, -0.2298372,  0.23526423,
    -0.10893522, 0.11957631,  0.04047799,  0.3134589,
    -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857,  0.10190072,  0.28402294,  0.26952152,
    -0.21634675, -0.17938656, 0.04358909,  -0.15007621,
    -0.1548502,  -0.18971131, 0.02710861,  0.05609494,
    0.10697846,  -0.06854968, 0.38167698,  -0.24269937,
    0.35705471,  -0.03063305, -0.02946109, -0.11244286,
    -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044,  0.02563311,  0.31356594,
    -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137,  0.07652984,  0.2995608,   0.2628057,
    -0.22011674, -0.12715361, 0.04879879,  -0.14075719,
    -0.15935895, -0.2123584,  0.01974813,  0.05523547,
    0.10011992,  -0.06428964, 0.37781868,  -0.21491644,
    0.34254215,  -0.03153528, -0.0310082,  -0.10761415,
    -0.14730405, -0.02475182, -0.2285588,  0.2515081,
    -0.10445128, 0.12446,     0.07062869,  0.30880162,
    -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168,  0.07993659,  0.28642181,  0.26038408,
    -0.22459419, -0.14820155, 0.04059549,  -0.14043529,
    -0.16111187, -0.2020305,  0.02602069,  0.04852717,
    0.10432153,  -0.06309942, 0.38402443,  -0.22397003,
    0.34814481,  -0.03774432, -0.03381438, -0.11245691,
    -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687,   0.05620835,  0.309178,
    -0.18065738, -0.19401479, -0.34495114, -0.01760592,
};

/// Verbatim `LATENT_SCALE` from `ideogram-oss/ideogram4.6/src/ideogram4/latent_norm.py`.
pub const LATENT_SCALE: [128]f32 = .{
    1.63933691, 1.70204478, 1.73642566, 1.90004803,
    1.6675316,  1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993,
    1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492,
    1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657,
    1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663,
    1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869,
    1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949,
    1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531,  1.68610394, 1.67772755,
    1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786,
    1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375,  1.57438785, 1.61711053,
    1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621,  1.65932006, 1.60816188, 1.75682671,
    1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281,
    1.80317197, 1.6767314,  1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348,
    1.67893609, 1.70635117, 1.5730906,  1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394,
    1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572,
    1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185,
    1.80029087, 1.67591476, 1.65655173, 1.68533454,
};
