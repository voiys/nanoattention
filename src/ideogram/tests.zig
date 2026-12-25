//! Comprehensive unit and Metal 3 / Metal 4 kernel tests for Ideogram 4.6 dev.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const image = @import("image.zig");
const pipeline = @import("pipeline.zig");
const scheduler = @import("scheduler.zig");
const text_encoder = @import("text_encoder.zig");
const tokenizer = @import("tokenizer.zig");
const vae = @import("vae.zig");
const weights = @import("weights.zig");
const metal = weights.metal;

extern "c" fn unlink([*:0]const u8) c_int;

test {
    _ = config;
    _ = dit;
    _ = gpu;
    _ = image;
    _ = pipeline;
    _ = scheduler;
    _ = text_encoder;
    _ = tokenizer;
    _ = vae;
    _ = weights;
}

// ============================================================================
// Pure helpers for deterministic inputs & exact conversions
// ============================================================================

const Rng = struct {
    state: u64,

    fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    fn uniform(self: *Rng, lo: f32, hi: f32) f32 {
        const u = @as(f64, @floatFromInt(self.nextU64() >> 11)) / 9007199254740992.0;
        return @floatCast(@as(f64, lo) + (@as(f64, hi) - @as(f64, lo)) * u);
    }

    fn e4m3Finite(self: *Rng) u8 {
        while (true) {
            const b: u8 = @truncate(self.nextU64());
            // Keep exponent <= 8 (values <= ~4.0) and never NaN (0x7F/0xFF).
            const exp = (b >> 3) & 0x0F;
            const mant = b & 0x07;
            if (exp == 0x0F and mant == 0x07) continue;
            if (exp > 8) continue;
            return b;
        }
    }
};

fn uploadBf16FromF32(buf: metal.Buffer, src: []const f32) void {
    const dst = buf.structs(u16);
    for (src, 0..) |v, i| dst[i] = gpu.f32ToBf16(v);
}

fn uploadF32(buf: metal.Buffer, src: []const f32) void {
    @memcpy(buf.structs(f32)[0..src.len], src);
}

fn uploadU8(buf: metal.Buffer, src: []const u8) void {
    @memcpy(buf.structs(u8)[0..src.len], src);
}

fn uploadI32(buf: metal.Buffer, src: []const i32) void {
    @memcpy(buf.structs(i32)[0..src.len], src);
}

fn readAsF32(gpa: std.mem.Allocator, buf: metal.Buffer, count: usize, is_bf16: bool) ![]f32 {
    const out = try gpa.alloc(f32, count);
    if (is_bf16) {
        const src = buf.structs(u16);
        for (0..count) |i| out[i] = gpu.bf16ToF32(src[i]);
    } else {
        @memcpy(out, buf.structs(f32)[0..count]);
    }
    return out;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var worst: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > worst or std.math.isNan(d)) worst = d;
    }
    return worst;
}

fn silu(x: f32) f32 {
    if (x < -80.0) return 0.0;
    if (x > 80.0) return x;
    return x / (1.0 + @exp(-x));
}

fn cpuGemm(
    x: []const f32,
    w: []const f32,
    scale: ?[]const f32,
    bias: ?[]const f32,
    dst_init: ?[]const f32,
    m: usize,
    n: usize,
    k: usize,
    out: []f32,
) void {
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f64 = 0.0;
            for (0..k) |kk| {
                acc += @as(f64, x[r * k + kk]) * @as(f64, w[c * k + kk]);
            }
            var v: f32 = @floatCast(acc);
            if (scale) |s| v *= s[c];
            if (bias) |b| v += b[c];
            if (dst_init) |d| v += d[r * n + c];
            out[r * n + c] = v;
        }
    }
}

fn cpuAttn(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    seg: ?[]const i32,
    mask: ?[]const i32,
    causal: bool,
    len: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    scale: f32,
    out: []f32,
) void {
    const gqa = heads / kv_heads;
    for (0..len) |qi| {
        for (0..heads) |h| {
            const kvh = h / gqa;
            const q_base = (qi * heads + h) * dim;
            const out_base = q_base;
            var max_s: f64 = -std.math.inf(f64);
            var sum_e: f64 = 0.0;
            for (0..dim) |d| out[out_base + d] = 0.0;

            const max_k = if (causal) qi + 1 else len;
            for (0..max_k) |ki| {
                if (seg) |s| if (s[ki] != s[qi]) continue;
                if (mask) |mk| if (mk[ki] == 0) continue;
                const k_base = (ki * kv_heads + kvh) * dim;
                var dot: f64 = 0.0;
                for (0..dim) |d| dot += @as(f64, q[q_base + d]) * @as(f64, k[k_base + d]);
                const sc = dot * @as(f64, scale);
                if (sc > max_s) max_s = sc;
            }
            if (!std.math.isFinite(max_s)) continue;
            for (0..max_k) |ki| {
                if (seg) |s| if (s[ki] != s[qi]) continue;
                if (mask) |mk| if (mk[ki] == 0) continue;
                const k_base = (ki * kv_heads + kvh) * dim;
                const v_base = k_base;
                var dot: f64 = 0.0;
                for (0..dim) |d| dot += @as(f64, q[q_base + d]) * @as(f64, k[k_base + d]);
                const w = @exp(dot * @as(f64, scale) - max_s);
                sum_e += w;
                for (0..dim) |d| out[out_base + d] += @floatCast(w * @as(f64, v[v_base + d]));
            }
            if (sum_e > 0.0) {
                const inv: f32 = @floatCast(1.0 / sum_e);
                for (0..dim) |d| out[out_base + d] *= inv;
            }
        }
    }
}

// ============================================================================
// Unit tests: config, scheduler, gpu conversions, image, weights
// ============================================================================

test "config tables, size checks, snapping, and JSON parsing" {
    const gpa = std.testing.allocator;

    try std.testing.expectEqual(@as(usize, 128), config.LATENT_SHIFT.len);
    try std.testing.expectEqual(@as(usize, 128), config.LATENT_SCALE.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.01984364), config.LATENT_SHIFT[0], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, -0.01760592), config.LATENT_SHIFT[127], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1.63933691), config.LATENT_SCALE[0], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1.68533454), config.LATENT_SCALE[127], 1e-7);
    for (config.LATENT_SCALE) |s| try std.testing.expect(s > 0.0);

    const pcfg: config.PipelineConfig = .{};
    const ok = try config.checkSizes(pcfg, &.{}, 1024, 768);
    try std.testing.expectEqual(@as(u32, 1024), ok.width);
    try std.testing.expectEqual(@as(u32, 768), ok.height);
    try std.testing.expectError(error.SizeNotAligned, config.checkSizes(pcfg, &.{}, 1000, 1024));
    try std.testing.expectError(error.IncompleteSize, config.checkSizes(pcfg, &.{}, 1024, null));
    try std.testing.expectError(error.MissingSizeAndReference, config.checkSizes(pcfg, &.{}, null, null));
    try std.testing.expectError(error.InvalidImageSize, config.checkSizes(pcfg, &.{}, 256, 2048)); // aspect 8 > 6

    const snapped = config.snapReferenceSize(pcfg, 1000, 700);
    try std.testing.expectEqual(@as(u32, 992), snapped.width);
    try std.testing.expectEqual(@as(u32, 672), snapped.height);
    const auto_out = try config.checkSizes(pcfg, &.{.{ .width = 1000, .height = 700 }}, null, null);
    try std.testing.expectEqual(snapped.width, auto_out.width);
    try std.testing.expectEqual(snapped.height, auto_out.height);

    // Huge ref downscales within max_reference_pixels.
    const big = config.snapReferenceSize(pcfg, 8192, 8192);
    try std.testing.expect(@as(u64, big.width) * @as(u64, big.height) <= pcfg.max_reference_pixels);
    try std.testing.expectEqual(@as(u32, 0), big.width % 32);
    try std.testing.expectEqual(@as(u32, 0), big.height % 32);

    const dit_native = try config.parseTransformerConfig(gpa,
        \\{"emb_dim":1024,"num_layers":4,"num_heads":8,"intermediate_size":2048,"mrope_section":[16,12,12]}
    );
    try std.testing.expectEqual(@as(u32, 1024), dit_native.emb_dim);
    try std.testing.expectEqual(@as(u32, 4), dit_native.num_layers);

    const dit_diff = try config.parseTransformerConfig(gpa,
        \\{"num_attention_heads":18,"attention_head_dim":256,"num_layers":34,"intermediate_size":12288}
    );
    try std.testing.expectEqual(@as(u32, 4608), dit_diff.emb_dim);
    try std.testing.expectEqual(@as(u32, 18), dit_diff.num_heads);

    const vae_native = try config.parseAutoEncoderConfig(gpa,
        \\{"resolution":256,"in_channels":3,"ch":128,"out_ch":3,"ch_mult":[1,2,4,4],"num_res_blocks":2,"z_channels":32}
    );
    try std.testing.expectEqual(@as(u32, 128), vae_native.ch);
    try std.testing.expectEqual(@as(u32, 32), vae_native.z_channels);

    const vae_diff = try config.parseAutoEncoderConfig(gpa,
        \\{"sample_size":1024,"block_out_channels":[128,256,512,512],"layers_per_block":2,"latent_channels":32,"out_channels":3}
    );
    try std.testing.expectEqual(@as(u32, 128), vae_diff.ch);
    try std.testing.expectEqual([4]u32{ 1, 2, 4, 4 }, vae_diff.ch_mult);

    const qwen_cfg = try config.parseQwen3VLTextConfig(gpa,
        \\{"text_config":{"hidden_size":4096,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":12288,"vocab_size":151936,"rms_norm_eps":1e-6,"rope_theta":5000000.0}}
    );
    try std.testing.expectEqual(@as(u32, 36), qwen_cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 8), qwen_cfg.num_key_value_heads);
}

test "scheduler ndtri and V4_6_TURBO_12 schedules" {
    const gpa = std.testing.allocator;
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), scheduler.ndtri(0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.959963984540054), scheduler.ndtri(0.975), 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, -1.959963984540054), scheduler.ndtri(0.025), 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, -4.753424308822899), scheduler.ndtri(1e-6), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.753424308822899), scheduler.ndtri(1.0 - 1e-6), 1e-9);
    try std.testing.expect(scheduler.ndtri(0.0) == -std.math.inf(f64));
    try std.testing.expect(scheduler.ndtri(1.0) == std.math.inf(f64));

    const s512 = scheduler.V4_6_TURBO_12.scheduleFor(512, 512);
    const s1024 = scheduler.V4_6_TURBO_12.scheduleFor(1024, 1024);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), s512.mean, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25 + 0.25 * @log(4.0)), s1024.mean, 1e-12);

    const expected_512_mid: f32 = @floatCast(1.0 - scheduler.expit(1.25));
    const expected_1024_mid: f32 = @floatCast(1.0 - scheduler.expit(1.25 + 0.25 * @log(4.0)));
    try std.testing.expectApproxEqAbs(expected_512_mid, s512.eval(0.5), 1e-6);
    try std.testing.expectApproxEqAbs(expected_1024_mid, s1024.eval(0.5), 1e-6);

    const ivs = try scheduler.makeStepIntervals(gpa, 12);
    defer gpa.free(ivs);
    try std.testing.expectEqual(@as(usize, 13), ivs.len);
    try std.testing.expectEqual(@as(f32, 0.0), ivs[0]);
    try std.testing.expectEqual(@as(f32, 1.0), ivs[12]);
    for (0..12) |i| {
        const t_hi = s1024.eval(@as(f64, ivs[i + 1]));
        const t_lo = s1024.eval(@as(f64, ivs[i]));
        try std.testing.expect(t_hi <= t_lo);
    }
}

test "gpu IdParams ABI, bf16 rounding, and e4m3fn decoding" {
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(gpu.IdParams));

    // BF16 round-to-nearest-even ties.
    try std.testing.expectEqual(@as(u16, 0x3F80), gpu.f32ToBf16(@bitCast(@as(u32, 0x3F80_8000)))); // tie -> even
    try std.testing.expectEqual(@as(u16, 0x3F82), gpu.f32ToBf16(@bitCast(@as(u32, 0x3F81_8000)))); // tie -> even
    try std.testing.expectEqual(@as(u16, 0x3F81), gpu.f32ToBf16(@bitCast(@as(u32, 0x3F80_8001)))); // above tie -> up
    try std.testing.expectEqual(@as(u16, 0x0000), gpu.f32ToBf16(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), gpu.f32ToBf16(-0.0));
    try std.testing.expect(std.math.isNan(gpu.bf16ToF32(gpu.f32ToBf16(std.math.nan(f32)))));

    // Exact OCP e4m3fn values.
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(gpu.e4m3ToF32(0x00))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(gpu.e4m3ToF32(0x80))));
    try std.testing.expectEqual(@as(f32, 1.0 / 512.0), gpu.e4m3ToF32(0x01));
    try std.testing.expectEqual(@as(f32, 1.0 / 64.0), gpu.e4m3ToF32(0x08));
    try std.testing.expectEqual(@as(f32, 1.0), gpu.e4m3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, 448.0), gpu.e4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(f32, -448.0), gpu.e4m3ToF32(0xFE));
    try std.testing.expect(std.math.isNan(gpu.e4m3ToF32(0x7F)));
    try std.testing.expect(std.math.isNan(gpu.e4m3ToF32(0xFF)));
}

test "image PNG round-trip, bicubic resize, and diffSnapback" {
    const gpa = std.testing.allocator;
    const w: u32 = 64;
    const h: u32 = 64;
    const pixels = try gpa.alloc(u8, w * h * 3);
    var img: image.ImageRGB = .{ .width = w, .height = h, .pixels = pixels };
    defer img.deinit(gpa);
    for (0..h) |y| {
        for (0..w) |x| {
            const o = (y * w + x) * 3;
            img.pixels[o + 0] = @intCast((x * 4) & 255);
            img.pixels[o + 1] = @intCast((y * 4) & 255);
            img.pixels[o + 2] = @intCast(((x + y) * 2) & 255);
        }
    }

    const tmp_path = "/tmp/nano_ideogram_test.png";
    defer _ = unlink(tmp_path);
    try image.savePng(gpa, tmp_path, img);
    var loaded = try image.loadRgb(gpa, tmp_path);
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(w, loaded.width);
    try std.testing.expectEqual(h, loaded.height);
    try std.testing.expectEqualSlices(u8, img.pixels, loaded.pixels);

    var const_img: image.ImageRGB = .{ .width = 16, .height = 16, .pixels = try gpa.alloc(u8, 16 * 16 * 3) };
    defer const_img.deinit(gpa);
    @memset(const_img.pixels, 123);
    var resized = try image.resizeBicubic(gpa, const_img, 24, 12);
    defer resized.deinit(gpa);
    for (resized.pixels) |px| try std.testing.expectEqual(@as(u8, 123), px);

    // diffSnapback: unedited far pixels stay identical to ref; bright edited square stays preserved.
    const sb_w: u32 = 128;
    const sb_h: u32 = 128;
    var ref_img: image.ImageRGB = .{ .width = sb_w, .height = sb_h, .pixels = try gpa.alloc(u8, sb_w * sb_h * 3) };
    defer ref_img.deinit(gpa);
    var out_img: image.ImageRGB = .{ .width = sb_w, .height = sb_h, .pixels = try gpa.alloc(u8, sb_w * sb_h * 3) };
    defer out_img.deinit(gpa);
    @memset(ref_img.pixels, 40);
    @memset(out_img.pixels, 42); // slight global noise on unedited region
    for (48..80) |y| {
        for (48..80) |x| {
            const o = (y * sb_w + x) * 3;
            out_img.pixels[o + 0] = 220;
            out_img.pixels[o + 1] = 20;
            out_img.pixels[o + 2] = 30;
        }
    }
    var snapped = try image.diffSnapback(gpa, out_img, ref_img, null, .{ .change_thr = 15.0, .blur = 4.0, .feather = 12.0, .shade_match = false });
    defer snapped.deinit(gpa);
    try std.testing.expectEqual(@as(u8, 40), snapped.pixels[0]); // corner unedited -> exact ref
    const center = (64 * sb_w + 64) * 3;
    try std.testing.expectEqual(@as(u8, 220), snapped.pixels[center + 0]);
    try std.testing.expectEqual(@as(u8, 20), snapped.pixels[center + 1]);
    try std.testing.expectEqual(@as(u8, 30), snapped.pixels[center + 2]);
}

test "image encodePngMemory and decodeMemory round-trip" {
    const gpa = std.testing.allocator;
    const w: u32 = 37;
    const h: u32 = 29;
    const pixels = try gpa.alloc(u8, w * h * 3);
    var img: image.ImageRGB = .{ .width = w, .height = h, .pixels = pixels };
    defer img.deinit(gpa);
    for (0..h) |y| {
        for (0..w) |x| {
            const o = (y * w + x) * 3;
            img.pixels[o + 0] = @intCast((x * 7 + 13) & 255);
            img.pixels[o + 1] = @intCast((y * 9 + 41) & 255);
            img.pixels[o + 2] = @intCast(((x ^ y) * 11 + 5) & 255);
        }
    }

    const png = try image.encodePngMemory(gpa, img);
    defer gpa.free(png);
    const png_sig = [_]u8{ 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    try std.testing.expect(png.len > png_sig.len);
    try std.testing.expectEqualSlices(u8, &png_sig, png[0..png_sig.len]);

    var decoded = try image.decodeMemory(gpa, png);
    defer decoded.deinit(gpa);
    try std.testing.expectEqual(w, decoded.width);
    try std.testing.expectEqual(h, decoded.height);
    try std.testing.expectEqualSlices(u8, img.pixels, decoded.pixels);

    try std.testing.expectError(error.ImageLoadFailed, image.decodeMemory(gpa, &.{}));
    try std.testing.expectError(error.InvalidImage, image.encodePngMemory(gpa, .{ .width = 0, .height = 4, .pixels = &.{} }));
    try std.testing.expectError(error.InvalidImage, image.encodePngMemory(gpa, .{ .width = 2, .height = 2, .pixels = img.pixels[0..3] }));
}

test "weights rewriteDiffusersVaeKey mappings" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "decoder.up.3.block.1.nin_shortcut.weight",
        weights.rewriteDiffusersVaeKey(&buf, "decoder.up_blocks.0.resnets.1.conv_shortcut.weight").?,
    );
    try std.testing.expectEqualStrings(
        "decoder.up.0.upsample.conv.weight",
        weights.rewriteDiffusersVaeKey(&buf, "decoder.up_blocks.3.upsamplers.0.conv.weight").?,
    );
    try std.testing.expectEqualStrings(
        "decoder.mid.attn_1.q.weight",
        weights.rewriteDiffusersVaeKey(&buf, "decoder.mid_block.attentions.0.to_q.weight").?,
    );
    try std.testing.expectEqualStrings(
        "encoder.mid.attn_1.proj_out.bias",
        weights.rewriteDiffusersVaeKey(&buf, "encoder.mid_block.attentions.0.to_out.0.bias").?,
    );
    try std.testing.expectEqualStrings(
        "encoder.quant_conv.weight",
        weights.rewriteDiffusersVaeKey(&buf, "quant_conv.weight").?,
    );
    try std.testing.expectEqualStrings(
        "decoder.post_quant_conv.bias",
        weights.rewriteDiffusersVaeKey(&buf, "post_quant_conv.bias").?,
    );
    try std.testing.expectEqualStrings(
        "encoder.norm_out.weight",
        weights.rewriteDiffusersVaeKey(&buf, "encoder.conv_norm_out.weight").?,
    );
    try std.testing.expectEqualStrings(
        "encoder.down.2.downsample.conv.weight",
        weights.rewriteDiffusersVaeKey(&buf, "encoder.down_blocks.2.downsamplers.0.conv.weight").?,
    );
    try std.testing.expect(weights.isMidAttn2dWeight("decoder.mid.attn_1.q.weight", &.{ 512, 512 }));
}

// ============================================================================
// Metal 3 & Metal 4 GPU kernel tests
// ============================================================================

test "GPU GEMM bf16 (M3, M4 32x64, M4 64x64) vs CPU ref" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0x12345678 };
    const cases = [_]struct { m: u32, n: u32, k: u32, out_bf16: bool, with_bias: bool, with_add: bool }{
        .{ .m = 35, .n = 67, .k = 64, .out_bf16 = false, .with_bias = true, .with_add = false },
        .{ .m = 35, .n = 67, .k = 96, .out_bf16 = true, .with_bias = true, .with_add = true },
        .{ .m = 19, .n = 29, .k = 27, .out_bf16 = false, .with_bias = true, .with_add = true },
    };

    for (cases) |tc| {
        const m: usize = tc.m;
        const n: usize = tc.n;
        const k: usize = tc.k;

        const x_f32 = try gpa.alloc(f32, m * k);
        defer gpa.free(x_f32);
        const w_f32 = try gpa.alloc(f32, n * k);
        defer gpa.free(w_f32);
        const bias_f32 = try gpa.alloc(f32, n);
        defer gpa.free(bias_f32);
        const dst_init = try gpa.alloc(f32, m * n);
        defer gpa.free(dst_init);
        const ref = try gpa.alloc(f32, m * n);
        defer gpa.free(ref);

        for (x_f32) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.5, 1.5)));
        for (w_f32) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.5, 1.5)));
        for (bias_f32) |*v| v.* = rng.uniform(-0.5, 0.5);
        for (dst_init) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.5, 0.5)));

        cpuGemm(
            x_f32,
            w_f32,
            null,
            if (tc.with_bias) bias_f32 else null,
            if (tc.with_add) dst_init else null,
            m,
            n,
            k,
            ref,
        );

        const x_buf = try ctx.allocBytes(m * k * 2);
        defer x_buf.deinit();
        const w_buf = try ctx.allocBytes(n * k * 2);
        defer w_buf.deinit();
        const b_buf = try ctx.allocBytes(n * 4);
        defer b_buf.deinit();
        const d_buf = try ctx.allocBytes(m * n * 4);
        defer d_buf.deinit();

        uploadBf16FromF32(x_buf, x_f32);
        uploadBf16FromF32(w_buf, w_f32);
        uploadF32(b_buf, bias_f32);

        var flags: u32 = gpu.gemm_x_bf16;
        if (tc.with_bias) flags |= gpu.gemm_has_bias;
        if (tc.with_add) flags |= gpu.gemm_add_dst;
        if (tc.out_bf16) flags |= gpu.gemm_out_bf16;

        const p: gpu.IdParams = .{ .m = tc.m, .n = tc.n, .k = tc.k, .flags = flags };
        const tol: f32 = if (tc.out_bf16) 0.15 else 1e-2;

        // M3.
        if (tc.out_bf16) uploadBf16FromF32(d_buf, dst_init) else uploadF32(d_buf, dst_init);
        const g_m3 = ((m + 31) / 32) * ((n + 31) / 32);
        try gpu.dispatchGroups(ctx, "id_gemm_bf16_m3", &.{ x_buf, w_buf, b_buf, d_buf }, &p, g_m3, 128);
        try gpu.finish(ctx);
        const out_m3 = try readAsF32(gpa, d_buf, m * n, tc.out_bf16);
        defer gpa.free(out_m3);
        try std.testing.expect(maxAbsDiff(out_m3, ref) < tol);

        if (gpu.useM4(ctx)) {
            // M4 32x64.
            if (tc.out_bf16) uploadBf16FromF32(d_buf, dst_init) else uploadF32(d_buf, dst_init);
            const g32 = ((m + 31) / 32) * ((n + 63) / 64);
            try gpu.dispatchGroups(ctx, "id_m4_gemm_bf16_32x64", &.{ x_buf, w_buf, b_buf, d_buf }, &p, g32, 128);
            try gpu.finish(ctx);
            const out_32 = try readAsF32(gpa, d_buf, m * n, tc.out_bf16);
            defer gpa.free(out_32);
            try std.testing.expect(maxAbsDiff(out_32, ref) < tol);
            try std.testing.expect(maxAbsDiff(out_32, out_m3) < tol);

            // M4 64x64.
            if (tc.out_bf16) uploadBf16FromF32(d_buf, dst_init) else uploadF32(d_buf, dst_init);
            const g64 = ((m + 63) / 64) * ((n + 63) / 64);
            try gpu.dispatchGroups(ctx, "id_m4_gemm_bf16_64x64", &.{ x_buf, w_buf, b_buf, d_buf }, &p, g64, 128);
            try gpu.finish(ctx);
            const out_64 = try readAsF32(gpa, d_buf, m * n, tc.out_bf16);
            defer gpa.free(out_64);
            try std.testing.expect(maxAbsDiff(out_64, ref) < tol);
            try std.testing.expect(maxAbsDiff(out_64, out_m3) < tol);
        }
    }
}

test "GPU GEMM fp8 e4m3fn (M3, M4 32x64, M4 64x64) vs CPU ref" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0xDEADBEEF };
    const cases = [_]struct { m: u32, n: u32, k: u32, with_bias: bool, with_add: bool }{
        .{ .m = 35, .n = 67, .k = 64, .with_bias = true, .with_add = false },
        .{ .m = 35, .n = 67, .k = 96, .with_bias = true, .with_add = true },
        .{ .m = 19, .n = 29, .k = 27, .with_bias = true, .with_add = true },
    };

    for (cases) |tc| {
        const m: usize = tc.m;
        const n: usize = tc.n;
        const k: usize = tc.k;

        const x_f32 = try gpa.alloc(f32, m * k);
        defer gpa.free(x_f32);
        const w_fp8 = try gpa.alloc(u8, n * k);
        defer gpa.free(w_fp8);
        const w_f32 = try gpa.alloc(f32, n * k);
        defer gpa.free(w_f32);
        const scale_f32 = try gpa.alloc(f32, n);
        defer gpa.free(scale_f32);
        const bias_f32 = try gpa.alloc(f32, n);
        defer gpa.free(bias_f32);
        const dst_init = try gpa.alloc(f32, m * n);
        defer gpa.free(dst_init);
        const ref = try gpa.alloc(f32, m * n);
        defer gpa.free(ref);

        for (x_f32) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.5, 1.5)));
        for (w_fp8, 0..) |*b, idx| {
            b.* = rng.e4m3Finite();
            w_f32[idx] = gpu.e4m3ToF32(b.*);
        }
        for (scale_f32) |*s| s.* = rng.uniform(0.05, 0.8);
        for (bias_f32) |*b| b.* = rng.uniform(-0.5, 0.5);
        for (dst_init) |*d| d.* = rng.uniform(-0.5, 0.5);

        cpuGemm(
            x_f32,
            w_f32,
            scale_f32,
            if (tc.with_bias) bias_f32 else null,
            if (tc.with_add) dst_init else null,
            m,
            n,
            k,
            ref,
        );

        const x_buf = try ctx.allocBytes(m * k * 2);
        defer x_buf.deinit();
        const w_buf = try ctx.allocBytes(n * k);
        defer w_buf.deinit();
        const s_buf = try ctx.allocBytes(n * 4);
        defer s_buf.deinit();
        const b_buf = try ctx.allocBytes(n * 4);
        defer b_buf.deinit();
        const d_buf = try ctx.allocBytes(m * n * 4);
        defer d_buf.deinit();

        uploadBf16FromF32(x_buf, x_f32);
        uploadU8(w_buf, w_fp8);
        uploadF32(s_buf, scale_f32);
        uploadF32(b_buf, bias_f32);

        var flags: u32 = gpu.gemm_x_bf16;
        if (tc.with_bias) flags |= gpu.gemm_has_bias;
        if (tc.with_add) flags |= gpu.gemm_add_dst;

        const p: gpu.IdParams = .{ .m = tc.m, .n = tc.n, .k = tc.k, .flags = flags };

        // M3.
        uploadF32(d_buf, dst_init);
        const g_m3 = ((m + 31) / 32) * ((n + 31) / 32);
        try gpu.dispatchGroups(ctx, "id_gemm_fp8_m3", &.{ x_buf, w_buf, s_buf, b_buf, d_buf }, &p, g_m3, 128);
        try gpu.finish(ctx);
        const out_m3 = try readAsF32(gpa, d_buf, m * n, false);
        defer gpa.free(out_m3);
        try std.testing.expect(maxAbsDiff(out_m3, ref) < 1e-2);

        if (gpu.useM4(ctx)) {
            uploadF32(d_buf, dst_init);
            const g32 = ((m + 31) / 32) * ((n + 63) / 64);
            try gpu.dispatchGroups(ctx, "id_m4_gemm_fp8_32x64", &.{ x_buf, w_buf, s_buf, b_buf, d_buf }, &p, g32, 128);
            try gpu.finish(ctx);
            const out_32 = try readAsF32(gpa, d_buf, m * n, false);
            defer gpa.free(out_32);
            try std.testing.expect(maxAbsDiff(out_32, ref) < 1e-2);

            uploadF32(d_buf, dst_init);
            const g64 = ((m + 63) / 64) * ((n + 63) / 64);
            try gpu.dispatchGroups(ctx, "id_m4_gemm_fp8_64x64", &.{ x_buf, w_buf, s_buf, b_buf, d_buf }, &p, g64, 128);
            try gpu.finish(ctx);
            const out_64 = try readAsF32(gpa, d_buf, m * n, false);
            defer gpa.free(out_64);
            try std.testing.expect(maxAbsDiff(out_64, ref) < 1e-2);
        }
    }
}

test "GPU FlashAttention D=256 (M3 & M4) unmasked and segment_ids" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0xA5A5A5A5 };
    const seq_len: u32 = 37;
    const heads: u32 = 4;
    const kv_heads: u32 = 4;
    const dim: u32 = 256;
    const n_elems: usize = @as(usize, seq_len) * heads * dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

    const q = try gpa.alloc(f32, n_elems);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, n_elems);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, n_elems);
    defer gpa.free(v);
    const seg = try gpa.alloc(i32, seq_len);
    defer gpa.free(seg);
    const ref = try gpa.alloc(f32, n_elems);
    defer gpa.free(ref);

    for (q) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
    for (k) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
    for (v) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
    for (seg, 0..) |*s, i| s.* = if (i < 11) 0 else if (i < 25) 1 else 2;

    const q_buf = try ctx.allocBytes(n_elems * 2);
    defer q_buf.deinit();
    const k_buf = try ctx.allocBytes(n_elems * 2);
    defer k_buf.deinit();
    const v_buf = try ctx.allocBytes(n_elems * 2);
    defer v_buf.deinit();
    const seg_buf = try ctx.allocBytes(seq_len * 4);
    defer seg_buf.deinit();
    const o_buf = try ctx.allocBytes(n_elems * 4);
    defer o_buf.deinit();

    uploadBf16FromF32(q_buf, q);
    uploadBf16FromF32(k_buf, k);
    uploadBf16FromF32(v_buf, v);
    uploadI32(seg_buf, seg);

    for ([_]bool{ false, true }) |use_seg| {
        cpuAttn(q, k, v, if (use_seg) seg else null, null, false, seq_len, heads, kv_heads, dim, scale, ref);
        var flags: u32 = gpu.attn_qkv_bf16;
        if (use_seg) flags |= gpu.attn_use_segment_ids;
        const p: gpu.IdParams = .{
            .m = seq_len,
            .n = seq_len,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .scale = scale,
            .flags = flags,
        };

        try o_buf.zero(ctx);
        try gpu.dispatchGroups(ctx, "id_flash_attn_m3", &.{ q_buf, k_buf, v_buf, seg_buf, o_buf }, &p, @as(usize, seq_len) * heads, 128);
        try gpu.finish(ctx);
        const out_m3 = try readAsF32(gpa, o_buf, n_elems, false);
        defer gpa.free(out_m3);
        try std.testing.expect(maxAbsDiff(out_m3, ref) < 1e-3);

        if (gpu.useM4(ctx)) {
            try o_buf.zero(ctx);
            const g_m4 = ((@as(usize, seq_len) + 31) / 32) * heads;
            try gpu.dispatchGroups(ctx, "id_m4_flash_attn_d256", &.{ q_buf, k_buf, v_buf, seg_buf, o_buf }, &p, g_m4, 128);
            try gpu.finish(ctx);
            const out_m4 = try readAsF32(gpa, o_buf, n_elems, false);
            defer gpa.free(out_m4);
            try std.testing.expect(maxAbsDiff(out_m4, ref) < 2e-2);
            try std.testing.expect(maxAbsDiff(out_m4, out_m3) < 2e-2);
        }
    }
}

test "GPU FlashAttention D=128 GQA causal + mask (M3 & M4) and D=512 (M3)" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0x51515151 };
    // D=128, GQA 32/8, L=41.
    {
        const seq_len: u32 = 41;
        const heads: u32 = 32;
        const kv_heads: u32 = 8;
        const dim: u32 = 128;
        const q_elems: usize = @as(usize, seq_len) * heads * dim;
        const kv_elems: usize = @as(usize, seq_len) * kv_heads * dim;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

        const q = try gpa.alloc(f32, q_elems);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, kv_elems);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, kv_elems);
        defer gpa.free(v);
        const mask = try gpa.alloc(i32, seq_len);
        defer gpa.free(mask);
        const ref = try gpa.alloc(f32, q_elems);
        defer gpa.free(ref);

        for (q) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (k) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (v) |*x| x.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        @memset(mask, 1);
        mask[2] = 0;
        mask[15] = 0;

        const q_buf = try ctx.allocBytes(q_elems * 2);
        defer q_buf.deinit();
        const k_buf = try ctx.allocBytes(kv_elems * 2);
        defer k_buf.deinit();
        const v_buf = try ctx.allocBytes(kv_elems * 2);
        defer v_buf.deinit();
        const m_buf = try ctx.allocBytes(seq_len * 4);
        defer m_buf.deinit();
        const o_buf = try ctx.allocBytes(q_elems * 4);
        defer o_buf.deinit();

        uploadBf16FromF32(q_buf, q);
        uploadBf16FromF32(k_buf, k);
        uploadBf16FromF32(v_buf, v);
        uploadI32(m_buf, mask);

        for ([_]bool{ false, true }) |use_mask| {
            cpuAttn(q, k, v, null, if (use_mask) mask else null, true, seq_len, heads, kv_heads, dim, scale, ref);
            var flags: u32 = gpu.attn_qkv_bf16 | gpu.attn_causal;
            if (use_mask) flags |= gpu.attn_use_mask;
            const p: gpu.IdParams = .{
                .m = seq_len,
                .n = seq_len,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .scale = scale,
                .flags = flags,
            };

            try o_buf.zero(ctx);
            try gpu.dispatchGroups(ctx, "id_flash_attn_m3", &.{ q_buf, k_buf, v_buf, m_buf, o_buf }, &p, @as(usize, seq_len) * heads, 128);
            try gpu.finish(ctx);
            const out_m3 = try readAsF32(gpa, o_buf, q_elems, false);
            defer gpa.free(out_m3);
            try std.testing.expect(maxAbsDiff(out_m3, ref) < 1e-3);

            if (gpu.useM4(ctx)) {
                try o_buf.zero(ctx);
                const g_m4 = ((@as(usize, seq_len) + 31) / 32) * heads;
                try gpu.dispatchGroups(ctx, "id_m4_flash_attn_d128", &.{ q_buf, k_buf, v_buf, m_buf, o_buf }, &p, g_m4, 128);
                try gpu.finish(ctx);
                const out_m4 = try readAsF32(gpa, o_buf, q_elems, false);
                defer gpa.free(out_m4);
                try std.testing.expect(maxAbsDiff(out_m4, ref) < 2e-2);
            }
        }
    }

    // D=512 VAE mid-block attention (M3).
    {
        const seq_len: u32 = 17;
        const dim: u32 = 512;
        const n_elems: usize = @as(usize, seq_len) * dim;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

        const q = try gpa.alloc(f32, n_elems);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, n_elems);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, n_elems);
        defer gpa.free(v);
        const ref = try gpa.alloc(f32, n_elems);
        defer gpa.free(ref);

        for (q) |*x| x.* = rng.uniform(-1.0, 1.0);
        for (k) |*x| x.* = rng.uniform(-1.0, 1.0);
        for (v) |*x| x.* = rng.uniform(-1.0, 1.0);
        cpuAttn(q, k, v, null, null, false, seq_len, 1, 1, dim, scale, ref);

        const q_buf = try ctx.allocBytes(n_elems * 4);
        defer q_buf.deinit();
        const k_buf = try ctx.allocBytes(n_elems * 4);
        defer k_buf.deinit();
        const v_buf = try ctx.allocBytes(n_elems * 4);
        defer v_buf.deinit();
        const d_buf = try ctx.allocBytes(16);
        defer d_buf.deinit();
        const o_buf = try ctx.allocBytes(n_elems * 4);
        defer o_buf.deinit();
        uploadF32(q_buf, q);
        uploadF32(k_buf, k);
        uploadF32(v_buf, v);
        try d_buf.zero(ctx);

        const p: gpu.IdParams = .{ .m = seq_len, .n = seq_len, .heads = 1, .kv_heads = 1, .dim = dim, .scale = scale, .flags = 0 };
        try gpu.dispatchGroups(ctx, "id_flash_attn_m3", &.{ q_buf, k_buf, v_buf, d_buf, o_buf }, &p, seq_len, 128);
        try gpu.finish(ctx);
        const out_m3 = try readAsF32(gpa, o_buf, n_elems, false);
        defer gpa.free(out_m3);
        try std.testing.expect(maxAbsDiff(out_m3, ref) < 1e-4);
    }
}

test "GPU QK-norm + interleaved 3D MRoPE (pos=65536+) and 1D RoPE vs CPU ref" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0x2468ACE0 };
    const seq_len: u32 = 5;
    const heads: u32 = 4;
    const kv_heads: u32 = 2;
    const dim: u32 = 128;
    const row_stride: u32 = (heads + 2 * kv_heads) * dim;
    const total: usize = @as(usize, seq_len) * row_stride;
    const theta: f32 = 5_000_000.0;
    const eps: f32 = 1e-6;
    const sec = [3]u32{ 24, 20, 20 };

    const qkv_init = try gpa.alloc(f32, total);
    defer gpa.free(qkv_init);
    const nq = try gpa.alloc(f32, dim);
    defer gpa.free(nq);
    const nk = try gpa.alloc(f32, dim);
    defer gpa.free(nk);
    const pos = try gpa.alloc(i32, seq_len * 3);
    defer gpa.free(pos);
    const ref = try gpa.alloc(f32, total);
    defer gpa.free(ref);

    for (qkv_init) |*x| x.* = rng.uniform(-1.0, 1.0);
    for (nq) |*x| x.* = rng.uniform(0.5, 1.5);
    for (nk) |*x| x.* = rng.uniform(0.5, 1.5);
    for (0..seq_len) |r| {
        pos[r * 3 + 0] = 65536 + @as(i32, @intCast(r));
        pos[r * 3 + 1] = 65540 + @as(i32, @intCast(r * 2));
        pos[r * 3 + 2] = 65545 + @as(i32, @intCast(r * 3));
    }

    const qkv_buf = try ctx.allocBytes(total * 4);
    defer qkv_buf.deinit();
    const nq_buf = try ctx.allocBytes(dim * 4);
    defer nq_buf.deinit();
    const nk_buf = try ctx.allocBytes(dim * 4);
    defer nk_buf.deinit();
    const pos_buf = try ctx.allocBytes(seq_len * 3 * 4);
    defer pos_buf.deinit();
    const inv_freq_vals = try gpa.alloc(f32, dim / 2);
    defer gpa.free(inv_freq_vals);
    for (inv_freq_vals, 0..) |*dst, j| {
        const exp_f: f64 = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(dim));
        dst.* = @floatCast(1.0 / std.math.pow(f64, @as(f64, theta), exp_f));
    }
    const inv_freq_buf = try ctx.allocBytes((dim / 2) * 4);
    defer inv_freq_buf.deinit();
    uploadF32(nq_buf, nq);
    uploadF32(nk_buf, nk);
    uploadI32(pos_buf, pos);
    uploadF32(inv_freq_buf, inv_freq_vals);

    for ([_]u32{ 2, 3 }) |mode| {
        @memcpy(ref, qkv_init);
        const half_dim = dim / 2;
        for (0..seq_len) |r| {
            for (0..(heads + kv_heads)) |h| {
                const is_k = h >= heads;
                const nw = if (is_k) nk else nq;
                const base = r * row_stride + h * dim;
                var sq: f64 = 0.0;
                for (0..dim) |j| sq += @as(f64, ref[base + j]) * @as(f64, ref[base + j]);
                const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, dim) + eps));
                var tmp: [128]f32 = undefined;
                for (0..dim) |j| tmp[j] = (ref[base + j] * inv) * nw[j];
                for (0..half_dim) |j| {
                    const inv_freq: f32 = inv_freq_vals[j];
                    const pval: f32 = if (mode == 3)
                        @floatFromInt(r)
                    else blk: {
                        var axis: usize = 0;
                        if ((j % 3) == 1 and j < sec[1] * 3) axis = 1 else if ((j % 3) == 2 and j < sec[2] * 3) axis = 2;
                        break :blk @floatFromInt(pos[r * 3 + axis]);
                    };
                    const ang = pval * inv_freq;
                    const c = @cos(ang);
                    const s = @sin(ang);
                    ref[base + j] = tmp[j] * c - tmp[j + half_dim] * s;
                    ref[base + j + half_dim] = tmp[j + half_dim] * c + tmp[j] * s;
                }
            }
        }

        uploadF32(qkv_buf, qkv_init);
        const p: gpu.IdParams = .{
            .m = seq_len,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .eps = eps,
            .theta = theta,
            .extra0 = row_stride,
            .extra1 = mode,
            .extra2 = sec[0],
            .extra3 = sec[1],
            .extra4 = sec[2],
            .flags = 8,
        };
        try gpu.dispatchGroups(ctx, "id_qk_norm_mrope", &.{ qkv_buf, nq_buf, nk_buf, pos_buf, inv_freq_buf }, &p, @as(usize, seq_len) * (heads + kv_heads), 128);
        try gpu.finish(ctx);
        const got = try readAsF32(gpa, qkv_buf, total, false);
        defer gpa.free(got);
        const d = maxAbsDiff(got, ref);
        if (d >= 1e-4) {
            var worst: usize = 0;
            var wd: f32 = 0;
            for (0..got.len) |idx| {
                const diff = @abs(got[idx] - ref[idx]);
                if (diff > wd) {
                    wd = diff;
                    worst = idx;
                }
            }
            const wr = worst / row_stride;
            const wc = worst % row_stride;
            const wh = wc / dim;
            const wj = wc % dim;
            std.debug.print("MRoPE mode={d} maxAbs={e} at r={d} h={d} j={d} pos=({d},{d},{d}) got={d} ref={d}\n", .{
                mode, d, wr, wh, wj, pos[wr * 3], pos[wr * 3 + 1], pos[wr * 3 + 2], got[worst], ref[worst],
            });
        }
        try std.testing.expect(d < 1e-4);
    }
}

test "GPU norms, sinusoidal_t, packing, tap capture, and VAE kernels vs CPU ref" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var rng: Rng = .{ .state = 0xCAFEBABE };

    // 1. id_rmsnorm_scale, id_rmsnorm_gate_add, id_layernorm_scale
    {
        const rows: u32 = 4;
        const dim: u32 = 64;
        const n: usize = rows * dim;
        const eps: f32 = 1e-5;

        const x = try gpa.alloc(f32, n);
        defer gpa.free(x);
        const res = try gpa.alloc(f32, n);
        defer gpa.free(res);
        const w = try gpa.alloc(f32, dim);
        defer gpa.free(w);
        const mod = try gpa.alloc(f32, dim);
        defer gpa.free(mod);
        const ref = try gpa.alloc(f32, n);
        defer gpa.free(ref);
        for (x) |*v| v.* = rng.uniform(-2.0, 2.0);
        for (res) |*v| v.* = rng.uniform(-1.0, 1.0);
        for (w) |*v| v.* = rng.uniform(0.5, 1.5);
        for (mod) |*v| v.* = rng.uniform(-0.8, 0.8);

        const x_buf = try ctx.allocBytes(n * 4);
        defer x_buf.deinit();
        const r_buf = try ctx.allocBytes(n * 4);
        defer r_buf.deinit();
        const w_buf = try ctx.allocBytes(dim * 4);
        defer w_buf.deinit();
        const m_buf = try ctx.allocBytes(dim * 4);
        defer m_buf.deinit();
        const o_buf = try ctx.allocBytes(n * 4);
        defer o_buf.deinit();
        uploadF32(x_buf, x);
        uploadF32(r_buf, res);
        uploadF32(w_buf, w);
        uploadF32(m_buf, mod);

        // rmsnorm_scale
        for (0..rows) |row| {
            var sq: f64 = 0.0;
            for (0..dim) |c| sq += @as(f64, x[row * dim + c]) * @as(f64, x[row * dim + c]);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, dim) + eps));
            for (0..dim) |c| ref[row * dim + c] = (x[row * dim + c] * inv) * w[c] * (1.0 + mod[c]);
        }
        const p_rs: gpu.IdParams = .{ .m = rows, .n = dim, .eps = eps };
        try gpu.dispatchGroups(ctx, "id_rmsnorm_scale", &.{ x_buf, w_buf, m_buf, o_buf }, &p_rs, rows, 256);
        try gpu.finish(ctx);
        const got_rs = try readAsF32(gpa, o_buf, n, false);
        defer gpa.free(got_rs);
        try std.testing.expect(maxAbsDiff(got_rs, ref) < 1e-5);

        // rmsnorm_gate_add
        for (0..rows) |row| {
            var sq: f64 = 0.0;
            for (0..dim) |c| sq += @as(f64, x[row * dim + c]) * @as(f64, x[row * dim + c]);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, dim) + eps));
            for (0..dim) |c| ref[row * dim + c] = res[row * dim + c] + std.math.tanh(mod[c]) * ((x[row * dim + c] * inv) * w[c]);
        }
        try gpu.dispatchGroups(ctx, "id_rmsnorm_gate_add", &.{ r_buf, x_buf, w_buf, m_buf }, &p_rs, rows, 256);
        try gpu.finish(ctx);
        const got_rg = try readAsF32(gpa, r_buf, n, false);
        defer gpa.free(got_rg);
        try std.testing.expect(maxAbsDiff(got_rg, ref) < 1e-5);

        // layernorm_scale
        for (0..rows) |row| {
            var sum: f64 = 0.0;
            for (0..dim) |c| sum += x[row * dim + c];
            const mean: f32 = @floatCast(sum / @as(f64, dim));
            var vsum: f64 = 0.0;
            for (0..dim) |c| {
                const d = x[row * dim + c] - mean;
                vsum += @as(f64, d) * @as(f64, d);
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(vsum / @as(f64, dim) + eps));
            for (0..dim) |c| ref[row * dim + c] = ((x[row * dim + c] - mean) * inv) * (1.0 + mod[c]);
        }
        try gpu.dispatchGroups(ctx, "id_layernorm_scale", &.{ x_buf, m_buf, o_buf }, &p_rs, rows, 256);
        try gpu.finish(ctx);
        const got_ln = try readAsF32(gpa, o_buf, n, false);
        defer gpa.free(got_ln);
        try std.testing.expect(maxAbsDiff(got_ln, ref) < 1e-5);
    }

    // 2. id_sinusoidal_t
    {
        const dim: u32 = 32;
        const t_val: f32 = 0.37;
        const out_buf = try ctx.allocBytes(dim * 4);
        defer out_buf.deinit();
        const p: gpu.IdParams = .{ .m = dim, .scale = t_val, .alpha = 0.0, .theta = 1.0 };
        try gpu.dispatchGroups(ctx, "id_sinusoidal_t", &.{out_buf}, &p, 1, 128);
        try gpu.finish(ctx);
        const got = try readAsF32(gpa, out_buf, dim, false);
        defer gpa.free(got);
        const half = dim / 2;
        var ref: [32]f32 = undefined;
        for (0..half) |j| {
            const freq = @exp(-@as(f32, @floatFromInt(j)) * @log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(half - 1)));
            const arg = (10000.0 * t_val) * freq;
            ref[j] = @sin(arg);
            ref[half + j] = @cos(arg);
        }
        const d = maxAbsDiff(got, &ref);
        if (d >= 5e-4) std.debug.print("sinusoidal_t maxAbs={e}\n", .{d});
        try std.testing.expect(d < 5e-4);
    }

    // 3. id_pack_dit_inputs & id_capture_tap_interleaved
    {
        const seq: u32 = 6;
        const hid: u32 = 8;
        const total = seq * hid;
        const ind = [_]i32{ 3, 3, 5, 5, 2, 2 };
        var xp: [total]f32 = undefined;
        var lp: [total]f32 = undefined;
        var rp: [total]f32 = undefined;
        var ie: [2 * hid]f32 = undefined;
        var re: [2 * hid]f32 = undefined;
        for (&xp) |*v| v.* = rng.uniform(-1, 1);
        for (&lp) |*v| v.* = rng.uniform(-1, 1);
        for (&rp) |*v| v.* = rng.uniform(-1, 1);
        for (&ie) |*v| v.* = rng.uniform(-1, 1);
        for (&re) |*v| v.* = rng.uniform(-1, 1);

        const h_b = try ctx.allocBytes(total * 4);
        defer h_b.deinit();
        const xp_b = try ctx.allocBytes(total * 4);
        defer xp_b.deinit();
        const lp_b = try ctx.allocBytes(total * 4);
        defer lp_b.deinit();
        const rp_b = try ctx.allocBytes(total * 4);
        defer rp_b.deinit();
        const ind_b = try ctx.allocBytes(seq * 4);
        defer ind_b.deinit();
        const ie_b = try ctx.allocBytes(2 * hid * 4);
        defer ie_b.deinit();
        const re_b = try ctx.allocBytes(2 * hid * 4);
        defer re_b.deinit();
        uploadF32(xp_b, &xp);
        uploadF32(lp_b, &lp);
        uploadF32(rp_b, &rp);
        uploadI32(ind_b, &ind);
        uploadF32(ie_b, &ie);
        uploadF32(re_b, &re);

        const p: gpu.IdParams = .{ .m = seq, .n = hid, .flags = 8 };
        try gpu.dispatchGroups(ctx, "id_pack_dit_inputs", &.{ h_b, xp_b, lp_b, rp_b, ind_b, ie_b, re_b }, &p, 1, 256);
        try gpu.finish(ctx);
        const got_h = try readAsF32(gpa, h_b, total, false);
        defer gpa.free(got_h);
        var ref_h: [total]f32 = undefined;
        for (0..seq) |r| {
            for (0..hid) |c| {
                const idx = r * hid + c;
                var val: f32 = 0.0;
                if (ind[r] == 2) val += xp[idx];
                if (ind[r] == 3) val += lp[idx];
                if (ind[r] == 5) val += rp[idx];
                val += ie[(if (ind[r] == 2) @as(usize, 1) else 0) * hid + c];
                val += re[(if (ind[r] == 5) @as(usize, 1) else 0) * hid + c];
                ref_h[idx] = val;
            }
        }
        try std.testing.expect(maxAbsDiff(got_h, &ref_h) < 1e-6);

        const num_taps: u32 = 3;
        const tap_idx: u32 = 1;
        const tap_b = try ctx.allocBytes(total * num_taps * 4);
        defer tap_b.deinit();
        try tap_b.zero(ctx);
        const tp: gpu.IdParams = .{ .m = seq, .n = hid, .extra0 = num_taps, .extra1 = tap_idx };
        try gpu.dispatchGroups(ctx, "id_capture_tap_interleaved", &.{ h_b, tap_b }, &tp, 1, 256);
        try gpu.finish(ctx);
        const got_t = try readAsF32(gpa, tap_b, total * num_taps, false);
        defer gpa.free(got_t);
        for (0..total) |idx| {
            try std.testing.expectEqual(@as(f32, 0.0), got_t[idx * num_taps + 0]);
            try std.testing.expectApproxEqAbs(ref_h[idx], got_t[idx * num_taps + 1], 1e-6);
            try std.testing.expectEqual(@as(f32, 0.0), got_t[idx * num_taps + 2]);
        }
    }

    // 4. id_groupnorm_silu (with & without SiLU)
    {
        const c_dim: u32 = 8;
        const groups: u32 = 2;
        const hw: u32 = 12;
        const n: usize = c_dim * hw;
        const eps: f32 = 1e-6;
        var x: [n]f32 = undefined;
        var g: [c_dim]f32 = undefined;
        var b: [c_dim]f32 = undefined;
        var ref: [n]f32 = undefined;
        for (&x) |*v| v.* = rng.uniform(-2, 2);
        for (&g) |*v| v.* = rng.uniform(0.5, 1.5);
        for (&b) |*v| v.* = rng.uniform(-0.5, 0.5);

        const x_b = try ctx.allocBytes(n * 4);
        defer x_b.deinit();
        const g_b = try ctx.allocBytes(c_dim * 4);
        defer g_b.deinit();
        const b_b = try ctx.allocBytes(c_dim * 4);
        defer b_b.deinit();
        const o_b = try ctx.allocBytes(n * 4);
        defer o_b.deinit();
        uploadF32(x_b, &x);
        uploadF32(g_b, &g);
        uploadF32(b_b, &b);

        for ([_]bool{ false, true }) |use_silu| {
            const gch = c_dim / groups;
            for (0..groups) |gr| {
                var sum: f64 = 0.0;
                const cnt: usize = gch * hw;
                for (0..cnt) |i| sum += x[gr * cnt + i];
                const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(cnt)));
                var vsum: f64 = 0.0;
                for (0..cnt) |i| {
                    const d = x[gr * cnt + i] - mean;
                    vsum += @as(f64, d) * @as(f64, d);
                }
                const inv: f32 = @floatCast(1.0 / @sqrt(vsum / @as(f64, @floatFromInt(cnt)) + eps));
                for (0..gch) |lc| {
                    const ch = gr * gch + lc;
                    for (0..hw) |s| {
                        const idx = ch * hw + s;
                        var v = (x[idx] - mean) * inv * g[ch] + b[ch];
                        if (use_silu) v = silu(v);
                        ref[idx] = v;
                    }
                }
            }
            const p: gpu.IdParams = .{ .m = hw, .n = c_dim, .extra0 = groups, .eps = eps, .flags = if (use_silu) 8 else 0 };
            try gpu.dispatchGroups(ctx, "id_groupnorm_silu", &.{ x_b, g_b, b_b, o_b }, &p, groups, 256);
            try gpu.finish(ctx);
            const got = try readAsF32(gpa, o_b, n, false);
            defer gpa.free(got);
            try std.testing.expect(maxAbsDiff(got, &ref) < 1e-5);
        }
    }

    // 5. id_im2col_3x3 (stride 1 sym & stride 2 asym)
    {
        const c_dim: u32 = 2;
        const h_dim: u32 = 4;
        const w_dim: u32 = 4;
        var src: [c_dim * h_dim * w_dim]f32 = undefined;
        for (&src, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        const s_b = try ctx.allocBytes(src.len * 4);
        defer s_b.deinit();
        uploadF32(s_b, &src);

        for ([_]struct { stride: u32, pad_mode: u32, oh: u32, ow: u32 }{
            .{ .stride = 1, .pad_mode = 0, .oh = 4, .ow = 4 },
            .{ .stride = 2, .pad_mode = 1, .oh = 2, .ow = 2 },
        }) |tc| {
            const pix_cnt = tc.oh * tc.ow;
            const col_k = c_dim * 9;
            const total = pix_cnt * col_k;
            const c_b = try ctx.allocBytes(total * 4);
            defer c_b.deinit();
            const p: gpu.IdParams = .{
                .m = c_dim,
                .n = h_dim,
                .k = w_dim,
                .extra0 = tc.stride,
                .extra1 = tc.pad_mode,
                .extra2 = tc.oh,
                .extra3 = tc.ow,
                .extra4 = 0,
                .extra5 = pix_cnt,
            };
            const tg_cnt = (total + 255) / 256;
            try gpu.dispatchGroups(ctx, "id_im2col_3x3", &.{ s_b, c_b }, &p, tg_cnt, 256);
            try gpu.finish(ctx);
            const got = try readAsF32(gpa, c_b, total, false);
            defer gpa.free(got);
            const pad_tl: i32 = if (tc.pad_mode == 1) 0 else 1;
            for (0..pix_cnt) |pix| {
                const oy: i32 = @intCast(pix / tc.ow);
                const ox: i32 = @intCast(pix % tc.ow);
                for (0..c_dim) |ic| {
                    for (0..3) |ky| {
                        for (0..3) |kx| {
                            const iy = oy * @as(i32, @intCast(tc.stride)) + @as(i32, @intCast(ky)) - pad_tl;
                            const ix = ox * @as(i32, @intCast(tc.stride)) + @as(i32, @intCast(kx)) - pad_tl;
                            const expected: f32 = if (iy >= 0 and iy < h_dim and ix >= 0 and ix < w_dim)
                                src[(ic * h_dim + @as(usize, @intCast(iy))) * w_dim + @as(usize, @intCast(ix))]
                            else
                                0.0;
                            try std.testing.expectEqual(expected, got[pix * col_k + ic * 9 + ky * 3 + kx]);
                        }
                    }
                }
            }
        }
    }

    // 6. id_upsample2x_nearest
    {
        const c_dim: u32 = 2;
        const h_dim: u32 = 2;
        const w_dim: u32 = 3;
        var src: [c_dim * h_dim * w_dim]f32 = undefined;
        for (&src, 0..) |*v, i| v.* = @floatFromInt(i);
        const s_b = try ctx.allocBytes(src.len * 4);
        defer s_b.deinit();
        const d_b = try ctx.allocBytes(src.len * 4 * 4);
        defer d_b.deinit();
        uploadF32(s_b, &src);
        const p: gpu.IdParams = .{ .m = c_dim, .n = h_dim, .k = w_dim };
        try gpu.dispatchGroups(ctx, "id_upsample2x_nearest", &.{ s_b, d_b }, &p, 1, 256);
        try gpu.finish(ctx);
        const got = try readAsF32(gpa, d_b, src.len * 4, false);
        defer gpa.free(got);
        for (0..c_dim) |c| {
            for (0..h_dim * 2) |y| {
                for (0..w_dim * 2) |x| {
                    const dst_i = (c * h_dim * 2 + y) * w_dim * 2 + x;
                    const src_i = (c * h_dim + (y >> 1)) * w_dim + (x >> 1);
                    try std.testing.expectEqual(src[src_i], got[dst_i]);
                }
            }
        }
    }

    // 7. id_unpatch_denorm + id_norm_patch4 round-trip
    {
        const gh: u32 = 2;
        const gw: u32 = 2;
        const ae_c: u32 = 32;
        const z_elems: usize = gh * gw * 4 * ae_c; // 512
        const z_in = try gpa.alloc(f32, z_elems);
        defer gpa.free(z_in);
        for (z_in) |*v| v.* = rng.uniform(-2.0, 2.0);

        const zi_b = try ctx.allocBytes(z_elems * 4);
        defer zi_b.deinit();
        const sh_b = try ctx.allocBytes(128 * 4);
        defer sh_b.deinit();
        const sc_b = try ctx.allocBytes(128 * 4);
        defer sc_b.deinit();
        const zm_b = try ctx.allocBytes(z_elems * 4);
        defer zm_b.deinit();
        const ref_b = try ctx.allocBytes(z_elems * 4);
        defer ref_b.deinit();
        uploadF32(zi_b, z_in);
        uploadF32(sh_b, &config.LATENT_SHIFT);
        uploadF32(sc_b, &config.LATENT_SCALE);

        const pu: gpu.IdParams = .{ .m = gh, .n = gw, .k = ae_c, .extra0 = 2 };
        try gpu.dispatchGroups(ctx, "id_unpatch_denorm", &.{ zi_b, sh_b, sc_b, zm_b }, &pu, (z_elems + 255) / 256, 256);
        const pn: gpu.IdParams = .{ .m = gh * 2, .n = gw * 2, .k = ae_c };
        try gpu.dispatchGroups(ctx, "id_norm_patch4", &.{ zm_b, sh_b, sc_b, ref_b }, &pn, (z_elems + 255) / 256, 256);
        try gpu.finish(ctx);

        const got_ref = try readAsF32(gpa, ref_b, z_elems, false);
        defer gpa.free(got_ref);
        // Verify exact bijection back to `z_in`.
        for (0..ae_c) |c| {
            for (0..(gh * 2)) |y| {
                for (0..(gw * 2)) |x| {
                    const tok = (y / 2) * gw + (x / 2);
                    const d = ((y % 2) * 2 + (x % 2)) * ae_c + c;
                    const out_col = ((y % 4) * 4 + (x % 4)) * ae_c + c;
                    try std.testing.expectApproxEqAbs(z_in[tok * 128 + d], got_ref[out_col], 1e-5);
                }
            }
        }
    }

    // 8. id_rgb_u8_to_nchw + id_nchw_to_rgb_u8 exact round-trip over all 256 u8 values
    {
        const h_dim: u32 = 16;
        const w_dim: u32 = 16;
        const nbytes: usize = @as(usize, h_dim) * w_dim * 3;
        var src_rgb: [nbytes]u8 = undefined;
        for (0..256) |i| {
            src_rgb[i * 3 + 0] = @intCast(i);
            src_rgb[i * 3 + 1] = @intCast(255 - i);
            src_rgb[i * 3 + 2] = @intCast((i * 7) & 255);
        }
        const s_b = try ctx.allocBytes(nbytes);
        defer s_b.deinit();
        const mid_b = try ctx.allocBytes(nbytes * 4);
        defer mid_b.deinit();
        const d_b = try ctx.allocBytes(nbytes);
        defer d_b.deinit();
        uploadU8(s_b, &src_rgb);

        const p: gpu.IdParams = .{ .m = h_dim, .n = w_dim };
        const tg = (nbytes + 255) / 256;
        try gpu.dispatchGroups(ctx, "id_rgb_u8_to_nchw", &.{ s_b, mid_b }, &p, tg, 256);
        try gpu.dispatchGroups(ctx, "id_nchw_to_rgb_u8", &.{ mid_b, d_b }, &p, tg, 256);
        try gpu.finish(ctx);

        try std.testing.expectEqualSlices(u8, &src_rgb, d_b.structs(u8)[0..nbytes]);
    }
}

test "audit regression: config aliases, tokenizer null flags, weights NUL shard rejection" {
    const gpa = std.testing.allocator;

    // 1. parseTransformerConfig accepts diffusers `adaln_dim` alias.
    const dit_cfg = try config.parseTransformerConfig(gpa, "{\"adaln_dim\":256}");
    try std.testing.expectEqual(@as(u32, 256), dit_cfg.adanln_dim);

    // 2. parseQwen3VLTextConfig falls back to `rope_parameters.rope_theta`.
    const qwen_cfg = try config.parseQwen3VLTextConfig(gpa,
        \\{"text_config":{"hidden_size":128,"num_hidden_layers":36,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":256,"rope_parameters":{"rope_theta":1234567}}}
    );
    try std.testing.expectApproxEqAbs(@as(f32, 1234567.0), qwen_cfg.rope_theta, 0.5);

    // 3. Tokenizer accepts null `byte_fallback` / `ignore_merges` and preserves raw added_token text.
    const tok_json =
        \\{
        \\  "normalizer": null,
        \\  "pre_tokenizer": {"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"},{"type":"ByteLevel"}]},
        \\  "model": {"type":"BPE","byte_fallback":null,"ignore_merges":null,"vocab":{"a":0,"b":1},"merges":[]},
        \\  "added_tokens": [{"id":2,"content":"<|tok|>","special":true}]
        \\}
    ;
    var tok = try tokenizer.Tokenizer.init(gpa, tok_json);
    defer tok.deinit();
    const dec = try tok.decode(gpa, &.{2});
    defer gpa.free(dec);
    try std.testing.expectEqualStrings("<|tok|>", dec);

    // 4. weights.isSafeShardName rejects embedded NUL, slashes, dot-segments.
    try std.testing.expect(weights.isSafeShardName("model-00001-of-00002.safetensors"));
    try std.testing.expect(!weights.isSafeShardName("bad\x00name.safetensors"));
    try std.testing.expect(!weights.isSafeShardName("../evil.safetensors"));
    try std.testing.expect(!weights.isSafeShardName("a/b.safetensors"));
}

test "tier1 perf kernels: fp8 unpack, gemv m1, fast NAX gemms, flash_attn d512, fused norm, NHWC VAE" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const is_m4 = gpu.useM4(ctx);
    var rng: Rng = .{ .state = 0x71E2_0001 };

    // 1. Exhaustive 256-byte id_unpack_fp8_to_bf16 parity against CPU e4m3ToF32.
    {
        var raw: [256]u8 = undefined;
        for (0..256) |i| raw[i] = @intCast(i);
        const s_b = try ctx.allocBytes(256);
        defer s_b.deinit();
        const d_b = try ctx.allocBytes(256 * 2);
        defer d_b.deinit();
        uploadU8(s_b, &raw);
        const p: gpu.IdParams = .{ .m = 16, .n = 16 };
        try gpu.dispatch(ctx, "id_unpack_fp8_to_bf16", &.{ s_b, d_b }, &p, 256, 256);
        try gpu.finish(ctx);
        const got_u16 = d_b.structs(u16)[0..256];
        for (0..256) |i| {
            const b: u8 = @intCast(i);
            const expected_f = gpu.e4m3ToF32(b);
            if (std.math.isNan(expected_f)) {
                try std.testing.expect(std.math.isNan(gpu.bf16ToF32(got_u16[i])));
            } else {
                try std.testing.expectEqual(gpu.f32ToBf16(expected_f), got_u16[i]);
            }
        }
    }

    // 2. id_gemv_bf16_m1 (scaled + swiglu_dst) & id_gemv_fp8_m1 parity.
    {
        const n: u32 = 132;
        const k: u32 = 128;
        const x_h = try gpa.alloc(f32, k);
        defer gpa.free(x_h);
        const w_h = try gpa.alloc(f32, n * k);
        defer gpa.free(w_h);
        const s_h = try gpa.alloc(f32, n);
        defer gpa.free(s_h);
        const g_h = try gpa.alloc(f32, n);
        defer gpa.free(g_h);
        for (x_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (w_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (s_h) |*v| v.* = rng.uniform(0.2, 2.0);
        for (g_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.5, 1.5)));

        const x_b = try ctx.allocBytes(k * 2);
        defer x_b.deinit();
        const w_b = try ctx.allocBytes(n * k * 2);
        defer w_b.deinit();
        const s_b = try ctx.allocBytes(n * 4);
        defer s_b.deinit();
        const d_b = try ctx.allocBytes(n * 2);
        defer d_b.deinit();
        const dummy = try ctx.allocBytes(16);
        defer dummy.deinit();
        uploadBf16FromF32(x_b, x_h);
        uploadBf16FromF32(w_b, w_h);
        uploadF32(s_b, s_h);
        uploadBf16FromF32(d_b, g_h);

        const p: gpu.IdParams = .{
            .m = 1,
            .n = n,
            .k = k,
            .flags = gpu.gemm_x_bf16 | gpu.gemm_out_bf16 | gpu.gemm_has_scale | gpu.gemm_swiglu_dst,
        };
        try gpu.dispatchGroups(ctx, "id_gemv_bf16_m1", &.{ x_b, w_b, dummy, d_b, s_b }, &p, (n + 3) / 4, 128);
        try gpu.finish(ctx);

        const got = try readAsF32(gpa, d_b, n, true);
        defer gpa.free(got);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            for (0..k) |j| acc += @as(f64, x_h[j]) * @as(f64, w_h[col * k + j]);
            const silu_g: f64 = @as(f64, g_h[col]) / (1.0 + @exp(-@as(f64, g_h[col])));
            const exp_v: f32 = @floatCast(silu_g * (acc * @as(f64, s_h[col])));
            try std.testing.expectApproxEqAbs(exp_v, got[col], 0.12);
        }

        // id_gemv_fp8_m1 parity.
        const w_fp8 = try gpa.alloc(u8, n * k);
        defer gpa.free(w_fp8);
        for (w_fp8) |*v| v.* = rng.e4m3Finite();
        const wf_b = try ctx.allocBytes(n * k);
        defer wf_b.deinit();
        uploadU8(wf_b, w_fp8);
        uploadBf16FromF32(d_b, g_h);
        const pf: gpu.IdParams = .{
            .m = 1,
            .n = n,
            .k = k,
            .flags = gpu.gemm_x_bf16 | gpu.gemm_out_bf16 | gpu.gemm_swiglu_dst,
        };
        try gpu.dispatchGroups(ctx, "id_gemv_fp8_m1", &.{ x_b, wf_b, s_b, dummy, d_b }, &pf, (n + 3) / 4, 128);
        try gpu.finish(ctx);
        const got_f = try readAsF32(gpa, d_b, n, true);
        defer gpa.free(got_f);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            for (0..k) |j| acc += @as(f64, x_h[j]) * @as(f64, gpu.e4m3ToF32(w_fp8[col * k + j]));
            const silu_g: f64 = @as(f64, g_h[col]) / (1.0 + @exp(-@as(f64, g_h[col])));
            const exp_v: f32 = @floatCast(silu_g * (acc * @as(f64, s_h[col])));
            try std.testing.expectApproxEqAbs(exp_v, got_f[col], 0.15);
        }
    }

    // 3. M4 fast NAX BF16 (with scale + swiglu_dst), FP8 64x64, and FlashAttn d512 parity.
    if (is_m4) {
        const m: u32 = 260;
        const n: u32 = 260;
        const k: u32 = 128;
        const x_h = try gpa.alloc(f32, m * k);
        defer gpa.free(x_h);
        const w_h = try gpa.alloc(f32, n * k);
        defer gpa.free(w_h);
        const s_h = try gpa.alloc(f32, n);
        defer gpa.free(s_h);
        const g_h = try gpa.alloc(f32, m * n);
        defer gpa.free(g_h);
        for (x_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.5, 0.5)));
        for (w_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.5, 0.5)));
        for (s_h) |*v| v.* = rng.uniform(0.3, 1.7);
        for (g_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));

        const x_b = try ctx.allocBytes(m * k * 2);
        defer x_b.deinit();
        const w_b = try ctx.allocBytes(n * k * 2);
        defer w_b.deinit();
        const s_b = try ctx.allocBytes(n * 4);
        defer s_b.deinit();
        const d_b = try ctx.allocBytes(m * n * 2);
        defer d_b.deinit();
        const dummy = try ctx.allocBytes(16);
        defer dummy.deinit();
        uploadBf16FromF32(x_b, x_h);
        uploadBf16FromF32(w_b, w_h);
        uploadF32(s_b, s_h);
        uploadBf16FromF32(d_b, g_h);

        const p: gpu.IdParams = .{
            .m = m,
            .n = n,
            .k = k,
            .flags = gpu.gemm_x_bf16 | gpu.gemm_out_bf16 | gpu.gemm_has_scale | gpu.gemm_swiglu_dst,
        };
        const groups = ((n + 127) / 128) * ((m + 127) / 128);
        try gpu.dispatchGroups(ctx, "id_m4_gemm_bf16_fast_128x128", &.{ x_b, w_b, dummy, d_b, s_b }, &p, groups, 256);
        try gpu.finish(ctx);

        const got = try readAsF32(gpa, d_b, m * n, true);
        defer gpa.free(got);
        for ([_]usize{ 0, 1, 127, 128, 255, 259 }) |row| {
            for ([_]usize{ 0, 1, 127, 128, 255, 259 }) |col| {
                var acc: f64 = 0.0;
                for (0..k) |j| acc += @as(f64, x_h[row * k + j]) * @as(f64, w_h[col * k + j]);
                const g = @as(f64, g_h[row * n + col]);
                const exp_v: f32 = @floatCast((g / (1.0 + @exp(-g))) * (acc * @as(f64, s_h[col])));
                try std.testing.expectApproxEqAbs(exp_v, got[row * n + col], 0.08);
            }
        }

        // id_m4_gemm_fp8_fast_64x64 parity (with swiglu_dst).
        const wf_h = try gpa.alloc(u8, n * k);
        defer gpa.free(wf_h);
        for (wf_h) |*v| v.* = rng.e4m3Finite();
        const wf_b = try ctx.allocBytes(n * k);
        defer wf_b.deinit();
        uploadU8(wf_b, wf_h);
        uploadBf16FromF32(d_b, g_h);
        const pf: gpu.IdParams = .{
            .m = m,
            .n = n,
            .k = k,
            .flags = gpu.gemm_x_bf16 | gpu.gemm_out_bf16 | gpu.gemm_swiglu_dst,
        };
        const groups_f = ((n + 63) / 64) * ((m + 63) / 64);
        try gpu.dispatchGroups(ctx, "id_m4_gemm_fp8_fast_64x64", &.{ x_b, wf_b, s_b, dummy, d_b }, &pf, groups_f, 128);
        try gpu.finish(ctx);
        const got_fp8 = try readAsF32(gpa, d_b, m * n, true);
        defer gpa.free(got_fp8);
        for ([_]usize{ 0, 1, 63, 64, 255, 259 }) |row| {
            for ([_]usize{ 0, 1, 63, 64, 255, 259 }) |col| {
                var acc: f64 = 0.0;
                for (0..k) |j| acc += @as(f64, x_h[row * k + j]) * @as(f64, gpu.e4m3ToF32(wf_h[col * k + j]));
                const g = @as(f64, g_h[row * n + col]);
                const exp_v: f32 = @floatCast((g / (1.0 + @exp(-g))) * (acc * @as(f64, s_h[col])));
                try std.testing.expectApproxEqAbs(exp_v, got_fp8[row * n + col], 0.15);
            }
        }

        // FlashAttention fast d512 (Flux2 VAE mid_attn_1 head dim = 512)
        const seq: u32 = 35;
        const dim: u32 = 512;
        const q_h = try gpa.alloc(f32, seq * dim);
        defer gpa.free(q_h);
        const k_h = try gpa.alloc(f32, seq * dim);
        defer gpa.free(k_h);
        const v_h = try gpa.alloc(f32, seq * dim);
        defer gpa.free(v_h);
        for (q_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.4, 0.4)));
        for (k_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.4, 0.4)));
        for (v_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.4, 0.4)));

        const q_b = try ctx.allocBytes(seq * dim * 2);
        defer q_b.deinit();
        const k_b = try ctx.allocBytes(seq * dim * 2);
        defer k_b.deinit();
        const v_b = try ctx.allocBytes(seq * dim * 2);
        defer v_b.deinit();
        const o_b = try ctx.allocBytes(seq * dim * 2);
        defer o_b.deinit();
        uploadBf16FromF32(q_b, q_h);
        uploadBf16FromF32(k_b, k_h);
        uploadBf16FromF32(v_b, v_h);

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
        const ap: gpu.IdParams = .{
            .m = seq,
            .n = seq,
            .heads = 1,
            .kv_heads = 1,
            .dim = dim,
            .flags = gpu.attn_qkv_bf16 | gpu.attn_out_bf16,
            .scale = scale,
        };
        try gpu.dispatchGroups(ctx, "id_m4_flash_attn_fast_d512", &.{ q_b, k_b, v_b, dummy, o_b }, &ap, (seq + 15) / 16, 128);
        try gpu.finish(ctx);

        const got_o = try readAsF32(gpa, o_b, seq * dim, true);
        defer gpa.free(got_o);
        for ([_]usize{ 0, 15, 16, 34 }) |qi| {
            var scores: [35]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (0..seq) |ki| {
                var dot: f64 = 0.0;
                for (0..dim) |d| dot += @as(f64, q_h[qi * dim + d]) * @as(f64, k_h[ki * dim + d]);
                scores[ki] = dot * @as(f64, scale);
                if (scores[ki] > mx) mx = scores[ki];
            }
            var sum_e: f64 = 0.0;
            for (0..seq) |ki| {
                scores[ki] = @exp(scores[ki] - mx);
                sum_e += scores[ki];
            }
            for ([_]usize{ 0, 63, 255, 511 }) |d| {
                var acc: f64 = 0.0;
                for (0..seq) |ki| acc += (scores[ki] / sum_e) * @as(f64, v_h[ki * dim + d]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), got_o[qi * dim + d], 0.015);
            }
        }
    }

    // 4. id_rmsnorm_gate_add_scale (both fast register-cached n=256 and fallback n=5120).
    for ([_]u32{ 256, 5120 }) |n| {
        const m: u32 = 3;
        const h_h = try gpa.alloc(f32, m * n);
        defer gpa.free(h_h);
        const b_h = try gpa.alloc(f32, m * n);
        defer gpa.free(b_h);
        const wp_h = try gpa.alloc(f32, n);
        defer gpa.free(wp_h);
        const wn_h = try gpa.alloc(f32, n);
        defer gpa.free(wn_h);
        const gate_h = try gpa.alloc(f32, n);
        defer gpa.free(gate_h);
        const sc_h = try gpa.alloc(f32, n);
        defer gpa.free(sc_h);
        for (h_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (b_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (wp_h) |*v| v.* = rng.uniform(0.5, 1.5);
        for (wn_h) |*v| v.* = rng.uniform(0.5, 1.5);
        for (gate_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-1.0, 1.0)));
        for (sc_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.5, 0.5)));

        const h_b = try ctx.allocBytes(m * n * 2);
        defer h_b.deinit();
        const b_b = try ctx.allocBytes(m * n * 2);
        defer b_b.deinit();
        const wp_b = try ctx.allocBytes(n * 4);
        defer wp_b.deinit();
        const wn_b = try ctx.allocBytes(n * 4);
        defer wn_b.deinit();
        const gate_b = try ctx.allocBytes(n * 2);
        defer gate_b.deinit();
        const sc_b = try ctx.allocBytes(n * 2);
        defer sc_b.deinit();
        const out_b = try ctx.allocBytes(m * n * 2);
        defer out_b.deinit();
        uploadBf16FromF32(h_b, h_h);
        uploadBf16FromF32(b_b, b_h);
        uploadF32(wp_b, wp_h);
        uploadF32(wn_b, wn_h);
        uploadBf16FromF32(gate_b, gate_h);
        uploadBf16FromF32(sc_b, sc_h);

        const p: gpu.IdParams = .{ .m = m, .n = n, .eps = 1e-5, .flags = 1 };
        try gpu.dispatchGroups(ctx, "id_rmsnorm_gate_add_scale", &.{ h_b, b_b, wp_b, wn_b, gate_b, sc_b, out_b }, &p, m, 256);
        try gpu.finish(ctx);

        const got_h = try readAsF32(gpa, h_b, m * n, true);
        defer gpa.free(got_h);
        const got_o = try readAsF32(gpa, out_b, m * n, true);
        defer gpa.free(got_o);
        for (0..m) |row| {
            var b_ss: f64 = 0.0;
            for (0..n) |c| b_ss += @as(f64, b_h[row * n + c]) * @as(f64, b_h[row * n + c]);
            const b_inv = 1.0 / @sqrt(b_ss / @as(f64, @floatFromInt(n)) + 1e-5);
            var h_ss: f64 = 0.0;
            const h_new = try gpa.alloc(f32, n);
            defer gpa.free(h_new);
            for (0..n) |c| {
                const bn = @as(f64, b_h[row * n + c]) * b_inv * @as(f64, wp_h[c]);
                const hv: f32 = @floatCast(@as(f64, h_h[row * n + c]) + std.math.tanh(@as(f64, gate_h[c])) * bn);
                h_new[c] = gpu.bf16ToF32(gpu.f32ToBf16(hv));
                h_ss += @as(f64, h_new[c]) * @as(f64, h_new[c]);
                try std.testing.expectApproxEqAbs(h_new[c], got_h[row * n + c], 0.02);
            }
            const h_inv = 1.0 / @sqrt(h_ss / @as(f64, @floatFromInt(n)) + 1e-5);
            for ([_]usize{ 0, 17, n - 1 }) |c| {
                const ov: f32 = @floatCast(@as(f64, h_new[c]) * h_inv * @as(f64, wn_h[c]) * (1.0 + @as(f64, sc_h[c])));
                try std.testing.expectApproxEqAbs(ov, got_o[row * n + c], 0.03);
            }
        }
    }

    // 5. Parallel 3-pass shifted-Welford NHWC GroupNorm (+ SiLU) with large mean offset (+500.0).
    {
        const spatial: u32 = 2053;
        const c_dim: u32 = 128;
        const groups: u32 = 32;
        const chunks: u32 = 4;
        const x_h = try gpa.alloc(f32, spatial * c_dim);
        defer gpa.free(x_h);
        const g_h = try gpa.alloc(f32, c_dim);
        defer gpa.free(g_h);
        const b_h = try gpa.alloc(f32, c_dim);
        defer gpa.free(b_h);
        for (x_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(500.0 + rng.uniform(-2.0, 2.0)));
        for (g_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(0.5, 1.5)));
        for (b_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.5, 0.5)));

        const x_b = try ctx.allocBytes(x_h.len * 2);
        defer x_b.deinit();
        const g_b = try ctx.allocBytes(c_dim * 2);
        defer g_b.deinit();
        const b_b = try ctx.allocBytes(c_dim * 2);
        defer b_b.deinit();
        const st_b = try ctx.allocBytes(groups * chunks * 3 * 4);
        defer st_b.deinit();
        const mi_b = try ctx.allocBytes(groups * 2 * 4);
        defer mi_b.deinit();
        const o_b = try ctx.allocBytes(x_h.len * 2);
        defer o_b.deinit();
        uploadBf16FromF32(x_b, x_h);
        uploadBf16FromF32(g_b, g_h);
        uploadBf16FromF32(b_b, b_h);

        try gpu.dispatchGroups(ctx, "id_groupnorm_nhwc_stats", &.{ x_b, st_b }, &.{
            .m = spatial, .n = c_dim, .extra0 = groups, .extra1 = chunks, .flags = 1,
        }, groups * chunks, 256);
        try gpu.dispatchGroups(ctx, "id_groupnorm_nhwc_reduce", &.{ st_b, mi_b }, &.{
            .extra0 = groups, .extra1 = chunks, .eps = 1e-6,
        }, groups, 64);
        try gpu.dispatch(ctx, "id_groupnorm_nhwc_apply", &.{ x_b, g_b, b_b, mi_b, o_b }, &.{
            .m = spatial, .n = c_dim, .extra0 = groups, .flags = 1 | 2 | 4 | 8 | 16,
        }, try dit.grid1d(spatial * (c_dim / 4), 256), 256);
        try gpu.finish(ctx);

        const got = try readAsF32(gpa, o_b, x_h.len, true);
        defer gpa.free(got);
        const g_ch = c_dim / groups;
        for ([_]usize{ 0, 15, 31 }) |gr| {
            var sum: f64 = 0.0;
            const cnt: f64 = @floatFromInt(spatial * g_ch);
            for (0..spatial) |s| {
                for (0..g_ch) |lc| sum += @as(f64, x_h[s * c_dim + gr * g_ch + lc]);
            }
            const mean = sum / cnt;
            var vs: f64 = 0.0;
            for (0..spatial) |s| {
                for (0..g_ch) |lc| {
                    const d = @as(f64, x_h[s * c_dim + gr * g_ch + lc]) - mean;
                    vs += d * d;
                }
            }
            const inv = 1.0 / @sqrt(vs / cnt + 1e-6);
            for ([_]usize{ 0, 1024, spatial - 1 }) |s| {
                const c = gr * g_ch + 1;
                const v = (@as(f64, x_h[s * c_dim + c]) - mean) * inv * @as(f64, g_h[c]) + @as(f64, b_h[c]);
                const sv: f32 = @floatCast(v / (1.0 + @exp(-v)));
                try std.testing.expectApproxEqAbs(sv, got[s * c_dim + c], 0.04);
            }
        }
    }

    // 6. id_repack_conv3x3_oihw_to_ohwi + id_conv3x3_nhwc_to_rgb_u8 exact parity vs CPU direct conv3x3.
    {
        const h: u32 = 19;
        const w: u32 = 17;
        const in_c: u32 = 16;
        const col_k: u32 = in_c * 9;
        const x_h = try gpa.alloc(f32, h * w * in_c);
        defer gpa.free(x_h);
        const w_oihw = try gpa.alloc(f32, 3 * in_c * 9);
        defer gpa.free(w_oihw);
        const bias_h = [3]f32{ 0.1, -0.05, 0.2 };
        for (x_h) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.3, 0.3)));
        for (w_oihw) |*v| v.* = gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-0.2, 0.2)));

        const x_b = try ctx.allocBytes(x_h.len * 2);
        defer x_b.deinit();
        const wo_b = try ctx.allocBytes(w_oihw.len * 2);
        defer wo_b.deinit();
        const wr_b = try ctx.allocBytes(3 * col_k * 2);
        defer wr_b.deinit();
        const bi_b = try ctx.allocBytes(3 * 4);
        defer bi_b.deinit();
        const rgb_b = try ctx.allocBytes(h * w * 3);
        defer rgb_b.deinit();
        uploadBf16FromF32(x_b, x_h);
        uploadBf16FromF32(wo_b, w_oihw);
        uploadF32(bi_b, &bias_h);

        try gpu.dispatch(ctx, "id_repack_conv3x3_oihw_to_ohwi", &.{ wo_b, wr_b }, &.{
            .m = 3, .n = in_c, .k = col_k, .flags = 1,
        }, try dit.grid1d(3 * col_k, 256), 256);
        const groups = ((w + 15) / 16) * ((h + 15) / 16);
        try gpu.dispatchGroups(ctx, "id_conv3x3_nhwc_to_rgb_u8", &.{ x_b, wr_b, bi_b, rgb_b }, &.{
            .m = h, .n = w, .k = in_c, .extra0 = col_k, .flags = 1 | 2 | 4,
        }, groups, 256);
        try gpu.finish(ctx);

        const got_rgb = rgb_b.structs(u8)[0 .. h * w * 3];
        for (0..h) |oy| {
            for (0..w) |ox| {
                for (0..3) |oc| {
                    var acc: f64 = bias_h[oc];
                    for (0..3) |ky| {
                        const iy = @as(i32, @intCast(oy)) + @as(i32, @intCast(ky)) - 1;
                        if (iy < 0 or iy >= @as(i32, @intCast(h))) continue;
                        for (0..3) |kx| {
                            const ix = @as(i32, @intCast(ox)) + @as(i32, @intCast(kx)) - 1;
                            if (ix < 0 or ix >= @as(i32, @intCast(w))) continue;
                            for (0..in_c) |ic| {
                                const xv = x_h[(@as(usize, @intCast(iy)) * w + @as(usize, @intCast(ix))) * in_c + ic];
                                const wv = w_oihw[(oc * in_c + ic) * 9 + ky * 3 + kx];
                                acc += @as(f64, xv) * @as(f64, wv);
                            }
                        }
                    }
                    const clamped = @max(-1.0, @min(1.0, acc));
                    const expected_u: i32 = @intFromFloat(@max(0.0, @min(255.0, @round((clamped + 1.0) * 127.5))));
                    const got_u: i32 = got_rgb[(oy * w + ox) * 3 + oc];
                    try std.testing.expect(@abs(expected_u - got_u) <= 1);
                }
            }
        }
    }
}

test "T27 kernels: unpatch/norm_patch2 NHWC round-trip, buf_sub, and rel_l1 CPU f64 parity" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var rng: Rng = .{ .state = 0x2700_0001 };

    // 1. id_unpatch_denorm_nhwc <-> id_norm_patch2_nhwc exact round-trip (with ignored logvar channels).
    {
        const gh: u32 = 3;
        const gw: u32 = 4;
        const ae_c: u32 = 32;
        const d_dim: u32 = 4 * ae_c; // 128
        const lh: u32 = gh * 2;
        const lw: u32 = gw * 2;
        const z_elems: usize = @as(usize, gh) * gw * d_dim;
        const z_in = try gpa.alloc(f32, z_elems);
        defer gpa.free(z_in);
        for (z_in) |*v| v.* = rng.uniform(-2.5, 2.5);

        const zi_b = try ctx.allocBytes(z_elems * 4);
        defer zi_b.deinit();
        const sh_b = try ctx.allocBytes(d_dim * 4);
        defer sh_b.deinit();
        const sc_b = try ctx.allocBytes(d_dim * 4);
        defer sc_b.deinit();
        const nhwc_b = try ctx.allocBytes(z_elems * 4);
        defer nhwc_b.deinit();
        const moments_b = try ctx.allocBytes(@as(usize, lh) * lw * 2 * ae_c * 4);
        defer moments_b.deinit();
        const z_out_b = try ctx.allocBytes(z_elems * 4);
        defer z_out_b.deinit();

        uploadF32(zi_b, z_in);
        uploadF32(sh_b, &config.LATENT_SHIFT);
        uploadF32(sc_b, &config.LATENT_SCALE);

        const pu: gpu.IdParams = .{ .m = gh, .n = gw, .k = ae_c, .extra0 = 2, .flags = 0 };
        try gpu.dispatch(ctx, "id_unpatch_denorm_nhwc", &.{ zi_b, sh_b, sc_b, nhwc_b }, &pu, try dit.grid1d(z_elems, 256), 256);
        try gpu.finish(ctx);

        // Interleave mean with sentinel logvar channels to prove logvar channels are ignored.
        const nhwc = nhwc_b.structs(f32);
        const mom = moments_b.structs(f32);
        for (0..(@as(usize, lh) * lw)) |pix| {
            @memcpy(mom[pix * 2 * ae_c ..][0..ae_c], nhwc[pix * ae_c ..][0..ae_c]);
            @memset(mom[pix * 2 * ae_c + ae_c ..][0..ae_c], 999.0);
        }

        const pn: gpu.IdParams = .{ .m = lh, .n = lw, .k = ae_c, .extra0 = 2 * ae_c, .flags = 0 };
        try gpu.dispatch(ctx, "id_norm_patch2_nhwc", &.{ moments_b, sh_b, sc_b, z_out_b }, &pn, try dit.grid1d(z_elems, 256), 256);
        try gpu.finish(ctx);

        const got = try readAsF32(gpa, z_out_b, z_elems, false);
        defer gpa.free(got);
        try std.testing.expect(maxAbsDiff(z_in, got) < 1e-5);
    }

    // 2. id_buf_sub + id_rel_l1_partials + id_rel_l1_finalize vs CPU f64 (F32 & BF16, plus zero-ref floor).
    for ([_]bool{ false, true }) |is_bf16| {
        const count: u32 = 4099;
        const eb: usize = dit.elemBytes(is_bf16);
        const chunks: u32 = 17;

        const a_h = try gpa.alloc(f32, count);
        defer gpa.free(a_h);
        const b_h = try gpa.alloc(f32, count);
        defer gpa.free(b_h);
        for (a_h) |*v| v.* = if (is_bf16) gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-3.0, 3.0))) else rng.uniform(-3.0, 3.0);
        for (b_h) |*v| v.* = if (is_bf16) gpu.bf16ToF32(gpu.f32ToBf16(rng.uniform(-3.0, 3.0))) else rng.uniform(-3.0, 3.0);

        const a_b = try ctx.allocBytes(@as(usize, count) * eb);
        defer a_b.deinit();
        const b_b = try ctx.allocBytes(@as(usize, count) * eb);
        defer b_b.deinit();
        const sub_b = try ctx.allocBytes(@as(usize, count) * eb);
        defer sub_b.deinit();
        const part_b = try ctx.allocBytes(@as(usize, chunks) * 2 * 4);
        defer part_b.deinit();
        const res_b = try ctx.allocBytes(4);
        defer res_b.deinit();

        if (is_bf16) {
            uploadBf16FromF32(a_b, a_h);
            uploadBf16FromF32(b_b, b_h);
        } else {
            uploadF32(a_b, a_h);
            uploadF32(b_b, b_h);
        }

        const flag: u32 = if (is_bf16) 1 else 0;
        try gpu.dispatch(ctx, "id_buf_sub", &.{ a_b, b_b, sub_b }, &.{ .m = count, .flags = flag }, try dit.grid1d(count, 256), 256);
        try gpu.dispatchGroups(ctx, "id_rel_l1_partials", &.{ a_b, b_b, part_b }, &.{ .m = count, .extra0 = chunks, .flags = flag }, chunks, 256);
        try gpu.dispatchGroups(ctx, "id_rel_l1_finalize", &.{ part_b, res_b }, &.{ .extra0 = chunks }, 1, 64);
        try gpu.finish(ctx);

        const got_sub = try readAsF32(gpa, sub_b, count, is_bf16);
        defer gpa.free(got_sub);
        var sum_diff: f64 = 0.0;
        var sum_ref: f64 = 0.0;
        for (a_h, b_h, got_sub) |av, bv, sv| {
            const exp_sub: f32 = if (is_bf16) gpu.bf16ToF32(gpu.f32ToBf16(av - bv)) else av - bv;
            try std.testing.expectEqual(exp_sub, sv);
            sum_diff += @abs(@as(f64, av) - @as(f64, bv));
            sum_ref += @abs(@as(f64, bv));
        }
        const exp_rel: f32 = @floatCast(sum_diff / @max(sum_ref, 1e-6));
        try std.testing.expectApproxEqAbs(exp_rel, res_b.structs(f32)[0], 1e-4);

        // Zero-reference floor check: sum_ref == 0 clamps denominator to 1e-6.
        try b_b.zero(ctx);
        try gpu.dispatchGroups(ctx, "id_rel_l1_partials", &.{ a_b, b_b, part_b }, &.{ .m = count, .extra0 = chunks, .flags = flag }, chunks, 256);
        try gpu.dispatchGroups(ctx, "id_rel_l1_finalize", &.{ part_b, res_b }, &.{ .extra0 = chunks }, 1, 64);
        try gpu.finish(ctx);
        var sum_abs_a: f64 = 0.0;
        for (a_h) |av| sum_abs_a += @abs(@as(f64, av));
        const exp_zero_ref: f32 = @floatCast(sum_abs_a / 1e-6);
        const rel_zero = res_b.structs(f32)[0];
        try std.testing.expectApproxEqRel(exp_zero_ref, rel_zero, 1e-4);
    }
}

test "T27 DiT: out_row_start parity, TeaCache skip semantics, and B=2 segment_ids batching" {
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var rng: Rng = .{ .state = 0x2700_0002 };

    const cfg: config.Ideogram4_6Config = .{
        .emb_dim = 512,
        .num_layers = 2,
        .num_heads = 2,
        .intermediate_size = 512,
        .adanln_dim = 128,
        .in_channels = 128,
        .ref_in_channels = 512,
        .llm_features_dim = 256,
        .mrope_section = .{ 24, 20, 20 },
    };
    var model = try dit.Ideogram4_6Transformer.initSynthetic(gpa, ctx, cfg, false);
    defer {
        gpu.finish(ctx) catch {};
        model.deinit();
    }

    const num_text: u32 = 8;
    const num_ref: u32 = 4;
    const num_img: u32 = 16;
    const cond_len: u32 = num_text + num_ref;
    const seq1: u32 = cond_len + num_img;
    const seq2: u32 = seq1 * 2;

    var ws = try model.createWorkspace(ctx, seq2);
    defer ws.deinit();

    // Randomize synthetic projection weights so LayerNorm outputs are non-trivial and distinct across segments.
    const randomizeBf16 = struct {
        fn run(r: *Rng, lw: weights.LinearWeight, scale: f32) void {
            const dst: [*]u16 = @ptrCast(@alignCast(lw.w.buffer.structs(u8)[lw.w.offset..].ptr));
            const count = lw.w.len / 2;
            for (0..count) |i| dst[i] = gpu.f32ToBf16(r.uniform(-scale, scale));
        }
    }.run;
    randomizeBf16(&rng, model.input_proj, 0.12);
    randomizeBf16(&rng, model.ref_latent_proj, 0.08);
    randomizeBf16(&rng, model.llm_cond_proj, 0.08);
    for (model.layers) |ly| {
        randomizeBf16(&rng, ly.qkv, 0.06);
        randomizeBf16(&rng, ly.o, 0.06);
        randomizeBf16(&rng, ly.w1, 0.06);
        randomizeBf16(&rng, ly.w2, 0.06);
        randomizeBf16(&rng, ly.w3, 0.06);
    }
    randomizeBf16(&rng, model.final_linear, 0.12);

    const in_ch: usize = cfg.in_channels;
    const ref_ch: usize = cfg.ref_in_channels;
    const llm_dim: usize = cfg.llm_features_dim;

    // Build two distinct single-request inputs (b = 0, b = 1).
    const x_sep = [2][]f32{
        try gpa.alloc(f32, @as(usize, seq1) * in_ch),
        try gpa.alloc(f32, @as(usize, seq1) * in_ch),
    };
    defer gpa.free(x_sep[0]);
    defer gpa.free(x_sep[1]);
    const llm_sep = [2][]f32{
        try gpa.alloc(f32, @as(usize, num_text) * llm_dim),
        try gpa.alloc(f32, @as(usize, num_text) * llm_dim),
    };
    defer gpa.free(llm_sep[0]);
    defer gpa.free(llm_sep[1]);
    const ref_sep = [2][]f32{
        try gpa.alloc(f32, @as(usize, seq1) * ref_ch),
        try gpa.alloc(f32, @as(usize, seq1) * ref_ch),
    };
    defer gpa.free(ref_sep[0]);
    defer gpa.free(ref_sep[1]);

    for (0..2) |b| {
        const bias: f32 = if (b == 0) 0.6 else -0.6;
        @memset(x_sep[b], 0.0);
        @memset(ref_sep[b], 0.0);
        for (x_sep[b][@as(usize, cond_len) * in_ch ..]) |*v| v.* = bias + rng.uniform(-0.8, 0.8);
        for (llm_sep[b]) |*v| v.* = bias + rng.uniform(-0.8, 0.8);
        for (ref_sep[b][@as(usize, num_text) * ref_ch ..][0 .. @as(usize, num_ref) * ref_ch]) |*v| v.* = bias + rng.uniform(-0.8, 0.8);
    }

    const pos1 = try gpa.alloc(i32, @as(usize, seq1) * 3);
    defer gpa.free(pos1);
    const ind1 = try gpa.alloc(i32, seq1);
    defer gpa.free(ind1);
    for (0..num_text) |i| {
        const pi: i32 = @intCast(i);
        pos1[i * 3 + 0] = pi;
        pos1[i * 3 + 1] = pi;
        pos1[i * 3 + 2] = pi;
        ind1[i] = config.LLM_TOKEN_INDICATOR;
    }
    for (0..num_ref) |i| {
        const row = num_text + i;
        pos1[row * 3 + 0] = @intCast(num_text);
        pos1[row * 3 + 1] = @intCast(num_text + i / 2);
        pos1[row * 3 + 2] = @intCast(num_text + i % 2);
        ind1[row] = config.INPUT_IMAGE_LATENT_INDICATOR;
    }
    for (0..num_img) |i| {
        const row = cond_len + i;
        pos1[row * 3 + 0] = config.IMAGE_POSITION_OFFSET;
        pos1[row * 3 + 1] = config.IMAGE_POSITION_OFFSET + @as(i32, @intCast(i / 4));
        pos1[row * 3 + 2] = config.IMAGE_POSITION_OFFSET + @as(i32, @intCast(i % 4));
        ind1[row] = config.OUTPUT_IMAGE_INDICATOR;
    }

    const x_b0 = try ctx.allocBytes(x_sep[0].len * 4);
    defer x_b0.deinit();
    const llm_b0 = try ctx.allocBytes(llm_sep[0].len * 4);
    defer llm_b0.deinit();
    const ref_b0 = try ctx.allocBytes(ref_sep[0].len * 4);
    defer ref_b0.deinit();
    const pos_b1 = try ctx.allocBytes(pos1.len * 4);
    defer pos_b1.deinit();
    const ind_b1 = try ctx.allocBytes(ind1.len * 4);
    defer ind_b1.deinit();
    const out_full = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_full.deinit();
    const out_sliced = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_sliced.deinit();
    const out_sep1 = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_sep1.deinit();
    defer gpu.finish(ctx) catch {};

    uploadF32(x_b0, x_sep[0]);
    uploadF32(llm_b0, llm_sep[0]);
    uploadF32(ref_b0, ref_sep[0]);
    uploadI32(pos_b1, pos1);
    uploadI32(ind_b1, ind1);

    // 1. out_row_start == cond_len matches out_row_start == 0 bit-for-bit on image rows, leaving cond rows untouched.
    try model.forward(ctx, &ws, .{
        .x_buf = x_b0,
        .llm_buf = llm_b0,
        .ref_buf = ref_b0,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_full,
        .seq_len = seq1,
        .t_val = 0.7,
        .has_refs = true,
        .text_rows = num_text,
        .out_row_start = 0,
    });
    @memset(out_sliced.structs(f32), -999.0);
    try model.forward(ctx, &ws, .{
        .x_buf = x_b0,
        .llm_buf = llm_b0,
        .ref_buf = ref_b0,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_sliced,
        .seq_len = seq1,
        .t_val = 0.7,
        .has_refs = true,
        .text_rows = num_text,
        .out_row_start = cond_len,
    });
    try gpu.finish(ctx);

    const cond_elems: usize = @as(usize, cond_len) * in_ch;
    for (out_sliced.structs(f32)[0..cond_elems]) |sv| {
        try std.testing.expectEqual(@as(f32, -999.0), sv);
    }
    try std.testing.expectEqualSlices(
        u32,
        out_full.structs(u32)[cond_elems..],
        out_sliced.structs(u32)[cond_elems..],
    );

    // 2. TeaCache skip semantics: allow_skip=false never skips; allow_skip=true skips on identical input and preserves output.
    const out_tc0 = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_tc0.deinit();
    const out_tc_noskip = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_tc_noskip.deinit();
    const out_tc_skip = try ctx.allocBytes(x_sep[0].len * 4);
    defer out_tc_skip.deinit();

    try model.forward(ctx, &ws, .{
        .x_buf = x_b0,
        .llm_buf = llm_b0,
        .ref_buf = ref_b0,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_tc0,
        .seq_len = seq1,
        .t_val = 0.5,
        .has_refs = true,
        .text_rows = num_text,
        .out_row_start = cond_len,
        .teacache_thresh = 0.5,
        .teacache_allow_skip = false,
        .teacache_reset = true,
    });
    try gpu.finish(ctx);
    try std.testing.expectEqual(@as(u32, 0), ws.tc_skipped_steps);
    try std.testing.expect(ws.tc_valid);

    try model.forward(ctx, &ws, .{
        .x_buf = x_b0,
        .llm_buf = llm_b0,
        .ref_buf = ref_b0,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_tc_noskip,
        .seq_len = seq1,
        .t_val = 0.5,
        .has_refs = true,
        .text_rows = num_text,
        .reuse_cond = true,
        .out_row_start = cond_len,
        .teacache_thresh = 0.5,
        .teacache_allow_skip = false,
        .teacache_reset = false,
    });
    try gpu.finish(ctx);
    try std.testing.expectEqual(@as(u32, 0), ws.tc_skipped_steps);

    try model.forward(ctx, &ws, .{
        .x_buf = x_b0,
        .llm_buf = llm_b0,
        .ref_buf = ref_b0,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_tc_skip,
        .seq_len = seq1,
        .t_val = 0.5,
        .has_refs = true,
        .text_rows = num_text,
        .reuse_cond = true,
        .out_row_start = cond_len,
        .teacache_thresh = 0.5,
        .teacache_allow_skip = true,
        .teacache_reset = false,
    });
    try gpu.finish(ctx);
    try std.testing.expectEqual(@as(u32, 1), ws.tc_skipped_steps);
    // act_bf16=true: noskip is bit-exact; skip h_in + bf16(h_out - h_in) matches h_out within BF16 rounding (~0.5% rel).
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        out_tc0.structs(f32)[cond_elems..],
        out_tc_noskip.structs(f32)[cond_elems..],
    ));
    try std.testing.expect(maxAbsDiff(
        out_tc0.structs(f32)[cond_elems..],
        out_tc_skip.structs(f32)[cond_elems..],
    ) < 1e-1);

    // 3. Separate B=1 forward for segment 1, then packed text-first B=2 forward with segment_ids_buf.
    const x_b1 = try ctx.allocBytes(x_sep[1].len * 4);
    defer x_b1.deinit();
    const llm_b1 = try ctx.allocBytes(llm_sep[1].len * 4);
    defer llm_b1.deinit();
    const ref_b1 = try ctx.allocBytes(ref_sep[1].len * 4);
    defer ref_b1.deinit();
    uploadF32(x_b1, x_sep[1]);
    uploadF32(llm_b1, llm_sep[1]);
    uploadF32(ref_b1, ref_sep[1]);

    try model.forward(ctx, &ws, .{
        .x_buf = x_b1,
        .llm_buf = llm_b1,
        .ref_buf = ref_b1,
        .ind_buf = ind_b1,
        .pos_buf = pos_b1,
        .out_f32_buf = out_sep1,
        .seq_len = seq1,
        .t_val = 0.7,
        .has_refs = true,
        .text_rows = num_text,
        .out_row_start = cond_len,
    });
    try gpu.finish(ctx);

    const sum_text: usize = 2 * num_text;
    const sum_ref: usize = 2 * num_ref;
    const cond2: usize = sum_text + sum_ref;
    const x_pack = try ctx.allocBytes(@as(usize, seq2) * in_ch * 4);
    defer x_pack.deinit();
    const llm_pack = try ctx.allocBytes(sum_text * llm_dim * 4);
    defer llm_pack.deinit();
    const ref_pack = try ctx.allocBytes(@as(usize, seq2) * ref_ch * 4);
    defer ref_pack.deinit();
    const pos_pack = try ctx.allocBytes(@as(usize, seq2) * 3 * 4);
    defer pos_pack.deinit();
    const ind_pack = try ctx.allocBytes(@as(usize, seq2) * 4);
    defer ind_pack.deinit();
    const seg_pack = try ctx.allocBytes(@as(usize, seq2) * 4);
    defer seg_pack.deinit();
    const out_pack = try ctx.allocBytes(@as(usize, seq2) * in_ch * 4);
    defer out_pack.deinit();

    try x_pack.zero(ctx);
    try ref_pack.zero(ctx);
    const xp = x_pack.structs(f32);
    const lp = llm_pack.structs(f32);
    const rp = ref_pack.structs(f32);
    const pp = pos_pack.structs(i32);
    const ip = ind_pack.structs(i32);
    const sp = seg_pack.structs(i32);

    for (0..2) |b| {
        const bi: i32 = @intCast(b);
        @memcpy(lp[b * num_text * llm_dim ..][0 .. num_text * llm_dim], llm_sep[b]);
        @memcpy(
            rp[(sum_text + b * num_ref) * ref_ch ..][0 .. num_ref * ref_ch],
            ref_sep[b][@as(usize, num_text) * ref_ch ..][0 .. num_ref * ref_ch],
        );
        @memcpy(
            xp[(cond2 + b * num_img) * in_ch ..][0 .. num_img * in_ch],
            x_sep[b][@as(usize, cond_len) * in_ch ..][0 .. num_img * in_ch],
        );

        @memcpy(pp[b * num_text * 3 ..][0 .. num_text * 3], pos1[0 .. num_text * 3]);
        @memcpy(pp[(sum_text + b * num_ref) * 3 ..][0 .. num_ref * 3], pos1[num_text * 3 ..][0 .. num_ref * 3]);
        @memcpy(pp[(cond2 + b * num_img) * 3 ..][0 .. num_img * 3], pos1[cond_len * 3 ..][0 .. num_img * 3]);

        @memcpy(ip[b * num_text ..][0..num_text], ind1[0..num_text]);
        @memcpy(ip[sum_text + b * num_ref ..][0..num_ref], ind1[num_text..][0..num_ref]);
        @memcpy(ip[cond2 + b * num_img ..][0..num_img], ind1[cond_len..][0..num_img]);

        @memset(sp[b * num_text ..][0..num_text], bi);
        @memset(sp[sum_text + b * num_ref ..][0..num_ref], bi);
        @memset(sp[cond2 + b * num_img ..][0..num_img], bi);
    }

    try model.forward(ctx, &ws, .{
        .x_buf = x_pack,
        .llm_buf = llm_pack,
        .ref_buf = ref_pack,
        .ind_buf = ind_pack,
        .pos_buf = pos_pack,
        .segment_ids_buf = seg_pack,
        .out_f32_buf = out_pack,
        .seq_len = seq2,
        .t_val = 0.7,
        .has_refs = true,
        .text_rows = @intCast(sum_text),
        .out_row_start = @intCast(cond2),
    });
    try gpu.finish(ctx);

    const img_elems: usize = @as(usize, num_img) * in_ch;
    const sep0_img = out_full.structs(f32)[cond_elems..][0..img_elems];
    const sep1_img = out_sep1.structs(f32)[cond_elems..][0..img_elems];
    const pack0_img = out_pack.structs(f32)[cond2 * in_ch ..][0..img_elems];
    const pack1_img = out_pack.structs(f32)[(cond2 + num_img) * in_ch ..][0..img_elems];

    try std.testing.expect(maxAbsDiff(pack0_img, sep0_img) < 2e-2);
    try std.testing.expect(maxAbsDiff(pack1_img, sep1_img) < 2e-2);
    try std.testing.expect(maxAbsDiff(sep0_img, sep1_img) > 1e-3);

    // 4. Verify Ideogram 4.6 flow-matching blend direction: t=0 is noise (strength=1.0), t->1 is x_init (strength->0+).
    const sched = scheduler.V4_6_TURBO_12.scheduleFor(1024, 1024);
    const intervals = try scheduler.makeStepIntervals(gpa, 12);
    defer gpa.free(intervals);
    const t_full = sched.eval(@as(f64, intervals[12])); // strength = 1.0 -> u = 1.0 -> t ≈ 0
    const t_low = sched.eval(@as(f64, intervals[1])); // strength -> 0+ -> u = 1/12 -> t ≈ 0.82
    const x_init_val: f32 = 10.0;
    const noise_val: f32 = -5.0;
    const z_full = t_full * x_init_val + (1.0 - t_full) * noise_val;
    const z_low = t_low * x_init_val + (1.0 - t_low) * noise_val;
    try std.testing.expect(@abs(z_full - noise_val) < 0.05);
    try std.testing.expect(z_low > 5.0 and z_low < x_init_val);
}
