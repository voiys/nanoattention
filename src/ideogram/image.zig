//! RGB image loading/saving (via ImageIO in `src/image.m`), PIL-matching separable
//! bicubic/Lanczos resampling, and pure-Zig `diffSnapback` matching `ideogram4/snapback.py`.
const std = @import("std");
const Allocator = std.mem.Allocator;

extern fn fm_load_image_rgba(path: [*:0]const u8, out_rgba: *?[*]u8, out_w: *u32, out_h: *u32) c_int;
extern fn fm_load_image_rgba_bytes(data: [*]const u8, len: usize, out_rgba: *?[*]u8, out_w: *u32, out_h: *u32) c_int;
extern fn fm_free_image(pixels: [*]u8) void;
extern fn fm_write_png_rgb(path: [*:0]const u8, rgb: [*]const u8, width: usize, height: usize) c_int;
extern fn fm_encode_png_rgb(rgb: [*]const u8, width: u32, height: u32, out_len: *usize) ?[*]u8;
extern fn fm_free_bytes(ptr: [*]u8) void;

pub const ImageRGB = struct {
    width: u32,
    height: u32,
    /// Packed row-major RGB u8 pixels (`width * height * 3`).
    pixels: []u8,

    pub fn deinit(self: *ImageRGB, gpa: Allocator) void {
        gpa.free(self.pixels);
        self.* = undefined;
    }
};

pub const MaskGray = struct {
    width: u32,
    height: u32,
    /// Row-major grayscale u8 mask (`width * height`).
    pixels: []const u8,
};

pub const SnapbackOptions = struct {
    change_thr: f32 = 15.0,
    blur: f32 = 8.0,
    feather: f32 = 60.0,
    shade_match: bool = true,
    change_reference: ?ImageRGB = null,
};

fn rgbaToRgb(gpa: Allocator, raw: [*]u8, w: u32, h: u32) !ImageRGB {
    if (w == 0 or h == 0) return error.ImageLoadFailed;
    const count = try std.math.mul(usize, w, h);
    const rgb_len = try std.math.mul(usize, count, 3);
    const pixels = try gpa.alloc(u8, rgb_len);
    for (0..count) |i| {
        pixels[i * 3 + 0] = raw[i * 4 + 0];
        pixels[i * 3 + 1] = raw[i * 4 + 1];
        pixels[i * 3 + 2] = raw[i * 4 + 2];
    }
    return .{ .width = w, .height = h, .pixels = pixels };
}

pub fn loadRgb(gpa: Allocator, path: []const u8) !ImageRGB {
    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);

    var raw_opt: ?[*]u8 = null;
    var w: u32 = 0;
    var h: u32 = 0;
    if (fm_load_image_rgba(z, &raw_opt, &w, &h) == 0) return error.ImageLoadFailed;
    const raw = raw_opt orelse return error.ImageLoadFailed;
    defer fm_free_image(raw);
    return rgbaToRgb(gpa, raw, w, h);
}

pub fn decodeMemory(gpa: Allocator, bytes: []const u8) !ImageRGB {
    if (bytes.len == 0) return error.ImageLoadFailed;

    var raw_opt: ?[*]u8 = null;
    var w: u32 = 0;
    var h: u32 = 0;
    if (fm_load_image_rgba_bytes(bytes.ptr, bytes.len, &raw_opt, &w, &h) == 0) return error.ImageLoadFailed;
    const raw = raw_opt orelse return error.ImageLoadFailed;
    defer fm_free_image(raw);
    return rgbaToRgb(gpa, raw, w, h);
}

pub fn savePng(gpa: Allocator, path: []const u8, img: ImageRGB) !void {
    if (img.width == 0 or img.height == 0) return error.InvalidImage;
    const expected = try std.math.mul(usize, try std.math.mul(usize, img.width, img.height), 3);
    if (img.pixels.len != expected) return error.InvalidImage;

    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);
    if (fm_write_png_rgb(z, img.pixels.ptr, img.width, img.height) == 0) return error.ImageWriteFailed;
}

pub fn encodePngMemory(gpa: Allocator, img: ImageRGB) ![]u8 {
    if (img.width == 0 or img.height == 0) return error.InvalidImage;
    const expected = try std.math.mul(usize, try std.math.mul(usize, img.width, img.height), 3);
    if (img.pixels.len != expected) return error.InvalidImage;

    var out_len: usize = 0;
    const raw = fm_encode_png_rgb(img.pixels.ptr, img.width, img.height, &out_len) orelse return error.ImageWriteFailed;
    defer fm_free_bytes(raw);
    if (out_len == 0) return error.ImageWriteFailed;
    return try gpa.dupe(u8, raw[0..out_len]);
}

const ResampleFilter = enum { bicubic, lanczos };

inline fn filterRadius(comptime f: ResampleFilter) f64 {
    return switch (f) {
        .bicubic => 2.0,
        .lanczos => 3.0,
    };
}

inline fn evalFilter(comptime f: ResampleFilter, x_in: f64) f64 {
    const x = @abs(x_in);
    return switch (f) {
        .bicubic => blk: {
            // Catmull-Rom (a = -0.5), matching PIL Image.Resampling.BICUBIC.
            if (x < 1.0) break :blk (1.5 * x - 2.5) * x * x + 1.0;
            if (x < 2.0) break :blk ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
            break :blk 0.0;
        },
        .lanczos => blk: {
            if (x == 0.0) break :blk 1.0;
            if (x >= 3.0) break :blk 0.0;
            const px = std.math.pi * x;
            const px3 = px / 3.0;
            break :blk (@sin(px) / px) * (@sin(px3) / px3);
        },
    };
}

const KernelTap = struct {
    xmin: usize,
    offset: usize,
    count: usize,
};

const AxisPlan = struct {
    taps: []KernelTap,
    weights: []f32,

    fn deinit(self: *AxisPlan, gpa: Allocator) void {
        gpa.free(self.taps);
        gpa.free(self.weights);
    }
};

fn buildAxisPlan(gpa: Allocator, comptime f: ResampleFilter, src_len: usize, dst_len: usize) !AxisPlan {
    const scale = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
    const filter_scale = @max(1.0, scale);
    const support = filterRadius(f) * filter_scale;

    const taps = try gpa.alloc(KernelTap, dst_len);
    errdefer gpa.free(taps);

    const ksize_max: usize = @intFromFloat(@ceil(support) * 2.0 + 2.0);
    const weights = try gpa.alloc(f32, dst_len * ksize_max);
    errdefer gpa.free(weights);

    var w_acc: std.ArrayList(f64) = .empty;
    defer w_acc.deinit(gpa);

    for (0..dst_len) |i| {
        const center = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
        const xmin_i = @max(@as(isize, 0), @as(isize, @intFromFloat(center - support + 0.5)));
        const xmax_i = @min(@as(isize, @intCast(src_len)), @as(isize, @intFromFloat(center + support + 0.5)));
        const xmin: usize = @intCast(xmin_i);
        const xmax: usize = @max(xmin + 1, @as(usize, @intCast(xmax_i)));
        const count = xmax - xmin;

        const base = i * ksize_max;
        w_acc.clearRetainingCapacity();
        var sum: f64 = 0.0;
        for (0..count) |j| {
            const sample_x = (@as(f64, @floatFromInt(xmin + j)) - center + 0.5) / filter_scale;
            const w = evalFilter(f, sample_x);
            try w_acc.append(gpa, w);
            sum += w;
        }
        const inv = if (sum != 0.0) 1.0 / sum else 1.0;
        for (0..count) |j| {
            weights[base + j] = @floatCast(w_acc.items[j] * inv);
        }
        taps[i] = .{ .xmin = xmin, .offset = base, .count = count };
    }
    return .{ .taps = taps, .weights = weights };
}

fn resizeSeparable(gpa: Allocator, comptime f: ResampleFilter, img: ImageRGB, dst_w: u32, dst_h: u32) !ImageRGB {
    if (img.width == 0 or img.height == 0 or dst_w == 0 or dst_h == 0) return error.InvalidImage;
    if (dst_w == img.width and dst_h == img.height) {
        return .{ .width = dst_w, .height = dst_h, .pixels = try gpa.dupe(u8, img.pixels) };
    }

    const sw: usize = img.width;
    const sh: usize = img.height;
    const dw: usize = dst_w;
    const dh: usize = dst_h;

    var x_plan = try buildAxisPlan(gpa, f, sw, dw);
    defer x_plan.deinit(gpa);
    var y_plan = try buildAxisPlan(gpa, f, sh, dh);
    defer y_plan.deinit(gpa);

    const tmp = try gpa.alloc(f32, dw * sh * 3);
    defer gpa.free(tmp);

    // Horizontal pass.
    for (0..sh) |y| {
        const src_row = img.pixels[y * sw * 3 ..][0 .. sw * 3];
        const tmp_row = tmp[y * dw * 3 ..][0 .. dw * 3];
        for (0..dw) |x| {
            const tap = x_plan.taps[x];
            const ws = x_plan.weights[tap.offset..][0..tap.count];
            var sr: f32 = 0.0;
            var sg: f32 = 0.0;
            var sb: f32 = 0.0;
            for (0..tap.count) |j| {
                const sx = (tap.xmin + j) * 3;
                const w = ws[j];
                sr += @as(f32, @floatFromInt(src_row[sx + 0])) * w;
                sg += @as(f32, @floatFromInt(src_row[sx + 1])) * w;
                sb += @as(f32, @floatFromInt(src_row[sx + 2])) * w;
            }
            tmp_row[x * 3 + 0] = sr;
            tmp_row[x * 3 + 1] = sg;
            tmp_row[x * 3 + 2] = sb;
        }
    }

    // Vertical pass.
    const out = try gpa.alloc(u8, dw * dh * 3);
    errdefer gpa.free(out);
    for (0..dh) |y| {
        const tap = y_plan.taps[y];
        const ws = y_plan.weights[tap.offset..][0..tap.count];
        const dst_row = out[y * dw * 3 ..][0 .. dw * 3];
        for (0..dw) |x| {
            var sr: f32 = 0.0;
            var sg: f32 = 0.0;
            var sb: f32 = 0.0;
            for (0..tap.count) |j| {
                const ty = (tap.xmin + j) * dw * 3 + x * 3;
                const w = ws[j];
                sr += tmp[ty + 0] * w;
                sg += tmp[ty + 1] * w;
                sb += tmp[ty + 2] * w;
            }
            dst_row[x * 3 + 0] = @intFromFloat(@round(std.math.clamp(sr, 0.0, 255.0)));
            dst_row[x * 3 + 1] = @intFromFloat(@round(std.math.clamp(sg, 0.0, 255.0)));
            dst_row[x * 3 + 2] = @intFromFloat(@round(std.math.clamp(sb, 0.0, 255.0)));
        }
    }

    return .{ .width = dst_w, .height = dst_h, .pixels = out };
}

pub fn resizeBicubic(gpa: Allocator, img: ImageRGB, dst_w: u32, dst_h: u32) !ImageRGB {
    return resizeSeparable(gpa, .bicubic, img, dst_w, dst_h);
}

pub fn resizeLanczos(gpa: Allocator, img: ImageRGB, dst_w: u32, dst_h: u32) !ImageRGB {
    return resizeSeparable(gpa, .lanczos, img, dst_w, dst_h);
}

/// Pure-Zig port of `diff_snapback` from `ideogram4/snapback.py`.
pub fn diffSnapback(
    gpa: Allocator,
    output: ImageRGB,
    reference: ImageRGB,
    mask_opt: ?MaskGray,
    opts: SnapbackOptions,
) !ImageRGB {
    if (output.width == 0 or output.height == 0) return error.InvalidImage;
    const w: usize = output.width;
    const h: usize = output.height;
    const count = try std.math.mul(usize, w, h);

    var ref_owned: ?ImageRGB = null;
    defer if (ref_owned) |*r| r.deinit(gpa);
    const ref_img: ImageRGB = if (reference.width == output.width and reference.height == output.height)
        reference
    else blk: {
        ref_owned = try resizeLanczos(gpa, reference, output.width, output.height);
        break :blk ref_owned.?;
    };

    var cref_owned: ?ImageRGB = null;
    defer if (cref_owned) |*r| r.deinit(gpa);
    const cref_img: ImageRGB = if (opts.change_reference) |cr| blk: {
        if (cr.width == output.width and cr.height == output.height) break :blk cr;
        cref_owned = try resizeLanczos(gpa, cr, output.width, output.height);
        break :blk cref_owned.?;
    } else ref_img;

    const diff = try gpa.alloc(f32, count);
    defer gpa.free(diff);
    for (0..count) |i| {
        const dr = @abs(@as(f32, @floatFromInt(output.pixels[i * 3 + 0])) - @as(f32, @floatFromInt(cref_img.pixels[i * 3 + 0])));
        const dg = @abs(@as(f32, @floatFromInt(output.pixels[i * 3 + 1])) - @as(f32, @floatFromInt(cref_img.pixels[i * 3 + 1])));
        const db = @abs(@as(f32, @floatFromInt(output.pixels[i * 3 + 2])) - @as(f32, @floatFromInt(cref_img.pixels[i * 3 + 2])));
        diff[i] = (dr + dg + db) * (1.0 / 3.0);
    }

    if (opts.blur > 0.0) {
        try gaussianBlurInPlace(gpa, diff, w, h, opts.blur);
    }

    const core = try gpa.alloc(bool, count);
    defer gpa.free(core);
    var any_core = false;
    for (0..count) |i| {
        const c = diff[i] >= opts.change_thr;
        core[i] = c;
        if (c) any_core = true;
    }

    if (mask_opt) |mask| {
        if (mask.width == 0 or mask.height == 0) return error.InvalidImage;
        for (0..h) |y| {
            const my = (y * mask.height) / h;
            for (0..w) |x| {
                const mx = (x * mask.width) / w;
                if (mask.pixels[my * mask.width + mx] > 127) {
                    core[y * w + x] = true;
                    any_core = true;
                }
            }
        }
    }

    const need_dist = opts.feather > 0.0 or (opts.shade_match and any_core);
    var dist: []f32 = &.{};
    defer if (dist.len != 0) gpa.free(dist);
    if (need_dist) {
        dist = try edt2d(gpa, core, w, h);
    }

    const alpha = try gpa.alloc(f32, count);
    defer gpa.free(alpha);
    if (opts.feather > 0.0) {
        const inv_f = 1.0 / opts.feather;
        for (0..count) |i| {
            const a0 = std.math.clamp(1.0 - dist[i] * inv_f, 0.0, 1.0);
            alpha[i] = a0 * a0 * (3.0 - 2.0 * a0);
        }
    } else {
        for (0..count) |i| alpha[i] = if (core[i]) 1.0 else 0.0;
    }

    // Working copy of `out` only allocated if shade matching adjusts it.
    var out_adj: ?[]f32 = null;
    defer if (out_adj) |p| gpa.free(p);

    if (opts.shade_match and any_core) {
        const rad: f32 = @floatFromInt(@max(@as(i64, @intFromFloat(@round(opts.feather))), 1));
        var ring_count: usize = 0;
        for (0..count) |i| {
            if (!core[i] and dist[i] <= rad) ring_count += 1;
        }
        if (ring_count > 50) {
            const out_lab = try gpa.alloc([3]f32, count);
            defer gpa.free(out_lab);

            var mean_lo: [3]f64 = .{ 0.0, 0.0, 0.0 };
            var mean_lr: [3]f64 = .{ 0.0, 0.0, 0.0 };
            for (0..count) |i| {
                const lo = rgbU8ToLab(output.pixels[i * 3 + 0], output.pixels[i * 3 + 1], output.pixels[i * 3 + 2]);
                out_lab[i] = lo;
                if (!core[i] and dist[i] <= rad) {
                    const lr = rgbU8ToLab(ref_img.pixels[i * 3 + 0], ref_img.pixels[i * 3 + 1], ref_img.pixels[i * 3 + 2]);
                    mean_lo[0] += lo[0];
                    mean_lo[1] += lo[1];
                    mean_lo[2] += lo[2];
                    mean_lr[0] += lr[0];
                    mean_lr[1] += lr[1];
                    mean_lr[2] += lr[2];
                }
            }
            const inv_n = 1.0 / @as(f64, @floatFromInt(ring_count));
            const shift: [3]f32 = .{
                @floatCast((mean_lr[0] - mean_lo[0]) * inv_n),
                @floatCast((mean_lr[1] - mean_lo[1]) * inv_n),
                @floatCast((mean_lr[2] - mean_lo[2]) * inv_n),
            };

            const adj = try gpa.alloc(f32, count * 3);
            for (0..count) |i| {
                const rgb = labToRgbF32(out_lab[i][0] + shift[0], out_lab[i][1] + shift[1], out_lab[i][2] + shift[2]);
                adj[i * 3 + 0] = rgb[0];
                adj[i * 3 + 1] = rgb[1];
                adj[i * 3 + 2] = rgb[2];
            }
            out_adj = adj;
        }
    }

    const res = try gpa.alloc(u8, count * 3);
    for (0..count) |i| {
        const a = alpha[i];
        const ia = 1.0 - a;
        inline for (0..3) |c| {
            const rv: f32 = @floatFromInt(ref_img.pixels[i * 3 + c]);
            const ov: f32 = if (out_adj) |adj| adj[i * 3 + c] else @floatFromInt(output.pixels[i * 3 + c]);
            res[i * 3 + c] = @intFromFloat(std.math.clamp(rv * ia + ov * a, 0.0, 255.0));
        }
    }
    return .{ .width = output.width, .height = output.height, .pixels = res };
}

fn reflect101(idx_in: isize, n: usize) usize {
    if (n == 1) return 0;
    const max_i: isize = @intCast(n - 1);
    var idx = idx_in;
    while (idx < 0 or idx > max_i) {
        if (idx < 0) {
            idx = -idx;
        } else {
            idx = 2 * max_i - idx;
        }
    }
    return @intCast(idx);
}

fn gaussianBlurInPlace(gpa: Allocator, img: []f32, w: usize, h: usize, sigma: f32) !void {
    const s: f64 = sigma;
    const radius: usize = @max(1, @as(usize, @intFromFloat(@ceil(3.0 * s))));
    const ksize = radius * 2 + 1;
    const kernel = try gpa.alloc(f32, ksize);
    defer gpa.free(kernel);

    var sum: f64 = 0.0;
    const inv_2s2 = -0.5 / (s * s);
    for (0..ksize) |i| {
        const x: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(radius)));
        const v = @exp(x * x * inv_2s2);
        kernel[i] = @floatCast(v);
        sum += v;
    }
    const inv_sum: f32 = @floatCast(1.0 / sum);
    for (kernel) |*v| v.* *= inv_sum;

    const tmp = try gpa.alloc(f32, w * h);
    defer gpa.free(tmp);

    // Horizontal pass.
    for (0..h) |y| {
        const row_off = y * w;
        for (0..w) |x| {
            var acc: f32 = 0.0;
            for (0..ksize) |k| {
                const sx = reflect101(@as(isize, @intCast(x)) + @as(isize, @intCast(k)) - @as(isize, @intCast(radius)), w);
                acc += img[row_off + sx] * kernel[k];
            }
            tmp[row_off + x] = acc;
        }
    }

    // Vertical pass.
    for (0..h) |y| {
        for (0..w) |x| {
            var acc: f32 = 0.0;
            for (0..ksize) |k| {
                const sy = reflect101(@as(isize, @intCast(y)) + @as(isize, @intCast(k)) - @as(isize, @intCast(radius)), h);
                acc += tmp[sy * w + x] * kernel[k];
            }
            img[y * w + x] = acc;
        }
    }
}

const edt_inf: f64 = 1e20;

/// Exact O(n) Felzenszwalb-Huttenlocher 1D squared Euclidean distance transform.
fn edt1d(f: []const f64, out: []f64, v: []usize, z: []f64) void {
    const n = f.len;
    var k: usize = 0;
    var started = false;
    for (0..n) |q| {
        if (f[q] >= edt_inf) continue;
        const fq = f[q];
        const qf: f64 = @floatFromInt(q);
        if (!started) {
            v[0] = q;
            z[0] = -std.math.inf(f64);
            z[1] = std.math.inf(f64);
            k = 0;
            started = true;
            continue;
        }
        var s: f64 = 0.0;
        while (true) {
            const r = v[k];
            const rf: f64 = @floatFromInt(r);
            s = ((fq + qf * qf) - (f[r] + rf * rf)) / (2.0 * (qf - rf));
            if (s <= z[k]) {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = std.math.inf(f64);
    }

    if (!started) {
        @memset(out, edt_inf);
        return;
    }

    var j: usize = 0;
    for (0..n) |q| {
        const qf: f64 = @floatFromInt(q);
        while (z[j + 1] < qf) j += 1;
        const d = qf - @as(f64, @floatFromInt(v[j]));
        out[q] = d * d + f[v[j]];
    }
}

/// Exact O(W*H) 2D Euclidean distance transform to the nearest `core[i] == true` pixel.
fn edt2d(gpa: Allocator, core: []const bool, w: usize, h: usize) ![]f32 {
    const count = try std.math.mul(usize, w, h);
    const max_dim = @max(w, h);

    const grid = try gpa.alloc(f64, count);
    defer gpa.free(grid);
    const f_buf = try gpa.alloc(f64, max_dim);
    defer gpa.free(f_buf);
    const d_buf = try gpa.alloc(f64, max_dim);
    defer gpa.free(d_buf);
    const v_buf = try gpa.alloc(usize, max_dim);
    defer gpa.free(v_buf);
    const z_buf = try gpa.alloc(f64, max_dim + 1);
    defer gpa.free(z_buf);

    for (0..count) |i| grid[i] = if (core[i]) 0.0 else edt_inf;

    // Columns.
    for (0..w) |x| {
        for (0..h) |y| f_buf[y] = grid[y * w + x];
        edt1d(f_buf[0..h], d_buf[0..h], v_buf, z_buf);
        for (0..h) |y| grid[y * w + x] = d_buf[y];
    }

    // Rows -> sqrt into f32 output.
    const out = try gpa.alloc(f32, count);
    for (0..h) |y| {
        const row = y * w;
        edt1d(grid[row..][0..w], d_buf[0..w], v_buf, z_buf);
        for (0..w) |x| out[row + x] = @floatCast(@sqrt(d_buf[x]));
    }
    return out;
}

inline fn srgbToLinear(c: f32) f32 {
    return if (c <= 0.04045) c * (1.0 / 12.92) else std.math.pow(f32, (c + 0.055) / 1.055, 2.4);
}

inline fn linearToSrgb(c_in: f32) f32 {
    const c = std.math.clamp(c_in, 0.0, 1.0);
    return if (c <= 0.0031308) 12.92 * c else 1.055 * std.math.pow(f32, c, 1.0 / 2.4) - 0.055;
}

inline fn labF(t: f32) f32 {
    return if (t > 0.008856) std.math.cbrt(t) else 7.787 * t + (16.0 / 116.0);
}

inline fn labFInv(t: f32) f32 {
    return if (t > 0.20689655) t * t * t else (t - (16.0 / 116.0)) * (1.0 / 7.787);
}

/// Exact OpenCV float32 `COLOR_RGB2LAB` (D65 white point).
fn rgbU8ToLab(ru: u8, gu: u8, bu: u8) [3]f32 {
    const r = srgbToLinear(@as(f32, @floatFromInt(ru)) * (1.0 / 255.0));
    const g = srgbToLinear(@as(f32, @floatFromInt(gu)) * (1.0 / 255.0));
    const b = srgbToLinear(@as(f32, @floatFromInt(bu)) * (1.0 / 255.0));

    const x = (0.412453 * r + 0.357580 * g + 0.180423 * b) * (1.0 / 0.950456);
    const y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    const z = (0.019334 * r + 0.119193 * g + 0.950227 * b) * (1.0 / 1.088754);

    const fx = labF(x);
    const fy = labF(y);
    const fz = labF(z);
    return .{
        116.0 * fy - 16.0,
        500.0 * (fx - fy),
        200.0 * (fy - fz),
    };
}

/// Exact OpenCV float32 `COLOR_LAB2RGB` matching `snapback.py`'s `(rgb.clip(0, 1) * 255).round().astype(uint8)`.
fn labToRgbF32(l: f32, a: f32, b: f32) [3]f32 {
    const fy = (l + 16.0) * (1.0 / 116.0);
    const fx = fy + a * (1.0 / 500.0);
    const fz = fy - b * (1.0 / 200.0);

    const x = labFInv(fx) * 0.950456;
    const y = labFInv(fy);
    const z = labFInv(fz) * 1.088754;

    const r = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    const g = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    const bv = 0.055648 * x - 0.204043 * y + 1.057311 * z;

    return .{
        @round(linearToSrgb(r) * 255.0),
        @round(linearToSrgb(g) * 255.0),
        @round(linearToSrgb(bv) * 255.0),
    };
}
