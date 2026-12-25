//! Ideogram 4.6 Metal 3 / Metal 4 hybrid GPU bridge over shared `src/metal.m`.
const std = @import("std");
const metal = @import("weights").metal;

const m3_source = @embedFile("kernels_m3.metal");
const m4_source = @embedFile("kernels_m4.metal");

extern fn fm_open_fast([*:0]const u8) ?*anyopaque;
extern fn fm_open_fast_hybrid([*:0]const u8, [*:0]const u8) ?*anyopaque;
extern fn fm_dispatch(*anyopaque, [*:0]const u8, [*]const *anyopaque, usize, *const anyopaque, usize, usize, usize) c_int;
extern fn fm_d2_dispatch(*anyopaque, [*:0]const u8, [*]const *anyopaque, usize, *const anyopaque, usize, usize, usize, c_int) c_int;
extern fn fm_is_metal4(*anyopaque) c_int;
extern fn fm_mpp_mode(*anyopaque) c_int;
extern fn fm_is_apple10(*anyopaque) c_int;
extern fn fm_blit_copy(*anyopaque, *anyopaque, usize, *anyopaque, usize, usize) c_int;
extern fn fm_error() [*:0]const u8;

/// Shared 128-byte kernel parameter ABI mirrored by `kernels_m3.metal` and `kernels_m4.metal`.
pub const IdParams = extern struct {
    a_off: u64 = 0,
    b_off: u64 = 0,
    c_off: u64 = 0,
    d_off: u64 = 0,
    m: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    heads: u32 = 0,
    kv_heads: u32 = 0,
    dim: u32 = 0,
    seq_len: u32 = 0,
    flags: u32 = 0,
    extra0: u32 = 0,
    extra1: u32 = 0,
    extra2: u32 = 0,
    extra3: u32 = 0,
    extra4: u32 = 0,
    extra5: u32 = 0,
    extra6: u32 = 0,
    extra7: u32 = 0,
    eps: f32 = 1e-6,
    theta: f32 = 5_000_000.0,
    scale: f32 = 1.0,
    alpha: f32 = 0.0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
    pad3: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(IdParams) == 128);
}

// GEMM `flags` bitmask.
pub const gemm_has_bias: u32 = 1;
pub const gemm_add_dst: u32 = 2;
pub const gemm_out_bf16: u32 = 4;
pub const gemm_x_bf16: u32 = 8;
pub const gemm_w_f32: u32 = 16;
pub const gemm_bias_bf16: u32 = 32;
pub const gemm_swiglu_dst: u32 = 64;
pub const gemm_has_scale: u32 = 128;

const fm_d2_no_barrier: c_int = 4;

// Attention `flags` bitmask.
pub const attn_causal: u32 = 1;
pub const attn_use_segment_ids: u32 = 2;
pub const attn_use_mask: u32 = 4;
pub const attn_qkv_bf16: u32 = 8;
pub const attn_out_bf16: u32 = 16;

pub fn lastError() []const u8 {
    return std.mem.span(fm_error());
}

fn failure() error{MetalFailure} {
    std.debug.print("Metal: {s}\n", .{lastError()});
    return error.MetalFailure;
}

/// Opens a Metal context with hybrid M3/M4 shader compilation.
pub fn open() !metal.Context {
    const handle = fm_open_fast_hybrid(m3_source, m4_source);
    return .{ .handle = handle orelse return failure() };
}

/// Opens a Metal context compiling only the Metal 3 kernels (useful for M4 vs M3 comparisons).
pub fn openM3Only() !metal.Context {
    const handle = fm_open_fast(m3_source);
    return .{ .handle = handle orelse return failure() };
}

pub fn dispatch(
    ctx: metal.Context,
    kernel: [:0]const u8,
    buffers: []const metal.Buffer,
    p: *const IdParams,
    threads: usize,
    group: usize,
) !void {
    if (buffers.len > 8 or threads == 0 or group == 0 or threads % group != 0) {
        return error.InvalidDispatch;
    }
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(IdParams), threads, group) == 0) {
        return failure();
    }
}

pub fn dispatchGroups(
    ctx: metal.Context,
    kernel: [:0]const u8,
    buffers: []const metal.Buffer,
    p: *const IdParams,
    num_groups: usize,
    group_size: usize,
) !void {
    const threads = std.math.mul(usize, num_groups, group_size) catch return error.InvalidDispatch;
    return dispatch(ctx, kernel, buffers, p, threads, group_size);
}

/// Dispatches without an inter-dispatch barrier on Metal 4 (falls back to normal dispatch on Metal 3).
/// Caller MUST guarantee no RAW/WAW/WAR hazard with the immediately preceding dispatch.
pub fn dispatchNoBarrier(
    ctx: metal.Context,
    kernel: [:0]const u8,
    buffers: []const metal.Buffer,
    p: *const IdParams,
    threads: usize,
    group: usize,
) !void {
    if (buffers.len > 8 or threads == 0 or group == 0 or threads % group != 0) {
        return error.InvalidDispatch;
    }
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    const rc = if (isMetal4(ctx))
        fm_d2_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(IdParams), threads, group, fm_d2_no_barrier)
    else
        fm_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(IdParams), threads, group);
    if (rc == 0) return failure();
}

pub fn dispatchGroupsNoBarrier(
    ctx: metal.Context,
    kernel: [:0]const u8,
    buffers: []const metal.Buffer,
    p: *const IdParams,
    num_groups: usize,
    group_size: usize,
) !void {
    const threads = std.math.mul(usize, num_groups, group_size) catch return error.InvalidDispatch;
    return dispatchNoBarrier(ctx, kernel, buffers, p, threads, group_size);
}

pub fn isMetal4(ctx: metal.Context) bool {
    return fm_is_metal4(ctx.handle) != 0;
}

pub fn mppMode(ctx: metal.Context) i32 {
    return @intCast(fm_mpp_mode(ctx.handle));
}

pub fn isApple10(ctx: metal.Context) bool {
    return fm_is_apple10(ctx.handle) != 0;
}

pub fn useM4(ctx: metal.Context) bool {
    return isMetal4(ctx) and mppMode(ctx) > 0;
}

pub fn blitCopy(
    ctx: metal.Context,
    src: metal.Buffer,
    src_off: usize,
    dst: metal.Buffer,
    dst_off: usize,
    size: usize,
) !void {
    if (fm_blit_copy(ctx.handle, src.handle, src_off, dst.handle, dst_off, size) == 0) {
        return failure();
    }
}

pub fn finish(ctx: metal.Context) !void {
    return ctx.finish();
}

/// Round-to-nearest-even f32 -> bf16 conversion matching PyTorch `torch.bfloat16`.
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000 and (bits & 0x007F_FFFF) != 0) {
        // Quiet NaN: preserve upper payload bits and set quiet bit.
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((bits +% rounding_bias) >> 16);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

/// Exact OCP/IEEE `float8_e4m3fn` -> f32 conversion (bias 7, 0x7F/0xFF = NaN, max finite 448.0).
pub inline fn e4m3ToF32(b: u8) f32 {
    const sign: u32 = @as(u32, b >> 7) << 31;
    const exp: u32 = (b >> 3) & 0x0F;
    const mant: u32 = b & 0x07;
    if (exp == 0x0F and mant == 0x07) {
        return @bitCast(sign | 0x7FC0_0000);
    }
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const mag = @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        return if (sign != 0) -mag else mag;
    }
    return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
}
