//! Ideogram 4.6 DiT (34-layer MMDiT/single-stream transformer) over Metal 3/4 hybrid kernels.
//! Exports shared `dispatchLinear` and `dispatchAttention` helpers reused by `text_encoder.zig` and `vae.zig`.
const std = @import("std");
const config = @import("config.zig");
const gpu = @import("gpu.zig");
const weights = @import("weights.zig");

pub const metal = weights.metal;
pub const st = weights.st;

pub fn checkDtype(dtype: st.DType) !bool {
    return switch (dtype) {
        .bf16 => true,
        .f32 => false,
        else => error.UnsupportedDtype,
    };
}

pub fn elemBytes(is_bf16: bool) usize {
    return if (is_bf16) 2 else 4;
}

pub fn grid1d(total: usize, group: usize) !usize {
    if (group == 0) return error.InvalidDispatch;
    if (total == 0) return 0;
    const bumped = std.math.add(usize, total, group - 1) catch return error.InvalidDispatch;
    return (bumped / group) * group;
}

pub fn splitU64(v: u64) struct { lo: u32, hi: u32 } {
    return .{
        .lo = @truncate(v),
        .hi = @truncate(v >> 32),
    };
}

pub fn checkedMulBytes(dims: []const usize) !usize {
    var acc: usize = 1;
    for (dims) |d| {
        acc = std.math.mul(usize, acc, d) catch return error.ShapeOverflow;
    }
    return acc;
}

pub fn checkedEndOffset(off: usize, bytes: usize, buf_len: usize) !void {
    const end = std.math.add(usize, off, bytes) catch return error.BufferTooSmall;
    if (end > buf_len) return error.BufferTooSmall;
}

pub const LinearArgs = struct {
    x_buf: metal.Buffer,
    x_off: usize = 0,
    x_bf16: bool,
    x_stride: u32 = 0,
    w: weights.LinearWeight,
    m: u32,
    n: u32,
    k: u32,
    dst_buf: metal.Buffer,
    dst_off: usize = 0,
    dst_bf16: bool,
    dst_stride: u32 = 0,
    add_dst: bool = false,
    swiglu_dst: bool = false,
    no_barrier: bool = false,
    dummy_buf: metal.Buffer,
};

fn dispatchLin(
    ctx: metal.Context,
    kname: [:0]const u8,
    bufs: []const metal.Buffer,
    p: *const gpu.IdParams,
    groups: usize,
    group_size: usize,
    no_barrier: bool,
) !void {
    if (no_barrier) return gpu.dispatchGroupsNoBarrier(ctx, kname, bufs, p, groups, group_size);
    return gpu.dispatchGroups(ctx, kname, bufs, p, groups, group_size);
}

/// Dispatches dense BF16/F32 or per-row scaled FP8 (`e4m3fn`) GEMM: `dst = x @ w^T (+ bias) (+ dst)`.
/// Selects zero-TG Metal 4 NAX fast kernels when aligned, `id_gemv_*_m1` for M=1, and M3/staged fallback otherwise.
pub fn dispatchLinear(ctx: metal.Context, args: LinearArgs) !void {
    if (args.m == 0 or args.n == 0 or args.k == 0) return;

    var flags: u32 = 0;
    if (args.x_bf16) flags |= gpu.gemm_x_bf16;
    if (args.dst_bf16) flags |= gpu.gemm_out_bf16;
    if (args.add_dst) flags |= gpu.gemm_add_dst;
    if (args.swiglu_dst) flags |= gpu.gemm_swiglu_dst;

    const bias_buf = if (args.w.bias) |b| b.buffer else args.dummy_buf;
    const bias_off: u64 = if (args.w.bias) |b| blk: {
        const b_bf16 = try checkDtype(b.dtype);
        flags |= gpu.gemm_has_bias;
        if (b_bf16) flags |= gpu.gemm_bias_bf16;
        break :blk @intCast(b.offset);
    } else 0;

    const use_m4_hw = gpu.useM4(ctx);
    const eff_x_stride: u32 = if (args.x_stride != 0) args.x_stride else args.k;

    if (args.w.isFp8()) {
        const scale = args.w.scale orelse return error.MissingWeightScale;
        if (scale.dtype != .f32) return error.WeightDTypeMismatch;
        const bias_pair = splitU64(bias_off);
        const p: gpu.IdParams = .{
            .a_off = @intCast(args.x_off),
            .b_off = @intCast(args.w.w.offset),
            .c_off = @intCast(scale.offset),
            .d_off = @intCast(args.dst_off),
            .m = args.m,
            .n = args.n,
            .k = args.k,
            .flags = flags,
            .extra0 = args.x_stride,
            .extra1 = 0, // packed [N, K]
            .extra2 = args.dst_stride,
            .extra3 = bias_pair.lo,
            .extra4 = bias_pair.hi,
        };
        const bufs = [_]metal.Buffer{ args.x_buf, args.w.w.buffer, scale.buffer, bias_buf, args.dst_buf };
        if (args.m == 1) {
            const groups: usize = (@as(usize, args.n) + 3) / 4;
            return dispatchLin(ctx, "id_gemv_fp8_m1", &bufs, &p, groups, 128, args.no_barrier);
        }
        if (use_m4_hw and args.m >= 2 and args.k >= 64) {
            const direct_x = args.x_bf16 and (args.k & 63) == 0 and (eff_x_stride & 15) == 0 and (args.x_off & 3) == 0;
            if (direct_x) {
                const bm: usize = if (args.m >= 64) 64 else 32;
                const n_tiles: usize = (@as(usize, args.n) + 63) / 64;
                const m_tiles: usize = (@as(usize, args.m) + bm - 1) / bm;
                const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
                const kname: [:0]const u8 = if (bm == 64) "id_m4_gemm_fp8_fast_64x64" else "id_m4_gemm_fp8_fast_32x64";
                return dispatchLin(ctx, kname, &bufs, &p, groups, 128, args.no_barrier);
            }
            const bm: usize = if (args.m >= 48) 64 else 32;
            const n_tiles: usize = (@as(usize, args.n) + 63) / 64;
            const m_tiles: usize = (@as(usize, args.m) + bm - 1) / bm;
            const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
            const kname: [:0]const u8 = if (bm == 64) "id_m4_gemm_fp8_64x64" else "id_m4_gemm_fp8_32x64";
            return dispatchLin(ctx, kname, &bufs, &p, groups, 128, args.no_barrier);
        }
        const n_tiles: usize = (@as(usize, args.n) + 31) / 32;
        const m_tiles: usize = (@as(usize, args.m) + 31) / 32;
        const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
        return dispatchLin(ctx, "id_gemm_fp8_m3", &bufs, &p, groups, 128, args.no_barrier);
    }

    const w_bf16 = try checkDtype(args.w.w.dtype);
    if (!w_bf16) flags |= gpu.gemm_w_f32;
    const scale_buf = if (args.w.scale) |sc| blk: {
        if (sc.dtype != .f32) return error.WeightDTypeMismatch;
        flags |= gpu.gemm_has_scale;
        break :blk sc.buffer;
    } else args.dummy_buf;
    const scale_pair = splitU64(if (args.w.scale) |sc| @intCast(sc.offset) else 0);

    const p: gpu.IdParams = .{
        .a_off = @intCast(args.x_off),
        .b_off = @intCast(args.w.w.offset),
        .c_off = bias_off,
        .d_off = @intCast(args.dst_off),
        .m = args.m,
        .n = args.n,
        .k = args.k,
        .flags = flags,
        .extra0 = args.x_stride,
        .extra1 = 0, // packed [N, K]
        .extra2 = args.dst_stride,
        .extra3 = scale_pair.lo,
        .extra4 = scale_pair.hi,
    };
    const bufs4 = [_]metal.Buffer{ args.x_buf, args.w.w.buffer, bias_buf, args.dst_buf };
    const bufs5 = [_]metal.Buffer{ args.x_buf, args.w.w.buffer, bias_buf, args.dst_buf, scale_buf };
    if (args.m == 1) {
        const groups: usize = (@as(usize, args.n) + 3) / 4;
        return dispatchLin(ctx, "id_gemv_bf16_m1", &bufs5, &p, groups, 128, args.no_barrier);
    }
    // Keep pure F32 weights on the M3 kernel so FP32 tests avoid M4 bfloat16 rounding.
    if (use_m4_hw and w_bf16 and args.m >= 2 and args.k >= 32) {
        const direct_ok = args.x_bf16 and (args.k & 31) == 0 and (eff_x_stride & 15) == 0 and (args.k & 15) == 0 and
            ((args.x_off | args.w.w.offset) & 3) == 0;
        if (direct_ok) {
            if (args.m >= 256 and args.n >= 256) {
                const n_tiles: usize = (@as(usize, args.n) + 127) / 128;
                const m_tiles: usize = (@as(usize, args.m) + 127) / 128;
                const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
                return dispatchLin(ctx, "id_m4_gemm_bf16_fast_128x128", &bufs5, &p, groups, 256, args.no_barrier);
            }
            if (args.m >= 128 and args.n >= 128) {
                const n_tiles: usize = (@as(usize, args.n) + 127) / 128;
                const m_tiles: usize = (@as(usize, args.m) + 63) / 64;
                const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
                return dispatchLin(ctx, "id_m4_gemm_bf16_fast_64x128", &bufs5, &p, groups, 128, args.no_barrier);
            }
            const bm: usize = if (args.m >= 64) 64 else 32;
            const n_tiles: usize = (@as(usize, args.n) + 63) / 64;
            const m_tiles: usize = (@as(usize, args.m) + bm - 1) / bm;
            const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
            const kname: [:0]const u8 = if (bm == 64) "id_m4_gemm_bf16_fast_64x64" else "id_m4_gemm_bf16_fast_32x64";
            return dispatchLin(ctx, kname, &bufs5, &p, groups, 128, args.no_barrier);
        }
        if (args.w.scale != null) return error.UnsupportedScaledBf16Fallback;
        const bm: usize = if (args.m >= 48) 64 else 32;
        const n_tiles: usize = (@as(usize, args.n) + 63) / 64;
        const m_tiles: usize = (@as(usize, args.m) + bm - 1) / bm;
        const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
        const kname: [:0]const u8 = if (bm == 64) "id_m4_gemm_bf16_64x64" else "id_m4_gemm_bf16_32x64";
        return dispatchLin(ctx, kname, &bufs4, &p, groups, 128, args.no_barrier);
    }
    if (args.w.scale != null) return error.UnsupportedScaledBf16Fallback;
    const n_tiles: usize = (@as(usize, args.n) + 31) / 32;
    const m_tiles: usize = (@as(usize, args.m) + 31) / 32;
    const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
    return dispatchLin(ctx, "id_gemm_bf16_m3", &bufs4, &p, groups, 128, args.no_barrier);
}

pub const AttentionArgs = struct {
    q_buf: metal.Buffer,
    q_off: usize = 0,
    k_buf: metal.Buffer,
    k_off: usize = 0,
    v_buf: metal.Buffer,
    v_off: usize = 0,
    mask_buf: ?metal.Buffer = null,
    mask_off: usize = 0,
    out_buf: metal.Buffer,
    out_off: usize = 0,
    m: u32,
    n: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    scale: f32,
    q_row_stride: u32 = 0,
    k_row_stride: u32 = 0,
    v_row_stride: u32 = 0,
    out_row_stride: u32 = 0,
    causal: bool = false,
    use_segment_ids: bool = false,
    use_mask: bool = false,
    qkv_bf16: bool,
    out_bf16: bool,
    dummy_buf: metal.Buffer,
};

/// Dispatches FlashAttention (`[seq, heads, dim]` row-major).
/// Uses M4 NAX kernels for `dim == 256` / `128` on BF16 inputs and falls back to `id_flash_attn_m3` otherwise.
pub fn dispatchAttention(ctx: metal.Context, args: AttentionArgs) !void {
    if (args.m == 0 or args.heads == 0 or args.kv_heads == 0 or args.dim == 0) return;
    if (args.dim > 512) return error.UnsupportedHeadDim;

    var flags: u32 = 0;
    if (args.causal) flags |= gpu.attn_causal;
    if (args.use_segment_ids) flags |= gpu.attn_use_segment_ids;
    if (args.use_mask) flags |= gpu.attn_use_mask;
    if (args.qkv_bf16) flags |= gpu.attn_qkv_bf16;
    if (args.out_bf16) flags |= gpu.attn_out_bf16;

    const mask_buf = args.mask_buf orelse args.dummy_buf;
    const mask_pair = splitU64(@intCast(if (args.mask_buf != null) args.mask_off else 0));

    const p: gpu.IdParams = .{
        .a_off = @intCast(args.q_off),
        .b_off = @intCast(args.k_off),
        .c_off = @intCast(args.v_off),
        .d_off = @intCast(args.out_off),
        .m = args.m,
        .n = args.n,
        .heads = args.heads,
        .kv_heads = args.kv_heads,
        .dim = args.dim,
        .flags = flags,
        .extra0 = args.q_row_stride,
        .extra1 = args.k_row_stride,
        .extra2 = args.v_row_stride,
        .extra3 = args.out_row_stride,
        .extra4 = mask_pair.lo,
        .extra5 = mask_pair.hi,
        .scale = args.scale,
    };
    const bufs = [_]metal.Buffer{ args.q_buf, args.k_buf, args.v_buf, mask_buf, args.out_buf };

    if (gpu.useM4(ctx) and args.qkv_bf16 and (args.dim == 256 or args.dim == 128 or args.dim == 512)) {
        const eff_qs = if (args.q_row_stride != 0) args.q_row_stride else args.heads * args.dim;
        const eff_ks = if (args.k_row_stride != 0) args.k_row_stride else args.kv_heads * args.dim;
        const eff_vs = if (args.v_row_stride != 0) args.v_row_stride else args.kv_heads * args.dim;
        const aligned = ((args.q_off | args.k_off | args.v_off) & 3) == 0 and
            ((eff_qs | eff_ks | eff_vs) & 15) == 0;
        if (aligned) {
            const bq: usize = if (args.dim == 512) 16 else 32;
            const q_tiles: usize = (@as(usize, args.m) + bq - 1) / bq;
            const groups = std.math.mul(usize, q_tiles, @as(usize, args.heads)) catch return error.InvalidDispatch;
            const kname: [:0]const u8 = if (args.dim == 512)
                "id_m4_flash_attn_fast_d512"
            else if (args.dim == 256)
                "id_m4_flash_attn_fast_d256"
            else
                "id_m4_flash_attn_fast_d128";
            return gpu.dispatchGroups(ctx, kname, &bufs, &p, groups, 128);
        }
        if (args.dim == 256 or args.dim == 128) {
            const q_tiles: usize = (@as(usize, args.m) + 31) / 32;
            const groups = std.math.mul(usize, q_tiles, @as(usize, args.heads)) catch return error.InvalidDispatch;
            const kname: [:0]const u8 = if (args.dim == 256) "id_m4_flash_attn_d256" else "id_m4_flash_attn_d128";
            return gpu.dispatchGroups(ctx, kname, &bufs, &p, groups, 128);
        }
    }

    const groups = std.math.mul(usize, @as(usize, args.m), @as(usize, args.heads)) catch return error.InvalidDispatch;
    return gpu.dispatchGroups(ctx, "id_flash_attn_m3", &bufs, &p, groups, 128);
}

pub const Profile = struct {
    pack_ms: f64 = 0,
    cond_ms: f64 = 0,
    qkv_ms: f64 = 0,
    attn_ms: f64 = 0,
    mlp_ms: f64 = 0,
    final_ms: f64 = 0,
    total_ms: f64 = 0,
};

pub const ForwardInputs = struct {
    x_buf: metal.Buffer,
    x_off: usize = 0,
    llm_buf: metal.Buffer,
    llm_off: usize = 0,
    ref_buf: ?metal.Buffer = null,
    ref_off: usize = 0,
    ind_buf: metal.Buffer,
    ind_off: usize = 0,
    pos_buf: metal.Buffer,
    pos_off: usize = 0,
    segment_ids_buf: ?metal.Buffer = null,
    segment_ids_off: usize = 0,
    out_f32_buf: metal.Buffer,
    out_f32_off: usize = 0,
    seq_len: u32,
    t_val: f32,
    has_refs: bool = false,
    inputs_bf16: bool = false,
    /// When true, copies `llm_buf` into a workspace buffer and masks rows where `ind != 3` before `llm_cond_norm`.
    mask_llm: bool = false,
    /// When > 0, `llm_cond_norm` + `llm_cond_proj` run only on rows `[0..text_rows)` (caller guarantees all `ind == 3` rows lie there).
    text_rows: u32 = 0,
    /// When true, reuses `ws.llm_proj` and `ws.ref_proj` populated by an earlier step with identical conditioning.
    reuse_cond: bool = false,
    /// When > 0, `FinalLayer` (`id_layernorm_scale` + `final_linear`) only computes rows `[out_row_start..seq_len)`.
    out_row_start: u32 = 0,
    /// Residual TeaCache threshold (`<= 0.0` disables TeaCache completely).
    teacache_thresh: f32 = 0.0,
    /// Caller sets `false` on first & last step; when `false`, always runs all layers and resets `tc_accum = 0`.
    teacache_allow_skip: bool = false,
    /// Caller sets `true` on step 0 of a new generation to invalidate previous cache state.
    teacache_reset: bool = false,
};

pub const LayerWeights = struct {
    qkv: weights.LinearWeight,
    norm_q: weights.TensorRef,
    norm_k: weights.TensorRef,
    o: weights.LinearWeight,
    w1: weights.LinearWeight,
    w2: weights.LinearWeight,
    w3: weights.LinearWeight,
    attention_norm1: weights.TensorRef,
    ffn_norm1: weights.TensorRef,
    attention_norm2: weights.TensorRef,
    ffn_norm2: weights.TensorRef,
    adaln_modulation: weights.LinearWeight,
};

pub const ForwardWorkspace = struct {
    ctx: metal.Context,
    max_seq_len: u32,
    act_bf16: bool,
    emb_dim: u32,
    intermediate_size: u32,
    adanln_dim: u32,
    t_hidden_dim: u32,
    t_cond_dim: u32,
    llm_features_dim: u32,
    h: metal.Buffer,
    x_norm: metal.Buffer,
    qkv: metal.Buffer,
    attn_out: metal.Buffer,
    proj_out: metal.Buffer,
    mlp_g: metal.Buffer,
    x_proj: metal.Buffer,
    ref_proj: metal.Buffer,
    llm_proj: metal.Buffer,
    t_sin_f32: metal.Buffer,
    t_sin_act: metal.Buffer,
    t_h: metal.Buffer,
    t_cond: metal.Buffer,
    adaln_in: metal.Buffer,
    mod_buf: metal.Buffer,
    mod_buf_next: metal.Buffer,
    final_scale: metal.Buffer,
    llm_norm: ?metal.Buffer = null,
    llm_norm_bytes: usize = 0,
    llm_masked: ?metal.Buffer = null,
    llm_masked_bytes: usize = 0,
    cond_valid: bool = false,
    cond_has_refs: bool = false,
    cond_seq_len: u32 = 0,
    cond_text_rows: u32 = 0,
    tc_prev_in: ?metal.Buffer = null,
    tc_h_in: ?metal.Buffer = null,
    tc_residual: ?metal.Buffer = null,
    tc_partials: ?metal.Buffer = null,
    tc_result: ?metal.Buffer = null,
    tc_buf_bytes: usize = 0,
    tc_valid: bool = false,
    tc_seq_len: u32 = 0,
    tc_accum: f32 = 0.0,
    tc_skipped_steps: u32 = 0,

    pub fn deinit(self: *ForwardWorkspace) void {
        gpu.finish(self.ctx) catch {};
        if (self.tc_result) |b| b.deinit();
        if (self.tc_partials) |b| b.deinit();
        if (self.tc_residual) |b| b.deinit();
        if (self.tc_h_in) |b| b.deinit();
        if (self.tc_prev_in) |b| b.deinit();
        if (self.llm_masked) |b| b.deinit();
        if (self.llm_norm) |b| b.deinit();
        self.final_scale.deinit();
        self.mod_buf_next.deinit();
        self.mod_buf.deinit();
        self.adaln_in.deinit();
        self.t_cond.deinit();
        self.t_h.deinit();
        self.t_sin_act.deinit();
        self.t_sin_f32.deinit();
        self.llm_proj.deinit();
        self.ref_proj.deinit();
        self.x_proj.deinit();
        self.mlp_g.deinit();
        self.proj_out.deinit();
        self.attn_out.deinit();
        self.qkv.deinit();
        self.x_norm.deinit();
        self.h.deinit();
        self.* = undefined;
    }

    fn ensureLlmNorm(self: *ForwardWorkspace, bytes: usize) !metal.Buffer {
        if (self.llm_norm) |b| {
            if (self.llm_norm_bytes >= bytes) return b;
            try gpu.finish(self.ctx);
            b.deinit();
            self.llm_norm = null;
            self.llm_norm_bytes = 0;
        }
        const buf = try self.ctx.allocBytes(bytes);
        errdefer buf.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.resident(buf);
        self.llm_norm = buf;
        self.llm_norm_bytes = bytes;
        return buf;
    }

    fn ensureLlmMasked(self: *ForwardWorkspace, bytes: usize) !metal.Buffer {
        if (self.llm_masked) |b| {
            if (self.llm_masked_bytes >= bytes) return b;
            try gpu.finish(self.ctx);
            b.deinit();
            self.llm_masked = null;
            self.llm_masked_bytes = 0;
        }
        const buf = try self.ctx.allocBytes(bytes);
        errdefer buf.deinit();
        if (!gpu.isMetal4(self.ctx)) try self.ctx.resident(buf);
        self.llm_masked = buf;
        self.llm_masked_bytes = bytes;
        return buf;
    }

    fn ensureTeaCache(self: *ForwardWorkspace, h_bytes: usize) !void {
        if (self.tc_prev_in != null and self.tc_h_in != null and self.tc_residual != null and
            self.tc_partials != null and self.tc_result != null and self.tc_buf_bytes >= h_bytes)
        {
            return;
        }
        try gpu.finish(self.ctx);
        if (self.tc_buf_bytes < h_bytes) {
            if (self.tc_prev_in) |b| b.deinit();
            if (self.tc_h_in) |b| b.deinit();
            if (self.tc_residual) |b| b.deinit();
            self.tc_prev_in = null;
            self.tc_h_in = null;
            self.tc_residual = null;
            self.tc_buf_bytes = 0;
            self.tc_valid = false;
            self.tc_accum = 0.0;
        }
        if (self.tc_prev_in == null) {
            const prev_in = try allocRes(self.ctx, h_bytes);
            errdefer prev_in.deinit();
            const h_in = try allocRes(self.ctx, h_bytes);
            errdefer h_in.deinit();
            const residual = try allocRes(self.ctx, h_bytes);
            errdefer residual.deinit();
            self.tc_prev_in = prev_in;
            self.tc_h_in = h_in;
            self.tc_residual = residual;
            self.tc_buf_bytes = h_bytes;
        }
        if (self.tc_partials == null) {
            self.tc_partials = try allocRes(self.ctx, 64 * 2 * 4);
        }
        if (self.tc_result == null) {
            self.tc_result = try allocRes(self.ctx, 4);
        }
    }
};

pub fn buildInvFreqBuf(
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    head_dim: u32,
    theta: f32,
) !metal.Buffer {
    const half_dim: usize = @as(usize, head_dim) / 2;
    const vals = try gpa.alloc(f32, half_dim);
    defer gpa.free(vals);
    const dim_f: f64 = @floatFromInt(head_dim);
    const theta_f: f64 = @floatCast(theta);
    for (vals, 0..) |*dst, j| {
        const exp_f: f64 = @as(f64, @floatFromInt(2 * j)) / dim_f;
        dst.* = @floatCast(1.0 / std.math.pow(f64, theta_f, exp_f));
    }
    const buf = try allocRes(ctx, half_dim * @sizeOf(f32));
    errdefer buf.deinit();
    try buf.upload(ctx, 0, std.mem.sliceAsBytes(vals));
    return buf;
}

pub const LoadOptions = struct {
    unpack_fp8: ?bool = null,
};

pub const Ideogram4_6Transformer = struct {
    allocator: std.mem.Allocator,
    ctx: metal.Context,
    cfg: config.Ideogram4_6Config,
    act_bf16: bool,
    emb_bf16: bool,
    unpacked_fp8: bool = false,
    t_hidden_dim: u32,
    t_cond_dim: u32,
    input_proj: weights.LinearWeight,
    ref_latent_proj: weights.LinearWeight,
    llm_cond_norm: weights.TensorRef,
    llm_cond_proj: weights.LinearWeight,
    t_mlp_in: weights.LinearWeight,
    t_mlp_out: weights.LinearWeight,
    adaln_proj: weights.LinearWeight,
    embed_image_indicator: weights.TensorRef,
    reference_latent_indicator: weights.TensorRef,
    layers: []LayerWeights,
    final_linear: weights.LinearWeight,
    final_adaln_modulation: weights.LinearWeight,
    inv_freq_buf: metal.Buffer,
    dummy: metal.Buffer,
    owned_tensors: std.ArrayList(weights.OwnedTensor) = .empty,
    owned_bufs: std.ArrayList(metal.Buffer) = .empty,

    pub fn load(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.Ideogram4_6Config,
        store: *const weights.Store,
    ) !Ideogram4_6Transformer {
        return loadWithOptions(gpa, ctx, cfg, store, .{});
    }

    pub fn loadWithOptions(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.Ideogram4_6Config,
        store: *const weights.Store,
        opts: LoadOptions,
    ) !Ideogram4_6Transformer {
        try cfg.validate();
        const h = cfg.emb_dim;
        const head_dim = cfg.headDim();
        if (head_dim > 256 or (head_dim & 1) != 0) return error.UnsupportedHeadDim;

        var owned_tensors: std.ArrayList(weights.OwnedTensor) = .empty;
        errdefer {
            gpu.finish(ctx) catch {};
            for (owned_tensors.items) |*t| t.deinit();
            owned_tensors.deinit(gpa);
        }

        const dummy = try ctx.allocBytes(16);
        errdefer dummy.deinit();
        try dummy.zero(ctx);
        if (!gpu.isMetal4(ctx)) {
            try ctx.resident(dummy);
            try store.resident(ctx);
        }
        const inv_freq_buf = try buildInvFreqBuf(gpa, ctx, head_dim, cfg.rope_theta);
        errdefer inv_freq_buf.deinit();

        const input_proj = try requireLinear(store, "input_proj", h, cfg.in_channels, false);
        const ref_latent_proj = try requireLinear(store, "ref_latent_proj", h, cfg.ref_in_channels, false);
        const llm_cond_norm = try requireNorm(store, "llm_cond_norm.weight", cfg.llm_features_dim);
        const llm_cond_proj = try requireLinear(store, "llm_cond_proj", h, cfg.llm_features_dim, false);

        const t_mlp_in = try requireLinearAnyOut(store, "t_embedding.mlp_in", cfg.emb_dim, false);
        const t_mlp_out = try requireLinearAnyOut(store, "t_embedding.mlp_out", t_mlp_in.outFeatures(), false);
        const adaln_proj = try requireLinear(store, "adaln_proj", cfg.adanln_dim, t_mlp_out.outFeatures(), false);

        const embed_image_indicator = try requireTensor2d(store, "embed_image_indicator.weight", 2, h);
        const reference_latent_indicator = try requireTensor2d(store, "reference_latent_indicator.weight", 2, h);
        const emb_bf16 = try checkDtype(embed_image_indicator.dtype);
        if (try checkDtype(reference_latent_indicator.dtype) != emb_bf16) return error.WeightDTypeMismatch;

        const act_bf16 = input_proj.w.dtype == .bf16 or input_proj.w.dtype == .f8_e4m3;
        if (input_proj.w.dtype == .f16) return error.UnsupportedDtype;

        const layers = try gpa.alloc(LayerWeights, cfg.num_layers);
        errdefer gpa.free(layers);
        // Reserve upfront so `OwnedTensor.ref().shape` slices into `shape_buf` never invalidate on append.
        // Up to 1 fused QKV + 5 unpacked FP8->BF16 weights per layer.
        try owned_tensors.ensureTotalCapacity(gpa, cfg.num_layers * 6);
        const unpack_fp8 = (opts.unpack_fp8 orelse shouldUnpackFp8(ctx)) and gpu.useM4(ctx) and act_bf16;
        var unpacked_fp8 = false;

        var key_buf: [256]u8 = undefined;
        var kq_buf: [256]u8 = undefined;
        var kk_buf: [256]u8 = undefined;
        var kv_buf: [256]u8 = undefined;

        for (0..cfg.num_layers) |i| {
            const qkv_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention.qkv", .{i}) catch return error.KeyTooLong;
            const qkv: weights.LinearWeight = if (try weights.resolveLinear(store, qkv_key)) |lw| blk: {
                try validateLinear(lw, 3 * h, h, false);
                break :blk lw;
            } else blk: {
                const to_q = std.fmt.bufPrint(&kq_buf, "layers.{d}.attention.to_q.weight", .{i}) catch return error.KeyTooLong;
                const to_k = std.fmt.bufPrint(&kk_buf, "layers.{d}.attention.to_k.weight", .{i}) catch return error.KeyTooLong;
                const to_v = std.fmt.bufPrint(&kv_buf, "layers.{d}.attention.to_v.weight", .{i}) catch return error.KeyTooLong;
                const fused_opt = try weights.fuseDiffusersQkv(gpa, ctx, store, to_q, to_k, to_v);
                var fused = fused_opt orelse {
                    std.debug.print("Missing checkpoint tensor: {s}.weight (or split to_q/to_k/to_v)\n", .{qkv_key});
                    return error.MissingWeight;
                };
                errdefer fused.deinit();
                const lw: weights.LinearWeight = .{ .w = fused.ref() };
                try validateLinear(lw, 3 * h, h, false);
                owned_tensors.appendAssumeCapacity(fused);
                break :blk .{ .w = owned_tensors.items[owned_tensors.items.len - 1].ref() };
            };

            const nq_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention.norm_q.weight", .{i}) catch return error.KeyTooLong;
            const norm_q = try requireNorm(store, nq_key, head_dim);
            const nk_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention.norm_k.weight", .{i}) catch return error.KeyTooLong;
            const norm_k = try requireNorm(store, nk_key, head_dim);
            if (try checkDtype(norm_q.dtype) != try checkDtype(norm_k.dtype)) return error.WeightDTypeMismatch;

            const o_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention.o", .{i}) catch return error.KeyTooLong;
            const o = if (try weights.resolveLinear(store, o_key)) |lw| blk: {
                try validateLinear(lw, h, h, false);
                break :blk lw;
            } else blk: {
                const to_out = std.fmt.bufPrint(&kq_buf, "layers.{d}.attention.to_out.0", .{i}) catch return error.KeyTooLong;
                break :blk try requireLinear(store, to_out, h, h, false);
            };

            const w1_key = std.fmt.bufPrint(&key_buf, "layers.{d}.feed_forward.w1", .{i}) catch return error.KeyTooLong;
            const w1 = try requireLinear(store, w1_key, cfg.intermediate_size, h, false);
            const w2_key = std.fmt.bufPrint(&key_buf, "layers.{d}.feed_forward.w2", .{i}) catch return error.KeyTooLong;
            const w2 = try requireLinear(store, w2_key, h, cfg.intermediate_size, false);
            const w3_key = std.fmt.bufPrint(&key_buf, "layers.{d}.feed_forward.w3", .{i}) catch return error.KeyTooLong;
            const w3 = try requireLinear(store, w3_key, cfg.intermediate_size, h, false);

            const an1_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention_norm1.weight", .{i}) catch return error.KeyTooLong;
            const attention_norm1 = try requireNorm(store, an1_key, h);
            const fn1_key = std.fmt.bufPrint(&key_buf, "layers.{d}.ffn_norm1.weight", .{i}) catch return error.KeyTooLong;
            const ffn_norm1 = try requireNorm(store, fn1_key, h);
            const an2_key = std.fmt.bufPrint(&key_buf, "layers.{d}.attention_norm2.weight", .{i}) catch return error.KeyTooLong;
            const attention_norm2 = try requireNorm(store, an2_key, h);
            const fn2_key = std.fmt.bufPrint(&key_buf, "layers.{d}.ffn_norm2.weight", .{i}) catch return error.KeyTooLong;
            const ffn_norm2 = try requireNorm(store, fn2_key, h);

            const adaln_key = std.fmt.bufPrint(&key_buf, "layers.{d}.adaln_modulation", .{i}) catch return error.KeyTooLong;
            const adaln_modulation = try requireLinear(store, adaln_key, 4 * h, cfg.adanln_dim, true);

            const before_unpack = owned_tensors.items.len;
            layers[i] = .{
                .qkv = if (unpack_fp8) try maybeUnpackFp8Linear(ctx, qkv, &owned_tensors) else qkv,
                .norm_q = norm_q,
                .norm_k = norm_k,
                .o = if (unpack_fp8) try maybeUnpackFp8Linear(ctx, o, &owned_tensors) else o,
                .w1 = if (unpack_fp8) try maybeUnpackFp8Linear(ctx, w1, &owned_tensors) else w1,
                .w2 = if (unpack_fp8) try maybeUnpackFp8Linear(ctx, w2, &owned_tensors) else w2,
                .w3 = if (unpack_fp8) try maybeUnpackFp8Linear(ctx, w3, &owned_tensors) else w3,
                .attention_norm1 = attention_norm1,
                .ffn_norm1 = ffn_norm1,
                .attention_norm2 = attention_norm2,
                .ffn_norm2 = ffn_norm2,
                .adaln_modulation = adaln_modulation,
            };
            if (owned_tensors.items.len > before_unpack) unpacked_fp8 = true;
        }
        if (unpack_fp8 and owned_tensors.items.len > 0) try gpu.finish(ctx);

        const final_linear = try requireLinear(store, "final_layer.linear", cfg.in_channels, h, true);
        const final_adaln_modulation = try requireLinear(store, "final_layer.adaln_modulation", h, cfg.adanln_dim, true);

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .act_bf16 = act_bf16,
            .emb_bf16 = emb_bf16,
            .unpacked_fp8 = unpacked_fp8,
            .t_hidden_dim = t_mlp_in.outFeatures(),
            .t_cond_dim = t_mlp_out.outFeatures(),
            .input_proj = input_proj,
            .ref_latent_proj = ref_latent_proj,
            .llm_cond_norm = llm_cond_norm,
            .llm_cond_proj = llm_cond_proj,
            .t_mlp_in = t_mlp_in,
            .t_mlp_out = t_mlp_out,
            .adaln_proj = adaln_proj,
            .embed_image_indicator = embed_image_indicator,
            .reference_latent_indicator = reference_latent_indicator,
            .layers = layers,
            .final_linear = final_linear,
            .final_adaln_modulation = final_adaln_modulation,
            .inv_freq_buf = inv_freq_buf,
            .dummy = dummy,
            .owned_tensors = owned_tensors,
        };
    }

    /// Allocates deterministic synthetic weights (BF16 or weight-only FP8 `e4m3fn` + F32 scale) for benchmarking.
    pub fn initSynthetic(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.Ideogram4_6Config,
        fp8: bool,
    ) !Ideogram4_6Transformer {
        try cfg.validate();
        const h = cfg.emb_dim;
        const head_dim = cfg.headDim();
        if (head_dim > 256 or (head_dim & 1) != 0) return error.UnsupportedHeadDim;

        var owned_bufs: std.ArrayList(metal.Buffer) = .empty;
        errdefer {
            gpu.finish(ctx) catch {};
            for (owned_bufs.items) |b| b.deinit();
            owned_bufs.deinit(gpa);
        }

        const dummy = try ctx.allocBytes(16);
        errdefer dummy.deinit();
        try dummy.zero(ctx);
        if (!gpu.isMetal4(ctx)) try ctx.resident(dummy);
        const inv_freq_buf = try buildInvFreqBuf(gpa, ctx, head_dim, cfg.rope_theta);
        errdefer inv_freq_buf.deinit();

        const w_dtype: st.DType = if (fp8) .f8_e4m3 else .bf16;
        const w_bpe: usize = if (fp8) 1 else 2;
        const bf16_001 = gpu.f32ToBf16(0.01);
        const bf16_1 = gpu.f32ToBf16(1.0);
        // OCP float8_e4m3fn: 0x18 = 2^(3-7) = 0.0625; scale = 0.16 => effective 0.01.
        const fp8_val: u8 = 0x18;
        const fp8_scale: f32 = 0.16;

        // Global buffer for embeddings, projections, norms, and final layer.
        var g_cur: usize = 0;
        const g_input_w = reserveLinearW(&g_cur, h, cfg.in_channels, w_bpe);
        const g_input_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_ref_w = reserveLinearW(&g_cur, h, cfg.ref_in_channels, w_bpe);
        const g_ref_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_llm_norm = reserveBytes(&g_cur, @as(usize, cfg.llm_features_dim) * 4);
        const g_llm_w = reserveLinearW(&g_cur, h, cfg.llm_features_dim, w_bpe);
        const g_llm_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_tmlp_in_w = reserveLinearW(&g_cur, h, h, w_bpe);
        const g_tmlp_in_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_tmlp_out_w = reserveLinearW(&g_cur, h, h, w_bpe);
        const g_tmlp_out_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_adaln_w = reserveLinearW(&g_cur, cfg.adanln_dim, h, w_bpe);
        const g_adaln_s = if (fp8) reserveBytes(&g_cur, @as(usize, cfg.adanln_dim) * 4) else 0;
        const g_img_emb = reserveBytes(&g_cur, @as(usize, 2) * h * 2);
        const g_ref_emb = reserveBytes(&g_cur, @as(usize, 2) * h * 2);
        const g_final_w = reserveLinearW(&g_cur, cfg.in_channels, h, w_bpe);
        const g_final_s = if (fp8) reserveBytes(&g_cur, @as(usize, cfg.in_channels) * 4) else 0;
        const g_final_b = reserveBytes(&g_cur, @as(usize, cfg.in_channels) * 4);
        const g_fadaln_w = reserveLinearW(&g_cur, h, cfg.adanln_dim, w_bpe);
        const g_fadaln_s = if (fp8) reserveBytes(&g_cur, @as(usize, h) * 4) else 0;
        const g_fadaln_b = reserveBytes(&g_cur, @as(usize, h) * 4);

        try owned_bufs.ensureTotalCapacity(gpa, 1 + @as(usize, cfg.num_layers));
        const g_buf = try ctx.allocBytes(g_cur);
        owned_bufs.appendAssumeCapacity(g_buf);
        if (!gpu.isMetal4(ctx)) try ctx.resident(g_buf);
        try g_buf.zero(ctx);

        const input_proj = synthLinear(g_buf, g_input_w, h, cfg.in_channels, w_dtype, if (fp8) g_input_s else null, null, fp8_val, bf16_001, fp8_scale);
        const ref_latent_proj = synthLinear(g_buf, g_ref_w, h, cfg.ref_in_channels, w_dtype, if (fp8) g_ref_s else null, null, fp8_val, bf16_001, fp8_scale);
        const llm_cond_norm = synthF32Ref(g_buf, g_llm_norm, cfg.llm_features_dim, 1.0);
        const llm_cond_proj = synthLinear(g_buf, g_llm_w, h, cfg.llm_features_dim, w_dtype, if (fp8) g_llm_s else null, null, fp8_val, bf16_001, fp8_scale);
        const t_mlp_in = synthLinear(g_buf, g_tmlp_in_w, h, h, w_dtype, if (fp8) g_tmlp_in_s else null, null, fp8_val, bf16_001, fp8_scale);
        const t_mlp_out = synthLinear(g_buf, g_tmlp_out_w, h, h, w_dtype, if (fp8) g_tmlp_out_s else null, null, fp8_val, bf16_001, fp8_scale);
        const adaln_proj = synthLinear(g_buf, g_adaln_w, cfg.adanln_dim, h, w_dtype, if (fp8) g_adaln_s else null, null, fp8_val, bf16_001, fp8_scale);
        const embed_image_indicator = synthBf16Ref2d(g_buf, g_img_emb, 2, h, bf16_001);
        const reference_latent_indicator = synthBf16Ref2d(g_buf, g_ref_emb, 2, h, bf16_001);
        const final_linear = synthLinear(g_buf, g_final_w, cfg.in_channels, h, w_dtype, if (fp8) g_final_s else null, g_final_b, fp8_val, bf16_001, fp8_scale);
        const final_adaln_modulation = synthLinear(g_buf, g_fadaln_w, h, cfg.adanln_dim, w_dtype, if (fp8) g_fadaln_s else null, g_fadaln_b, fp8_val, bf16_001, fp8_scale);

        // One buffer per layer keeps each Metal allocation well under 1 GB even for 34-layer BF16.
        const layers = try gpa.alloc(LayerWeights, cfg.num_layers);
        errdefer gpa.free(layers);

        const inter = cfg.intermediate_size;
        for (0..cfg.num_layers) |i| {
            var cur: usize = 0;
            const o_qkv_w = reserveLinearW(&cur, 3 * h, h, w_bpe);
            const o_qkv_s = if (fp8) reserveBytes(&cur, @as(usize, 3 * h) * 4) else 0;
            const o_nq = reserveBytes(&cur, @as(usize, head_dim) * 2);
            const o_nk = reserveBytes(&cur, @as(usize, head_dim) * 2);
            const o_o_w = reserveLinearW(&cur, h, h, w_bpe);
            const o_o_s = if (fp8) reserveBytes(&cur, @as(usize, h) * 4) else 0;
            const o_w1_w = reserveLinearW(&cur, inter, h, w_bpe);
            const o_w1_s = if (fp8) reserveBytes(&cur, @as(usize, inter) * 4) else 0;
            const o_w2_w = reserveLinearW(&cur, h, inter, w_bpe);
            const o_w2_s = if (fp8) reserveBytes(&cur, @as(usize, h) * 4) else 0;
            const o_w3_w = reserveLinearW(&cur, inter, h, w_bpe);
            const o_w3_s = if (fp8) reserveBytes(&cur, @as(usize, inter) * 4) else 0;
            const o_an1 = reserveBytes(&cur, @as(usize, h) * 4);
            const o_fn1 = reserveBytes(&cur, @as(usize, h) * 4);
            const o_an2 = reserveBytes(&cur, @as(usize, h) * 4);
            const o_fn2 = reserveBytes(&cur, @as(usize, h) * 4);
            const o_adaln_w = reserveLinearW(&cur, 4 * h, cfg.adanln_dim, w_bpe);
            const o_adaln_s = if (fp8) reserveBytes(&cur, @as(usize, 4 * h) * 4) else 0;
            const o_adaln_b = reserveBytes(&cur, @as(usize, 4 * h) * 4);

            const lbuf = try ctx.allocBytes(cur);
            owned_bufs.appendAssumeCapacity(lbuf);
            if (!gpu.isMetal4(ctx)) try ctx.resident(lbuf);
            try lbuf.zero(ctx);

            layers[i] = .{
                .qkv = synthLinear(lbuf, o_qkv_w, 3 * h, h, w_dtype, if (fp8) o_qkv_s else null, null, fp8_val, bf16_001, fp8_scale),
                .norm_q = synthBf16Ref1d(lbuf, o_nq, head_dim, bf16_1),
                .norm_k = synthBf16Ref1d(lbuf, o_nk, head_dim, bf16_1),
                .o = synthLinear(lbuf, o_o_w, h, h, w_dtype, if (fp8) o_o_s else null, null, fp8_val, bf16_001, fp8_scale),
                .w1 = synthLinear(lbuf, o_w1_w, inter, h, w_dtype, if (fp8) o_w1_s else null, null, fp8_val, bf16_001, fp8_scale),
                .w2 = synthLinear(lbuf, o_w2_w, h, inter, w_dtype, if (fp8) o_w2_s else null, null, fp8_val, bf16_001, fp8_scale),
                .w3 = synthLinear(lbuf, o_w3_w, inter, h, w_dtype, if (fp8) o_w3_s else null, null, fp8_val, bf16_001, fp8_scale),
                .attention_norm1 = synthF32Ref(lbuf, o_an1, h, 1.0),
                .ffn_norm1 = synthF32Ref(lbuf, o_fn1, h, 1.0),
                .attention_norm2 = synthF32Ref(lbuf, o_an2, h, 1.0),
                .ffn_norm2 = synthF32Ref(lbuf, o_fn2, h, 1.0),
                .adaln_modulation = synthLinear(lbuf, o_adaln_w, 4 * h, cfg.adanln_dim, w_dtype, if (fp8) o_adaln_s else null, o_adaln_b, fp8_val, bf16_001, fp8_scale),
            };
        }

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .act_bf16 = true,
            .emb_bf16 = true,
            .t_hidden_dim = h,
            .t_cond_dim = h,
            .input_proj = input_proj,
            .ref_latent_proj = ref_latent_proj,
            .llm_cond_norm = llm_cond_norm,
            .llm_cond_proj = llm_cond_proj,
            .t_mlp_in = t_mlp_in,
            .t_mlp_out = t_mlp_out,
            .adaln_proj = adaln_proj,
            .embed_image_indicator = embed_image_indicator,
            .reference_latent_indicator = reference_latent_indicator,
            .layers = layers,
            .final_linear = final_linear,
            .final_adaln_modulation = final_adaln_modulation,
            .inv_freq_buf = inv_freq_buf,
            .dummy = dummy,
            .owned_bufs = owned_bufs,
        };
    }

    pub fn deinit(self: *Ideogram4_6Transformer) void {
        gpu.finish(self.ctx) catch {};
        self.allocator.free(self.layers);
        for (self.owned_tensors.items) |*t| t.deinit();
        self.owned_tensors.deinit(self.allocator);
        for (self.owned_bufs.items) |b| b.deinit();
        self.owned_bufs.deinit(self.allocator);
        self.inv_freq_buf.deinit();
        self.dummy.deinit();
        self.* = undefined;
    }

    pub fn createWorkspace(self: *const Ideogram4_6Transformer, ctx: metal.Context, max_seq_len: u32) !ForwardWorkspace {
        if (max_seq_len == 0) return error.InvalidSequenceLength;
        const eb = elemBytes(self.act_bf16);
        const h_dim: usize = self.cfg.emb_dim;
        const inter: usize = self.cfg.intermediate_size;
        const seq: usize = max_seq_len;
        const t_h_dim: usize = self.t_hidden_dim;
        const t_c_dim: usize = self.t_cond_dim;
        const adaln_dim: usize = self.cfg.adanln_dim;

        const h_bytes = try checkedMulBytes(&.{ seq, h_dim, eb });
        const qkv_bytes = try checkedMulBytes(&.{ seq, 3 * h_dim, eb });
        const mlp_bytes = try checkedMulBytes(&.{ seq, inter, eb });

        const h_buf = try allocRes(ctx, h_bytes);
        errdefer h_buf.deinit();
        const x_norm = try allocRes(ctx, h_bytes);
        errdefer x_norm.deinit();
        const qkv = try allocRes(ctx, qkv_bytes);
        errdefer qkv.deinit();
        const attn_out = try allocRes(ctx, h_bytes);
        errdefer attn_out.deinit();
        const proj_out = try allocRes(ctx, h_bytes);
        errdefer proj_out.deinit();
        const mlp_g = try allocRes(ctx, mlp_bytes);
        errdefer mlp_g.deinit();
        const x_proj = try allocRes(ctx, h_bytes);
        errdefer x_proj.deinit();
        const ref_proj = try allocRes(ctx, h_bytes);
        errdefer ref_proj.deinit();
        const llm_proj = try allocRes(ctx, h_bytes);
        errdefer llm_proj.deinit();
        const t_sin_f32 = try allocRes(ctx, try checkedMulBytes(&.{ h_dim, 4 }));
        errdefer t_sin_f32.deinit();
        const t_sin_act = try allocRes(ctx, try checkedMulBytes(&.{ h_dim, eb }));
        errdefer t_sin_act.deinit();
        const t_h = try allocRes(ctx, try checkedMulBytes(&.{ t_h_dim, eb }));
        errdefer t_h.deinit();
        const t_cond = try allocRes(ctx, try checkedMulBytes(&.{ t_c_dim, eb }));
        errdefer t_cond.deinit();
        const adaln_in = try allocRes(ctx, try checkedMulBytes(&.{ adaln_dim, eb }));
        errdefer adaln_in.deinit();
        const mod_buf = try allocRes(ctx, try checkedMulBytes(&.{ 4 * h_dim, eb }));
        errdefer mod_buf.deinit();
        const mod_buf_next = try allocRes(ctx, try checkedMulBytes(&.{ 4 * h_dim, eb }));
        errdefer mod_buf_next.deinit();
        const final_scale = try allocRes(ctx, try checkedMulBytes(&.{ h_dim, eb }));
        errdefer final_scale.deinit();

        return .{
            .ctx = ctx,
            .max_seq_len = max_seq_len,
            .act_bf16 = self.act_bf16,
            .emb_dim = self.cfg.emb_dim,
            .intermediate_size = self.cfg.intermediate_size,
            .adanln_dim = self.cfg.adanln_dim,
            .t_hidden_dim = @intCast(t_h_dim),
            .t_cond_dim = @intCast(t_c_dim),
            .llm_features_dim = self.cfg.llm_features_dim,
            .h = h_buf,
            .x_norm = x_norm,
            .qkv = qkv,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .mlp_g = mlp_g,
            .x_proj = x_proj,
            .ref_proj = ref_proj,
            .llm_proj = llm_proj,
            .t_sin_f32 = t_sin_f32,
            .t_sin_act = t_sin_act,
            .t_h = t_h,
            .t_cond = t_cond,
            .adaln_in = adaln_in,
            .mod_buf = mod_buf,
            .mod_buf_next = mod_buf_next,
            .final_scale = final_scale,
        };
    }

    pub fn forward(
        self: *const Ideogram4_6Transformer,
        ctx: metal.Context,
        ws: *ForwardWorkspace,
        inputs: ForwardInputs,
    ) !void {
        try self.forwardImpl(ctx, ws, inputs, null);
    }

    pub fn forwardProfile(
        self: *const Ideogram4_6Transformer,
        ctx: metal.Context,
        ws: *ForwardWorkspace,
        inputs: ForwardInputs,
    ) !Profile {
        var prof: Profile = .{};
        try self.forwardImpl(ctx, ws, inputs, &prof);
        return prof;
    }

    fn forwardImpl(
        self: *const Ideogram4_6Transformer,
        ctx: metal.Context,
        ws: *ForwardWorkspace,
        inputs: ForwardInputs,
        prof: ?*Profile,
    ) !void {
        if (inputs.seq_len == 0 or inputs.seq_len > ws.max_seq_len) return error.InvalidSequenceLength;
        if (ws.act_bf16 != self.act_bf16) return error.WorkspaceMismatch;

        const l = inputs.seq_len;
        const h = self.cfg.emb_dim;
        const heads = self.cfg.num_heads;
        const head_dim = self.cfg.headDim();
        const inter = self.cfg.intermediate_size;
        const adaln_dim = self.cfg.adanln_dim;
        const act_bf16 = self.act_bf16;
        const eb = elemBytes(act_bf16);
        const in_eb = elemBytes(inputs.inputs_bf16);
        const act_bit: u32 = if (act_bf16) 1 else 0;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const h_elems = std.math.mul(usize, @as(usize, l), @as(usize, h)) catch return error.ShapeOverflow;

        // Bounds-check caller buffers before encoding dispatches.
        if (inputs.text_rows > l) return error.InvalidSequenceLength;
        if (inputs.out_row_start >= l) return error.InvalidSequenceLength;
        const llm_rows: u32 = if (inputs.text_rows > 0) inputs.text_rows else l;
        try checkedEndOffset(inputs.x_off, try checkedMulBytes(&.{ l, self.cfg.in_channels, in_eb }), inputs.x_buf.len);
        const llm_sub_bytes = try checkedMulBytes(&.{ llm_rows, self.cfg.llm_features_dim, in_eb });
        try checkedEndOffset(inputs.llm_off, llm_sub_bytes, inputs.llm_buf.len);
        if (inputs.has_refs) {
            const rb = inputs.ref_buf orelse return error.MissingRefBuffer;
            try checkedEndOffset(inputs.ref_off, try checkedMulBytes(&.{ l, self.cfg.ref_in_channels, in_eb }), rb.len);
        }
        try checkedEndOffset(inputs.ind_off, try checkedMulBytes(&.{ l, 4 }), inputs.ind_buf.len);
        try checkedEndOffset(inputs.pos_off, try checkedMulBytes(&.{ l, 3, 4 }), inputs.pos_buf.len);
        if (inputs.segment_ids_buf) |sb| {
            try checkedEndOffset(inputs.segment_ids_off, try checkedMulBytes(&.{ l, 4 }), sb.len);
        }
        try checkedEndOffset(inputs.out_f32_off, try checkedMulBytes(&.{ l, self.cfg.in_channels, 4 }), inputs.out_f32_buf.len);

        const total_t0 = if (prof != null) try nowNs() else 0;
        var stage_t0 = total_t0;

        // 1. Project x, ref_latents, and masked/normed llm_features, then pack into h.
        try dispatchLinear(ctx, .{
            .x_buf = inputs.x_buf,
            .x_off = inputs.x_off,
            .x_bf16 = inputs.inputs_bf16,
            .w = self.input_proj,
            .m = l,
            .n = h,
            .k = self.cfg.in_channels,
            .dst_buf = ws.x_proj,
            .dst_bf16 = act_bf16,
            .dummy_buf = self.dummy,
        });

        if (inputs.reuse_cond) {
            if (!ws.cond_valid or ws.cond_has_refs != inputs.has_refs or ws.cond_seq_len != l or ws.cond_text_rows != llm_rows) {
                return error.InvalidCondReuse;
            }
        } else {
            ws.cond_valid = false;
            if (inputs.has_refs) {
                try dispatchLinear(ctx, .{
                    .x_buf = inputs.ref_buf.?,
                    .x_off = inputs.ref_off,
                    .x_bf16 = inputs.inputs_bf16,
                    .w = self.ref_latent_proj,
                    .m = l,
                    .n = h,
                    .k = self.cfg.ref_in_channels,
                    .dst_buf = ws.ref_proj,
                    .dst_bf16 = act_bf16,
                    .dummy_buf = self.dummy,
                });
            }

            var llm_src_buf = inputs.llm_buf;
            var llm_src_off = inputs.llm_off;
            if (inputs.mask_llm) {
                const masked_buf = try ws.ensureLlmMasked(llm_sub_bytes);
                try gpu.blitCopy(ctx, inputs.llm_buf, inputs.llm_off, masked_buf, 0, llm_sub_bytes);
                const mask_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = @intCast(inputs.ind_off),
                    .m = llm_rows,
                    .n = self.cfg.llm_features_dim,
                    .extra0 = @bitCast(config.LLM_TOKEN_INDICATOR),
                    .flags = if (inputs.inputs_bf16) 1 else 0,
                };
                try gpu.dispatchGroups(ctx, "id_mask_rows", &.{ masked_buf, inputs.ind_buf }, &mask_p, llm_rows, 256);
                llm_src_buf = masked_buf;
                llm_src_off = 0;
            }

            const llm_norm_buf = try ws.ensureLlmNorm(try checkedMulBytes(&.{ llm_rows, self.cfg.llm_features_dim, eb }));
            const llm_norm_bf16 = try checkDtype(self.llm_cond_norm.dtype);
            const llm_norm_p: gpu.IdParams = .{
                .a_off = @intCast(llm_src_off),
                .b_off = @intCast(self.llm_cond_norm.offset),
                .c_off = 0,
                .m = llm_rows,
                .n = self.cfg.llm_features_dim,
                .flags = (if (inputs.inputs_bf16) @as(u32, 1) else 0) |
                    (if (llm_norm_bf16) @as(u32, 2) else 0) |
                    (if (act_bf16) @as(u32, 4) else 0),
                .eps = 1e-6,
            };
            try gpu.dispatchGroups(ctx, "id_rmsnorm", &.{ llm_src_buf, self.llm_cond_norm.buffer, llm_norm_buf }, &llm_norm_p, llm_rows, 256);

            try dispatchLinear(ctx, .{
                .x_buf = llm_norm_buf,
                .x_bf16 = act_bf16,
                .w = self.llm_cond_proj,
                .m = llm_rows,
                .n = h,
                .k = self.cfg.llm_features_dim,
                .dst_buf = ws.llm_proj,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });
            ws.cond_valid = true;
            ws.cond_has_refs = inputs.has_refs;
            ws.cond_seq_len = l;
            ws.cond_text_rows = llm_rows;
        }

        const ind_pair = splitU64(@intCast(inputs.ind_off));
        const img_emb_pair = splitU64(@intCast(self.embed_image_indicator.offset));
        const ref_emb_pair = splitU64(@intCast(self.reference_latent_indicator.offset));
        const pack_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .c_off = 0,
            .d_off = 0,
            .m = l,
            .n = h,
            .extra0 = ind_pair.lo,
            .extra1 = ind_pair.hi,
            .extra2 = img_emb_pair.lo,
            .extra3 = img_emb_pair.hi,
            .extra4 = ref_emb_pair.lo,
            .extra5 = ref_emb_pair.hi,
            .flags = (if (act_bf16) @as(u32, 1 | 2) else 0) |
                (if (self.emb_bf16) @as(u32, 4) else 0) |
                (if (inputs.has_refs) @as(u32, 8) else 0),
        };
        const ref_proj_buf = if (inputs.has_refs) ws.ref_proj else self.dummy;
        try gpu.dispatch(
            ctx,
            "id_pack_dit_inputs",
            &.{ ws.h, ws.x_proj, ws.llm_proj, ref_proj_buf, inputs.ind_buf, self.embed_image_indicator.buffer, self.reference_latent_indicator.buffer },
            &pack_p,
            try grid1d(h_elems, 256),
            256,
        );

        if (prof) |pf| {
            try gpu.finish(ctx);
            const t1 = try nowNs();
            pf.pack_ms += nsToMs(t1 - stage_t0);
            stage_t0 = t1;
        }

        // 2. Timestep conditioning: sinusoidal -> mlp_in -> silu -> mlp_out -> adaln_proj -> silu.
        const sin_p: gpu.IdParams = .{
            .a_off = 0,
            .m = h,
            .scale = inputs.t_val,
            .alpha = 0.0,
            .theta = 1.0,
        };
        try gpu.dispatch(ctx, "id_sinusoidal_t", &.{ws.t_sin_f32}, &sin_p, try grid1d(@max(h / 2, 1), 128), 128);

        const t_in_buf = if (act_bf16) blk: {
            const cast_p: gpu.IdParams = .{ .a_off = 0, .b_off = 0, .m = h };
            try gpu.dispatch(ctx, "id_cast_f32_to_bf16", &.{ ws.t_sin_f32, ws.t_sin_act }, &cast_p, try grid1d(h, 256), 256);
            break :blk ws.t_sin_act;
        } else ws.t_sin_f32;

        try dispatchLinear(ctx, .{
            .x_buf = t_in_buf,
            .x_bf16 = act_bf16,
            .w = self.t_mlp_in,
            .m = 1,
            .n = ws.t_hidden_dim,
            .k = h,
            .dst_buf = ws.t_h,
            .dst_bf16 = act_bf16,
            .dummy_buf = self.dummy,
        });
        try gpu.dispatch(ctx, "id_silu_inplace", &.{ws.t_h}, &.{ .m = ws.t_hidden_dim, .flags = act_bit }, try grid1d(ws.t_hidden_dim, 256), 256);

        try dispatchLinear(ctx, .{
            .x_buf = ws.t_h,
            .x_bf16 = act_bf16,
            .w = self.t_mlp_out,
            .m = 1,
            .n = ws.t_cond_dim,
            .k = ws.t_hidden_dim,
            .dst_buf = ws.t_cond,
            .dst_bf16 = act_bf16,
            .dummy_buf = self.dummy,
        });

        try dispatchLinear(ctx, .{
            .x_buf = ws.t_cond,
            .x_bf16 = act_bf16,
            .w = self.adaln_proj,
            .m = 1,
            .n = adaln_dim,
            .k = ws.t_cond_dim,
            .dst_buf = ws.adaln_in,
            .dst_bf16 = act_bf16,
            .dummy_buf = self.dummy,
        });
        try gpu.dispatch(ctx, "id_silu_inplace", &.{ws.adaln_in}, &.{ .m = adaln_dim, .flags = act_bit }, try grid1d(adaln_dim, 256), 256);

        if (prof) |pf| {
            try gpu.finish(ctx);
            const t1 = try nowNs();
            pf.cond_ms += nsToMs(t1 - stage_t0);
            stage_t0 = t1;
        }

        const scale_msa_off: usize = 0;
        const gate_msa_off: usize = @as(usize, h) * eb;
        const scale_mlp_off: usize = @as(usize, 2 * h) * eb;
        const gate_mlp_off: usize = @as(usize, 3 * h) * eb;
        const k_off: usize = @as(usize, h) * eb;
        const v_off: usize = @as(usize, 2 * h) * eb;
        const use_seg = inputs.segment_ids_buf != null;

        // 3. Transformer blocks (with cross-layer ffn_norm2 + next attention_norm1 fusion).
        var cur_mod = ws.mod_buf;
        var nxt_mod = ws.mod_buf_next;
        if (self.layers.len > 0) {
            try dispatchLinear(ctx, .{
                .x_buf = ws.adaln_in,
                .x_bf16 = act_bf16,
                .w = self.layers[0].adaln_modulation,
                .m = 1,
                .n = 4 * h,
                .k = adaln_dim,
                .dst_buf = cur_mod,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });
            const an1_0_bf16 = try checkDtype(self.layers[0].attention_norm1.dtype);
            const rms_an1_0_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(self.layers[0].attention_norm1.offset),
                .c_off = scale_msa_off,
                .d_off = 0,
                .m = l,
                .n = h,
                .eps = self.cfg.norm_eps,
                .flags = (if (act_bf16) @as(u32, 1 | 4 | 8) else 0) | (if (an1_0_bf16) @as(u32, 2) else 0),
            };
            try gpu.dispatchGroups(ctx, "id_rmsnorm_scale", &.{ ws.h, self.layers[0].attention_norm1.buffer, cur_mod, ws.x_norm }, &rms_an1_0_p, l, 256);
        }

        const tc_enabled = inputs.teacache_thresh > 0.0 and self.layers.len > 0;
        var tc_skip = false;
        if (tc_enabled) {
            const h_elems_u32 = std.math.cast(u32, h_elems) orelse return error.ShapeOverflow;
            const h_bytes = try checkedMulBytes(&.{ h_elems, eb });
            try ws.ensureTeaCache(h_bytes);
            if (inputs.teacache_reset or ws.tc_seq_len != l) {
                ws.tc_valid = false;
                ws.tc_accum = 0.0;
                ws.tc_skipped_steps = 0;
                ws.tc_seq_len = l;
            }
            if (inputs.teacache_allow_skip and ws.tc_valid) {
                const tc_chunks: u32 = @min(@as(u32, 64), @max(@as(u32, 1), @as(u32, @intCast((h_elems + 1023) / 1024))));
                const rel_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = 0,
                    .c_off = 0,
                    .m = h_elems_u32,
                    .extra0 = tc_chunks,
                    .flags = act_bit,
                };
                try gpu.dispatchGroups(ctx, "id_rel_l1_partials", &.{ ws.x_norm, ws.tc_prev_in.?, ws.tc_partials.? }, &rel_p, tc_chunks, 256);
                const fin_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = 0,
                    .extra0 = tc_chunks,
                };
                try gpu.dispatchGroups(ctx, "id_rel_l1_finalize", &.{ ws.tc_partials.?, ws.tc_result.? }, &fin_p, 1, 64);
                try gpu.finish(ctx);
                const rel_l1: f32 = ws.tc_result.?.structs(f32)[0];
                if (std.math.isFinite(rel_l1) and ws.tc_accum + rel_l1 < inputs.teacache_thresh) {
                    ws.tc_accum += rel_l1;
                    ws.tc_skipped_steps += 1;
                    tc_skip = true;
                    const add_p: gpu.IdParams = .{
                        .a_off = 0,
                        .b_off = 0,
                        .m = h_elems_u32,
                        .flags = if (act_bf16) 1 | 2 else 0,
                    };
                    try gpu.dispatch(ctx, "id_residual_add", &.{ ws.h, ws.tc_residual.? }, &add_p, try grid1d(h_elems, 256), 256);
                }
            }
            if (!tc_skip) {
                try gpu.blitCopy(ctx, ws.h, 0, ws.tc_h_in.?, 0, h_bytes);
            }
            // Always update `tc_prev_in` so consecutive TeaCache steps measure incremental drift |x_k - x_{k-1}|.
            try gpu.blitCopy(ctx, ws.x_norm, 0, ws.tc_prev_in.?, 0, h_bytes);
        }

        if (!tc_skip) {
            for (self.layers, 0..) |layer, li| {
            try dispatchLinear(ctx, .{
                .x_buf = ws.x_norm,
                .x_bf16 = act_bf16,
                .w = layer.qkv,
                .m = l,
                .n = 3 * h,
                .k = h,
                .dst_buf = ws.qkv,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });

            const qk_norm_bf16 = try checkDtype(layer.norm_q.dtype);
            const mrope_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(layer.norm_q.offset),
                .c_off = @intCast(layer.norm_k.offset),
                .d_off = @intCast(inputs.pos_off),
                .m = l,
                .heads = heads,
                .kv_heads = heads,
                .dim = head_dim,
                .extra0 = 3 * h,
                .extra1 = 2, // fused Q+K 3D interleaved MRoPE
                .extra2 = self.cfg.mrope_section[0],
                .extra3 = self.cfg.mrope_section[1],
                .extra4 = self.cfg.mrope_section[2],
                .eps = 1e-5,
                .theta = self.cfg.rope_theta,
                .flags = (if (act_bf16) @as(u32, 1) else 0) |
                    (if (qk_norm_bf16) @as(u32, 2) else 0) |
                    8,
            };
            const qk_groups = std.math.mul(usize, @as(usize, l), @as(usize, heads + heads)) catch return error.InvalidDispatch;
            try gpu.dispatchGroups(ctx, "id_qk_norm_mrope", &.{ ws.qkv, layer.norm_q.buffer, layer.norm_k.buffer, inputs.pos_buf, self.inv_freq_buf }, &mrope_p, qk_groups, 128);

            if (prof) |pf| {
                try gpu.finish(ctx);
                const t1 = try nowNs();
                pf.qkv_ms += nsToMs(t1 - stage_t0);
                stage_t0 = t1;
            }

            try dispatchAttention(ctx, .{
                .q_buf = ws.qkv,
                .q_off = 0,
                .k_buf = ws.qkv,
                .k_off = k_off,
                .v_buf = ws.qkv,
                .v_off = v_off,
                .mask_buf = inputs.segment_ids_buf,
                .mask_off = inputs.segment_ids_off,
                .out_buf = ws.attn_out,
                .out_off = 0,
                .m = l,
                .n = l,
                .heads = heads,
                .kv_heads = heads,
                .dim = head_dim,
                .scale = attn_scale,
                .q_row_stride = 3 * h,
                .k_row_stride = 3 * h,
                .v_row_stride = 3 * h,
                .out_row_stride = h,
                .causal = false,
                .use_segment_ids = use_seg,
                .use_mask = false,
                .qkv_bf16 = act_bf16,
                .out_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });

            if (prof) |pf| {
                try gpu.finish(ctx);
                const t1 = try nowNs();
                pf.attn_ms += nsToMs(t1 - stage_t0);
                stage_t0 = t1;
            }

            try dispatchLinear(ctx, .{
                .x_buf = ws.attn_out,
                .x_bf16 = act_bf16,
                .w = layer.o,
                .m = l,
                .n = h,
                .k = h,
                .dst_buf = ws.proj_out,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });

            const an2_bf16 = try checkDtype(layer.attention_norm2.dtype);
            const fn1_bf16 = try checkDtype(layer.ffn_norm1.dtype);
            const an2_off = splitU64(@intCast(layer.attention_norm2.offset));
            const fn1_off = splitU64(@intCast(layer.ffn_norm1.offset));
            const fused_attn_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = 0,
                .c_off = gate_msa_off,
                .d_off = scale_mlp_off,
                .m = l,
                .n = h,
                .eps = self.cfg.norm_eps,
                .extra0 = an2_off.lo,
                .extra1 = an2_off.hi,
                .extra2 = fn1_off.lo,
                .extra3 = fn1_off.hi,
                .flags = (if (act_bf16) @as(u32, 1) else 0) |
                    (if (an2_bf16) @as(u32, 2) else 0) |
                    (if (fn1_bf16) @as(u32, 4) else 0),
            };
            try gpu.dispatchGroups(
                ctx,
                "id_rmsnorm_gate_add_scale",
                &.{ ws.h, ws.proj_out, layer.attention_norm2.buffer, layer.ffn_norm1.buffer, cur_mod, cur_mod, ws.x_norm },
                &fused_attn_p,
                l,
                256,
            );

            try dispatchLinear(ctx, .{
                .x_buf = ws.x_norm,
                .x_bf16 = act_bf16,
                .w = layer.w1,
                .m = l,
                .n = inter,
                .k = h,
                .dst_buf = ws.mlp_g,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });
            try dispatchLinear(ctx, .{
                .x_buf = ws.x_norm,
                .x_bf16 = act_bf16,
                .w = layer.w3,
                .m = l,
                .n = inter,
                .k = h,
                .dst_buf = ws.mlp_g,
                .dst_bf16 = act_bf16,
                .swiglu_dst = true,
                .dummy_buf = self.dummy,
            });

            try dispatchLinear(ctx, .{
                .x_buf = ws.mlp_g,
                .x_bf16 = act_bf16,
                .w = layer.w2,
                .m = l,
                .n = h,
                .k = inter,
                .dst_buf = ws.proj_out,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });

            const fn2_bf16 = try checkDtype(layer.ffn_norm2.dtype);
            if (li + 1 < self.layers.len) {
                const next_layer = self.layers[li + 1];
                try dispatchLinear(ctx, .{
                    .x_buf = ws.adaln_in,
                    .x_bf16 = act_bf16,
                    .w = next_layer.adaln_modulation,
                    .m = 1,
                    .n = 4 * h,
                    .k = adaln_dim,
                    .dst_buf = nxt_mod,
                    .dst_bf16 = act_bf16,
                    .no_barrier = true,
                    .dummy_buf = self.dummy,
                });
                const next_an1_bf16 = try checkDtype(next_layer.attention_norm1.dtype);
                const fn2_off = splitU64(@intCast(layer.ffn_norm2.offset));
                const next_an1_off = splitU64(@intCast(next_layer.attention_norm1.offset));
                const fused_ffn_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = 0,
                    .c_off = gate_mlp_off,
                    .d_off = scale_msa_off,
                    .m = l,
                    .n = h,
                    .eps = self.cfg.norm_eps,
                    .extra0 = fn2_off.lo,
                    .extra1 = fn2_off.hi,
                    .extra2 = next_an1_off.lo,
                    .extra3 = next_an1_off.hi,
                    .flags = (if (act_bf16) @as(u32, 1) else 0) |
                        (if (fn2_bf16) @as(u32, 2) else 0) |
                        (if (next_an1_bf16) @as(u32, 4) else 0),
                };
                try gpu.dispatchGroups(
                    ctx,
                    "id_rmsnorm_gate_add_scale",
                    &.{ ws.h, ws.proj_out, layer.ffn_norm2.buffer, next_layer.attention_norm1.buffer, cur_mod, nxt_mod, ws.x_norm },
                    &fused_ffn_p,
                    l,
                    256,
                );
                const tmp_mod = cur_mod;
                cur_mod = nxt_mod;
                nxt_mod = tmp_mod;
            } else {
                const gate_fn2_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = 0,
                    .c_off = @intCast(layer.ffn_norm2.offset),
                    .d_off = gate_mlp_off,
                    .m = l,
                    .n = h,
                    .eps = self.cfg.norm_eps,
                    .flags = (if (act_bf16) @as(u32, 1 | 2 | 8) else 0) | (if (fn2_bf16) @as(u32, 4) else 0),
                };
                try gpu.dispatchGroups(ctx, "id_rmsnorm_gate_add", &.{ ws.h, ws.proj_out, layer.ffn_norm2.buffer, cur_mod }, &gate_fn2_p, l, 256);
            }

            if (prof) |pf| {
                try gpu.finish(ctx);
                const t1 = try nowNs();
                pf.mlp_ms += nsToMs(t1 - stage_t0);
                stage_t0 = t1;
            }
            }
        }

        if (!tc_skip and tc_enabled) {
            const h_elems_u32 = std.math.cast(u32, h_elems) orelse return error.ShapeOverflow;
            const sub_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = 0,
                .c_off = 0,
                .m = h_elems_u32,
                .flags = act_bit,
            };
            try gpu.dispatch(ctx, "id_buf_sub", &.{ ws.h, ws.tc_h_in.?, ws.tc_residual.? }, &sub_p, try grid1d(h_elems, 256), 256);
            ws.tc_accum = 0.0;
            ws.tc_valid = true;
        }

        // 4. FinalLayer: scale = 1 + final_adaln_modulation(silu(adaln_in)), LayerNorm(eps=1e-6), linear -> F32.
        // `ws.adaln_in` is dead after the layer loop, so SiLU in place avoids a copy.
        try gpu.dispatch(ctx, "id_silu_inplace", &.{ws.adaln_in}, &.{ .m = adaln_dim, .flags = act_bit }, try grid1d(adaln_dim, 256), 256);
        try dispatchLinear(ctx, .{
            .x_buf = ws.adaln_in,
            .x_bf16 = act_bf16,
            .w = self.final_adaln_modulation,
            .m = 1,
            .n = h,
            .k = adaln_dim,
            .dst_buf = ws.final_scale,
            .dst_bf16 = act_bf16,
            .dummy_buf = self.dummy,
        });

        const out_rows: u32 = l - inputs.out_row_start;
        const h_out_off: usize = try checkedMulBytes(&.{ inputs.out_row_start, h, eb });
        const out_dst_off: usize = std.math.add(
            usize,
            inputs.out_f32_off,
            try checkedMulBytes(&.{ inputs.out_row_start, self.cfg.in_channels, 4 }),
        ) catch return error.BufferTooSmall;
        const ln_p: gpu.IdParams = .{
            .a_off = @intCast(h_out_off),
            .b_off = 0,
            .c_off = 0,
            .m = out_rows,
            .n = h,
            .eps = 1e-6,
            .flags = if (act_bf16) 1 | 2 | 4 else 0,
        };
        try gpu.dispatchGroups(ctx, "id_layernorm_scale", &.{ ws.h, ws.final_scale, ws.x_norm }, &ln_p, out_rows, 256);

        try dispatchLinear(ctx, .{
            .x_buf = ws.x_norm,
            .x_bf16 = act_bf16,
            .w = self.final_linear,
            .m = out_rows,
            .n = self.cfg.in_channels,
            .k = h,
            .dst_buf = inputs.out_f32_buf,
            .dst_off = out_dst_off,
            .dst_bf16 = false,
            .dummy_buf = self.dummy,
        });

        if (prof) |pf| {
            try gpu.finish(ctx);
            const t1 = try nowNs();
            pf.final_ms += nsToMs(t1 - stage_t0);
            pf.total_ms = nsToMs(t1 - total_t0);
        }
    }
};

fn allocRes(ctx: metal.Context, bytes: usize) !metal.Buffer {
    const buf = try ctx.allocBytes(bytes);
    errdefer buf.deinit();
    if (!gpu.isMetal4(ctx)) try ctx.resident(buf);
    return buf;
}

fn validateLinear(lw: weights.LinearWeight, out_f: u32, in_f: u32, require_bias: bool) !void {
    if (lw.w.shape.len != 2 or lw.w.shape[0] != out_f or lw.w.shape[1] != in_f) {
        return error.WeightShapeMismatch;
    }
    if (lw.w.dtype == .f16) return error.UnsupportedDtype;
    if (lw.w.dtype == .f8_e4m3) {
        const s = lw.scale orelse return error.MissingWeightScale;
        if (s.dtype != .f32) return error.WeightDTypeMismatch;
    } else {
        _ = try checkDtype(lw.w.dtype);
    }
    if (require_bias and lw.bias == null) return error.MissingBias;
    if (lw.bias) |b| _ = try checkDtype(b.dtype);
}

fn requireLinear(store: *const weights.Store, key_prefix: []const u8, out_f: u32, in_f: u32, require_bias: bool) !weights.LinearWeight {
    const lw = (try weights.resolveLinear(store, key_prefix)) orelse {
        std.debug.print("Missing checkpoint linear: {s}.weight\n", .{key_prefix});
        return error.MissingWeight;
    };
    try validateLinear(lw, out_f, in_f, require_bias);
    return lw;
}

fn requireLinearAnyOut(store: *const weights.Store, key_prefix: []const u8, in_f: u32, require_bias: bool) !weights.LinearWeight {
    const lw = (try weights.resolveLinear(store, key_prefix)) orelse {
        std.debug.print("Missing checkpoint linear: {s}.weight\n", .{key_prefix});
        return error.MissingWeight;
    };
    if (lw.w.shape.len != 2 or lw.w.shape[1] != in_f or lw.w.shape[0] == 0) {
        return error.WeightShapeMismatch;
    }
    try validateLinear(lw, lw.outFeatures(), in_f, require_bias);
    return lw;
}

fn requireNorm(store: *const weights.Store, key: []const u8, dim: u32) !weights.TensorRef {
    const t = try store.require(key);
    if (t.shape.len != 1 or t.shape[0] != dim) return error.WeightShapeMismatch;
    _ = try checkDtype(t.dtype);
    return t;
}

fn requireTensor2d(store: *const weights.Store, key: []const u8, rows: usize, cols: usize) !weights.TensorRef {
    const t = try store.require(key);
    if (t.shape.len != 2 or t.shape[0] != rows or t.shape[1] != cols) return error.WeightShapeMismatch;
    _ = try checkDtype(t.dtype);
    return t;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn reserveBytes(cur: *usize, bytes: usize) usize {
    const off = alignUp(cur.*, 16);
    cur.* = off + bytes;
    return off;
}

fn reserveLinearW(cur: *usize, out_f: u32, in_f: u32, bpe: usize) usize {
    return reserveBytes(cur, @as(usize, out_f) * @as(usize, in_f) * bpe);
}

fn fillU16(bytes: []u8, count: usize, val: u16) void {
    const dst: [*]u16 = @ptrCast(@alignCast(bytes.ptr));
    const packed4: u64 = @as(u64, val) | (@as(u64, val) << 16) | (@as(u64, val) << 32) | (@as(u64, val) << 48);
    const n4 = count / 4;
    const dst64: [*]u64 = @ptrCast(@alignCast(bytes.ptr));
    @memset(dst64[0..n4], packed4);
    for (n4 * 4..count) |i| dst[i] = val;
}

fn fillF32(bytes: []u8, count: usize, val: f32) void {
    const dst: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
    @memset(dst[0..count], val);
}

fn synthF32Ref(buf: metal.Buffer, off: usize, dim: u32, val: f32) weights.TensorRef {
    const len = @as(usize, dim) * 4;
    const host = buf.structs(u8);
    fillF32(host[off..][0..len], dim, val);
    return .{
        .buffer = buf,
        .host_bytes = host,
        .offset = off,
        .len = len,
        .dtype = .f32,
        .shape = &.{},
    };
}

fn synthBf16Ref1d(buf: metal.Buffer, off: usize, dim: u32, val: u16) weights.TensorRef {
    const len = @as(usize, dim) * 2;
    const host = buf.structs(u8);
    fillU16(host[off..][0..len], dim, val);
    return .{
        .buffer = buf,
        .host_bytes = host,
        .offset = off,
        .len = len,
        .dtype = .bf16,
        .shape = &.{},
    };
}

fn synthBf16Ref2d(buf: metal.Buffer, off: usize, rows: usize, cols: usize, val: u16) weights.TensorRef {
    const count = rows * cols;
    const len = count * 2;
    const host = buf.structs(u8);
    fillU16(host[off..][0..len], count, val);
    return .{
        .buffer = buf,
        .host_bytes = host,
        .offset = off,
        .len = len,
        .dtype = .bf16,
        .shape = &.{},
    };
}

fn synthLinear(
    buf: metal.Buffer,
    w_off: usize,
    out_f: u32,
    in_f: u32,
    w_dtype: st.DType,
    scale_off: ?usize,
    bias_off: ?usize,
    fp8_val: u8,
    bf16_val: u16,
    scale_val: f32,
) weights.LinearWeight {
    const host = buf.structs(u8);
    const count = @as(usize, out_f) * @as(usize, in_f);
    const bpe: usize = if (w_dtype == .f8_e4m3) 1 else 2;
    const w_len = count * bpe;
    if (w_dtype == .f8_e4m3) {
        @memset(host[w_off..][0..w_len], fp8_val);
    } else {
        fillU16(host[w_off..][0..w_len], count, bf16_val);
    }
    const scale: ?weights.TensorRef = if (scale_off) |so| blk: {
        const s_len = @as(usize, out_f) * 4;
        fillF32(host[so..][0..s_len], out_f, scale_val);
        break :blk .{
            .buffer = buf,
            .host_bytes = host,
            .offset = so,
            .len = s_len,
            .dtype = .f32,
            .shape = &.{},
        };
    } else null;
    const bias: ?weights.TensorRef = if (bias_off) |bo| blk: {
        const b_len = @as(usize, out_f) * 4;
        fillF32(host[bo..][0..b_len], out_f, 0.0);
        break :blk .{
            .buffer = buf,
            .host_bytes = host,
            .offset = bo,
            .len = b_len,
            .dtype = .f32,
            .shape = &.{},
        };
    } else null;
    return .{
        .w = .{
            .buffer = buf,
            .host_bytes = host,
            .offset = w_off,
            .len = w_len,
            .dtype = w_dtype,
            .shape = &.{},
        },
        .scale = scale,
        .bias = bias,
    };
}

extern "c" fn sysctlbyname(
    name: [*:0]const u8,
    oldp: ?*anyopaque,
    oldlenp: *usize,
    newp: ?*const anyopaque,
    newlen: usize,
) c_int;

pub fn shouldUnpackFp8(ctx: metal.Context) bool {
    if (!gpu.useM4(ctx)) return false;
    if (std.c.getenv("NANO_IDEOGRAM_UNPACK_FP8")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "0") or
            std.ascii.eqlIgnoreCase(s, "false") or
            std.ascii.eqlIgnoreCase(s, "no") or
            std.ascii.eqlIgnoreCase(s, "off"))
        {
            return false;
        }
        if (std.ascii.eqlIgnoreCase(s, "1") or
            std.ascii.eqlIgnoreCase(s, "true") or
            std.ascii.eqlIgnoreCase(s, "yes") or
            std.ascii.eqlIgnoreCase(s, "on"))
        {
            return true;
        }
    }
    var mem_bytes: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, null, 0) != 0) return false;
    return mem_bytes >= @as(u64, 48) * 1024 * 1024 * 1024;
}

/// Promotes a per-row scaled FP8 (e4m3fn) weight to exact BF16 on GPU, preserving `w.scale`
/// so the NAX BF16 fast GEMM applies the exact F32 per-row scale in the epilogue (0 ULP loss).
fn maybeUnpackFp8Linear(
    ctx: metal.Context,
    lw: weights.LinearWeight,
    owned_tensors: *std.ArrayList(weights.OwnedTensor),
) !weights.LinearWeight {
    if (!lw.isFp8()) return lw;
    const scale = lw.scale orelse return lw;
    if (scale.dtype != .f32) return error.WeightDTypeMismatch;
    if (lw.w.shape.len != 2) return lw;
    const out_f: usize = lw.w.shape[0];
    const in_f: usize = lw.w.shape[1];
    if (in_f < 32 or (in_f & 31) != 0) return lw;
    const total = std.math.mul(usize, out_f, in_f) catch return error.ShapeOverflow;
    const dst_bytes = std.math.mul(usize, total, 2) catch return error.ShapeOverflow;

    const buf = try allocRes(ctx, dst_bytes);
    errdefer buf.deinit();
    const p: gpu.IdParams = .{
        .a_off = @intCast(lw.w.offset),
        .b_off = 0,
        .m = @intCast(out_f),
        .n = @intCast(in_f),
    };
    const quads = (total + 3) / 4;
    try gpu.dispatch(ctx, "id_unpack_fp8_to_bf16", &.{ lw.w.buffer, buf }, &p, try grid1d(quads, 256), 256);

    owned_tensors.appendAssumeCapacity(.{
        .buffer = buf,
        .shape_buf = .{ out_f, in_f, 0, 0 },
        .rank_val = 2,
        .dtype = .bf16,
    });
    return .{
        .w = owned_tensors.items[owned_tensors.items.len - 1].ref(),
        .scale = scale,
        .bias = lw.bias,
    };
}

fn nowNs() !u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return error.ClockFailed;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}
