// Metal 4 (MSL 4.0 / Apple10 NAX MPP) kernels for Ideogram 4.6, Qwen3-VL, and VAE.
// Concatenated after kernels_m3.metal by fm_open_fast_hybrid(m3_source, m4_source).
// Reuses IdParams, id_bf16_to_f32, id_f32_to_bf16, id_e4m3_to_f32, ID_GEMM_*, ID_ATTN_*
// from kernels_m3.metal without redeclaring them.

#if __METAL_VERSION__ >= 400

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

static inline ulong id_m4_u64(uint lo, uint hi) {
    return ulong(lo) | (ulong(hi) << 32u);
}

static inline uint id_m4_pack_bf16_pair(ushort lo, ushort hi) {
    return uint(lo) | (uint(hi) << 16u);
}

// Exact branchless OCP float8_e4m3fn -> bfloat16 bits (0 B TG memory, 0 TG bank conflicts).
// Every finite e4m3fn value is exact in bfloat16; 0x7F/0xFF map to quiet NaN preserving sign.
static inline ushort id_m4_e4m3_to_bf16(uchar b) {
    const uint s = uint(b & 0x80u) << 8u;
    const uint a = uint(b & 0x7Fu);
    const uint norm = (a << 4u) + 0x3C00u;
    const uint sub_val = (a == 0u) ? 0u :
        ((a == 1u) ? 0x3B00u :
        ((a == 2u) ? 0x3B80u :
        ((a == 3u) ? 0x3BC0u :
        (0x3C00u + ((a - 4u) << 5u)))));
    const uint mag = (a == 0x7Fu) ? 0x7FC0u : ((a < 8u) ? sub_val : norm);
    return ushort(s | mag);
}

static inline float id_m4_silu(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return x;
    return x / (1.0f + metal::precise::exp(-x));
}

// 2D L2/SLC tile swizzle: sweeps GROUP_M consecutive M-tiles per N-tile so weight tiles stay hot in L2.
static inline uint2 id_m4_swizzle_mn(uint tg_lin, uint m_tiles, uint n_tiles) {
    constexpr uint GROUP_M = 8u;
    const uint group_size = GROUP_M * n_tiles;
    const uint group_id = tg_lin / group_size;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(m_tiles - first_m, GROUP_M);
    const uint in_group = tg_lin % group_size;
    return uint2(first_m + (in_group % group_m), in_group / group_m);
}

// ============================================================================
// 1. NAX BF16 GEMMs (DiT, Qwen3-VL, and VAE strip-tiled im2col)
//    C[M, N] = X[M, K] @ W[N, K]^T (+ bias) (+ dst)
//    Bindings: 0=x, 1=w, 2=bias, 3=dst, 8=IdParams
//    Params:   a_off=x_off, b_off=w_off, c_off=bias_off, d_off=dst_off
//              extra0=x_stride (0=>k), extra1=w_stride (0=>k), extra2=dst_stride (0=>n)
//    Grid:     ((N + 63) / 64) * ((M + BM - 1) / BM), tg = 128 (4 simdgroups)
// ============================================================================
template <int BM, int BN>
kernel void id_m4_gemm_bf16_impl(
    const device uchar *x_buf [[buffer(0)]],
    const device uchar *w_buf [[buffer(1)]],
    const device uchar *bias_buf [[buffer(2)]],
    device uchar *dst_buf [[buffer(3)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;

    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint m0 = (tg_lin / n_tiles) * uint(BM);
    const uint n0 = (tg_lin % n_tiles) * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);
    const uint x_stride = p.extra0 ? p.extra0 : p.k;
    const uint w_stride = p.extra1 ? p.extra1 : p.k;
    const uint dst_stride = p.extra2 ? p.extra2 : p.n;

    const bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    const bool w_f32 = (p.flags & ID_GEMM_W_F32) != 0u;
    const bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    const device uchar *x_base = x_buf + p.a_off;
    const device uchar *w_base = w_buf + p.b_off;
    const device uchar *bias_base = bias_buf + p.c_off;
    device uchar *dst_base = dst_buf + p.d_off;

    const device float *bias_f32 = reinterpret_cast<const device float *>(bias_base);
    const device ushort *bias_u16 = reinterpret_cast<const device ushort *>(bias_base);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_base);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_base);

    // Static TG staging for f32 / unaligned / tail-K fallback (BK=32):
    // 32x64 => 6,144 B; 64x64 => 8,192 B (16B-aligned).
    threadgroup uint4 sX_raw[BM * 4];
    threadgroup uint4 sW_raw[BN * 4];

    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);
    const bool direct_ok =
        x_bf16 && !w_f32 &&
        p.k >= 32u && (p.k & 31u) == 0u &&
        (x_stride & 15u) == 0u && (w_stride & 15u) == 0u &&
        (((ulong(x_base) | ulong(w_base)) & 3ul) == 0ul);

    if (direct_ok) {
        auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(x_base + ulong(m0) * ulong(x_stride) * 2ul),
            dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
            array<int32_t, 2>{1, int32_t(x_stride)});
        auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(w_base + ulong(n0) * ulong(w_stride) * 2ul),
            dextents<int32_t, 2>(int32_t(p.k), int32_t(N_rem)),
            array<int32_t, 2>{1, int32_t(w_stride)});

        constexpr auto desc = matmul2d_descriptor(
            BM, BN, static_cast<int>(dynamic_extent), false, true, false);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        op.run(tX, tW, acc);

        const uint16_t cap = acc.get_capacity();
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(idx[0]);
            const uint m = m0 + uint(idx[1]);
            if (!inside && (m >= p.m || n >= p.n)) continue;
            float v = acc[i];
            if (has_bias) {
                v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
            }
            const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
            if (add_dst) {
                v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
                const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
                v = id_m4_silu(g) * v;
            }
            if (out_bf16) {
                dst_u16[out_idx] = id_f32_to_bf16(v);
            } else {
                dst_f32[out_idx] = v;
            }
        }
        return;
    }

    // Zero-padded BK=32 TG staging fallback (handles f32 X, f32 W, odd K, unaligned pointers/strides).
    threadgroup bfloat *sX = reinterpret_cast<threadgroup bfloat *>(sX_raw);
    threadgroup bfloat *sW = reinterpret_cast<threadgroup bfloat *>(sW_raw);
    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_base);
    const device float *x_f32 = reinterpret_cast<const device float *>(x_base);
    const device ushort *w_u16 = reinterpret_cast<const device ushort *>(w_base);
    const device float *w_f32p = reinterpret_cast<const device float *>(w_base);

    auto tSX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sX, dextents<int32_t, 2>(32, BM));
    auto tSW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sW, dextents<int32_t, 2>(32, BN));
    constexpr auto desc_tg = matmul2d_descriptor(
        BM, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_tg, execution_simdgroups<4>> op_tg;
    auto acc = op_tg.template get_destination_cooperative_tensor<decltype(tSX), decltype(tSW), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
            const uint r = idx >> 5u;
            const uint kc = idx & 31u;
            bfloat xv = 0.0bf;
            if (r < M_rem && (k0 + kc) < p.k) {
                const ulong off = ulong(m0 + r) * ulong(x_stride) + ulong(k0 + kc);
                xv = x_bf16 ? as_type<bfloat>(x_u16[off]) : bfloat(x_f32[off]);
            }
            sX[idx] = xv;
        }
        for (uint idx = tid; idx < uint(BN * 32); idx += 128u) {
            const uint nr = idx >> 5u;
            const uint kc = idx & 31u;
            bfloat wv = 0.0bf;
            if (nr < N_rem && (k0 + kc) < p.k) {
                const ulong off = ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc);
                wv = w_f32 ? bfloat(w_f32p[off]) : as_type<bfloat>(w_u16[off]);
            }
            sW[idx] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_tg.run(tSX, tSW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(idx[0]);
        const uint m = m0 + uint(idx[1]);
        if (!inside && (m >= p.m || n >= p.n)) continue;
        float v = acc[i];
        if (has_bias) {
            v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
        }
        const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
        if (add_dst) {
            v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
            const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            v = id_m4_silu(g) * v;
        }
        if (out_bf16) {
            dst_u16[out_idx] = id_f32_to_bf16(v);
        } else {
            dst_f32[out_idx] = v;
        }
    }
}

template [[host_name("id_m4_gemm_bf16_32x64")]]
kernel void id_m4_gemm_bf16_impl<32, 64>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    constant IdParams &, uint, uint);

template [[host_name("id_m4_gemm_bf16_64x64")]]
kernel void id_m4_gemm_bf16_impl<64, 64>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    constant IdParams &, uint, uint);

// ============================================================================
// 1b. Zero-TG-Memory, 2D-Swizzled Direct BF16 NAX GEMM (optional per-row f32 scale!)
//     Bindings: 0=x, 1=w, 2=bias, 3=dst, 4=w_scale (f32, optional via ID_GEMM_HAS_SCALE), 8=IdParams
//     Params:   extra3/extra4 = w_scale byte offset (lo, hi).
//     Requires: x_bf16, !w_f32, k >= 32 && (k & 31) == 0, strides aligned to 16, ptrs aligned to 4.
//     Grid: ((N + BN - 1)/BN) * ((M + BM - 1)/BM), tg = NSG * 32
// ============================================================================
template <int BM, int BN, int NSG>
kernel void id_m4_gemm_bf16_fast_impl(
    const device uchar *x_buf [[buffer(0)]],
    const device uchar *w_buf [[buffer(1)]],
    const device uchar *bias_buf [[buffer(2)]],
    device uchar *dst_buf [[buffer(3)]],
    const device uchar *w_scale_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;

    const uint m_tiles = (p.m + uint(BM) - 1u) / uint(BM);
    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint2 mn_t = id_m4_swizzle_mn(tg_lin, m_tiles, n_tiles);
    const uint m0 = mn_t.x * uint(BM);
    const uint n0 = mn_t.y * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);
    const uint x_stride = p.extra0 ? p.extra0 : p.k;
    const uint w_stride = p.extra1 ? p.extra1 : p.k;
    const uint dst_stride = p.extra2 ? p.extra2 : p.n;
    const ulong scale_off = id_m4_u64(p.extra3, p.extra4);

    const bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    const bool has_scale = (p.flags & ID_GEMM_HAS_SCALE) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    const device uchar *x_base = x_buf + p.a_off;
    const device uchar *w_base = w_buf + p.b_off;
    const device uchar *bias_base = bias_buf + p.c_off;
    device uchar *dst_base = dst_buf + p.d_off;
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + scale_off);

    const device float *bias_f32 = reinterpret_cast<const device float *>(bias_base);
    const device ushort *bias_u16 = reinterpret_cast<const device ushort *>(bias_base);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_base);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_base);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(x_base + ulong(m0) * ulong(x_stride) * 2ul),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
        array<int32_t, 2>{1, int32_t(x_stride)});
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(w_base + ulong(n0) * ulong(w_stride) * 2ul),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(N_rem)),
        array<int32_t, 2>{1, int32_t(w_stride)});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, acc);

    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);
    const uint16_t cap = acc.get_capacity();
    if (inside && !has_bias && !add_dst && !swiglu_dst && out_bf16) {
        if (has_scale) {
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const uint n = n0 + uint(idx[0]);
                const ulong out_idx = ulong(m0 + uint(idx[1])) * ulong(dst_stride) + ulong(n);
                dst_u16[out_idx] = id_f32_to_bf16(acc[i] * w_scale[n]);
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const ulong out_idx = ulong(m0 + uint(idx[1])) * ulong(dst_stride) + ulong(n0 + uint(idx[0]));
                dst_u16[out_idx] = id_f32_to_bf16(acc[i]);
            }
        }
        return;
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(idx[0]);
        const uint m = m0 + uint(idx[1]);
        if (!inside && (m >= p.m || n >= p.n)) continue;
        float v = has_scale ? (acc[i] * w_scale[n]) : acc[i];
        if (has_bias) {
            v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
        }
        const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
        if (add_dst) {
            v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        } else if (swiglu_dst) {
            const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            v = id_m4_silu(g) * v;
        }
        if (out_bf16) {
            dst_u16[out_idx] = id_f32_to_bf16(v);
        } else {
            dst_f32[out_idx] = v;
        }
    }
}

template [[host_name("id_m4_gemm_bf16_fast_32x64")]]
kernel void id_m4_gemm_bf16_fast_impl<32, 64, 4>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    const device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_bf16_fast_64x64")]]
kernel void id_m4_gemm_bf16_fast_impl<64, 64, 4>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    const device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_bf16_fast_64x128")]]
kernel void id_m4_gemm_bf16_fast_impl<64, 128, 4>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    const device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_bf16_fast_128x64")]]
kernel void id_m4_gemm_bf16_fast_impl<128, 64, 4>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    const device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_bf16_fast_128x128")]]
kernel void id_m4_gemm_bf16_fast_impl<128, 128, 8>(
    const device uchar *, const device uchar *, const device uchar *, device uchar *,
    const device uchar *, constant IdParams &, uint);

// ============================================================================
// 2. NAX FP8 (e4m3fn + per-row f32 scale) GEMMs with exact BF16 256-entry LUT
//    C[M, N] = (X[M, K] @ W_fp8[N, K]^T) * w_scale[N] (+ bias) (+ dst)
//    Bindings: 0=x, 1=w_fp8, 2=w_scale (f32), 3=bias, 4=dst, 8=IdParams
//    Params:   a_off=x_off, b_off=w_fp8_off, c_off=scale_off, d_off=dst_off
//              extra0=x_stride (0=>k), extra1=w_stride bytes (0=>k), extra2=dst_stride (0=>n)
//              extra3/extra4 = bias byte offset (lo, hi)
//    Grid:     ((N + 63) / 64) * ((M + BM - 1) / BM), tg = 128 (4 simdgroups)
// ============================================================================
template <int BM, int BN>
kernel void id_m4_gemm_fp8_impl(
    const device uchar *x_buf [[buffer(0)]],
    const device uchar *w_fp8_buf [[buffer(1)]],
    const device uchar *w_scale_buf [[buffer(2)]],
    const device uchar *bias_buf [[buffer(3)]],
    device uchar *dst_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;

    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint m0 = (tg_lin / n_tiles) * uint(BM);
    const uint n0 = (tg_lin % n_tiles) * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);
    const uint x_stride = p.extra0 ? p.extra0 : p.k;
    const uint w_stride = p.extra1 ? p.extra1 : p.k;
    const uint dst_stride = p.extra2 ? p.extra2 : p.n;
    const ulong bias_off = id_m4_u64(p.extra3, p.extra4);

    const bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    const bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    const device uchar *x_base = x_buf + p.a_off;
    const device uchar *w_base = w_fp8_buf + p.b_off;
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.c_off);
    const device uchar *bias_base = bias_buf + bias_off;
    device uchar *dst_base = dst_buf + p.d_off;

    const device float *bias_f32 = reinterpret_cast<const device float *>(bias_base);
    const device ushort *bias_u16 = reinterpret_cast<const device ushort *>(bias_base);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_base);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_base);

    // Every finite e4m3fn value is exact in bfloat16.
    // TG: lut (512 B) + sW (8,192 B) + sX (BM=32: 4,096 B; BM=64: 8,192 B)
    // Total: 32x64 => 12,800 B; 64x64 => 16,896 B.
    threadgroup ushort lut[256];
    threadgroup uint4 sW_raw[BN * 8];
    threadgroup uint4 sX_raw[BM * 8];
    threadgroup bfloat *sW = reinterpret_cast<threadgroup bfloat *>(sW_raw);
    threadgroup bfloat *sX = reinterpret_cast<threadgroup bfloat *>(sX_raw);

    lut[tid] = id_f32_to_bf16(id_e4m3_to_f32(uchar(tid)));
    lut[tid + 128u] = id_f32_to_bf16(id_e4m3_to_f32(uchar(tid + 128u)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool w_al8 = (((ulong(w_base) | ulong(w_stride)) & 7ul) == 0ul);
    const bool direct_x =
        x_bf16 &&
        p.k >= 64u && (p.k & 63u) == 0u &&
        (x_stride & 15u) == 0u &&
        ((ulong(x_base) & 3ul) == 0ul);

    const uint lane_r = tid >> 3u;
    const uint lane8 = tid & 7u;
    const uint kc8 = lane8 * 8u;
    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);

    auto tSW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sW, dextents<int32_t, 2>(64, BN));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    if (direct_x) {
        auto tX_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(x_base + ulong(m0) * ulong(x_stride) * 2ul),
            dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
            array<int32_t, 2>{1, int32_t(x_stride)});
        auto mX0 = tX_dev.slice(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tSW), float>();
        const uint16_t cap = acc.get_capacity();
        for (uint16_t i = 0; i < cap; ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
            for (uint r_it = 0u; r_it < uint(BN) / 16u; ++r_it) {
                const uint nr = r_it * 16u + lane_r;
                if (nr < N_rem && w_al8) {
                    const uint2 w8 = *reinterpret_cast<const device uint2 *>(
                        w_base + ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8));
                    sW_raw[nr * 8u + lane8] = uint4(
                        id_m4_pack_bf16_pair(lut[w8.x & 0xFFu], lut[(w8.x >> 8u) & 0xFFu]),
                        id_m4_pack_bf16_pair(lut[(w8.x >> 16u) & 0xFFu], lut[w8.x >> 24u]),
                        id_m4_pack_bf16_pair(lut[w8.y & 0xFFu], lut[(w8.y >> 8u) & 0xFFu]),
                        id_m4_pack_bf16_pair(lut[(w8.y >> 16u) & 0xFFu], lut[w8.y >> 24u]));
                } else if (nr < N_rem) {
                    const ulong row_off = ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8);
                    sW_raw[nr * 8u + lane8] = uint4(
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 0u]], lut[w_base[row_off + 1u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 2u]], lut[w_base[row_off + 3u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 4u]], lut[w_base[row_off + 5u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 6u]], lut[w_base[row_off + 7u]]));
                } else {
                    sW_raw[nr * 8u + lane8] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mX = tX_dev.slice(int32_t(k0), 0);
            op.run(mX, tSW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(idx[0]);
            const uint m = m0 + uint(idx[1]);
            if (!inside && (m >= p.m || n >= p.n)) continue;
            float v = acc[i] * w_scale[n];
            if (has_bias) {
                v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
            }
            const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
            if (add_dst) {
                v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
                const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
                v = id_m4_silu(g) * v;
            }
            if (out_bf16) {
                dst_u16[out_idx] = id_f32_to_bf16(v);
            } else {
                dst_f32[out_idx] = v;
            }
        }
        return;
    }

    // Staged X + W path (handles f32 X, odd K, and unaligned pointers/strides).
    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_base);
    const device float *x_f32 = reinterpret_cast<const device float *>(x_base);
    const bool x_al16 = x_bf16 && (((ulong(x_base) | (ulong(x_stride) * 2ul)) & 15ul) == 0ul);

    auto tSX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sX, dextents<int32_t, 2>(64, BM));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tSX), decltype(tSW), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        const bool full_k8 = (k0 + kc8 + 8u) <= p.k;
        for (uint r_it = 0u; r_it < uint(BM) / 16u; ++r_it) {
            const uint mr = r_it * 16u + lane_r;
            if (mr < M_rem && x_al16 && full_k8) {
                const ulong x_byte = (ulong(m0 + mr) * ulong(x_stride) + ulong(k0 + kc8)) * 2ul;
                sX_raw[mr * 8u + lane8] = *reinterpret_cast<const device uint4 *>(x_base + x_byte);
            } else if (mr < M_rem && (k0 + kc8) < p.k) {
                ushort tmp[8];
                const ulong row_off = ulong(m0 + mr) * ulong(x_stride) + ulong(k0 + kc8);
                for (uint j = 0u; j < 8u; ++j) {
                    if ((k0 + kc8 + j) < p.k) {
                        tmp[j] = x_bf16 ? x_u16[row_off + j] : as_type<ushort>(bfloat(x_f32[row_off + j]));
                    } else {
                        tmp[j] = 0u;
                    }
                }
                sX_raw[mr * 8u + lane8] = uint4(
                    id_m4_pack_bf16_pair(tmp[0], tmp[1]),
                    id_m4_pack_bf16_pair(tmp[2], tmp[3]),
                    id_m4_pack_bf16_pair(tmp[4], tmp[5]),
                    id_m4_pack_bf16_pair(tmp[6], tmp[7]));
            } else {
                sX_raw[mr * 8u + lane8] = uint4(0u);
            }
        }
        for (uint r_it = 0u; r_it < uint(BN) / 16u; ++r_it) {
            const uint nr = r_it * 16u + lane_r;
            if (nr < N_rem && w_al8 && full_k8) {
                const uint2 w8 = *reinterpret_cast<const device uint2 *>(
                    w_base + ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8));
                sW_raw[nr * 8u + lane8] = uint4(
                    id_m4_pack_bf16_pair(lut[w8.x & 0xFFu], lut[(w8.x >> 8u) & 0xFFu]),
                    id_m4_pack_bf16_pair(lut[(w8.x >> 16u) & 0xFFu], lut[w8.x >> 24u]),
                    id_m4_pack_bf16_pair(lut[w8.y & 0xFFu], lut[(w8.y >> 8u) & 0xFFu]),
                    id_m4_pack_bf16_pair(lut[(w8.y >> 16u) & 0xFFu], lut[w8.y >> 24u]));
            } else if (nr < N_rem && (k0 + kc8) < p.k) {
                ushort tmp[8];
                const ulong row_off = ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8);
                for (uint j = 0u; j < 8u; ++j) {
                    tmp[j] = ((k0 + kc8 + j) < p.k) ? lut[w_base[row_off + j]] : ushort(0u);
                }
                sW_raw[nr * 8u + lane8] = uint4(
                    id_m4_pack_bf16_pair(tmp[0], tmp[1]),
                    id_m4_pack_bf16_pair(tmp[2], tmp[3]),
                    id_m4_pack_bf16_pair(tmp[4], tmp[5]),
                    id_m4_pack_bf16_pair(tmp[6], tmp[7]));
            } else {
                sW_raw[nr * 8u + lane8] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tSX, tSW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(idx[0]);
        const uint m = m0 + uint(idx[1]);
        if (!inside && (m >= p.m || n >= p.n)) continue;
        float v = acc[i] * w_scale[n];
        if (has_bias) {
            v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
        }
        const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
        if (add_dst) {
            v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
            const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            v = id_m4_silu(g) * v;
        }
        if (out_bf16) {
            dst_u16[out_idx] = id_f32_to_bf16(v);
        } else {
            dst_f32[out_idx] = v;
        }
    }
}

template [[host_name("id_m4_gemm_fp8_32x64")]]
kernel void id_m4_gemm_fp8_impl<32, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

template [[host_name("id_m4_gemm_fp8_64x64")]]
kernel void id_m4_gemm_fp8_impl<64, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

// ============================================================================
// 2b. Fast Low-TG (8.7 KB), 2D-Swizzled Direct-X FP8 NAX GEMM (zero dead sX_raw!)
//     TG memory: lut (512 B) + sW (BN * BK * 2 B = 8,192 B for 64x64 and 128x32) = 8,704 B total.
//     Requires: x_bf16, k >= BK && (k & (BK - 1)) == 0, x_stride aligned to 16, x_base aligned to 4.
//     Grid: ((N + BN - 1)/BN) * ((M + BM - 1)/BM), tg = 128 (4 simdgroups)
// ============================================================================
template <int BM, int BN, int BK>
kernel void id_m4_gemm_fp8_fast_impl(
    const device uchar *x_buf [[buffer(0)]],
    const device uchar *w_fp8_buf [[buffer(1)]],
    const device uchar *w_scale_buf [[buffer(2)]],
    const device uchar *bias_buf [[buffer(3)]],
    device uchar *dst_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;

    const uint m_tiles = (p.m + uint(BM) - 1u) / uint(BM);
    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint2 mn_t = id_m4_swizzle_mn(tg_lin, m_tiles, n_tiles);
    const uint m0 = mn_t.x * uint(BM);
    const uint n0 = mn_t.y * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);
    const uint x_stride = p.extra0 ? p.extra0 : p.k;
    const uint w_stride = p.extra1 ? p.extra1 : p.k;
    const uint dst_stride = p.extra2 ? p.extra2 : p.n;
    const ulong bias_off = id_m4_u64(p.extra3, p.extra4);

    const bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    const device uchar *x_base = x_buf + p.a_off;
    const device uchar *w_base = w_fp8_buf + p.b_off;
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.c_off);
    const device uchar *bias_base = bias_buf + bias_off;
    device uchar *dst_base = dst_buf + p.d_off;

    const device float *bias_f32 = reinterpret_cast<const device float *>(bias_base);
    const device ushort *bias_u16 = reinterpret_cast<const device ushort *>(bias_base);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_base);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_base);

    // 512 B LUT + 8,192 B sW = 8,704 B total TG memory (nearly 2x higher occupancy than staged 16.9 KB!).
    threadgroup ushort lut[256];
    threadgroup uint4 sW_raw[BN * (BK / 8)];
    threadgroup bfloat *sW = reinterpret_cast<threadgroup bfloat *>(sW_raw);
    threadgroup uint2 *sW_u2 = reinterpret_cast<threadgroup uint2 *>(sW_raw);

    lut[tid] = id_m4_e4m3_to_bf16(uchar(tid));
    lut[tid + 128u] = id_m4_e4m3_to_bf16(uchar(tid + 128u));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool w_al8 = (((ulong(w_base) | ulong(w_stride)) & 7ul) == 0ul);
    const bool w_al4 = (((ulong(w_base) | ulong(w_stride)) & 3ul) == 0ul);
    const uint lane_r = tid >> 3u;
    const uint lane8 = tid & 7u;
    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);

    auto tSW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sW, dextents<int32_t, 2>(BK, BN));
    auto tX_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(x_base + ulong(m0) * ulong(x_stride) * 2ul),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
        array<int32_t, 2>{1, int32_t(x_stride)});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = tX_dev.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tSW), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k; k0 += uint(BK)) {
        if (BK == 64) {
            const uint kc8 = lane8 * 8u;
            #pragma unroll
            for (uint r_it = 0u; r_it < uint(BN) / 16u; ++r_it) {
                const uint nr = r_it * 16u + lane_r;
                if (nr < N_rem && w_al8) {
                    const uint2 w8 = *reinterpret_cast<const device uint2 *>(
                        w_base + ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8));
                    sW_raw[nr * 8u + lane8] = uint4(
                        id_m4_pack_bf16_pair(lut[w8.x & 0xFFu], lut[(w8.x >> 8u) & 0xFFu]),
                        id_m4_pack_bf16_pair(lut[(w8.x >> 16u) & 0xFFu], lut[w8.x >> 24u]),
                        id_m4_pack_bf16_pair(lut[w8.y & 0xFFu], lut[(w8.y >> 8u) & 0xFFu]),
                        id_m4_pack_bf16_pair(lut[(w8.y >> 16u) & 0xFFu], lut[w8.y >> 24u]));
                } else if (nr < N_rem) {
                    const ulong row_off = ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc8);
                    sW_raw[nr * 8u + lane8] = uint4(
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 0u]], lut[w_base[row_off + 1u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 2u]], lut[w_base[row_off + 3u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 4u]], lut[w_base[row_off + 5u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 6u]], lut[w_base[row_off + 7u]]));
                } else {
                    sW_raw[nr * 8u + lane8] = uint4(0u);
                }
            }
        } else {
            // BK == 32: 4 FP8 bytes -> 4 BF16 (uint2) per lane
            const uint kc4 = lane8 * 4u;
            #pragma unroll
            for (uint r_it = 0u; r_it < uint(BN) / 16u; ++r_it) {
                const uint nr = r_it * 16u + lane_r;
                if (nr < N_rem && w_al4) {
                    const uint w4 = *reinterpret_cast<const device uint *>(
                        w_base + ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc4));
                    sW_u2[nr * 8u + lane8] = uint2(
                        id_m4_pack_bf16_pair(lut[w4 & 0xFFu], lut[(w4 >> 8u) & 0xFFu]),
                        id_m4_pack_bf16_pair(lut[(w4 >> 16u) & 0xFFu], lut[w4 >> 24u]));
                } else if (nr < N_rem) {
                    const ulong row_off = ulong(n0 + nr) * ulong(w_stride) + ulong(k0 + kc4);
                    sW_u2[nr * 8u + lane8] = uint2(
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 0u]], lut[w_base[row_off + 1u]]),
                        id_m4_pack_bf16_pair(lut[w_base[row_off + 2u]], lut[w_base[row_off + 3u]]));
                } else {
                    sW_u2[nr * 8u + lane8] = uint2(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = tX_dev.slice(int32_t(k0), 0);
        op.run(mX, tSW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (inside && !has_bias && !add_dst && !swiglu_dst && out_bf16) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(idx[0]);
            const uint m = m0 + uint(idx[1]);
            dst_u16[ulong(m) * ulong(dst_stride) + ulong(n)] = id_f32_to_bf16(acc[i] * w_scale[n]);
        }
        return;
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(idx[0]);
        const uint m = m0 + uint(idx[1]);
        if (!inside && (m >= p.m || n >= p.n)) continue;
        float v = acc[i] * w_scale[n];
        if (has_bias) {
            v += bias_bf16 ? id_bf16_to_f32(bias_u16[n]) : bias_f32[n];
        }
        const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
        if (add_dst) {
            v += out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        } else if (swiglu_dst) {
            const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
            v = id_m4_silu(g) * v;
        }
        if (out_bf16) {
            dst_u16[out_idx] = id_f32_to_bf16(v);
        } else {
            dst_f32[out_idx] = v;
        }
    }
}

template [[host_name("id_m4_gemm_fp8_fast_32x64")]]
kernel void id_m4_gemm_fp8_fast_impl<32, 64, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

template [[host_name("id_m4_gemm_fp8_fast_64x64")]]
kernel void id_m4_gemm_fp8_fast_impl<64, 64, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

// ============================================================================
// 3. NAX FlashAttention (D=256 for Ideogram 4.6 DiT, D=128 for Qwen3-VL)
//    Bindings: 0=q, 1=k, 2=v, 3=seg_or_mask (int*), 4=out, 8=IdParams
//    Params:   m=q_len, n=kv_len, heads, kv_heads, dim=D, scale, flags
//              a_off=q_off, b_off=k_off, c_off=v_off, d_off=out_off
//              extra0=q_row_stride (0=>heads*D), extra1=k_row_stride (0=>kv_heads*D)
//              extra2=v_row_stride (0=>kv_heads*D), extra3=out_row_stride (0=>heads*D)
//              extra4/extra5 = seg_or_mask byte offset (lo, hi)
//    Layout:   [seq, heads, D] row-major
//    Grid:     ((m + 31) / 32) * heads, tg = 128 (4 simdgroups)
// ============================================================================

static inline void id_m4_fa_softmax_32x32(
    threadgroup float *sS,
    threadgroup bfloat *sP,
    threadgroup float *sM,
    threadgroup float *sL,
    threadgroup float *sAlpha,
    threadgroup int *s_qseg,
    threadgroup atomic_uint *any_rescale,
    const device int *seg_ptr,
    const device int *mask_ptr,
    uint tid,
    uint q0,
    uint Q_rem,
    uint k0,
    uint K_rem,
    float scale_log2,
    bool causal,
    bool use_seg,
    bool use_mask,
    bool full_blk,
    uint cur_pp)
{
    const uint r = tid >> 2u;
    const uint l = tid & 3u;
    const uint c_base = l * 8u;
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(sS + r * 32u + c_base);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(sP + r * 32u + c_base);

    float4 v0, v1;
    float rmax;
    if (full_blk) {
        v0 = sS4[0] * scale_log2;
        v1 = sS4[1] * scale_log2;
        const float4 mx = max(v0, v1);
        rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
    } else {
        const int my_qseg = (use_seg && r < Q_rem) ? s_qseg[r] : 0;
        float vals[8];
        rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const uint col = c_base + c;
            const uint kp = k0 + col;
            bool ok = (r < Q_rem) && (col < K_rem);
            if (ok && causal) ok = (kp <= q0 + r);
            if (ok && use_seg) ok = (seg_ptr[kp] == my_qseg);
            else if (ok && use_mask) ok = (mask_ptr[kp] != 0);
            const float sv = ok ? (sS[r * 32u + col] * scale_log2) : -INFINITY;
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        v0 = float4(vals[0], vals[1], vals[2], vals[3]);
        v1 = float4(vals[4], vals[5], vals[6], vals[7]);
    }

    rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

    const float m_old = sM[r];
    const float m_new = max(m_old, rmax);
    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
    float4 p0, p1;
    if (full_blk) {
        p0 = exp2(v0 - m_new);
        p1 = exp2(v1 - m_new);
    } else if (m_new == -INFINITY) {
        p0 = float4(0.0f);
        p1 = float4(0.0f);
    } else {
        p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
        p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
    }
    sP4[0] = bfloat4(p0);
    sP4[1] = bfloat4(p1);

    const float4 ps4 = p0 + p1;
    float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
    psum += simd_shuffle_xor(psum, 2u);
    psum += simd_shuffle_xor(psum, 1u);

    if (l == 0u) {
        sM[r] = m_new;
        sL[r] = fma(sL[r], alpha, psum);
        sAlpha[r] = alpha;
        if (m_old != -INFINITY && m_new > m_old) {
            atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
    }
}

static inline void id_m4_fa_softmax_32x64(
    threadgroup float *sS,
    threadgroup bfloat *sP,
    threadgroup float *sM,
    threadgroup float *sL,
    threadgroup float *sAlpha,
    threadgroup int *s_qseg,
    threadgroup atomic_uint *any_rescale,
    const device int *seg_ptr,
    const device int *mask_ptr,
    uint tid,
    uint q0,
    uint Q_rem,
    uint k0,
    uint K_rem,
    float scale_log2,
    bool causal,
    bool use_seg,
    bool use_mask,
    bool full_blk,
    uint cur_pp)
{
    const uint r = tid >> 2u;
    const uint l = tid & 3u;
    const uint c_base = l * 16u;
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(sS + r * 64u + c_base);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(sP + r * 64u + c_base);

    float4 v0, v1, v2, v3;
    float rmax;
    if (full_blk) {
        v0 = sS4[0] * scale_log2;
        v1 = sS4[1] * scale_log2;
        v2 = sS4[2] * scale_log2;
        v3 = sS4[3] * scale_log2;
        const float4 mx = max(max(v0, v1), max(v2, v3));
        rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
    } else {
        const int my_qseg = (use_seg && r < Q_rem) ? s_qseg[r] : 0;
        float vals[16];
        rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            const uint col = c_base + c;
            const uint kp = k0 + col;
            bool ok = (r < Q_rem) && (col < K_rem);
            if (ok && causal) ok = (kp <= q0 + r);
            if (ok && use_seg) ok = (seg_ptr[kp] == my_qseg);
            else if (ok && use_mask) ok = (mask_ptr[kp] != 0);
            const float sv = ok ? (sS[r * 64u + col] * scale_log2) : -INFINITY;
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        v0 = float4(vals[0], vals[1], vals[2], vals[3]);
        v1 = float4(vals[4], vals[5], vals[6], vals[7]);
        v2 = float4(vals[8], vals[9], vals[10], vals[11]);
        v3 = float4(vals[12], vals[13], vals[14], vals[15]);
    }

    rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

    const float m_old = sM[r];
    const float m_new = max(m_old, rmax);
    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
    float4 p0, p1, p2, p3;
    if (full_blk) {
        p0 = exp2(v0 - m_new);
        p1 = exp2(v1 - m_new);
        p2 = exp2(v2 - m_new);
        p3 = exp2(v3 - m_new);
    } else if (m_new == -INFINITY) {
        p0 = float4(0.0f);
        p1 = float4(0.0f);
        p2 = float4(0.0f);
        p3 = float4(0.0f);
    } else {
        p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
        p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
        p2 = select(exp2(v2 - m_new), float4(0.0f), v2 == -INFINITY);
        p3 = select(exp2(v3 - m_new), float4(0.0f), v3 == -INFINITY);
    }
    sP4[0] = bfloat4(p0);
    sP4[1] = bfloat4(p1);
    sP4[2] = bfloat4(p2);
    sP4[3] = bfloat4(p3);

    const float4 ps4 = (p0 + p1) + (p2 + p3);
    float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
    psum += simd_shuffle_xor(psum, 2u);
    psum += simd_shuffle_xor(psum, 1u);

    if (l == 0u) {
        sM[r] = m_new;
        sL[r] = fma(sL[r], alpha, psum);
        sAlpha[r] = alpha;
        if (m_old != -INFINITY && m_new > m_old) {
            atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
    }
}

static inline void id_m4_fa_softmax_16x32(
    threadgroup float *sS,
    threadgroup bfloat *sP,
    threadgroup float *sM,
    threadgroup float *sL,
    threadgroup float *sAlpha,
    threadgroup int *s_qseg,
    threadgroup atomic_uint *any_rescale,
    const device int *seg_ptr,
    const device int *mask_ptr,
    uint tid,
    uint q_sub_base,
    uint q_sub_rem,
    uint qb,
    uint k0,
    uint K_rem,
    float scale_log2,
    bool causal,
    bool use_seg,
    bool use_mask)
{
    const uint r = tid >> 3u;
    const uint l = tid & 7u;
    const uint c_base = l * 4u;
    const int my_qseg = (use_seg && r < q_sub_rem) ? s_qseg[qb + r] : 0;

    float vals[4];
    float rmax = -INFINITY;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint col = c_base + c;
        const uint kp = k0 + col;
        bool ok = (r < q_sub_rem) && (col < K_rem);
        if (ok && causal) ok = (kp <= q_sub_base + r);
        if (ok && use_seg) ok = (seg_ptr[kp] == my_qseg);
        else if (ok && use_mask) ok = (mask_ptr[kp] != 0);
        const float sv = ok ? (sS[r * 32u + col] * scale_log2) : -INFINITY;
        vals[c] = sv;
        rmax = max(rmax, sv);
    }

    rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

    const float m_old = sM[r];
    const float m_new = max(m_old, rmax);
    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
    const float4 v0 = float4(vals[0], vals[1], vals[2], vals[3]);
    const float4 p0 = (m_new == -INFINITY)
        ? float4(0.0f)
        : select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
    *reinterpret_cast<threadgroup bfloat4 *>(sP + r * 32u + c_base) = bfloat4(p0);

    float psum = (p0.x + p0.y) + (p0.z + p0.w);
    psum += simd_shuffle_xor(psum, 4u);
    psum += simd_shuffle_xor(psum, 2u);
    psum += simd_shuffle_xor(psum, 1u);

    if (l == 0u) {
        sM[r] = m_new;
        sL[r] = fma(sL[r], alpha, psum);
        sAlpha[r] = alpha;
        if (m_old != -INFINITY && m_new > m_old) {
            atomic_store_explicit(&any_rescale[0], 1u, memory_order_relaxed);
        }
    }
}

static inline void id_m4_fa_stage_chunk(
    threadgroup uint4 *dst_raw,
    const device uchar *src_base,
    uint row0,
    uint rows_valid,
    uint rows_tile,
    uint head_col0,
    uint row_stride,
    bool is_bf16,
    uint tid)
{
    const device ushort *src_u16 = reinterpret_cast<const device ushort *>(src_base);
    const device float *src_f32 = reinterpret_cast<const device float *>(src_base);
    const uint lane_r = tid >> 3u;
    const uint lane8 = tid & 7u;
    const uint c0 = head_col0 + lane8 * 8u;
    for (uint r_it = 0u; r_it < rows_tile / 16u; ++r_it) {
        const uint r = r_it * 16u + lane_r;
        if (r < rows_valid) {
            const ulong row_off = ulong(row0 + r) * ulong(row_stride) + ulong(c0);
            ushort tmp[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                tmp[j] = is_bf16 ? src_u16[row_off + j] : as_type<ushort>(bfloat(src_f32[row_off + j]));
            }
            dst_raw[r * 8u + lane8] = uint4(
                id_m4_pack_bf16_pair(tmp[0], tmp[1]),
                id_m4_pack_bf16_pair(tmp[2], tmp[3]),
                id_m4_pack_bf16_pair(tmp[4], tmp[5]),
                id_m4_pack_bf16_pair(tmp[6], tmp[7]));
        } else {
            dst_raw[r * 8u + lane8] = uint4(0u);
        }
    }
}

template <int D, int BK>
kernel void id_m4_flash_attn_impl(
    const device uchar *q_buf [[buffer(0)]],
    const device uchar *k_buf [[buffer(1)]],
    const device uchar *v_buf [[buffer(2)]],
    const device uchar *seg_mask_buf [[buffer(3)]],
    device uchar *out_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.heads == 0u || p.kv_heads == 0u || p.dim != uint(D)) return;

    const uint q_tiles = (p.m + 31u) / 32u;
    const uint q_h = tg_lin / q_tiles;
    const uint q0 = (tg_lin % q_tiles) * 32u;
    if (q_h >= p.heads || q0 >= p.m) return;

    const uint Q_rem = min(32u, p.m - q0);
    const uint gqa_group = p.heads / p.kv_heads;
    const uint kv_h = q_h / (gqa_group ? gqa_group : 1u);

    const uint q_row_stride = p.extra0 ? p.extra0 : (p.heads * uint(D));
    const uint k_row_stride = p.extra1 ? p.extra1 : (p.kv_heads * uint(D));
    const uint v_row_stride = p.extra2 ? p.extra2 : (p.kv_heads * uint(D));
    const uint out_row_stride = p.extra3 ? p.extra3 : (p.heads * uint(D));
    const ulong seg_mask_off = id_m4_u64(p.extra4, p.extra5);

    const bool causal = (p.flags & ID_ATTN_CAUSAL) != 0u;
    const bool use_seg = (p.flags & ID_ATTN_USE_SEG) != 0u;
    const bool use_mask = (p.flags & ID_ATTN_USE_MASK) != 0u;
    const bool qkv_bf16 = (p.flags & ID_ATTN_QKV_BF16) != 0u;
    const bool out_bf16 = (p.flags & ID_ATTN_OUT_BF16) != 0u;

    const device uchar *q_base = q_buf + p.a_off;
    const device uchar *k_base = k_buf + p.b_off;
    const device uchar *v_base = v_buf + p.c_off;
    const device int *seg_ptr = reinterpret_cast<const device int *>(seg_mask_buf + seg_mask_off);
    const device int *mask_ptr = seg_ptr;
    device uchar *out_base = out_buf + p.d_off;
    device float *out_f32 = reinterpret_cast<device float *>(out_base);
    device ushort *out_u16 = reinterpret_cast<device ushort *>(out_base);

    if (p.n == 0u) {
        for (uint idx = tid; idx < Q_rem * uint(D); idx += 128u) {
            const uint lr = idx / uint(D);
            const uint lc = idx % uint(D);
            const ulong out_idx = ulong(q0 + lr) * ulong(out_row_stride) + ulong(q_h * uint(D) + lc);
            if (out_bf16) out_u16[out_idx] = 0u;
            else out_f32[out_idx] = 0.0f;
        }
        return;
    }

    // Static TG memory:
    //   d256 (BK=32): sS(4KB) + sP(2KB) + sQ_chunk(2KB) + sKV_chunk(4KB) + meta(520B) = 12,808 B
    //   d128 (BK=64): sS(8KB) + sP(4KB) + sQ_chunk(2KB) + sKV_chunk(4KB) + meta(520B) = 18,952 B
    threadgroup uint4 sS_raw[32 * (BK / 4)];
    threadgroup uint4 sP_raw[32 * (BK / 8)];
    threadgroup uint4 sQ_chunk_raw[16 * 8];
    threadgroup uint4 sKV_chunk_raw[32 * 8];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];
    threadgroup int s_qseg[32];
    threadgroup atomic_uint any_rescale[2];

    threadgroup float *sS = reinterpret_cast<threadgroup float *>(sS_raw);
    threadgroup bfloat *sP = reinterpret_cast<threadgroup bfloat *>(sP_raw);
    threadgroup bfloat *sQ_chunk = reinterpret_cast<threadgroup bfloat *>(sQ_chunk_raw);
    threadgroup bfloat *sKV_chunk = reinterpret_cast<threadgroup bfloat *>(sKV_chunk_raw);

    if (tid < 32u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
        if (use_seg && tid < Q_rem) {
            s_qseg[tid] = ((q0 + tid) < p.n) ? seg_ptr[q0 + tid] : -1;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_seg_lo = 0;
    int q_seg_hi = 0;
    if (use_seg) {
        q_seg_lo = s_qseg[0];
        q_seg_hi = s_qseg[0];
        for (uint i = 1u; i < Q_rem; ++i) {
            const int sg = s_qseg[i];
            q_seg_lo = min(q_seg_lo, sg);
            q_seg_hi = max(q_seg_hi, sg);
        }
    }

    const float scale_log2 = p.scale * 1.4426950408889634f;
    const uint q_pos_off = (p.n > p.m) ? (p.n - p.m) : 0u;
    const uint kv_end = (causal && !use_seg && !use_mask) ? min(p.n, q_pos_off + q0 + Q_rem) : p.n;
    const bool aligned_kv =
        qkv_bf16 &&
        (((ulong(q_base) | ulong(k_base) | ulong(v_base)) & 3ul) == 0ul) &&
        (((q_row_stride | k_row_stride | v_row_stride) & 15u) == 0u);

    if (aligned_kv) {
        auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            sS, dextents<int32_t, 2>(BK, 32));
        auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            sP, dextents<int32_t, 2>(BK, 32));

        constexpr auto desc_qk = matmul2d_descriptor(
            32, BK, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto desc_pv = matmul2d_descriptor(
            32, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
        matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

        const ulong q_row_byte = ulong(q0) * ulong(q_row_stride) * 2ul;
        const uint qh_col = q_h * uint(D);
        const uint kvh_col = kv_h * uint(D);

        auto tQ0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 0u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)),
            array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 64u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)),
            array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tK_type = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(k_base + ulong(kvh_col) * 2ul),
            dextents<int32_t, 2>(64, BK),
            array<int32_t, 2>{1, int32_t(k_row_stride)});
        auto tV_type = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(v_base + ulong(kvh_col) * 2ul),
            dextents<int32_t, 2>(64, BK),
            array<int32_t, 2>{1, int32_t(v_row_stride)});

        auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK_type), float>();
        const uint16_t capS = cS.get_capacity();
        uint cur_pp = 0u;

        if constexpr (D == 256) {
            auto tQ2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 128u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(Q_rem)),
                array<int32_t, 2>{1, int32_t(q_row_stride)});
            auto tQ3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 192u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(Q_rem)),
                array<int32_t, 2>{1, int32_t(q_row_stride)});

            auto cO0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            auto cO1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            auto cO2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            auto cO3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            const uint16_t capO = cO0.get_capacity();
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (cO0.is_valid_element(i)) {
                    cO0[i] = 0.0f;
                    cO1[i] = 0.0f;
                    cO2[i] = 0.0f;
                    cO3[i] = 0.0f;
                }
            }

            for (uint k0 = 0u; k0 < kv_end; k0 += uint(BK)) {
                const uint K_rem = min(uint(BK), kv_end - k0);
                if (use_seg || use_mask) {
                    bool any_k = false;
                    for (uint c = 0u; c < K_rem; ++c) {
                        const uint kp = k0 + c;
                        if (causal && kp > q_pos_off + q0 + Q_rem - 1u) break;
                        bool ok;
                        if (use_seg) {
                            const int sk = seg_ptr[kp];
                            ok = (q_seg_lo == q_seg_hi) ? (sk == q_seg_lo) : (sk >= q_seg_lo && sk <= q_seg_hi);
                        } else {
                            ok = (mask_ptr[kp] != 0);
                        }
                        if (ok) { any_k = true; break; }
                    }
                    if (!any_k) continue;
                }

                const ulong k_row_byte = ulong(k0) * ulong(k_row_stride) * 2ul;
                const ulong v_row_byte = ulong(k0) * ulong(v_row_stride) * 2ul;
                auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 0u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
                auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 64u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
                auto tK2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 128u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
                auto tK3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 192u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});

                #pragma unroll
                for (uint16_t i = 0; i < capS; ++i) {
                    if (cS.is_valid_element(i)) cS[i] = 0.0f;
                }
                op_qk.run(tQ0, tK0, cS);
                op_qk.run(tQ1, tK1, cS);
                op_qk.run(tQ2, tK2, cS);
                op_qk.run(tQ3, tK3, cS);
                cS.store(tS);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool full_blk =
                    !use_seg && !use_mask &&
                    (Q_rem == 32u) && (K_rem == uint(BK)) &&
                    (!causal || (k0 + uint(BK) <= q_pos_off + q0));
                id_m4_fa_softmax_32x32(
                    sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                    tid, q_pos_off + q0, Q_rem, k0, K_rem, scale_log2,
                    causal, use_seg, use_mask, full_blk, cur_pp);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
                    #pragma unroll
                    for (uint16_t i = 0; i < capO; ++i) {
                        if (!cO0.is_valid_element(i)) continue;
                        const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                        cO0[i] *= al;
                        cO1[i] *= al;
                        cO2[i] *= al;
                        cO3[i] *= al;
                    }
                }

                auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 0u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 64u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                auto tV2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 128u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                auto tV3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 192u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                op_pv.run(tP, tV0, cO0);
                op_pv.run(tP, tV1, cO1);
                op_pv.run(tP, tV2, cO2);
                op_pv.run(tP, tV3, cO3);
                cur_pp ^= 1u;
            }

            for (uint16_t i = 0; i < capO; ++i) {
                if (!cO0.is_valid_element(i)) continue;
                auto idx = cO0.get_multidimensional_index(i);
                const uint lr = uint(idx[1]);
                const uint lc = uint(idx[0]);
                if (lr >= Q_rem) continue;
                const float l_sum = sL[lr];
                const ulong row_base = ulong(q0 + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
                const float o0 = (l_sum > 0.0f) ? (cO0[i] / l_sum) : 0.0f;
                const float o1 = (l_sum > 0.0f) ? (cO1[i] / l_sum) : 0.0f;
                const float o2 = (l_sum > 0.0f) ? (cO2[i] / l_sum) : 0.0f;
                const float o3 = (l_sum > 0.0f) ? (cO3[i] / l_sum) : 0.0f;
                if (out_bf16) {
                    out_u16[row_base + 0u] = id_f32_to_bf16(o0);
                    out_u16[row_base + 64u] = id_f32_to_bf16(o1);
                    out_u16[row_base + 128u] = id_f32_to_bf16(o2);
                    out_u16[row_base + 192u] = id_f32_to_bf16(o3);
                } else {
                    out_f32[row_base + 0u] = o0;
                    out_f32[row_base + 64u] = o1;
                    out_f32[row_base + 128u] = o2;
                    out_f32[row_base + 192u] = o3;
                }
            }
        } else {
            // D == 128, BK == 64
            auto cO0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            auto cO1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
            const uint16_t capO = cO0.get_capacity();
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (cO0.is_valid_element(i)) {
                    cO0[i] = 0.0f;
                    cO1[i] = 0.0f;
                }
            }

            for (uint k0 = 0u; k0 < kv_end; k0 += uint(BK)) {
                const uint K_rem = min(uint(BK), kv_end - k0);
                if (use_seg || use_mask) {
                    bool any_k = false;
                    for (uint c = 0u; c < K_rem; ++c) {
                        const uint kp = k0 + c;
                        if (causal && kp > q_pos_off + q0 + Q_rem - 1u) break;
                        bool ok;
                        if (use_seg) {
                            const int sk = seg_ptr[kp];
                            ok = (q_seg_lo == q_seg_hi) ? (sk == q_seg_lo) : (sk >= q_seg_lo && sk <= q_seg_hi);
                        } else {
                            ok = (mask_ptr[kp] != 0);
                        }
                        if (ok) { any_k = true; break; }
                    }
                    if (!any_k) continue;
                }

                const ulong k_row_byte = ulong(k0) * ulong(k_row_stride) * 2ul;
                const ulong v_row_byte = ulong(k0) * ulong(v_row_stride) * 2ul;
                auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 0u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
                auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 64u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});

                #pragma unroll
                for (uint16_t i = 0; i < capS; ++i) {
                    if (cS.is_valid_element(i)) cS[i] = 0.0f;
                }
                op_qk.run(tQ0, tK0, cS);
                op_qk.run(tQ1, tK1, cS);
                cS.store(tS);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool full_blk =
                    !use_seg && !use_mask &&
                    (Q_rem == 32u) && (K_rem == uint(BK)) &&
                    (!causal || (k0 + uint(BK) <= q_pos_off + q0));
                id_m4_fa_softmax_32x64(
                    sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                    tid, q_pos_off + q0, Q_rem, k0, K_rem, scale_log2,
                    causal, use_seg, use_mask, full_blk, cur_pp);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
                    #pragma unroll
                    for (uint16_t i = 0; i < capO; ++i) {
                        if (!cO0.is_valid_element(i)) continue;
                        const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                        cO0[i] *= al;
                        cO1[i] *= al;
                    }
                }

                auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 0u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 64u) * 2ul),
                    dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
                op_pv.run(tP, tV0, cO0);
                op_pv.run(tP, tV1, cO1);
                cur_pp ^= 1u;
            }

            for (uint16_t i = 0; i < capO; ++i) {
                if (!cO0.is_valid_element(i)) continue;
                auto idx = cO0.get_multidimensional_index(i);
                const uint lr = uint(idx[1]);
                const uint lc = uint(idx[0]);
                if (lr >= Q_rem) continue;
                const float l_sum = sL[lr];
                const ulong row_base = ulong(q0 + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
                const float o0 = (l_sum > 0.0f) ? (cO0[i] / l_sum) : 0.0f;
                const float o1 = (l_sum > 0.0f) ? (cO1[i] / l_sum) : 0.0f;
                if (out_bf16) {
                    out_u16[row_base + 0u] = id_f32_to_bf16(o0);
                    out_u16[row_base + 64u] = id_f32_to_bf16(o1);
                } else {
                    out_f32[row_base + 0u] = o0;
                    out_f32[row_base + 64u] = o1;
                }
            }
        }
        return;
    }

    // Fallback TG-staged path (BQ_F=16, BK_F=32, K_D=64) for f32 Q/K/V or unaligned bf16 pointers/strides.
    auto tS_f = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        sS, dextents<int32_t, 2>(32, 16));
    auto tP_f = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sP, dextents<int32_t, 2>(32, 16));
    auto tQ_f = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sQ_chunk, dextents<int32_t, 2>(64, 16));
    auto tKV_f = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sKV_chunk, dextents<int32_t, 2>(64, 32));

    constexpr auto desc_qk_f = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv_f = matmul2d_descriptor(
        16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk_f, execution_simdgroups<4>> op_qk_f;
    matmul2d<desc_pv_f, execution_simdgroups<4>> op_pv_f;

    auto cS_f = op_qk_f.template get_destination_cooperative_tensor<decltype(tQ_f), decltype(tKV_f), float>();
    const uint16_t capS_f = cS_f.get_capacity();
    const uint qh_col = q_h * uint(D);
    const uint kvh_col = kv_h * uint(D);

    for (uint qb = 0u; qb < Q_rem; qb += 16u) {
        const uint q_sub_base = q0 + qb;
        const uint q_sub_rem = min(16u, Q_rem - qb);
        const uint kv_sub_end = (causal && !use_seg && !use_mask) ? min(p.n, q_pos_off + q_sub_base + q_sub_rem) : p.n;

        if (tid < 16u) {
            sM[tid] = -INFINITY;
            sL[tid] = 0.0f;
            sAlpha[tid] = 0.0f;
        }
        if (tid == 0u) atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (D == 256) {
            auto cO0 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            auto cO1 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            auto cO2 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            auto cO3 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            const uint16_t capO_f = cO0.get_capacity();
            for (uint16_t i = 0; i < capO_f; ++i) {
                if (cO0.is_valid_element(i)) {
                    cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f;
                }
            }

            for (uint k0 = 0u; k0 < kv_sub_end; k0 += 32u) {
                const uint K_rem = min(32u, kv_sub_end - k0);
                for (uint16_t i = 0; i < capS_f; ++i) {
                    if (cS_f.is_valid_element(i)) cS_f[i] = 0.0f;
                }
                for (uint kd = 0u; kd < 256u; kd += 64u) {
                    id_m4_fa_stage_chunk(sQ_chunk_raw, q_base, q_sub_base, q_sub_rem, 16u, qh_col + kd, q_row_stride, qkv_bf16, tid);
                    id_m4_fa_stage_chunk(sKV_chunk_raw, k_base, k0, K_rem, 32u, kvh_col + kd, k_row_stride, qkv_bf16, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    op_qk_f.run(tQ_f, tKV_f, cS_f);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                cS_f.store(tS_f);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_softmax_16x32(
                    sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                    tid, q_pos_off + q_sub_base, q_sub_rem, qb, k0, K_rem, scale_log2,
                    causal, use_seg, use_mask);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&any_rescale[0], memory_order_relaxed) != 0u) {
                    for (uint16_t i = 0; i < capO_f; ++i) {
                        if (!cO0.is_valid_element(i)) continue;
                        const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                        cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
                    }
                }

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 0u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
                op_pv_f.run(tP_f, tKV_f, cO0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 64u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_pv_f.run(tP_f, tKV_f, cO1);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 128u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_pv_f.run(tP_f, tKV_f, cO2);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 192u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_pv_f.run(tP_f, tKV_f, cO3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint16_t i = 0; i < capO_f; ++i) {
                if (!cO0.is_valid_element(i)) continue;
                auto idx = cO0.get_multidimensional_index(i);
                const uint lr = uint(idx[1]);
                const uint lc = uint(idx[0]);
                if (lr >= q_sub_rem) continue;
                const float l_sum = sL[lr];
                const ulong row_base = ulong(q_sub_base + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
                const float o0 = (l_sum > 0.0f) ? (cO0[i] / l_sum) : 0.0f;
                const float o1 = (l_sum > 0.0f) ? (cO1[i] / l_sum) : 0.0f;
                const float o2 = (l_sum > 0.0f) ? (cO2[i] / l_sum) : 0.0f;
                const float o3 = (l_sum > 0.0f) ? (cO3[i] / l_sum) : 0.0f;
                if (out_bf16) {
                    out_u16[row_base + 0u] = id_f32_to_bf16(o0);
                    out_u16[row_base + 64u] = id_f32_to_bf16(o1);
                    out_u16[row_base + 128u] = id_f32_to_bf16(o2);
                    out_u16[row_base + 192u] = id_f32_to_bf16(o3);
                } else {
                    out_f32[row_base + 0u] = o0;
                    out_f32[row_base + 64u] = o1;
                    out_f32[row_base + 128u] = o2;
                    out_f32[row_base + 192u] = o3;
                }
            }
        } else {
            // D == 128
            auto cO0 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            auto cO1 = op_pv_f.template get_destination_cooperative_tensor<decltype(tP_f), decltype(tKV_f), float>();
            const uint16_t capO_f = cO0.get_capacity();
            for (uint16_t i = 0; i < capO_f; ++i) {
                if (cO0.is_valid_element(i)) {
                    cO0[i] = 0.0f; cO1[i] = 0.0f;
                }
            }

            for (uint k0 = 0u; k0 < kv_sub_end; k0 += 32u) {
                const uint K_rem = min(32u, kv_sub_end - k0);
                for (uint16_t i = 0; i < capS_f; ++i) {
                    if (cS_f.is_valid_element(i)) cS_f[i] = 0.0f;
                }
                for (uint kd = 0u; kd < 128u; kd += 64u) {
                    id_m4_fa_stage_chunk(sQ_chunk_raw, q_base, q_sub_base, q_sub_rem, 16u, qh_col + kd, q_row_stride, qkv_bf16, tid);
                    id_m4_fa_stage_chunk(sKV_chunk_raw, k_base, k0, K_rem, 32u, kvh_col + kd, k_row_stride, qkv_bf16, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    op_qk_f.run(tQ_f, tKV_f, cS_f);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                cS_f.store(tS_f);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_softmax_16x32(
                    sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                    tid, q_pos_off + q_sub_base, q_sub_rem, qb, k0, K_rem, scale_log2,
                    causal, use_seg, use_mask);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&any_rescale[0], memory_order_relaxed) != 0u) {
                    for (uint16_t i = 0; i < capO_f; ++i) {
                        if (!cO0.is_valid_element(i)) continue;
                        const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                        cO0[i] *= al; cO1[i] *= al;
                    }
                }

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 0u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
                op_pv_f.run(tP_f, tKV_f, cO0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                id_m4_fa_stage_chunk(sKV_chunk_raw, v_base, k0, K_rem, 32u, kvh_col + 64u, v_row_stride, qkv_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_pv_f.run(tP_f, tKV_f, cO1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint16_t i = 0; i < capO_f; ++i) {
                if (!cO0.is_valid_element(i)) continue;
                auto idx = cO0.get_multidimensional_index(i);
                const uint lr = uint(idx[1]);
                const uint lc = uint(idx[0]);
                if (lr >= q_sub_rem) continue;
                const float l_sum = sL[lr];
                const ulong row_base = ulong(q_sub_base + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
                const float o0 = (l_sum > 0.0f) ? (cO0[i] / l_sum) : 0.0f;
                const float o1 = (l_sum > 0.0f) ? (cO1[i] / l_sum) : 0.0f;
                if (out_bf16) {
                    out_u16[row_base + 0u] = id_f32_to_bf16(o0);
                    out_u16[row_base + 64u] = id_f32_to_bf16(o1);
                } else {
                    out_f32[row_base + 0u] = o0;
                    out_f32[row_base + 64u] = o1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("id_m4_flash_attn_d256")]]
kernel void id_m4_flash_attn_impl<256, 32>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

template [[host_name("id_m4_flash_attn_d128")]]
kernel void id_m4_flash_attn_impl<128, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

// ============================================================================
// 4. Dedicated Zero-Fallback Fast NAX FlashAttention
//    - D=256, BQ=32, BK=64 (12,808 B TG mem — 2x fewer KV steps/barriers vs BK=32!)
//    - D=128, BQ=32, BK=64 (12,808 B TG mem — zero dead staged buffers!)
//    - D=512, BQ=16, BK=64 (6,536 B TG mem — Flux2 VAE mid_attn_1 ~45x speedup!)
// ============================================================================
static inline void id_m4_fa_softmax_16x64(
    threadgroup float *sS,
    threadgroup bfloat *sP,
    threadgroup float *sM,
    threadgroup float *sL,
    threadgroup float *sAlpha,
    threadgroup int *s_qseg,
    threadgroup atomic_uint *any_rescale,
    const device int *seg_ptr,
    const device int *mask_ptr,
    uint tid,
    uint q0,
    uint Q_rem,
    uint k0,
    uint K_rem,
    float scale_log2,
    bool causal,
    bool use_seg,
    bool use_mask,
    bool full_blk,
    uint cur_pp)
{
    const uint r = tid >> 3u;
    const uint l = tid & 7u;
    const uint c_base = l * 8u;
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(sS + r * 64u + c_base);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(sP + r * 64u + c_base);

    float4 v0, v1;
    float rmax;
    if (full_blk) {
        v0 = sS4[0] * scale_log2;
        v1 = sS4[1] * scale_log2;
        const float4 mx = max(v0, v1);
        rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
    } else {
        const int my_qseg = (use_seg && r < Q_rem) ? s_qseg[r] : 0;
        float vals[8];
        rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const uint col = c_base + c;
            const uint kp = k0 + col;
            bool ok = (r < Q_rem) && (col < K_rem);
            if (ok && causal) ok = (kp <= q0 + r);
            if (ok && use_seg) ok = (seg_ptr[kp] == my_qseg);
            else if (ok && use_mask) ok = (mask_ptr[kp] != 0);
            const float sv = ok ? (sS[r * 64u + col] * scale_log2) : -INFINITY;
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        v0 = float4(vals[0], vals[1], vals[2], vals[3]);
        v1 = float4(vals[4], vals[5], vals[6], vals[7]);
    }

    rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

    const float m_old = sM[r];
    const float m_new = max(m_old, rmax);
    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
    float4 p0, p1;
    if (full_blk) {
        p0 = exp2(v0 - m_new);
        p1 = exp2(v1 - m_new);
    } else if (m_new == -INFINITY) {
        p0 = float4(0.0f);
        p1 = float4(0.0f);
    } else {
        p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
        p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
    }
    sP4[0] = bfloat4(p0);
    sP4[1] = bfloat4(p1);

    const float4 ps4 = p0 + p1;
    float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
    psum += simd_shuffle_xor(psum, 4u);
    psum += simd_shuffle_xor(psum, 2u);
    psum += simd_shuffle_xor(psum, 1u);

    if (l == 0u) {
        sM[r] = m_new;
        sL[r] = fma(sL[r], alpha, psum);
        sAlpha[r] = alpha;
        if (m_old != -INFINITY && m_new > m_old) {
            atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
    }
}

template <int D, int BQ, int BK>
kernel void id_m4_flash_attn_fast_impl(
    const device uchar *q_buf [[buffer(0)]],
    const device uchar *k_buf [[buffer(1)]],
    const device uchar *v_buf [[buffer(2)]],
    const device uchar *seg_mask_buf [[buffer(3)]],
    device uchar *out_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.heads == 0u || p.kv_heads == 0u || p.dim != uint(D)) return;

    const uint q_tiles = (p.m + uint(BQ) - 1u) / uint(BQ);
    const uint q_h = tg_lin / q_tiles;
    const uint q0 = (tg_lin % q_tiles) * uint(BQ);
    if (q_h >= p.heads || q0 >= p.m) return;

    const uint Q_rem = min(uint(BQ), p.m - q0);
    const uint gqa_group = p.heads / p.kv_heads;
    const uint kv_h = min(p.kv_heads - 1u, q_h / (gqa_group ? gqa_group : 1u));

    const uint q_row_stride = p.extra0 ? p.extra0 : (p.heads * uint(D));
    const uint k_row_stride = p.extra1 ? p.extra1 : (p.kv_heads * uint(D));
    const uint v_row_stride = p.extra2 ? p.extra2 : (p.kv_heads * uint(D));
    const uint out_row_stride = p.extra3 ? p.extra3 : (p.heads * uint(D));
    const ulong seg_mask_off = id_m4_u64(p.extra4, p.extra5);

    const bool causal = (p.flags & ID_ATTN_CAUSAL) != 0u;
    const bool use_seg = (p.flags & ID_ATTN_USE_SEG) != 0u;
    const bool use_mask = (p.flags & ID_ATTN_USE_MASK) != 0u;
    const bool out_bf16 = (p.flags & ID_ATTN_OUT_BF16) != 0u;

    const device uchar *q_base = q_buf + p.a_off;
    const device uchar *k_base = k_buf + p.b_off;
    const device uchar *v_base = v_buf + p.c_off;
    const device int *seg_ptr = reinterpret_cast<const device int *>(seg_mask_buf + seg_mask_off);
    const device int *mask_ptr = seg_ptr;
    device uchar *out_base = out_buf + p.d_off;
    device float *out_f32 = reinterpret_cast<device float *>(out_base);
    device ushort *out_u16 = reinterpret_cast<device ushort *>(out_base);

    if (p.n == 0u) {
        for (uint idx = tid; idx < Q_rem * uint(D); idx += 128u) {
            const uint lr = idx / uint(D);
            const uint lc = idx % uint(D);
            const ulong out_idx = ulong(q0 + lr) * ulong(out_row_stride) + ulong(q_h * uint(D) + lc);
            if (out_bf16) out_u16[out_idx] = 0u;
            else out_f32[out_idx] = 0.0f;
        }
        return;
    }

    threadgroup uint4 sS_raw[BQ * (BK / 4)];
    threadgroup uint4 sP_raw[BQ * (BK / 8)];
    threadgroup float sM[BQ];
    threadgroup float sL[BQ];
    threadgroup float sAlpha[BQ];
    threadgroup int s_qseg[BQ];
    threadgroup atomic_uint any_rescale[2];

    threadgroup float *sS = reinterpret_cast<threadgroup float *>(sS_raw);
    threadgroup bfloat *sP = reinterpret_cast<threadgroup bfloat *>(sP_raw);

    if (tid < uint(BQ)) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
        if (use_seg && tid < Q_rem) {
            s_qseg[tid] = ((q0 + tid) < p.n) ? seg_ptr[q0 + tid] : -1;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_seg_lo = 0;
    int q_seg_hi = 0;
    if (use_seg) {
        q_seg_lo = s_qseg[0];
        q_seg_hi = s_qseg[0];
        for (uint i = 1u; i < Q_rem; ++i) {
            const int sg = s_qseg[i];
            q_seg_lo = min(q_seg_lo, sg);
            q_seg_hi = max(q_seg_hi, sg);
        }
    }

    const float scale_log2 = p.scale * 1.4426950408889634f;
    const uint q_pos_off = (p.n > p.m) ? (p.n - p.m) : 0u;
    const uint kv_end = (causal && !use_seg && !use_mask) ? min(p.n, q_pos_off + q0 + Q_rem) : p.n;

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        sS, dextents<int32_t, 2>(BK, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        sP, dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    const ulong q_row_byte = ulong(q0) * ulong(q_row_stride) * 2ul;
    const uint qh_col = q_h * uint(D);
    const uint kvh_col = kv_h * uint(D);

    auto tQ_type = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(q_base + q_row_byte + ulong(qh_col) * 2ul),
        dextents<int32_t, 2>(64, int32_t(Q_rem)),
        array<int32_t, 2>{1, int32_t(q_row_stride)});
    auto tK_type = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(k_base + ulong(kvh_col) * 2ul),
        dextents<int32_t, 2>(64, BK),
        array<int32_t, 2>{1, int32_t(k_row_stride)});
    auto tV_type = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(v_base + ulong(kvh_col) * 2ul),
        dextents<int32_t, 2>(64, BK),
        array<int32_t, 2>{1, int32_t(v_row_stride)});

    auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ_type), decltype(tK_type), float>();
    const uint16_t capS = cS.get_capacity();
    uint cur_pp = 0u;

    if constexpr (D == 128) {
        auto tQ0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 0u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 64u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto cO0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        const uint16_t capO = cO0.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < capO; ++i) {
            if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
        }
        for (uint k0 = 0u; k0 < kv_end; k0 += uint(BK)) {
            const uint K_rem = min(uint(BK), kv_end - k0);
            if (use_seg || use_mask) {
                bool any_k = false;
                for (uint c = 0u; c < K_rem; ++c) {
                    const uint kp = k0 + c;
                    if (causal && kp > q_pos_off + q0 + Q_rem - 1u) break;
                    bool ok = use_seg
                        ? ((q_seg_lo == q_seg_hi) ? (seg_ptr[kp] == q_seg_lo) : (seg_ptr[kp] >= q_seg_lo && seg_ptr[kp] <= q_seg_hi))
                        : (mask_ptr[kp] != 0);
                    if (ok) { any_k = true; break; }
                }
                if (!any_k) continue;
            }
            const ulong k_row_byte = ulong(k0) * ulong(k_row_stride) * 2ul;
            const ulong v_row_byte = ulong(k0) * ulong(v_row_stride) * 2ul;
            #pragma unroll
            for (uint16_t i = 0; i < capS; ++i) { if (cS.is_valid_element(i)) cS[i] = 0.0f; }
            auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 0u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 64u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            op_qk.run(tQ0, tK0, cS);
            op_qk.run(tQ1, tK1, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool full_blk = !use_seg && !use_mask && (Q_rem == uint(BQ)) && (K_rem == uint(BK)) && (!causal || (k0 + uint(BK) <= q_pos_off + q0));
            id_m4_fa_softmax_32x64(
                sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                tid, q_pos_off + q0, Q_rem, k0, K_rem, scale_log2, causal, use_seg, use_mask, full_blk, cur_pp);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
                #pragma unroll
                for (uint16_t i = 0; i < capO; ++i) {
                    if (!cO0.is_valid_element(i)) continue;
                    const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                    cO0[i] *= al; cO1[i] *= al;
                }
            }
            auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 0u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 64u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            op_pv.run(tP, tV0, cO0);
            op_pv.run(tP, tV1, cO1);
            cur_pp ^= 1u;
        }
        for (uint16_t i = 0; i < capO; ++i) {
            if (!cO0.is_valid_element(i)) continue;
            auto idx = cO0.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr >= Q_rem) continue;
            const float l_sum = sL[lr];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const ulong row_base = ulong(q0 + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
            if (out_bf16) {
                out_u16[row_base + 0u] = id_f32_to_bf16(cO0[i] * inv_l);
                out_u16[row_base + 64u] = id_f32_to_bf16(cO1[i] * inv_l);
            } else {
                out_f32[row_base + 0u] = cO0[i] * inv_l;
                out_f32[row_base + 64u] = cO1[i] * inv_l;
            }
        }
    } else if constexpr (D == 256) {
        auto tQ0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 0u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 64u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 128u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(q_base + q_row_byte + ulong(qh_col + 192u) * 2ul),
            dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto cO0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        const uint16_t capO = cO0.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < capO; ++i) {
            if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f; }
        }
        for (uint k0 = 0u; k0 < kv_end; k0 += uint(BK)) {
            const uint K_rem = min(uint(BK), kv_end - k0);
            if (use_seg || use_mask) {
                bool any_k = false;
                for (uint c = 0u; c < K_rem; ++c) {
                    const uint kp = k0 + c;
                    if (causal && kp > q_pos_off + q0 + Q_rem - 1u) break;
                    bool ok = use_seg
                        ? ((q_seg_lo == q_seg_hi) ? (seg_ptr[kp] == q_seg_lo) : (seg_ptr[kp] >= q_seg_lo && seg_ptr[kp] <= q_seg_hi))
                        : (mask_ptr[kp] != 0);
                    if (ok) { any_k = true; break; }
                }
                if (!any_k) continue;
            }
            const ulong k_row_byte = ulong(k0) * ulong(k_row_stride) * 2ul;
            const ulong v_row_byte = ulong(k0) * ulong(v_row_stride) * 2ul;
            #pragma unroll
            for (uint16_t i = 0; i < capS; ++i) { if (cS.is_valid_element(i)) cS[i] = 0.0f; }
            auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 0u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 64u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 128u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 192u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            op_qk.run(tQ0, tK0, cS);
            op_qk.run(tQ1, tK1, cS);
            op_qk.run(tQ2, tK2, cS);
            op_qk.run(tQ3, tK3, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool full_blk = !use_seg && !use_mask && (Q_rem == uint(BQ)) && (K_rem == uint(BK)) && (!causal || (k0 + uint(BK) <= q_pos_off + q0));
            id_m4_fa_softmax_32x64(
                sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                tid, q_pos_off + q0, Q_rem, k0, K_rem, scale_log2, causal, use_seg, use_mask, full_blk, cur_pp);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
                #pragma unroll
                for (uint16_t i = 0; i < capO; ++i) {
                    if (!cO0.is_valid_element(i)) continue;
                    const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                    cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
                }
            }
            auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 0u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 64u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 128u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                (device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 192u) * 2ul),
                dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            op_pv.run(tP, tV0, cO0);
            op_pv.run(tP, tV1, cO1);
            op_pv.run(tP, tV2, cO2);
            op_pv.run(tP, tV3, cO3);
            cur_pp ^= 1u;
        }
        for (uint16_t i = 0; i < capO; ++i) {
            if (!cO0.is_valid_element(i)) continue;
            auto idx = cO0.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr >= Q_rem) continue;
            const float l_sum = sL[lr];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const ulong row_base = ulong(q0 + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
            if (out_bf16) {
                out_u16[row_base + 0u] = id_f32_to_bf16(cO0[i] * inv_l);
                out_u16[row_base + 64u] = id_f32_to_bf16(cO1[i] * inv_l);
                out_u16[row_base + 128u] = id_f32_to_bf16(cO2[i] * inv_l);
                out_u16[row_base + 192u] = id_f32_to_bf16(cO3[i] * inv_l);
            } else {
                out_f32[row_base + 0u] = cO0[i] * inv_l;
                out_f32[row_base + 64u] = cO1[i] * inv_l;
                out_f32[row_base + 128u] = cO2[i] * inv_l;
                out_f32[row_base + 192u] = cO3[i] * inv_l;
            }
        }
    } else {
        // D == 512 (BQ=16, BK=64) — Flux2 VAE mid_attn_1
        auto tQ0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 0u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 64u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 128u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 192u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ4 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 256u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ5 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 320u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ6 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 384u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});
        auto tQ7 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(q_base + q_row_byte + ulong(qh_col + 448u) * 2ul), dextents<int32_t, 2>(64, int32_t(Q_rem)), array<int32_t, 2>{1, int32_t(q_row_stride)});

        auto cO0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO4 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO5 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO6 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        auto cO7 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_type), float>();
        const uint16_t capO = cO0.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < capO; ++i) {
            if (cO0.is_valid_element(i)) {
                cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f;
                cO4[i] = 0.0f; cO5[i] = 0.0f; cO6[i] = 0.0f; cO7[i] = 0.0f;
            }
        }
        for (uint k0 = 0u; k0 < kv_end; k0 += uint(BK)) {
            const uint K_rem = min(uint(BK), kv_end - k0);
            if (use_seg || use_mask) {
                bool any_k = false;
                for (uint c = 0u; c < K_rem; ++c) {
                    const uint kp = k0 + c;
                    if (causal && kp > q_pos_off + q0 + Q_rem - 1u) break;
                    bool ok = use_seg
                        ? ((q_seg_lo == q_seg_hi) ? (seg_ptr[kp] == q_seg_lo) : (seg_ptr[kp] >= q_seg_lo && seg_ptr[kp] <= q_seg_hi))
                        : (mask_ptr[kp] != 0);
                    if (ok) { any_k = true; break; }
                }
                if (!any_k) continue;
            }
            const ulong k_row_byte = ulong(k0) * ulong(k_row_stride) * 2ul;
            const ulong v_row_byte = ulong(k0) * ulong(v_row_stride) * 2ul;
            #pragma unroll
            for (uint16_t i = 0; i < capS; ++i) { if (cS.is_valid_element(i)) cS[i] = 0.0f; }
            auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 0u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 64u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 128u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 192u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK4 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 256u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK5 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 320u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK6 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 384u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            auto tK7 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(k_base + k_row_byte + ulong(kvh_col + 448u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(k_row_stride)});
            op_qk.run(tQ0, tK0, cS);
            op_qk.run(tQ1, tK1, cS);
            op_qk.run(tQ2, tK2, cS);
            op_qk.run(tQ3, tK3, cS);
            op_qk.run(tQ4, tK4, cS);
            op_qk.run(tQ5, tK5, cS);
            op_qk.run(tQ6, tK6, cS);
            op_qk.run(tQ7, tK7, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool full_blk = !use_seg && !use_mask && (Q_rem == uint(BQ)) && (K_rem == uint(BK)) && (!causal || (k0 + uint(BK) <= q_pos_off + q0));
            id_m4_fa_softmax_16x64(
                sS, sP, sM, sL, sAlpha, s_qseg, any_rescale, seg_ptr, mask_ptr,
                tid, q_pos_off + q0, Q_rem, k0, K_rem, scale_log2, causal, use_seg, use_mask, full_blk, cur_pp);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
                #pragma unroll
                for (uint16_t i = 0; i < capO; ++i) {
                    if (!cO0.is_valid_element(i)) continue;
                    const float al = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                    cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
                    cO4[i] *= al; cO5[i] *= al; cO6[i] *= al; cO7[i] *= al;
                }
            }
            auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 0u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 64u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV2 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 128u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV3 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 192u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV4 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 256u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV5 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 320u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV6 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 384u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            auto tV7 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)(v_base + v_row_byte + ulong(kvh_col + 448u) * 2ul), dextents<int32_t, 2>(64, int32_t(K_rem)), array<int32_t, 2>{1, int32_t(v_row_stride)});
            op_pv.run(tP, tV0, cO0);
            op_pv.run(tP, tV1, cO1);
            op_pv.run(tP, tV2, cO2);
            op_pv.run(tP, tV3, cO3);
            op_pv.run(tP, tV4, cO4);
            op_pv.run(tP, tV5, cO5);
            op_pv.run(tP, tV6, cO6);
            op_pv.run(tP, tV7, cO7);
            cur_pp ^= 1u;
        }
        for (uint16_t i = 0; i < capO; ++i) {
            if (!cO0.is_valid_element(i)) continue;
            auto idx = cO0.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr >= Q_rem) continue;
            const float l_sum = sL[lr];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const ulong row_base = ulong(q0 + lr) * ulong(out_row_stride) + ulong(qh_col + lc);
            if (out_bf16) {
                out_u16[row_base + 0u] = id_f32_to_bf16(cO0[i] * inv_l);
                out_u16[row_base + 64u] = id_f32_to_bf16(cO1[i] * inv_l);
                out_u16[row_base + 128u] = id_f32_to_bf16(cO2[i] * inv_l);
                out_u16[row_base + 192u] = id_f32_to_bf16(cO3[i] * inv_l);
                out_u16[row_base + 256u] = id_f32_to_bf16(cO4[i] * inv_l);
                out_u16[row_base + 320u] = id_f32_to_bf16(cO5[i] * inv_l);
                out_u16[row_base + 384u] = id_f32_to_bf16(cO6[i] * inv_l);
                out_u16[row_base + 448u] = id_f32_to_bf16(cO7[i] * inv_l);
            } else {
                out_f32[row_base + 0u] = cO0[i] * inv_l;
                out_f32[row_base + 64u] = cO1[i] * inv_l;
                out_f32[row_base + 128u] = cO2[i] * inv_l;
                out_f32[row_base + 192u] = cO3[i] * inv_l;
                out_f32[row_base + 256u] = cO4[i] * inv_l;
                out_f32[row_base + 320u] = cO5[i] * inv_l;
                out_f32[row_base + 384u] = cO6[i] * inv_l;
                out_f32[row_base + 448u] = cO7[i] * inv_l;
            }
        }
    }
}

template [[host_name("id_m4_flash_attn_fast_d128")]]
kernel void id_m4_flash_attn_fast_impl<128, 32, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

template [[host_name("id_m4_flash_attn_fast_d256")]]
kernel void id_m4_flash_attn_fast_impl<256, 32, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

template [[host_name("id_m4_flash_attn_fast_d512")]]
kernel void id_m4_flash_attn_fast_impl<512, 16, 64>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint, uint);

#endif // __METAL_VERSION__ >= 400
