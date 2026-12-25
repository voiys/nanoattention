// MSL 4.0 MetalPerformancePrimitives (MPP) matmul2d kernels for Apple10 / M5 (NAX).
// Appended after gpu.source by fm_open_hybrid only when Metal 4 + MPP are enabled;
// MK, MKX, MKMat, MK_ROUND_BF16, MK_ROUND_OUT, mk_bf16, mk_sigmoid are already defined.
// All threadgroup arrays are alignas(16), declared in kernel bodies, and <= 24 KB total.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ---- Shared helpers --------------------------------------------------------

template <uint SDTYPE>
inline float m4_load_sb_f32(device const uchar *buf, ulong byte_off) {
    const ushort h = *reinterpret_cast<device const ushort *>(buf + byte_off);
    return (SDTYPE == 1u)
        ? float(as_type<half>(h))
        : as_type<float>(uint(h) << 16u);
}

inline float m4_load_sb_dyn(device const uchar *buf, ulong byte_off, uint dtype) {
    const ushort h = *reinterpret_cast<device const ushort *>(buf + byte_off);
    return (dtype == 1u)
        ? float(as_type<half>(h))
        : as_type<float>(uint(h) << 16u);
}

template <typename CoopT>
inline void m4_zero_coop(thread CoopT &acc) {
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
}

template <typename CoopT>
inline void m4_store_linear(
    thread CoopT &acc, device float *arena,
    uint y_off, uint ys, uint row0, uint m0, uint n0, uint M, uint N, uint row_sub_off,
    bool round_out)
{
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gn = n0 + uint(idx[0]);
        const uint lm = m0 + row_sub_off + uint(idx[1]);
        if (lm < M && gn < N) {
            const float v = acc[i];
            arena[ulong(y_off) + ulong(row0 + lm) * ulong(ys) + ulong(gn)] = round_out ? mk_bf16(v) : v;
        }
    }
}

// ============================================================================
// A. Cast & unpack helpers
// ============================================================================

// Cast FP32 activations [M, K] -> packed T [M_pad, K], zero-filling [M, M_pad).
// Buffers: 0=src_f32, 1=x_out, 8=MK (M=rows, M_pad=pad_r, K=n).
// Grid: ((M_pad * K + 3) / 4), group: 256.
template <typename OutT, typename OutT4, bool IS_BF16>
inline void m4_f32_to_t_impl(
    device const float *src_f32,
    device OutT *x_out,
    constant MK &p,
    uint gid)
{
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint K = p.n;
    if (M_pad == 0u || K == 0u) return;

    const ulong total = ulong(M_pad) * ulong(K);
    const ulong base = ulong(gid) * 4ul;
    if (base >= total) return;

    const bool round_in = !IS_BF16 && ((p.flags & MK_ROUND_BF16) != 0u);
    const uint r = uint(base / ulong(K));
    const uint c = uint(base % ulong(K));

    if (base + 4ul <= total) {
        if (r >= M) {
            *reinterpret_cast<device OutT4 *>(x_out + base) = OutT4(float4(0.0f));
            return;
        }
        if (c + 4u <= K) {
            device const float *sp = src_f32 + ulong(p.x) + ulong(p.row0 + r) * ulong(p.xs) + ulong(c);
            float4 v;
            if (((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) && ((c & 3u) == 0u)) {
                v = *reinterpret_cast<device const float4 *>(sp);
            } else {
                v = float4(sp[0], sp[1], sp[2], sp[3]);
            }
            if (round_in) {
                v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            }
            *reinterpret_cast<device OutT4 *>(x_out + base) = OutT4(v);
            return;
        }
    }

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const ulong idx = base + ulong(j);
        if (idx >= total) break;
        const uint rr = uint(idx / ulong(K));
        const uint cc = uint(idx % ulong(K));
        float v = (rr < M) ? src_f32[ulong(p.x) + ulong(p.row0 + rr) * ulong(p.xs) + ulong(cc)] : 0.0f;
        if (round_in) v = mk_bf16(v);
        x_out[idx] = OutT(v);
    }
}

kernel void mk_m4_f32_to_f16(
    device const float *src_f32 [[buffer(0)]],
    device half *x_f16 [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    m4_f32_to_t_impl<half, half4, false>(src_f32, x_f16, p, gid);
}

kernel void mk_m4_f32_to_bf16(
    device const float *src_f32 [[buffer(0)]],
    device bfloat *x_bf16 [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    m4_f32_to_t_impl<bfloat, bfloat4, true>(src_f32, x_bf16, p, gid);
}

// Fused SiLU(gate) * up -> packed T [M_pad, K] (zero-filling [M, M_pad)).
// If (p.flags & 1u) != 0u, also writes FP32 (or mk_bf16 if MK_ROUND_OUT) to arena[p.y].
// Buffers: 0=arena, 1=x_out, 8=MK (g=p.x/xs, u=p.z/zs, out=p.y/ys, M=rows, M_pad=pad_r, K=n).
// Grid: ((M_pad * K + 3) / 4), group: 256.
template <typename OutT, typename OutT4>
inline void m4_silu_mul_to_t_impl(
    device float *arena,
    device OutT *x_out,
    constant MK &p,
    uint gid)
{
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint K = p.n;
    if (M_pad == 0u || K == 0u) return;

    const ulong total = ulong(M_pad) * ulong(K);
    const ulong base = ulong(gid) * 4ul;
    if (base >= total) return;

    const bool write_arena = (p.flags & 1u) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint r = uint(base / ulong(K));
    const uint c = uint(base % ulong(K));

    if (base + 4ul <= total) {
        if (r >= M) {
            *reinterpret_cast<device OutT4 *>(x_out + base) = OutT4(float4(0.0f));
            return;
        }
        if (c + 4u <= K) {
            device const float *gp = arena + ulong(p.x) + ulong(p.row0 + r) * ulong(p.xs) + ulong(c);
            device const float *up = arena + ulong(p.z) + ulong(p.row0 + r) * ulong(p.zs) + ulong(c);
            float4 gv, uv;
            if (((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) && ((c & 3u) == 0u)) {
                gv = *reinterpret_cast<device const float4 *>(gp);
            } else {
                gv = float4(gp[0], gp[1], gp[2], gp[3]);
            }
            if (((p.z & 3u) == 0u) && ((p.zs & 3u) == 0u) && ((c & 3u) == 0u)) {
                uv = *reinterpret_cast<device const float4 *>(up);
            } else {
                uv = float4(up[0], up[1], up[2], up[3]);
            }
            const float4 v = float4(
                (gv.x * mk_sigmoid(gv.x)) * uv.x,
                (gv.y * mk_sigmoid(gv.y)) * uv.y,
                (gv.z * mk_sigmoid(gv.z)) * uv.z,
                (gv.w * mk_sigmoid(gv.w)) * uv.w);
            *reinterpret_cast<device OutT4 *>(x_out + base) = OutT4(v);
            if (write_arena) {
                const float4 ov = round_out
                    ? float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w))
                    : v;
                device float *yp = arena + ulong(p.y) + ulong(p.row0 + r) * ulong(p.ys) + ulong(c);
                if (((p.y & 3u) == 0u) && ((p.ys & 3u) == 0u) && ((c & 3u) == 0u)) {
                    *reinterpret_cast<device float4 *>(yp) = ov;
                } else {
                    yp[0] = ov.x; yp[1] = ov.y; yp[2] = ov.z; yp[3] = ov.w;
                }
            }
            return;
        }
    }

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const ulong idx = base + ulong(j);
        if (idx >= total) break;
        const uint rr = uint(idx / ulong(K));
        const uint cc = uint(idx % ulong(K));
        if (rr < M) {
            const float g = arena[ulong(p.x) + ulong(p.row0 + rr) * ulong(p.xs) + ulong(cc)];
            const float u = arena[ulong(p.z) + ulong(p.row0 + rr) * ulong(p.zs) + ulong(cc)];
            const float v = (g * mk_sigmoid(g)) * u;
            x_out[idx] = OutT(v);
            if (write_arena) {
                arena[ulong(p.y) + ulong(p.row0 + rr) * ulong(p.ys) + ulong(cc)] = round_out ? mk_bf16(v) : v;
            }
        } else {
            x_out[idx] = OutT(0.0f);
        }
    }
}

kernel void mk_m4_silu_mul_to_f16(
    device float *arena [[buffer(0)]],
    device half *x_f16 [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    m4_silu_mul_to_t_impl<half, half4>(arena, x_f16, p, gid);
}

kernel void mk_m4_silu_mul_to_bf16(
    device float *arena [[buffer(0)]],
    device bfloat *x_bf16 [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    m4_silu_mul_to_t_impl<bfloat, bfloat4>(arena, x_bf16, p, gid);
}

// Unpack affine Q4 (g=32 or 64, f16/bf16 s/b) -> dst_f16 + ulong(p.y).
// Strictly 4-byte uint weight loads (safe for d1-2B p.w % 16 == 4).
// Buffers: 0=W, 1=S, 2=B, 3=dst_f16, 8=MK (N=m, K=n, G=group).
// Grid: N * (K / 8), group: 256.
kernel void mk_m4_unpack_q4_to_f16(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device half *dst_f16 [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint N = p.m;
    const uint K = p.n;
    const uint G = p.group;
    if (N == 0u || K == 0u || (K & 7u) != 0u || (G != 32u && G != 64u) || (K % G) != 0u) return;
    if ((p.w & 3ul) != 0ul || (p.s & 1ul) != 0ul || (p.b & 1ul) != 0ul) return;
    if ((p.sdtype != 1u && p.sdtype != 2u) || (p.bdtype != 1u && p.bdtype != 2u)) return;

    const uint wpr = K >> 3u;
    const ulong total = ulong(N) * ulong(wpr);
    const ulong idx = ulong(gid);
    if (idx >= total) return;

    const uint row = uint(idx / ulong(wpr));
    const uint w_col = uint(idx % ulong(wpr));
    const uint k_col = w_col << 3u;
    const uint gpr = (G == 64u) ? (K >> 6u) : (K >> 5u);
    const uint g = (G == 64u) ? (k_col >> 6u) : (k_col >> 5u);
    const ulong sbo = (ulong(row) * ulong(gpr) + ulong(g)) * 2ul;

    const float sc = m4_load_sb_dyn(sb, p.s + sbo, p.sdtype);
    const float bi = m4_load_sb_dyn(bb, p.b + sbo, p.bdtype);
    const uint w = reinterpret_cast<device const uint *>(wb + p.w)[idx];

    const float4 lo = float4(
        float(w & 0xfu), float((w >> 4u) & 0xfu),
        float((w >> 8u) & 0xfu), float((w >> 12u) & 0xfu));
    const float4 hi = float4(
        float((w >> 16u) & 0xfu), float((w >> 20u) & 0xfu),
        float((w >> 24u) & 0xfu), float((w >> 28u) & 0xfu));
    const half4 h0 = half4(fma(lo, sc, bi));
    const half4 h1 = half4(fma(hi, sc, bi));

    device half *dst = dst_f16 + ulong(p.y) + idx * 8ul;
    if ((p.y & 3u) == 0u) {
        *reinterpret_cast<device half4 *>(dst) = h0;
        *reinterpret_cast<device half4 *>(dst + 4ul) = h1;
    } else {
        dst[0] = h0.x; dst[1] = h0.y; dst[2] = h0.z; dst[3] = h0.w;
        dst[4] = h1.x; dst[5] = h1.y; dst[6] = h1.z; dst[7] = h1.w;
    }
}

// Unpack affine Q8 (g=32 or 64, f16/bf16 s/b) -> dst_f16 + ulong(p.y).
// Strictly 4-byte uint weight loads.
// Buffers: 0=W, 1=S, 2=B, 3=dst_f16, 8=MK (N=m, K=n, G=group).
// Grid: N * (K / 4), group: 256.
kernel void mk_m4_unpack_q8_to_f16(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device half *dst_f16 [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint N = p.m;
    const uint K = p.n;
    const uint G = p.group;
    if (N == 0u || K == 0u || (K & 3u) != 0u || (G != 32u && G != 64u) || (K % G) != 0u) return;
    if ((p.w & 3ul) != 0ul || (p.s & 1ul) != 0ul || (p.b & 1ul) != 0ul) return;
    if ((p.sdtype != 1u && p.sdtype != 2u) || (p.bdtype != 1u && p.bdtype != 2u)) return;

    const uint wpr = K >> 2u;
    const ulong total = ulong(N) * ulong(wpr);
    const ulong idx = ulong(gid);
    if (idx >= total) return;

    const uint row = uint(idx / ulong(wpr));
    const uint w_col = uint(idx % ulong(wpr));
    const uint k_col = w_col << 2u;
    const uint gpr = (G == 64u) ? (K >> 6u) : (K >> 5u);
    const uint g = (G == 64u) ? (k_col >> 6u) : (k_col >> 5u);
    const ulong sbo = (ulong(row) * ulong(gpr) + ulong(g)) * 2ul;

    const float sc = m4_load_sb_dyn(sb, p.s + sbo, p.sdtype);
    const float bi = m4_load_sb_dyn(bb, p.b + sbo, p.bdtype);
    const uint w = reinterpret_cast<device const uint *>(wb + p.w)[idx];

    const float4 q = float4(
        float(w & 0xffu), float((w >> 8u) & 0xffu),
        float((w >> 16u) & 0xffu), float(w >> 24u));
    const half4 hv = half4(fma(q, sc, bi));

    device half *dst = dst_f16 + ulong(p.y) + idx * 4ul;
    if ((p.y & 3u) == 0u) {
        *reinterpret_cast<device half4 *>(dst) = hv;
    } else {
        dst[0] = hv.x; dst[1] = hv.y; dst[2] = hv.z; dst[3] = hv.w;
    }
}

// ============================================================================
// B. Device FP16 & BF16 NAX GEMMs (zero TG staging, zero barriers, dynamic_extent)
// Buffers: 0=W_buf (byte offset p.w), 1=X_buf (device T*), 2=arena (float*), 8=MK.
// Grid: ((M_pad + TM - 1)/TM) * ((N + TN - 1)/TN) * 128, group: 128.
// ============================================================================

template <typename ElemT, int TM, int TN>
kernel void mk_m4_dev_impl(
    device uchar *W_buf [[buffer(0)]],
    device ElemT *X_buf [[buffer(1)]],
    device float *arena [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint N = p.m;
    const uint K = p.n;
    if (M == 0u || N == 0u || K == 0u || M_pad < M || (M_pad % uint(TM)) != 0u || (p.w & 1ul) != 0ul) return;

    const uint n_tiles = (N + uint(TN) - 1u) / uint(TN);
    const uint m0 = (tg_lin / n_tiles) * uint(TM);
    const uint n0 = (tg_lin % n_tiles) * uint(TN);
    if (m0 >= M || n0 >= N) return;

    device ElemT *W = reinterpret_cast<device ElemT *>(W_buf + p.w);
    auto tx = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        X_buf + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M_pad - m0)));
    auto tw = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        W + ulong(n0) * ulong(K), dextents<int32_t, 2>(int(K), int(N - n0)));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    op.run(tx, tw, acc);

    const bool inside = (m0 + uint(TM) <= M) && (n0 + uint(TN) <= N);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gn = n0 + uint(idx[0]);
        const uint gm = m0 + uint(idx[1]);
        if (!inside && (gm >= M || gn >= N)) continue;
        const float v = acc[i];
        arena[ulong(p.y) + ulong(p.row0 + gm) * ulong(p.ys) + ulong(gn)] = round_out ? mk_bf16(v) : v;
    }
}

template [[host_name("mk_m4_f16_dev_16x64")]]
kernel void mk_m4_dev_impl<half, 16, 64>(device uchar *, device half *, device float *, constant MK &, uint);
template [[host_name("mk_m4_f16_dev_16x128")]]
kernel void mk_m4_dev_impl<half, 16, 128>(device uchar *, device half *, device float *, constant MK &, uint);
template [[host_name("mk_m4_f16_dev_32x64")]]
kernel void mk_m4_dev_impl<half, 32, 64>(device uchar *, device half *, device float *, constant MK &, uint);
template [[host_name("mk_m4_f16_dev_64x128")]]
kernel void mk_m4_dev_impl<half, 64, 128>(device uchar *, device half *, device float *, constant MK &, uint);
template [[host_name("mk_m4_bf16_dev_16x64")]]
kernel void mk_m4_dev_impl<bfloat, 16, 64>(device uchar *, device bfloat *, device float *, constant MK &, uint);
template [[host_name("mk_m4_bf16_dev_32x64")]]
kernel void mk_m4_dev_impl<bfloat, 32, 64>(device uchar *, device bfloat *, device float *, constant MK &, uint);

// ============================================================================
// C. Device FP16 & BF16 Split-K 16x64 (K_tile=64, SK=p.pad_k)
// Buffers: 0=W_buf, 1=X_buf, 2=partials ([SK, M, N] float*), 8=MK.
// Grid: ((M_pad + 15)/16) * ((N + 63)/64) * SK * 128, group: 128.
// ============================================================================

template <typename ElemT>
kernel void mk_m4_dev_16x64_sk_impl(
    device uchar *W_buf [[buffer(0)]],
    device ElemT *X_buf [[buffer(1)]],
    device float *partials [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint N = p.m;
    const uint K = p.n;
    const uint SK = p.pad_k;
    if (M == 0u || N == 0u || K == 0u || SK == 0u || (K & 63u) != 0u ||
        M_pad < M || (M_pad % 16u) != 0u || (p.w & 1ul) != 0ul) return;

    const uint m_tiles = (M_pad + 15u) >> 4u;
    const uint n_tiles = (N + 63u) >> 6u;
    const uint mn_tiles = m_tiles * n_tiles;
    const uint sk = tg_lin / mn_tiles;
    if (sk >= SK) return;
    const uint rem = tg_lin % mn_tiles;
    const uint m0 = (rem / n_tiles) * 16u;
    const uint n0 = (rem % n_tiles) * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint k_per = (((K + SK - 1u) / SK) + 63u) & ~63u;
    const uint k0 = sk * k_per;
    const uint k1 = min(k0 + k_per, K);

    device ElemT *W = reinterpret_cast<device ElemT *>(W_buf + p.w);
    auto tX_all = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        X_buf + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M_pad - m0)));
    auto tW_all = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        W + ulong(n0) * ulong(K), dextents<int32_t, 2>(int(K), int(N - n0)));
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tx0 = tX_all.slice(0, 0);
    auto tw0 = tW_all.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    m4_zero_coop(acc);

    for (uint k = k0; k < k1; k += 64u) {
        auto tx = tX_all.slice(int(k), 0);
        auto tw = tW_all.slice(int(k), 0);
        op.run(tx, tw, acc);
    }

    const ulong sk_base = ulong(sk) * ulong(M) * ulong(N);
    const bool inside = (m0 + 16u <= M) && (n0 + 64u <= N);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gn = n0 + uint(idx[0]);
        const uint gm = m0 + uint(idx[1]);
        if (!inside && (gm >= M || gn >= N)) continue;
        partials[sk_base + ulong(gm) * ulong(N) + ulong(gn)] = acc[i];
    }
}

template [[host_name("mk_m4_f16_dev_16x64_sk")]]
kernel void mk_m4_dev_16x64_sk_impl<half>(device uchar *, device half *, device float *, constant MK &, uint);
template [[host_name("mk_m4_bf16_dev_16x64_sk")]]
kernel void mk_m4_dev_16x64_sk_impl<bfloat>(device uchar *, device bfloat *, device float *, constant MK &, uint);

// ============================================================================
// D. Split-K reduce (0=partials, 1=arena, 8=MK)
// Grid: M * N, group: 256.
// ============================================================================

kernel void mk_m4_sk_reduce(
    device const float *partials [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint M = p.rows;
    const uint N = p.m;
    const uint SK = p.pad_k;
    const ulong plane = ulong(M) * ulong(N);
    const ulong idx = ulong(gid);
    if (M == 0u || N == 0u || SK == 0u || idx >= plane) return;

    float sum = 0.0f;
    for (uint sk = 0u; sk < SK; ++sk) {
        sum += partials[ulong(sk) * plane + idx];
    }
    const uint r = uint(idx / ulong(N));
    const uint c = uint(idx % ulong(N));
    if ((p.flags & 1u) != 0u) {
        sum += arena[ulong(p.z) + ulong(p.row0 + r) * ulong(p.zs) + ulong(c)];
    }
    if ((p.flags & MK_ROUND_OUT) != 0u) {
        sum = mk_bf16(sum);
    }
    arena[ulong(p.y) + ulong(p.row0 + r) * ulong(p.ys) + ulong(c)] = sum;
}

// ============================================================================
// E. Device FP16 & BF16 Multi 16x64 (one acc per TG, mx.count in 2..3)
// Buffers: 0=W_buf (byte offset mx.mat[k].w), 1=X_buf (device T*), 2=arena (float*), 8=MKX.
// Grid: sum_k((mx.mat[k].m + 63)/64) * ((M_pad + 15)/16) * 128, group: 128.
// ============================================================================

template <typename ElemT>
kernel void mk_m4_dev_multi_16x64_impl(
    device uchar *W_buf [[buffer(0)]],
    device ElemT *X_buf [[buffer(1)]],
    device float *arena [[buffer(2)]],
    constant MKX &mx [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    if (mx.count < 2u || mx.count > 3u) return;
    constant MK &p = mx.p;
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint K = p.n;
    if (M == 0u || K == 0u || M_pad < M || (M_pad % 16u) != 0u) return;
    for (uint k = 0u; k < mx.count; ++k) {
        if ((mx.mat[k].w & 1ul) != 0ul) return;
    }

    const uint m_tiles = (M_pad + 15u) >> 4u;
    uint rem = tg_lin;
    uint which = mx.count;
    uint n_tiles_k = 0u;
    for (uint k = 0u; k < mx.count; ++k) {
        const uint nt = (mx.mat[k].m + 63u) >> 6u;
        const uint tgs = nt * m_tiles;
        if (rem < tgs) {
            which = k;
            n_tiles_k = nt;
            break;
        }
        rem -= tgs;
    }
    if (which >= mx.count) return;

    constant MKMat &mat = mx.mat[which];
    const uint N = mat.m;
    const uint m0 = (rem / n_tiles_k) * 16u;
    const uint n0 = (rem % n_tiles_k) * 64u;
    if (m0 >= M || n0 >= N) return;

    device ElemT *W = reinterpret_cast<device ElemT *>(W_buf + mat.w);
    auto tx = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        X_buf + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M_pad - m0)));
    auto tw = tensor<device ElemT, dextents<int32_t, 2>, tensor_inline>(
        W + ulong(n0) * ulong(K), dextents<int32_t, 2>(int(K), int(N - n0)));
    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    op.run(tx, tw, acc);

    const bool inside = (m0 + 16u <= M) && (n0 + 64u <= N);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gn = n0 + uint(idx[0]);
        const uint gm = m0 + uint(idx[1]);
        if (!inside && (gm >= M || gn >= N)) continue;
        const float v = acc[i];
        arena[ulong(mat.y) + ulong(p.row0 + gm) * ulong(mat.ys) + ulong(gn)] = round_out ? mk_bf16(v) : v;
    }
}

template [[host_name("mk_m4_f16_dev_multi_16x64")]]
kernel void mk_m4_dev_multi_16x64_impl<half>(device uchar *, device half *, device float *, constant MKX &, uint);
template [[host_name("mk_m4_bf16_dev_multi_16x64")]]
kernel void mk_m4_dev_multi_16x64_impl<bfloat>(device uchar *, device bfloat *, device float *, constant MKX &, uint);

// ============================================================================
// F. Zero-extra-RAM Q4 MAC NAX prefill fallback (simple float4 dequant, one acc)
// Buffers: 0=W, 1=S, 2=B, 3=X_f16 (device half*), 4=arena (float*), 8=MK.
// Grid: ((M_pad + TM - 1)/TM) * ((N + 63)/64) * 128, group: 128.
// TG memory: 8,192 B (BK=64), 4,096 B (BK=32).
// ============================================================================

inline void m4_unpack_q4_u32_mac(uint w, float sc, float bi, threadgroup half *dst) {
    const float4 lo = float4(
        float(w & 0xfu), float((w >> 4u) & 0xfu),
        float((w >> 8u) & 0xfu), float((w >> 12u) & 0xfu));
    const float4 hi = float4(
        float((w >> 16u) & 0xfu), float((w >> 20u) & 0xfu),
        float((w >> 24u) & 0xfu), float((w >> 28u) & 0xfu));
    *reinterpret_cast<threadgroup half4 *>(dst + 0u) = half4(fma(lo, sc, bi));
    *reinterpret_cast<threadgroup half4 *>(dst + 4u) = half4(fma(hi, sc, bi));
}

template <int TM, int BK, uint SDTYPE>
kernel void mk_m4_q4_mac_impl(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device half *X_f16 [[buffer(3)]],
    device float *arena [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint M = p.rows;
    const uint M_pad = p.pad_r;
    const uint N = p.m;
    const uint K = p.n;
    if (M == 0u || N == 0u || K == 0u || M_pad < M || (M_pad % uint(TM)) != 0u) return;
    if ((K & (uint(BK) - 1u)) != 0u || (p.w & 3ul) != 0ul || (p.s & 1ul) != 0ul || (p.b & 1ul) != 0ul) return;

    const uint n_tiles = (N + 63u) >> 6u;
    const uint m0 = (tg_lin / n_tiles) * uint(TM);
    const uint n0 = (tg_lin % n_tiles) * 64u;
    if (m0 >= M || n0 >= N) return;

    alignas(16) threadgroup half sW[64u * uint(BK)];
    const uint lr = tid >> 1u;
    const uint lb = tid & 1u;
    const uint gr = n0 + lr;
    const bool valid_row = (gr < N);
    const uint n_groups = (BK == 64) ? (K >> 6u) : (K >> 5u);
    const uint wpr = K >> 3u;
    constexpr uint HALF_BK = uint(BK) >> 1u;
    constexpr uint WORDS_HALF = HALF_BK >> 3u; // 4 for BK=64, 2 for BK=32
    const uint dst_base = lr * uint(BK) + lb * HALF_BK;
    const bool w_al16_g64 = (BK == 64) && ((p.w & 15ul) == 0ul);
    const device uint *w_row = valid_row ? (reinterpret_cast<device const uint *>(wb + p.w) + ulong(gr) * ulong(wpr)) : nullptr;
    const ulong sb_row = valid_row ? (ulong(gr) * ulong(n_groups) * 2ul) : 0ul;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    auto tX_all = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_f16 + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M_pad - m0)));
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sW, dextents<int32_t, 2>(BK, 64));
    constexpr auto desc = matmul2d_descriptor(
        TM, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tx0 = tX_all.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tW), float>();
    m4_zero_coop(acc);

    for (uint g = 0u; g < n_groups; ++g) {
        if (valid_row) {
            const ulong sbo = sb_row + ulong(g) * 2ul;
            const float sc = m4_load_sb_f32<SDTYPE>(sb, p.s + sbo);
            const float bi = m4_load_sb_f32<SDTYPE>(bb, p.b + sbo);
            const device uint *wp = w_row + ulong(g * (uint(BK) >> 3u) + lb * WORDS_HALF);
            if (w_al16_g64) {
                const uint4 wv = *reinterpret_cast<device const uint4 *>(wp);
                m4_unpack_q4_u32_mac(wv.x, sc, bi, sW + dst_base + 0u);
                m4_unpack_q4_u32_mac(wv.y, sc, bi, sW + dst_base + 8u);
                m4_unpack_q4_u32_mac(wv.z, sc, bi, sW + dst_base + 16u);
                m4_unpack_q4_u32_mac(wv.w, sc, bi, sW + dst_base + 24u);
            } else {
                #pragma unroll
                for (uint i = 0u; i < WORDS_HALF; ++i) {
                    m4_unpack_q4_u32_mac(wp[i], sc, bi, sW + dst_base + i * 8u);
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < HALF_BK; i += 4u) {
                *reinterpret_cast<threadgroup half4 *>(sW + dst_base + i) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tx = tX_all.slice(int(g * uint(BK)), 0);
        op.run(tx, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    m4_store_linear(acc, arena, p.y, p.ys, p.row0, m0, n0, M, N, 0u, round_out);
}

template [[host_name("mk_m4_q4_g64_f16_mac_64x64")]]
kernel void mk_m4_q4_mac_impl<64, 64, 1u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);
template [[host_name("mk_m4_q4_g64_f16_mac_32x64")]]
kernel void mk_m4_q4_mac_impl<32, 64, 1u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);
template [[host_name("mk_m4_q4_g64_bf16_mac_64x64")]]
kernel void mk_m4_q4_mac_impl<64, 64, 2u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);
template [[host_name("mk_m4_q4_g64_bf16_mac_32x64")]]
kernel void mk_m4_q4_mac_impl<32, 64, 2u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);
template [[host_name("mk_m4_q4_g32_bf16_mac_64x64")]]
kernel void mk_m4_q4_mac_impl<64, 32, 2u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);
template [[host_name("mk_m4_q4_g32_bf16_mac_32x64")]]
kernel void mk_m4_q4_mac_impl<32, 32, 2u>(
    device const uchar *, device const uchar *, device const uchar *, device half *, device float *, constant MK &, uint, uint);

// ============================================================================
// 4. d1-2B NAX FlashAttention (BQ=32, BK=32, D=128, NSG=4)
// Mirrors mk_d1_full_attn_flash128 mask, tile-skip, GQA, launch order, and zero-NaN contract.
// Buffers: 0=arena, 1=K, 2=V, 3=q_ids, 8=MK.
// Grid: ((T + 31) / 32) * heads * 128, group: 128.
// TG memory:
//   8192 (sQ) + 8192 (sKV reused for K then V) + 4096 (sS) + 2048 (sP)
//   + 128 (s_factor) + 128 (s_qids_q) + 128 (s_qids_k) + 16 (tg_action, aligned) = 22,928 B
// ============================================================================

inline void m4_d1_load_kv_tile(
    device const float *src, uint k0, uint T, uint capacity,
    ulong kv_stride, ulong kv_head_off, bool full_k, uint simd, uint lane,
    threadgroup half *sKV)
{
    const uint col = lane * 4u;
    if (k0 + 32u <= capacity) {
        #pragma unroll
        for (uint rr = 0u; rr < 32u; rr += 4u) {
            const uint lr = rr + simd;
            const uint k_row = k0 + lr;
            half4 hv = half4(0.0h);
            if (full_k || k_row < T) {
                const ulong base = ulong(k_row) * kv_stride + kv_head_off + ulong(col);
                hv = half4(*reinterpret_cast<device const float4 *>(src + base));
            }
            *reinterpret_cast<threadgroup half4 *>(sKV + lr * 128u + col) = hv;
        }
    } else {
        #pragma unroll
        for (uint rr = 0u; rr < 32u; rr += 4u) {
            const uint lr = rr + simd;
            const uint k_row = k0 + lr;
            half4 hv = half4(0.0h);
            if (full_k || k_row < T) {
                const ulong base = ulong(k_row % capacity) * kv_stride + kv_head_off + ulong(col);
                hv = half4(*reinterpret_cast<device const float4 *>(src + base));
            }
            *reinterpret_cast<threadgroup half4 *>(sKV + lr * 128u + col) = hv;
        }
    }
}

// 4 contiguous threads per query row (8 rows per simdgroup, 8 columns per thread).
inline void m4_d1_softmax_row(
    bool unmasked, uint k0, uint q_r0, uint T, uint s_len,
    bool is_set, int my_qid, float scale, uint tid,
    threadgroup const float *sS, threadgroup half *sP,
    threadgroup const int *s_qids_k, threadgroup float *s_factor,
    thread float &row_max, thread float &row_sum)
{
    const uint r_loc = tid >> 2u;    // 0..31
    const uint c_grp = tid & 3u;     // 0..3
    const uint c_base = c_grp * 8u;  // 0, 8, 16, 24
    const uint gr = q_r0 + r_loc;
    const bool row_ok = (gr < T);
    const bool is_state_q = (gr < s_len);

    float sv[8];
    float tm = -INFINITY;
    uint vis_mask = 0u;
    if (unmasked) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float s = sS[r_loc * 32u + c_base + j] * scale;
            sv[j] = s;
            tm = max(tm, s);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint kl = c_base + j;
            const uint k_row = k0 + kl;
            const bool vis = row_ok && (k_row < T) &&
                (is_set ? (is_state_q || (k_row < s_len) || (my_qid == s_qids_k[kl]))
                        : ((k_row <= gr) || (is_state_q && (k_row < s_len))));
            if (vis) {
                const float s = sS[r_loc * 32u + kl] * scale;
                sv[j] = s;
                vis_mask |= (1u << j);
                tm = max(tm, s);
            } else {
                sv[j] = -INFINITY;
            }
        }
    }

    tm = max(tm, simd_shuffle_xor(tm, ushort(1)));
    tm = max(tm, simd_shuffle_xor(tm, ushort(2)));

    float new_max;
    float factor;
    float ts = 0.0f;
    if (unmasked) {
        new_max = (row_sum > 0.0f) ? max(row_max, tm) : tm;
        factor = (row_sum > 0.0f) ? metal::precise::exp(row_max - new_max) : 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float pv = metal::precise::exp(sv[j] - new_max);
            sP[r_loc * 32u + c_base + j] = half(pv);
            ts += pv;
        }
    } else {
        const bool has_tile = isfinite(tm);
        new_max = has_tile ? ((row_sum > 0.0f) ? max(row_max, tm) : tm) : row_max;
        factor = (has_tile && row_sum > 0.0f) ? metal::precise::exp(row_max - new_max)
                                              : (has_tile ? 0.0f : 1.0f);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float pv = ((vis_mask & (1u << j)) != 0u)
                ? metal::precise::exp(sv[j] - new_max)
                : 0.0f;
            sP[r_loc * 32u + c_base + j] = half(pv);
            ts += pv;
        }
    }

    ts += simd_shuffle_xor(ts, ushort(1));
    ts += simd_shuffle_xor(ts, ushort(2));
    row_sum = row_sum * factor + ts;
    row_max = new_max;
    if (c_grp == 0u) s_factor[r_loc] = factor;
}

kernel void mk_m4_d1_full_attn_nax(
    device float *arena [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const int *q_ids [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half sQ[32u * 128u];
    alignas(16) threadgroup half sKV[32u * 128u];
    alignas(16) threadgroup float sS[32u * 32u];
    alignas(16) threadgroup half sP[32u * 32u];
    alignas(16) threadgroup float s_factor[32u];
    alignas(16) threadgroup int s_qids_q[32u];
    alignas(16) threadgroup int s_qids_k[32u];
    alignas(16) threadgroup uint tg_action;

    const uint T = p.rows;
    if (T == 0u || p.row0 != 0u || p.dim != 128u || p.heads == 0u || p.kv_heads == 0u ||
        (p.heads % p.kv_heads) != 0u || p.capacity == 0u) {
        return;
    }
    const uint q_tiles = (T + 31u) >> 5u;
    if (tgid >= q_tiles * p.heads) return;

    const uint s_len = p.pad_r;
    const bool is_set = (p.flags & 1u) != 0u;
    const uint q_tile = is_set ? (tgid / p.heads) : ((q_tiles - 1u) - (tgid / p.heads));
    const uint h = tgid % p.heads;
    const uint kvh = h / (p.heads / p.kv_heads);
    const ulong kv_stride = ulong(p.kv_heads) * 128ul;
    const ulong kv_head_off = ulong(kvh) * 128ul;

    const uint q_r0 = q_tile * 32u;
    const uint q_r1 = min(q_r0 + 32u, T);
    const uint col = lane * 4u;
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);

    #pragma unroll
    for (uint rr = 0u; rr < 32u; rr += 4u) {
        const uint lr = rr + simd;
        const uint qr = q_r0 + lr;
        half4 qv = half4(0.0h);
        if (qr < T) {
            device const float *qp = arena + ulong(p.x) + ulong(qr) * ulong(p.xs) + ulong(h) * 128ul + ulong(col);
            if (x_al4) {
                qv = half4(*reinterpret_cast<device const float4 *>(qp));
            } else {
                qv = half4(float4(qp[0], qp[1], qp[2], qp[3]));
            }
        }
        *reinterpret_cast<threadgroup half4 *>(sQ + lr * 128u + col) = qv;
    }

    const uint r_loc = tid >> 2u;
    const uint c_grp = tid & 3u;
    const uint my_gr = q_r0 + r_loc;
    const int my_qid = (is_set && q_r1 > s_len && my_gr < T) ? q_ids[my_gr] : -1;

    // Q[32, 128] * K[32, 128]^T -> S[32, 32]
    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sQ, dextents<int32_t, 2>(128, 32));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sKV, dextents<int32_t, 2>(128, 32));
    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();

    // P[32, 32] * V[32, 128] -> O[32, 128] (transpose_right = false, extents (N=128, K=32))
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(32, 32));
    auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sKV, dextents<int32_t, 2>(128, 32));
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    m4_zero_coop(acc_o);

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    if (!is_set) {
        const uint k_end = min(T, (q_r0 < s_len) ? max(s_len, q_r1) : q_r1);
        const uint q_full_causal = (q_r0 >= 31u) ? ((q_r0 + 1u) & ~31u) : 0u;
        const uint unmasked_end = min(min(k_end, T & ~31u), max(s_len & ~31u, q_full_causal));

        for (uint k0 = 0u; k0 < k_end; k0 += 32u) {
            const bool unmasked = (k0 < unmasked_end);
            const bool full_k = (k0 + 32u <= T);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m4_d1_load_kv_tile(K, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 32u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_load_kv_tile(V, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            m4_d1_softmax_row(unmasked, k0, q_r0, T, s_len, false, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            op_pv.run(tP, tV, acc_o);
        }
    } else if (q_r1 <= s_len) {
        const uint full_end = T & ~31u;
        for (uint k0 = 0u; k0 < T; k0 += 32u) {
            const bool unmasked = (k0 < full_end);
            const bool full_k = unmasked;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m4_d1_load_kv_tile(K, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 32u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_load_kv_tile(V, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            m4_d1_softmax_row(unmasked, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            op_pv.run(tP, tV, acc_o);
        }
    } else {
        const uint nq = q_r1 - q_r0;
        bool q_all_same = false;
        int q_uniform_id = 0;
        if (simd == 0u) {
            const bool qv = (lane < nq);
            const int qid_l = qv ? q_ids[q_r0 + lane] : 0;
            s_qids_q[lane] = qid_l;
            q_uniform_id = simd_broadcast_first(qid_l);
            q_all_same = simd_all(!qv || (qid_l == q_uniform_id));
        }

        const uint state_full_end = min(s_len & ~31u, T & ~31u);
        for (uint k0 = 0u; k0 < state_full_end; k0 += 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m4_d1_load_kv_tile(K, k0, T, p.capacity, kv_stride, kv_head_off, true, simd, lane, sKV);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 32u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_load_kv_tile(V, k0, T, p.capacity, kv_stride, kv_head_off, true, simd, lane, sKV);
            m4_d1_softmax_row(true, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            op_pv.run(tP, tV, acc_o);
        }

        for (uint k0 = state_full_end; k0 < T; k0 += 32u) {
            const bool full_k = (k0 + 32u <= T);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const bool kv = (k0 + lane) < T;
                const int kid = kv ? q_ids[k0 + lane] : 0;
                s_qids_k[lane] = kid;
                uint action = 2u;
                if (q_r0 >= s_len && k0 >= s_len) {
                    if (q_all_same) {
                        const bool match = kv && (kid == q_uniform_id);
                        if (!simd_any(match)) {
                            action = 0u;
                        } else if (full_k && simd_all(match)) {
                            action = 1u;
                        }
                    } else {
                        bool match = false;
                        if (kv) {
                            for (uint qi = 0u; qi < nq; ++qi) {
                                if (s_qids_q[qi] == kid) {
                                    match = true;
                                    break;
                                }
                            }
                        }
                        if (!simd_any(match)) action = 0u;
                    }
                }
                if (lane == 0u) tg_action = action;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint action = tg_action;
            if (action == 0u) continue;

            m4_d1_load_kv_tile(K, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 32u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_load_kv_tile(V, k0, T, p.capacity, kv_stride, kv_head_off, full_k, simd, lane, sKV);
            m4_d1_softmax_row(action == 1u, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            op_pv.run(tP, tV, acc_o);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_grp == 0u) {
        s_factor[r_loc] = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const auto idx = acc_o.get_multidimensional_index(i);
        const uint d = uint(idx[0]);
        const uint lm = uint(idx[1]);
        const uint gr = q_r0 + lm;
        if (gr < T && d < 128u) {
            const float inv_s = s_factor[lm];
            const float v = (inv_s > 0.0f) ? (acc_o[i] * inv_s) : 0.0f;
            arena[ulong(p.y) + ulong(gr) * ulong(p.ys) + ulong(h) * 128ul + ulong(d)] = v;
        }
    }
}

// ============================================================================
// 5. d1-2B NAX FlashAttention 64x64 (zero sQ/sKV TG staging, packed QKV FP16)
// ============================================================================

// Pack Q (from arena) + K/V (from ring buffer) -> head-major contiguous half [H + 2*KVH, T_pad, 128],
// zero-filling rows t in [T, T_pad).
// Buffers: 0=arena, 1=K, 2=V, 3=qkv_f16, 8=MK (T=rows, q=x/xs, H=heads, KVH=kv_heads, dim=128, cap=capacity, T_pad=pad_k).
// Grid: ((H + 2 * KVH) * T_pad * 32), group: 256 (8 simdgroups, 1 simdgroup per (plane, t) row).
kernel void mk_m4_d1_pack_qkv_f16(
    device const float *arena [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device half *qkv_f16 [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint T = p.rows;
    const uint T_pad = p.pad_k;
    if (T == 0u || T_pad == 0u || p.dim != 128u || p.heads == 0u || p.kv_heads == 0u || p.capacity == 0u) {
        return;
    }

    const uint total_rows = (p.heads + 2u * p.kv_heads) * T_pad;
    const uint row_idx = tgid * 8u + simd;
    if (row_idx >= total_rows) return;

    const uint plane = row_idx / T_pad;
    const uint t = row_idx % T_pad;
    const uint col = lane * 4u;
    device half *dst = qkv_f16 + ulong(row_idx) * 128ul + ulong(col);

    if (t >= T) {
        *reinterpret_cast<device half4 *>(dst) = half4(0.0h);
        return;
    }

    float4 fv;
    if (plane < p.heads) {
        device const float *src = arena + ulong(p.x) + ulong(t) * ulong(p.xs) + ulong(plane) * 128ul + ulong(col);
        if (((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
            fv = *reinterpret_cast<device const float4 *>(src);
        } else {
            fv = float4(src[0], src[1], src[2], src[3]);
        }
    } else if (plane < p.heads + p.kv_heads) {
        const uint kvh = plane - p.heads;
        const uint slot = t % p.capacity;
        device const float *src = K + ulong(slot) * ulong(p.kv_heads) * 128ul + ulong(kvh) * 128ul + ulong(col);
        fv = *reinterpret_cast<device const float4 *>(src);
    } else {
        const uint kvh = plane - (p.heads + p.kv_heads);
        const uint slot = t % p.capacity;
        device const float *src = V + ulong(slot) * ulong(p.kv_heads) * 128ul + ulong(kvh) * 128ul + ulong(col);
        fv = *reinterpret_cast<device const float4 *>(src);
    }

    const half4 hv = half4(fv);
    *reinterpret_cast<device half4 *>(dst) = hv;
}

// 2 contiguous threads per query row (16 rows per simdgroup, 32 columns per thread).
inline void m4_d1_softmax_row_64(
    bool unmasked, uint k0, uint q_r0, uint T, uint s_len,
    bool is_set, int my_qid, float scale, uint tid,
    threadgroup const float *sS, threadgroup half *sP,
    threadgroup const int *s_qids_k, threadgroup float *s_factor,
    thread float &row_max, thread float &row_sum)
{
    const uint r_loc = tid >> 1u;     // 0..63
    const uint c_half = tid & 1u;     // 0..1
    const uint c_base = c_half * 32u; // 0, 32
    const uint gr = q_r0 + r_loc;
    const bool row_ok = (gr < T);
    const bool is_state_q = (gr < s_len);

    float tm = -INFINITY;
    uint vis_mask = 0u;
    if (unmasked) {
        for (uint j = 0u; j < 32u; ++j) {
            const float s = sS[r_loc * 64u + c_base + j] * scale;
            tm = max(tm, s);
        }
    } else {
        for (uint j = 0u; j < 32u; ++j) {
            const uint kl = c_base + j;
            const uint k_row = k0 + kl;
            const bool vis = row_ok && (k_row < T) &&
                (is_set ? (is_state_q || (k_row < s_len) || (my_qid == s_qids_k[kl]))
                        : ((k_row <= gr) || (is_state_q && (k_row < s_len))));
            if (vis) {
                const float s = sS[r_loc * 64u + kl] * scale;
                vis_mask |= (1u << j);
                tm = max(tm, s);
            }
        }
    }

    tm = max(tm, simd_shuffle_xor(tm, ushort(1)));

    float new_max;
    float factor;
    float ts = 0.0f;
    if (unmasked) {
        new_max = (row_sum > 0.0f) ? max(row_max, tm) : tm;
        factor = (row_sum > 0.0f) ? metal::precise::exp(row_max - new_max) : 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            const float s = sS[r_loc * 64u + c_base + j] * scale;
            const float pv = metal::precise::exp(s - new_max);
            sP[r_loc * 64u + c_base + j] = half(pv);
            ts += pv;
        }
    } else {
        const bool has_tile = isfinite(tm);
        new_max = has_tile ? ((row_sum > 0.0f) ? max(row_max, tm) : tm) : row_max;
        factor = (has_tile && row_sum > 0.0f) ? metal::precise::exp(row_max - new_max)
                                              : (has_tile ? 0.0f : 1.0f);
        for (uint j = 0u; j < 32u; ++j) {
            float pv = 0.0f;
            if ((vis_mask & (1u << j)) != 0u) {
                const float s = sS[r_loc * 64u + c_base + j] * scale;
                pv = metal::precise::exp(s - new_max);
            }
            sP[r_loc * 64u + c_base + j] = half(pv);
            ts += pv;
        }
    }

    ts += simd_shuffle_xor(ts, ushort(1));
    row_sum = row_sum * factor + ts;
    row_max = new_max;
    if (c_half == 0u) s_factor[r_loc] = factor;
}

// d1-2B NAX FlashAttention (BQ=64, BK=64, D=128, NSG=4), reading packed Q/K/V directly from device half.
// Buffers: 0=qkv_f16 (non-const for MPP tensor), 1=arena, 2=q_ids, 8=MK.
// Grid: (T_pad / 64) * heads * 128, group: 128.
// TG memory:
//   16384 (sS) + 8192 (sP) + 256 (s_factor) + 256 (s_qids_q) + 256 (s_qids_k)
//   + 16 (tg_action) + 16 (tg_q_all_same) + 16 (tg_q_uniform_id) = 25,392 B
kernel void mk_m4_d1_full_attn_nax_64x64(
    device half *qkv_f16 [[buffer(0)]],
    device float *arena [[buffer(1)]],
    device const int *q_ids [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup float sS[64u * 64u];
    alignas(16) threadgroup half sP[64u * 64u];
    alignas(16) threadgroup float s_factor[64u];
    alignas(16) threadgroup int s_qids_q[64u];
    alignas(16) threadgroup int s_qids_k[64u];
    alignas(16) threadgroup uint tg_action;
    alignas(16) threadgroup uint tg_q_all_same;
    alignas(16) threadgroup int tg_q_uniform_id;

    const uint T = p.rows;
    const uint T_pad = p.pad_k;
    if (T == 0u || p.row0 != 0u || p.dim != 128u || p.heads == 0u || p.kv_heads == 0u ||
        (p.heads % p.kv_heads) != 0u || T_pad < T || (T_pad & 63u) != 0u) {
        return;
    }
    const uint q_tiles = T_pad >> 6u;
    if (tgid >= q_tiles * p.heads) return;

    const uint s_len = p.pad_r;
    const bool is_set = (p.flags & 1u) != 0u;
    const uint q_tile = is_set ? (tgid / p.heads) : ((q_tiles - 1u) - (tgid / p.heads));
    const uint h = tgid % p.heads;
    const uint kvh = h / (p.heads / p.kv_heads);

    const uint q_r0 = q_tile * 64u;
    if (q_r0 >= T) return;
    const uint q_r1 = min(q_r0 + 64u, T);

    const uint r_loc = tid >> 1u;
    const uint c_half = tid & 1u;
    const uint my_gr = q_r0 + r_loc;
    const int my_qid = (is_set && q_r1 > s_len && my_gr < T) ? q_ids[my_gr] : -1;

    device half *q_ptr = qkv_f16 + (ulong(h) * ulong(T_pad) + ulong(q_r0)) * 128ul;
    device half *k_head = qkv_f16 + (ulong(p.heads) + ulong(kvh)) * ulong(T_pad) * 128ul;
    device half *v_head = qkv_f16 + (ulong(p.heads) + ulong(p.kv_heads) + ulong(kvh)) * ulong(T_pad) * 128ul;

    using DevHalf2D = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

    // Q[64, 128] * K[64, 128]^T -> S[64, 64]
    auto tQ = DevHalf2D(q_ptr, dextents<int32_t, 2>(128, 64));
    constexpr auto desc_qk = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto acc_s = op_qk.template get_destination_cooperative_tensor<DevHalf2D, DevHalf2D, float>();

    // P[64, 64] * V[64, 128] -> O[64, 128] (transpose_right = false, extents (N=128, K=64))
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(64, 64));
    constexpr auto desc_pv = matmul2d_descriptor(
        64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), DevHalf2D, float>();
    m4_zero_coop(acc_o);

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    if (!is_set) {
        const uint k_end = min(T, (q_r0 < s_len) ? max(s_len, q_r1) : q_r1);
        const uint q_full_causal = (q_r0 >= 63u) ? ((q_r0 + 1u) & ~63u) : 0u;
        const uint unmasked_end = min(min(k_end, T & ~63u), max(s_len & ~63u, q_full_causal));

        for (uint k0 = 0u; k0 < k_end; k0 += 64u) {
            const bool unmasked = (k0 < unmasked_end);
            auto tK = DevHalf2D(k_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_softmax_row_64(unmasked, k0, q_r0, T, s_len, false, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            auto tV = DevHalf2D(v_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_pv.run(tP, tV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (q_r1 <= s_len) {
        const uint full_end = T & ~63u;
        for (uint k0 = 0u; k0 < T; k0 += 64u) {
            const bool unmasked = (k0 < full_end);
            auto tK = DevHalf2D(k_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_softmax_row_64(unmasked, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            auto tV = DevHalf2D(v_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_pv.run(tP, tV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint nq = q_r1 - q_r0;
        if (tid < 64u) {
            s_qids_q[tid] = (q_r0 + tid < T) ? q_ids[q_r0 + tid] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const int q0 = s_qids_q[0];
            const bool qv0 = (lane < nq);
            const bool qv1 = (lane + 32u < nq);
            const bool same0 = !qv0 || (s_qids_q[lane] == q0);
            const bool same1 = !qv1 || (s_qids_q[lane + 32u] == q0);
            const bool all_same = simd_all(same0 && same1);
            if (lane == 0u) {
                tg_q_all_same = all_same ? 1u : 0u;
                tg_q_uniform_id = q0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool q_all_same = (tg_q_all_same != 0u);
        const int q_uniform_id = tg_q_uniform_id;

        const uint state_full_end = min(s_len & ~63u, T & ~63u);
        for (uint k0 = 0u; k0 < state_full_end; k0 += 64u) {
            auto tK = DevHalf2D(k_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_softmax_row_64(true, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            auto tV = DevHalf2D(v_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_pv.run(tP, tV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint k0 = state_full_end; k0 < T; k0 += 64u) {
            const bool full_k = (k0 + 64u <= T);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                s_qids_k[tid] = (k0 + tid < T) ? q_ids[k0 + tid] : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd == 0u) {
                uint action = 2u;
                if (q_r0 >= s_len && k0 >= s_len) {
                    const bool kv0 = (k0 + lane) < T;
                    const bool kv1 = (k0 + lane + 32u) < T;
                    if (q_all_same) {
                        const bool match0 = kv0 && (s_qids_k[lane] == q_uniform_id);
                        const bool match1 = kv1 && (s_qids_k[lane + 32u] == q_uniform_id);
                        if (!simd_any(match0 || match1)) {
                            action = 0u;
                        } else if (full_k && simd_all(match0 && match1)) {
                            action = 1u;
                        }
                    } else {
                        bool match0 = false;
                        bool match1 = false;
                        if (kv0) {
                            const int kid0 = s_qids_k[lane];
                            for (uint qi = 0u; qi < nq; ++qi) {
                                if (s_qids_q[qi] == kid0) {
                                    match0 = true;
                                    break;
                                }
                            }
                        }
                        if (kv1) {
                            const int kid1 = s_qids_k[lane + 32u];
                            for (uint qi = 0u; qi < nq; ++qi) {
                                if (s_qids_q[qi] == kid1) {
                                    match1 = true;
                                    break;
                                }
                            }
                        }
                        if (!simd_any(match0 || match1)) action = 0u;
                    }
                }
                if (lane == 0u) tg_action = action;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint action = tg_action;
            if (action == 0u) continue;

            auto tK = DevHalf2D(k_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_qk.run(tQ, tK, acc_s);
            #pragma unroll
            for (uint16_t i = 0u; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = acc_s[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            m4_d1_softmax_row_64(action == 1u, k0, q_r0, T, s_len, true, my_qid, p.scale, tid, sS, sP, s_qids_k, s_factor, row_max, row_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
                if (!acc_o.is_valid_element(i)) continue;
                const auto idx = acc_o.get_multidimensional_index(i);
                const float f = s_factor[uint(idx[1])];
                acc_o[i] = (f == 0.0f) ? 0.0f : (acc_o[i] * f);
            }
            auto tV = DevHalf2D(v_head + ulong(k0) * 128ul, dextents<int32_t, 2>(128, 64));
            op_pv.run(tP, tV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c_half == 0u) {
        s_factor[r_loc] = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0u; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const auto idx = acc_o.get_multidimensional_index(i);
        const uint d = uint(idx[0]);
        const uint lm = uint(idx[1]);
        const uint gr = q_r0 + lm;
        if (gr < T && d < 128u) {
            const float inv_s = s_factor[lm];
            const float v = (inv_s > 0.0f) ? (acc_o[i] * inv_s) : 0.0f;
            arena[ulong(p.y) + ulong(gr) * ulong(p.ys) + ulong(h) * 128ul + ulong(d)] = v;
        }
    }
}
