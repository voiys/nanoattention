#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NCParams {
    uint u[16];
};

struct NCExpertEntry {
    uint w1_shard;
    uint w2_shard;
    ulong w1_off;
    ulong w1_scale_off;
    ulong w2_off;
    ulong w2_scale_off;
};

constant float M4_E2M1_TABLE[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float m4_e8m0_to_f32(uchar s) {
    return (s == 0u) ? ldexp(1.0f, -127) : as_type<float>(uint(s) << 23);
}

inline float clamped_relu2_bf16(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float v = x / clamp_scale;
    float av = abs(v);
    float t = (av > 18.0f) ? copysign(1.0f, v) : tanh(v);
    float c = float(bfloat(clamp_scale * t));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// Metal 4 cooperative-tensor BF16 GEMM (MPP matmul2d natively on bfloat).
// buf0: X (bfloat[M, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float[M, N])
// u0=M(T), u1=N, u2=K, u3=act_mode(0=none,1=clamped_relu2), u4=clamp_bits, u5=out_f32
template <int TM, int TN, int NSG>
kernel void nc_m4_gemm_bf16_impl(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);

    const uint n_tiles = (uint(N) + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    if (m0 >= M || n0 >= N) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (m >= M || n >= N)) continue;
        float v = acc[i];
        if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
        ulong out_idx = ulong(m) * ulong(N) + ulong(n);
        if (out_f32) {
            reinterpret_cast<device float *>(Y)[out_idx] = v;
        } else {
            reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
        }
    }
}

template [[host_name("nc_m4_gemm_bf16_8x32")]]
kernel void nc_m4_gemm_bf16_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_16x32")]]
kernel void nc_m4_gemm_bf16_impl<16, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_16x64")]]
kernel void nc_m4_gemm_bf16_impl<16, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_32x32")]]
kernel void nc_m4_gemm_bf16_impl<32, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_32x64")]]
kernel void nc_m4_gemm_bf16_impl<32, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

// Fused up-to-4-way Metal 4 cooperative-tensor BF16 GEMM sharing X across W0..W3.
// buf0: X, buf1: W0, buf2: Y0, buf3: W1, buf4: Y1, buf5: W2, buf6: Y2, buf7: W3, buf8: Y3
// u0=M(T), u1=K, u2=N0, u3=N1, u4=N2, u5=N3, u6=f32_mask (bits 0..3)
template <int TM, int TN, int NSG>
kernel void nc_m4_gemm_bf16_multi4_impl(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    const device bfloat *W3 [[buffer(7)]],
    device uchar *Y3 [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint N0 = p.u[2];
    const uint N1 = p.u[3];
    const uint N2 = p.u[4];
    const uint N3 = p.u[5];
    const uint f32_mask = p.u[6];

    const uint t0 = (N0 + uint(TN) - 1u) / uint(TN);
    const uint t1 = (N1 + uint(TN) - 1u) / uint(TN);
    const uint t2 = (N2 + uint(TN) - 1u) / uint(TN);
    const uint t3 = (N3 + uint(TN) - 1u) / uint(TN);
    const uint t01 = t0 + t1;
    const uint t012 = t01 + t2;
    const uint tot_nt = t012 + t3;
    if (tot_nt == 0u) return;

    const int m0 = int((tg_lin / tot_nt) * uint(TM));
    const uint nt_loc = tg_lin % tot_nt;
    if (m0 >= M) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    int N_loc;
    int n0;
    bool out_f32;
    if (nt_loc < t0) {
        W_ptr = W0; Y_ptr = Y0; N_loc = int(N0); n0 = int(nt_loc * uint(TN)); out_f32 = (f32_mask & 1u) != 0u;
    } else if (nt_loc < t01) {
        W_ptr = W1; Y_ptr = Y1; N_loc = int(N1); n0 = int((nt_loc - t0) * uint(TN)); out_f32 = (f32_mask & 2u) != 0u;
    } else if (nt_loc < t012) {
        W_ptr = W2; Y_ptr = Y2; N_loc = int(N2); n0 = int((nt_loc - t01) * uint(TN)); out_f32 = (f32_mask & 4u) != 0u;
    } else {
        W_ptr = W3; Y_ptr = Y3; N_loc = int(N3); n0 = int((nt_loc - t012) * uint(TN)); out_f32 = (f32_mask & 8u) != 0u;
    }
    if (n0 >= N_loc) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W_ptr, dextents<int32_t, 2>(K, N_loc));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N_loc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (m >= M || n >= N_loc)) continue;
        ulong out_idx = ulong(m) * ulong(N_loc) + ulong(n);
        if (out_f32) {
            reinterpret_cast<device float *>(Y_ptr)[out_idx] = acc[i];
        } else {
            reinterpret_cast<device bfloat *>(Y_ptr)[out_idx] = bfloat(acc[i]);
        }
    }
}

template [[host_name("nc_m4_gemm_bf16_multi4_8x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_multi4_16x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<16, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_multi4_32x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<32, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

// Metal 4 batched DSA indexer scorer: runs matmul2d across idx_q_hm [H_idx, M, dim] x idx_k_cache [kv_end, dim]^T.
// buf0: idx_q_hm (bfloat[H_idx, M, dim]), buf1: idx_w (bfloat[M, H_idx]),
// buf2: idx_k_cache (bfloat[kv_end, dim]), buf3: scores (float[M, stride_kv])
// u0=M(T), u1=kv_end(start_pos + T), u2=H_idx, u3=dim, u4=stride_kv, u5=w_scale_bits, u6=start_pos
template <int TM, int TN, int NSG>
kernel void nc_m4_dsa_scores_impl(
    const device bfloat *Q_hm [[buffer(0)]],
    const device bfloat *W_hm [[buffer(1)]],
    const device bfloat *K_cache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int H_idx = int(p.u[2]);
    const int K = int(p.u[3]);
    const int stride_kv = int(p.u[4]);
    const float w_scale = as_type<float>(p.u[5]);
    const int start_pos = int(p.u[6]);

    const uint n_tiles = (uint(N) + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    if (m0 >= M || n0 >= N) return;

    threadgroup float tile[TM * TN];
    for (uint idx = tid; idx < uint(TM * TN); idx += uint(NSG * 32)) {
        tile[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(K, N));
    auto mK = tK.slice(0, n0);
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    for (int h = 0; h < H_idx; ++h) {
        const device bfloat *Qh = Q_hm + ulong(h) * ulong(M) * ulong(K);
        auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)Qh, dextents<int32_t, 2>(K, M));
        auto mQ = tQ.slice(0, m0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op.run(mQ, mK, acc);

        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (!inside && (m >= M || n >= N)) continue;
            float d = acc[i];
            if (d > 0.0f) {
                float w = float(W_hm[ulong(m) * ulong(H_idx) + ulong(h)]) * w_scale;
                tile[idx[1] * TN + idx[0]] = fma(w, d, tile[idx[1] * TN + idx[0]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < uint(TM * TN); idx += uint(NSG * 32)) {
        const int lm = int(idx / uint(TN));
        const int ln = int(idx % uint(TN));
        const int m = m0 + lm;
        const int n = n0 + ln;
        if (m < M && n < N) {
            scores[ulong(m) * ulong(stride_kv) + ulong(n)] = (n <= start_pos + m) ? tile[idx] : -INFINITY;
        }
    }
}

template [[host_name("nc_m4_dsa_scores_8x32")]]
kernel void nc_m4_dsa_scores_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, const device bfloat *, device float *, constant NCParams &, uint, uint);

template [[host_name("nc_m4_dsa_scores_16x64")]]
kernel void nc_m4_dsa_scores_impl<16, 64, 4>(
    const device bfloat *, const device bfloat *, const device bfloat *, device float *, constant NCParams &, uint, uint);

inline uint4 m4_load_16b_kind(const device uchar *p, uint kind) {
    if (kind == 0u) return *reinterpret_cast<const device uint4 *>(p);
    if (kind == 1u) {
        const device uint *u = reinterpret_cast<const device uint *>(p);
        return uint4(u[0], u[1], u[2], u[3]);
    }
    if (kind == 2u) {
        const device ushort *h = reinterpret_cast<const device ushort *>(p);
        return uint4(
            uint(h[0]) | (uint(h[1]) << 16u),
            uint(h[2]) | (uint(h[3]) << 16u),
            uint(h[4]) | (uint(h[5]) << 16u),
            uint(h[6]) | (uint(h[7]) << 16u));
    }
    return uint4(
        uint(p[0])  | (uint(p[1])  << 8u) | (uint(p[2])  << 16u) | (uint(p[3])  << 24u),
        uint(p[4])  | (uint(p[5])  << 8u) | (uint(p[6])  << 16u) | (uint(p[7])  << 24u),
        uint(p[8])  | (uint(p[9])  << 8u) | (uint(p[10]) << 16u) | (uint(p[11]) << 24u),
        uint(p[12]) | (uint(p[13]) << 8u) | (uint(p[14]) << 16u) | (uint(p[15]) << 24u));
}

inline void m4_unpack_u32_lut(uint word, float sc, threadgroup bfloat *dst) {
    float4 lo = float4(
        M4_E2M1_TABLE[word & 0xFu],
        M4_E2M1_TABLE[(word >> 4u) & 0xFu],
        M4_E2M1_TABLE[(word >> 8u) & 0xFu],
        M4_E2M1_TABLE[(word >> 12u) & 0xFu]) * sc;
    float4 hi = float4(
        M4_E2M1_TABLE[(word >> 16u) & 0xFu],
        M4_E2M1_TABLE[(word >> 20u) & 0xFu],
        M4_E2M1_TABLE[(word >> 24u) & 0xFu],
        M4_E2M1_TABLE[word >> 28u]) * sc;
    *reinterpret_cast<threadgroup bfloat4 *>(dst) = bfloat4(lo);
    *reinterpret_cast<threadgroup bfloat4 *>(dst + 4u) = bfloat4(hi);
}

// Metal 4 Cooperative-Tensor Grouped MXFP4 MoE (BN=64, BK=64, NSG=4 => 128 threads, 1 MXFP4 block/thread).
// grid = (ceilDiv(N, 64), gy, 1), tg = (128, 1, 1)
// W1: out is bfloat[T*topk, N] with clamped_relu2; W2: out is float[T*topk, N].
template <int BM, bool IS_W1>
kernel void nc_m4_mxfp4_moe_impl(
    const device uchar *s0 [[buffer(0)]],
    const device uchar *s1 [[buffer(1)]],
    const device uchar *s2 [[buffer(2)]],
    const device uchar *s3 [[buffer(3)]],
    const device bfloat *X [[buffer(4)]],
    const device int *active_eids [[buffer(5)]],
    const device uint *group_off [[buffer(6)]],
    const device uint *pair_tok [[buffer(7)]],
    const device uint *pair_k [[buffer(8)]],
    const device NCExpertEntry *table [[buffer(9)]],
    device uchar *out_buf [[buffer(10)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint topk = p.u[1];
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const uint E = IS_W1 ? p.u[5] : p.u[4];

    const uint n_active = uint(active_eids[E]);
    const uint ag = tgp.y;
    const uint n0 = tgp.x * 64u;
    if (ag >= n_active || n0 >= N) return;

    const int eid = active_eids[ag];
    const uint g_beg = group_off[ag];
    const uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    const uint sh = IS_W1 ? ent.w1_shard : ent.w2_shard;
    const device uchar *base = (sh == 0u) ? s0 : (sh == 1u) ? s1 : (sh == 2u) ? s2 : s3;
    const device uchar *exp_base = base + (IS_W1 ? ent.w1_off : ent.w2_off);
    const device uchar *sc_base = base + (IS_W1 ? ent.w1_scale_off : ent.w2_scale_off);
    const uint K2 = K >> 1u;
    const uint n_blocks = K >> 5u;

    threadgroup uint s_tok[BM];
    threadgroup uint s_k[BM];
    threadgroup bfloat sX[BM * 64];
    threadgroup bfloat sW[64 * 64];

    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX, dextents<int32_t, 2>(64, BM));
    auto tW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sW, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const uint lr = tid >> 1u;
    const uint lb = tid & 1u;
    const uint gr = n0 + lr;
    const bool valid_row = (gr < N);
    const device uchar *w_row = valid_row ? (exp_base + ulong(gr) * K2) : exp_base;
    const device uchar *sc_row = valid_row ? (sc_base + ulong(gr) * n_blocks) : sc_base;
    const ulong addr = (ulong)w_row;
    const uint align_kind = ((addr & 15ul) == 0ul) ? 0u : ((addr & 3ul) == 0ul) ? 1u : ((addr & 1ul) == 0ul) ? 2u : 3u;
    const uint n_xvec = uint(BM) * 16u;

    for (uint m_off = g_beg; m_off < g_end; m_off += uint(BM)) {
        const uint m_cnt = min(uint(BM), g_end - m_off);
        if (tid < m_cnt) {
            s_tok[tid] = pair_tok[m_off + tid];
            s_k[tid] = pair_k[m_off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 2u) {
            for (uint idx4 = tid; idx4 < n_xvec; idx4 += 128u) {
                uint mr = idx4 >> 4u;
                uint mk4 = idx4 & 15u;
                uint k_off = blk0 * 32u + mk4 * 4u;
                bfloat4 xv = bfloat4(float4(0.0f));
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device bfloat4 *>(X + xrow * K + k_off);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(sX + mr * 64u + mk4 * 4u) = xv;
            }

            uint blk = blk0 + lb;
            uint wdst = lr * 64u + lb * 32u;
            if (valid_row && blk < n_blocks) {
                float sc = m4_e8m0_to_f32(sc_row[blk]);
                uint4 bw = m4_load_16b_kind(w_row + ulong(blk) * 16u, align_kind);
                m4_unpack_u32_lut(bw.x, sc, sW + wdst);
                m4_unpack_u32_lut(bw.y, sc, sW + wdst + 8u);
                m4_unpack_u32_lut(bw.z, sc, sW + wdst + 16u);
                m4_unpack_u32_lut(bw.w, sc, sW + wdst + 24u);
            } else {
                for (uint wi = 0u; wi < 8u; ++wi) {
                    *reinterpret_cast<threadgroup bfloat4 *>(sW + wdst + wi * 4u) = bfloat4(float4(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            const uint n = n0 + ln;
            if (lm < m_cnt && n < N) {
                ulong out_slot = ulong(s_tok[lm]) * topk + s_k[lm];
                float v = acc[i];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Flattened 2x16 sW-Sharing Prefill MXFP4 MoE (BM=32 per tile, 2x 16x64 inner matmul2d sharing sW).
// buf6: tile_recs (uint4[max_tiles + 1], tile_recs[0].x = n_tiles, tile_recs[tile_id + 1] = (ag, m_beg, m_end, 0))
// grid = (ceilDiv(N, 64), max_tiles, 1), tg = (128, 1, 1)
template <bool IS_W1>
kernel void nc_m4_mxfp4_moe_2x16_flat_impl(
    const device uchar *s0 [[buffer(0)]],
    const device uchar *s1 [[buffer(1)]],
    const device uchar *s2 [[buffer(2)]],
    const device uchar *s3 [[buffer(3)]],
    const device bfloat *X [[buffer(4)]],
    const device int *active_eids [[buffer(5)]],
    const device uint4 *tile_recs [[buffer(6)]],
    const device uint *pair_tok [[buffer(7)]],
    const device uint *pair_k [[buffer(8)]],
    const device NCExpertEntry *table [[buffer(9)]],
    device uchar *out_buf [[buffer(10)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint topk = p.u[1];
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);

    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 64u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = m_end - m_beg;
    const int eid = active_eids[ag];

    NCExpertEntry ent = table[eid];
    const uint sh = IS_W1 ? ent.w1_shard : ent.w2_shard;
    const device uchar *base = (sh == 0u) ? s0 : (sh == 1u) ? s1 : (sh == 2u) ? s2 : s3;
    const device uchar *exp_base = base + (IS_W1 ? ent.w1_off : ent.w2_off);
    const device uchar *sc_base = base + (IS_W1 ? ent.w1_scale_off : ent.w2_scale_off);
    const uint K2 = K >> 1u;
    const uint n_blocks = K >> 5u;

    threadgroup uint s_tok[32];
    threadgroup uint s_k[32];
    threadgroup uint4 sX_raw[32 * 8];
    threadgroup uint4 sW_raw[64 * 8];
    threadgroup bfloat *sX = reinterpret_cast<threadgroup bfloat *>(sX_raw);
    threadgroup bfloat *sW = reinterpret_cast<threadgroup bfloat *>(sW_raw);

    if (tid < m_cnt) {
        s_tok[tid] = pair_tok[m_beg + tid];
        s_k[tid] = pair_k[m_beg + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr = tid >> 1u;
    const uint lb = tid & 1u;
    const uint gr = n0 + lr;
    const bool valid_row = (gr < N);
    const device uchar *w_row = valid_row ? (exp_base + ulong(gr) * K2) : exp_base;
    const device uchar *sc_row = valid_row ? (sc_base + ulong(gr) * n_blocks) : sc_base;
    const ulong addr = (ulong)w_row;
    const uint align_kind = ((addr & 15ul) == 0ul) ? 0u : ((addr & 3ul) == 0ul) ? 1u : ((addr & 1ul) == 0ul) ? 2u : 3u;
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul) && ((K & 7u) == 0u);

    auto tW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sW, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX, dextents<int32_t, 2>(64, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
    const bool has_t1 = (m_cnt > 16u);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (has_t1 && acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    const uint n_xvec16 = has_t1 ? 256u : 128u;
    const uint n_xvec4 = has_t1 ? 512u : 256u;
    for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 2u) {
        if (x_al16) {
            for (uint idx8 = tid; idx8 < n_xvec16; idx8 += 128u) {
                uint mr = idx8 >> 3u;
                uint mk8 = idx8 & 7u;
                uint k_off = blk0 * 32u + mk8 * 8u;
                uint4 xv = uint4(0u);
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device uint4 *>(X + xrow * K + k_off);
                }
                sX_raw[mr * 8u + mk8] = xv;
            }
        } else {
            for (uint idx4 = tid; idx4 < n_xvec4; idx4 += 128u) {
                uint mr = idx4 >> 4u;
                uint mk4 = idx4 & 15u;
                uint k_off = blk0 * 32u + mk4 * 4u;
                bfloat4 xv = bfloat4(float4(0.0f));
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device bfloat4 *>(X + xrow * K + k_off);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(sX + mr * 64u + mk4 * 4u) = xv;
            }
        }

        uint blk = blk0 + lb;
        uint wdst = lr * 64u + lb * 32u;
        if (valid_row && blk < n_blocks) {
            float sc = m4_e8m0_to_f32(sc_row[blk]);
            uint4 bw = m4_load_16b_kind(w_row + ulong(blk) * 16u, align_kind);
            m4_unpack_u32_lut(bw.x, sc, sW + wdst);
            m4_unpack_u32_lut(bw.y, sc, sW + wdst + 8u);
            m4_unpack_u32_lut(bw.z, sc, sW + wdst + 16u);
            m4_unpack_u32_lut(bw.w, sc, sW + wdst + 24u);
        } else {
            for (uint wi = 0u; wi < 8u; ++wi) {
                *reinterpret_cast<threadgroup bfloat4 *>(sW + wdst + wi * 4u) = bfloat4(float4(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tX0, tW, acc0);
        if (has_t1) {
            auto tX1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX + 1024u, dextents<int32_t, 2>(64, 16));
            op.run(tX1, tW, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (!acc0.is_valid_element(i)) continue;
        auto idx = acc0.get_multidimensional_index(i);
        const uint ln = uint(idx[0]);
        const uint lm = uint(idx[1]);
        const uint n = n0 + ln;
        if (n >= N) continue;
        if (lm < m_cnt) {
            ulong out_slot = ulong(s_tok[lm]) * topk + s_k[lm];
            float v = acc0[i];
            if (IS_W1) {
                reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                    bfloat(clamped_relu2_bf16(v, clamp_scale));
            } else {
                reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
            }
        }
        if (has_t1 && (16u + lm) < m_cnt) {
            ulong out_slot = ulong(s_tok[16u + lm]) * topk + s_k[16u + lm];
            float v = acc1[i];
            if (IS_W1) {
                reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                    bfloat(clamped_relu2_bf16(v, clamp_scale));
            } else {
                reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
            }
        }
    }
}

template [[host_name("nc_m4_mxfp4_moe_w1_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, true>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, false>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, true>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, false>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<true>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<false>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

// ---- CLS Stage-1 Telemetry Kernel (Metal 4.0) ----
// Exact 2-pass per-row softmax over vocab V -> 6 LE f32 (24 B/row):
//   out_stats[out_row_off + row] = (nll_bits, entropy_bits, p1, p2, p3, p4)
// buf0: logits (float[M, V]), buf1: targets (uint[>= target_off + M]),
// buf2: out_stats (float[>= (out_row_off + M) * 6])
// u0=M, u1=V, u2=target_off, u3=out_row_off
// grid = (M, 1, 1), tg = (256, 1, 1)
constant float NC_CLS_LOG2E = 1.4426950408889634f;

inline float4 nc_cls_top4_insert(float4 t, float v) {
    if (v > t.w) {
        if (v > t.z) {
            if (v > t.y) {
                if (v > t.x) {
                    t = float4(v, t.x, t.y, t.z);
                } else {
                    t = float4(t.x, v, t.y, t.z);
                }
            } else {
                t = float4(t.x, t.y, v, t.z);
            }
        } else {
            t = float4(t.x, t.y, t.z, v);
        }
    }
    return t;
}

inline float4 nc_cls_top4_merge(float4 a, float4 b) {
    float out[4];
    uint ia = 0u;
    uint ib = 0u;
    #pragma unroll
    for (uint idx = 0u; idx < 4u; ++idx) {
        float va = (ia == 0u) ? a.x : ((ia == 1u) ? a.y : ((ia == 2u) ? a.z : a.w));
        float vb = (ib == 0u) ? b.x : ((ib == 1u) ? b.y : ((ib == 2u) ? b.z : b.w));
        if (va >= vb) {
            out[idx] = va;
            ia++;
        } else {
            out[idx] = vb;
            ib++;
        }
    }
    return float4(out[0], out[1], out[2], out[3]);
}

inline float4 nc_cls_simd_top4_reduce(float4 t) {
    #pragma unroll
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        float4 other = float4(
            simd_shuffle_down(t.x, delta),
            simd_shuffle_down(t.y, delta),
            simd_shuffle_down(t.z, delta),
            simd_shuffle_down(t.w, delta)
        );
        t = nc_cls_top4_merge(t, other);
    }
    return t;
}

inline bool nc_cls_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

inline bool nc_cls_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

kernel void nc_cls_telemetry(
    const device float *logits [[buffer(0)]],
    const device uint *targets [[buffer(1)]],
    device float *out_stats [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    uint row = tgid;
    uint M = p.u[0];
    uint V = p.u[1];
    uint target_off = p.u[2];
    uint out_row_off = p.u[3];
    threadgroup float4 tg_top4[8];
    threadgroup uint tg_nan[8];
    threadgroup float tg_se[8];
    threadgroup float tg_sve[8];
    if (row >= M || V == 0u) return;

    uint simd = lid >> 5u;
    uint lane = lid & 31u;
    const device float *row_logits = logits + ulong(row) * ulong(V);

    // Pass 1: exact row max + tie-preserving top-4 + explicit bitwise NaN scan (fast-math safe).
    float4 top4 = float4(-INFINITY);
    uint local_nan = 0u;
    for (uint j = lid; j < V; j += 256u) {
        float v = row_logits[j];
        if (nc_cls_is_nan(v)) {
            local_nan = 1u;
        } else {
            top4 = nc_cls_top4_insert(top4, v);
        }
    }
    top4 = nc_cls_simd_top4_reduce(top4);
    local_nan = simd_max(local_nan);

    if (lane == 0u) {
        tg_top4[simd] = top4;
        tg_nan[simd] = local_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float4 sg = (lane < 8u) ? tg_top4[lane] : float4(-INFINITY);
        uint nv = (lane < 8u) ? tg_nan[lane] : 0u;
        #pragma unroll
        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            float4 other = float4(
                simd_shuffle_down(sg.x, delta),
                simd_shuffle_down(sg.y, delta),
                simd_shuffle_down(sg.z, delta),
                simd_shuffle_down(sg.w, delta)
            );
            sg = nc_cls_top4_merge(sg, other);
        }
        nv = simd_max(nv);
        if (lane == 0u) {
            tg_top4[0] = sg;
            tg_nan[0] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 global_top4 = tg_top4[0];
    float max_val = global_top4.x;
    if (tg_nan[0] != 0u || !nc_cls_is_finite(max_val)) {
        if (lid == 0u) {
            device float *out = out_stats + ulong(out_row_off + row) * 6ul;
            for (uint k = 0u; k < 6u; ++k) out[k] = 0.0f;
        }
        return;
    }

    // Pass 2: exact sum(exp(v - max)) and sum((v - max) * exp(v - max)) in FP32.
    float local_se = 0.0f;
    float local_sve = 0.0f;
    for (uint j = lid; j < V; j += 256u) {
        float diff = row_logits[j] - max_val;
        float e = metal::precise::exp(diff);
        local_se += e;
        if (e > 0.0f) local_sve += diff * e;
    }
    local_se = simd_sum(local_se);
    local_sve = simd_sum(local_sve);

    if (lane == 0u) {
        tg_se[simd] = local_se;
        tg_sve[simd] = local_sve;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float sum_exp = 0.0f;
        float sum_v_exp = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            sum_exp += tg_se[s];
            sum_v_exp += tg_sve[s];
        }
        bool ok = nc_cls_is_finite(sum_exp) && (sum_exp > 0.0f) && nc_cls_is_finite(sum_v_exp);
        float inv_se = ok ? (1.0f / sum_exp) : 0.0f;
        float log_se = ok ? metal::precise::log(sum_exp) : 0.0f;
        float h_raw = ok ? ((log_se - sum_v_exp * inv_se) * NC_CLS_LOG2E) : 0.0f;
        float h_bits = (ok && nc_cls_is_finite(h_raw)) ? max(0.0f, h_raw) : 0.0f;

        uint target = targets[target_off + row];
        float nll_bits = 0.0f;
        if (target < V && ok) {
            float tl = row_logits[target];
            if (nc_cls_is_finite(tl)) {
                float nll_raw = (max_val + log_se - tl) * NC_CLS_LOG2E;
                if (nc_cls_is_finite(nll_raw)) nll_bits = max(0.0f, nll_raw);
            }
        }

        float p1 = (nc_cls_is_finite(global_top4.x) && ok) ? (metal::precise::exp(global_top4.x - max_val) * inv_se) : 0.0f;
        float p2 = (nc_cls_is_finite(global_top4.y) && ok) ? (metal::precise::exp(global_top4.y - max_val) * inv_se) : 0.0f;
        float p3 = (nc_cls_is_finite(global_top4.z) && ok) ? (metal::precise::exp(global_top4.z - max_val) * inv_se) : 0.0f;
        float p4 = (nc_cls_is_finite(global_top4.w) && ok) ? (metal::precise::exp(global_top4.w - max_val) * inv_se) : 0.0f;

        device float *out = out_stats + ulong(out_row_off + row) * 6ul;
        out[0] = nll_bits;
        out[1] = h_bits;
        out[2] = nc_cls_is_finite(p1) ? p1 : 0.0f;
        out[3] = nc_cls_is_finite(p2) ? p2 : 0.0f;
        out[4] = nc_cls_is_finite(p3) ? p3 : 0.0f;
        out[5] = nc_cls_is_finite(p4) ? p4 : 0.0f;
    }
}
