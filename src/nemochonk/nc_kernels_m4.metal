#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NCParams {
    uint u[16];
};

struct NCExpertEntry {
    ulong w1_ptr;
    ulong w1_scale_ptr;
    ulong w2_ptr;
    ulong w2_scale_ptr;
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
    const device bfloat *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device uchar *out_buf [[buffer(6)]],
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
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_ptr : ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_scale_ptr : ent.w2_scale_ptr);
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
    const device bfloat *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device uchar *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint topk = p.u[1];
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_half = IS_W1 && (p.u[6] != 0u);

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
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_ptr : ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_scale_ptr : ent.w2_scale_ptr);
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
            float v = acc0[i];
            if (out_half) {
                reinterpret_cast<device half *>(out_buf)[ulong(m_beg + lm) * N + n] =
                    half(clamped_relu2_bf16(v, clamp_scale));
            } else {
                ulong out_slot = ulong(s_tok[lm]) * topk + s_k[lm];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
        if (has_t1 && (16u + lm) < m_cnt) {
            float v = acc1[i];
            if (out_half) {
                reinterpret_cast<device half *>(out_buf)[ulong(m_beg + 16u + lm) * N + n] =
                    half(clamped_relu2_bf16(v, clamp_scale));
            } else {
                ulong out_slot = ulong(s_tok[16u + lm]) * topk + s_k[16u + lm];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
    }
}

template [[host_name("nc_m4_mxfp4_moe_w1_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, true>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, false>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, true>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, false>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<true>(
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<false>(
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

// ---- M5 Ultra Zero-TG Direct-CT 64x64 GROUP_M=8 Swizzled BF16 NAX GEMM ----
// buf0: X (bfloat[M, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float[M, N])
// u0=M(T), u1=N, u2=K, u3=act_mode, u4=clamp_bits, u5=out_f32
// grid = (ceilDiv(M, 64) * ceilDiv(N, 64), 1, 1), tg = (128, 1, 1) (4 SGs, 0B TG SRAM, 0 barriers)
kernel void nc_m4_gemm_bf16_64x64_ztg(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) return;

    const uint m_tiles = (M + 63u) >> 6u;
    const uint n_tiles = (N + 63u) >> 6u;
    if (ulong(tgid) >= ulong(m_tiles) * ulong(n_tiles)) return;

    uint tm, tn;
    if (m_tiles >= 8u) {
        constexpr uint GROUP_M = 8u;
        const uint group_size = GROUP_M * n_tiles;
        const uint gid = tgid / group_size;
        const uint first_m = gid * GROUP_M;
        const uint group_m = min(m_tiles - first_m, GROUP_M);
        const uint local = tgid % group_size;
        tm = first_m + (local % group_m);
        tn = local / group_m;
    } else {
        tm = tgid / n_tiles;
        tn = tgid % n_tiles;
    }

    const uint m_sg = tm * 64u + (sg >> 1u) * 32u;
    const uint n_sg = tn * 64u + (sg & 1u) * 32u;
    if (m_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = 2u * fn;

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    device const bfloat *a_row[4];
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint mr = min(m_sg + mb * 16u + fm + r * 8u, M - 1u);
            a_row[mb * 2u + r] = X + ulong(mr) * ulong(K) + ulong(fcol);
        }
    }
    device const bfloat *b_row[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint nr = min(n_sg + (r >> 1u) * 16u + (r & 1u) * 8u + fm, N - 1u);
        b_row[r] = W + ulong(nr) * ulong(K) + ulong(fcol);
    }

    for (uint kk = 0u; kk < K; kk += 32u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint4 v = *reinterpret_cast<device const uint4 *>(b_row[r] + kk);
            const bfloat4 b0 = as_type<bfloat4>(v.xy);
            const bfloat4 b1 = as_type<bfloat4>(v.zw);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_b[r * 4u + j] = b0[j];
                ct_b[16u + r * 4u + j] = b1[j];
            }
        }
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < 2u; ++mb) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint4 v = *reinterpret_cast<device const uint4 *>(a_row[mb * 2u + r] + kk);
                const bfloat4 a0 = as_type<bfloat4>(v.xy);
                const bfloat4 a1 = as_type<bfloat4>(v.zw);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[mb * 16u + r * 4u + j] = a0[j];
                    ct_a[mb * 16u + 8u + r * 4u + j] = a1[j];
                }
            }
        }
        op.run(ct_a, ct_b, ct_c);
    }

    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint tn_i = 0u; tn_i < 2u; ++tn_i) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint m_idx = m_sg + mb * 16u + fm + r * 8u;
                if (m_idx >= M) continue;
                const ulong out_row = ulong(m_idx) * ulong(N);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint n_idx = n_sg + tn_i * 16u + fn + j;
                    if (n_idx < N) {
                        float v = ct_c[mb * 16u + tn_i * 8u + r * 4u + j];
                        if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
                        if (out_f32) reinterpret_cast<device float *>(Y)[out_row + ulong(n_idx)] = v;
                        else         reinterpret_cast<device bfloat *>(Y)[out_row + ulong(n_idx)] = bfloat(v);
                    }
                }
            }
        }
    }
}

// ---- M5 Ultra W8A8 INT8 NAX Q8 Affine gs=64 Prefill (zero TG SRAM, zero barriers) ----
// buf1: W (uchar[N, K]), buf2: Y (bfloat/float[T, N]), buf3: S (bfloat[N, K/64]), buf4: B (bfloat[N, K/64])
// buf5: qa (signed char[T, K]), buf6: sa (float[K/64, sa_stride]), buf7: ra (short[K/64, sa_stride])
// u0=T, u1=N, u2=K, u3=act_mode, u4=clamp_bits, u5=out_f32, u6=sa_stride
template <uint BM_TOK, uint WM, uint WN>
static inline void nc_m4_q8_a8_nax_impl(
    const device uchar *wb,
    device uchar *Y,
    const device uchar *sb,
    const device uchar *bb,
    const device signed char *qa,
    const device float *sa,
    const device short *ra,
    constant NCParams &p,
    uint tgid,
    uint sg,
    uint lane)
{
    static_assert(WN == 4u && (WM == 1u || WM == 2u), "unsupported 1acc Q8A8 SG grid");
    constexpr uint BN_OUT = WN * 16u;
    const uint T = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    const uint sa_stride = p.u[6];
    if (T == 0u || N == 0u || K == 0u || (K & 63u) != 0u || sa_stride < T) return;

    const uint m_tiles = (T + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (N + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    const uint n_tile = tgid % n_tiles;
    const uint m_tile = tgid / n_tiles;
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = n_tile * BN_OUT + sg_n * 16u;
    if (tok_sg >= T || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint cx = fn >> 2u;

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_mac, execution_simdgroup> op_mac;

    auto ct_a = op_mac.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_mac.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op_mac.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float out_acc[16];
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) out_acc[e] = 0.0f;

    const uint groups = K >> 6u;
    const uint n_eff0 = min(n_sg + fm, N - 1u);
    const uint n_eff1 = min(n_sg + fm + 8u, N - 1u);
    device const uchar *w_base0 = wb + ulong(n_eff0) * ulong(K) + ulong(cx) * 16ul;
    device const uchar *w_base1 = wb + ulong(n_eff1) * ulong(K) + ulong(cx) * 16ul;
    device const bfloat *s0 = reinterpret_cast<device const bfloat *>(sb) + ulong(n_eff0) * ulong(groups);
    device const bfloat *s1 = reinterpret_cast<device const bfloat *>(sb) + ulong(n_eff1) * ulong(groups);
    device const bfloat *b0 = reinterpret_cast<device const bfloat *>(bb) + ulong(n_eff0) * ulong(groups);
    device const bfloat *b1 = reinterpret_cast<device const bfloat *>(bb) + ulong(n_eff1) * ulong(groups);

    device const signed char *qa_base[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint m_eff = min(tok_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, T - 1u);
        qa_base[q] = qa + ulong(m_eff) * ulong(K) + ulong(cx) * 16ul;
    }

    const bool cap_al4 = (sa_stride & 3u) == 0u;
    const bool h0_vec_ok = cap_al4 && (tok_sg + 16u <= T);
    const bool h1_vec_ok = cap_al4 && (tok_sg + 32u <= T);

    for (uint g = 0u; g < groups; ++g) {
        const ulong g_byte = ulong(g) * 64ul;
        const uint4 wg[2] = {
            *reinterpret_cast<const device uint4 *>(w_base0 + g_byte),
            *reinterpret_cast<const device uint4 *>(w_base1 + g_byte)
        };

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const ulong qt_off = g_byte + ulong(t) * 4ul;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint a_word = *reinterpret_cast<const device uint *>(qa_base[q] + qt_off);
                const char4 quad = as_type<char4>(a_word);
                const uint base = q * 4u;
                ct_b[base + 0u] = quad.x;
                ct_b[base + 1u] = quad.y;
                ct_b[base + 2u] = quad.z;
                ct_b[base + 3u] = quad.w;
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const char4 quad = as_type<char4>(wg[r][t] ^ 0x80808080u);
                ct_a[r * 4u + 0u] = quad.x;
                ct_a[r * 4u + 1u] = quad.y;
                ct_a[r * 4u + 2u] = quad.z;
                ct_a[r * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_mul.run(ct_a, ct_b, ct_c);
            else         op_mac.run(ct_a, ct_b, ct_c);
        }

        const float sw0 = float(s0[g]);
        const float sw1 = float(s1[g]);
        const float bw0 = float(b0[g]);
        const float bw1 = float(b1[g]);
        const float corr0 = fma(128.0f, sw0, bw0);
        const float corr1 = fma(128.0f, sw1, bw1);

        const ulong g_meta = ulong(g) * ulong(sa_stride);
        device const float *srow = sa + g_meta;
        device const short *rrow = ra + g_meta;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            const uint t0 = tok_sg + h * 16u + fn;
            const bool vec_ok = (h == 0u) ? h0_vec_ok : h1_vec_ok;
            float4 sv, rv;
            if (vec_ok) {
                sv = *reinterpret_cast<const device float4 *>(srow + t0);
                const short4 r4 = *reinterpret_cast<const device short4 *>(rrow + t0);
                rv = float4(float(r4.x), float(r4.y), float(r4.z), float(r4.w));
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const bool valid = (t0 + c) < T;
                    sv[c] = valid ? srow[t0 + c] : 0.0f;
                    rv[c] = valid ? float(rrow[t0 + c]) : 0.0f;
                }
            }
            const uint base = h * 8u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const float s_g = sv[c];
                const float rg = rv[c];
                out_acc[base + c] = fma(s_g, fma(sw0, float(ct_c[base + c]), corr0 * rg), out_acc[base + c]);
                out_acc[base + 4u + c] = fma(s_g, fma(sw1, float(ct_c[base + 4u + c]), corr1 * rg), out_acc[base + 4u + c]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < T && out_idx < N) {
            float val = out_acc[e];
            if (act_mode == 1u) val = clamped_relu2_bf16(val, clamp_scale);
            const ulong o = ulong(tok_idx) * ulong(N) + ulong(out_idx);
            if (out_f32) reinterpret_cast<device float *>(Y)[o] = val;
            else         reinterpret_cast<device bfloat *>(Y)[o] = bfloat(val);
        }
    }
}

kernel void nc_m4_q8_a8_nax_32x64(
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device uchar *S [[buffer(3)]],
    const device uchar *B [[buffer(4)]],
    const device signed char *qa [[buffer(5)]],
    const device float *sa [[buffer(6)]],
    const device short *ra [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_a8_nax_impl<32u, 1u, 4u>(W, Y, S, B, qa, sa, ra, p, tgid, sg, lane);
}

kernel void nc_m4_q8_a8_nax_64x64(
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device uchar *S [[buffer(3)]],
    const device uchar *B [[buffer(4)]],
    const device signed char *qa [[buffer(5)]],
    const device float *sa [[buffer(6)]],
    const device short *ra [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_a8_nax_impl<64u, 2u, 4u>(W, Y, S, B, qa, sa, ra, p, tgid, sg, lane);
}

// ---- M5 Ultra MSL 4.1 Native fp4_e2m1 + ue8m0 BN=128 4sg MoE w2 (contiguous grouped) ----
#if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) && defined(__HAVE_TENSOR_MULTIPLANE__)
kernel void nc_m4_mxfp4_moe_w2_fp4_flat(
    const device half *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device float *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    const uint N = p.u[2];
    const uint K = p.u[3];
    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 128u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = min(m_end - m_beg, 32u);
    if (m_cnt == 0u) return;

    const int eid = active_eids[ag];
    NCExpertEntry ent = table[eid];

    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;
    using CTensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;

    const int bm_eff = int(m_cnt);
    const int bn_eff = int(min(128u, N - n0));
    ATensor tA(const_cast<device half *>(X) + ulong(m_beg) * ulong(K),
               metal::dextents<int, 2>(int(K), bm_eff));
    device uchar *w_base = reinterpret_cast<device uchar *>(ent.w2_ptr);
    device uchar *s_base = reinterpret_cast<device uchar *>(ent.w2_scale_ptr);
    BTensor tB(w_base + ulong(n0) * ulong(K >> 1u),
               metal::dextents<int, 2>(int(K), bn_eff),
               ScaleTag(s_base + ulong(n0) * ulong(K >> 5u)));
    CTensor tC(out_buf + ulong(m_beg) * ulong(N) + ulong(n0),
               metal::dextents<int, 2>(bn_eff, bm_eff),
               metal::array<int, 2>{1, int(N)});
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

kernel void nc_m4_mxfp4_moe_w1_fp4_flat(
    const device half *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device half *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 128u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = min(m_end - m_beg, 32u);
    if (m_cnt == 0u) return;

    const int eid = active_eids[ag];
    NCExpertEntry ent = table[eid];

    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;

    const int bm_eff = int(m_cnt);
    const int bn_eff = int(min(128u, N - n0));
    ATensor tA(const_cast<device half *>(X) + ulong(m_beg) * ulong(K),
               metal::dextents<int, 2>(int(K), bm_eff));
    device uchar *w_base = reinterpret_cast<device uchar *>(ent.w1_ptr);
    device uchar *s_base = reinterpret_cast<device uchar *>(ent.w1_scale_ptr);
    BTensor tB(w_base + ulong(n0) * ulong(K >> 1u),
               metal::dextents<int, 2>(int(K), bn_eff),
               ScaleTag(s_base + ulong(n0) * ulong(K >> 5u)));
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<ATensor, BTensor, float>();
    op.run(tA, tB, acc);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint ln = uint(idx[0]);
        const uint lm = uint(idx[1]);
        if (lm < m_cnt && (n0 + ln) < N) {
            out_buf[ulong(m_beg + lm) * ulong(N) + ulong(n0 + ln)] =
                half(clamped_relu2_bf16(acc[i], clamp_scale));
        }
    }
}
#endif
