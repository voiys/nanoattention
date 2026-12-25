// MSL 4.0/4.1 MPP (NAX) kernels for Muse-Glimmer Vision (50-layer BF16 ViT-G/14).
// Params bound by FireLang runtime at [[buffer(11)]]: struct GLParams { uint u[16]; }.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GLParams {
    uint u[16];
};

inline float glv_m4_bf16_u(const device uchar *p, ulong idx) {
    ulong off = idx * 2ul;
    ushort b = ushort(p[off]) | (ushort(p[off + 1ul]) << 8u);
    return as_type<float>(uint(b) << 16u);
}

inline float glv_m4_erf(float x) {
    float ax = fabs(x);
    if (ax > 6.0f) return x < 0.0f ? -1.0f : 1.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::precise::exp(-ax * ax);
    return x < 0.0f ? -y : y;
}

inline float glv_m4_gelu(float x) {
    return 0.5f * x * (1.0f + glv_m4_erf(x * 0.70710678118654752440f));
}

inline void glv_m4_swizzle(uint tgid, uint m_tiles, uint n_tiles, thread uint &tm, thread uint &tn) {
    constexpr uint GROUP_M = 8u;
    if (m_tiles < 4u) {
        tn = tgid % n_tiles;
        tm = tgid / n_tiles;
        return;
    }
    uint panel_tiles = GROUP_M * n_tiles;
    uint panel = tgid / panel_tiles;
    uint first_m = panel * GROUP_M;
    uint group_m = min(GROUP_M, m_tiles - first_m);
    uint in_panel = tgid - panel * panel_tiles;
    tm = first_m + (in_panel % group_m);
    tn = in_panel / group_m;
}

// buf0: src[n] (f32), buf1: dst[n] (bf16); u0=n
// Dispatch: ceil(n/1024) TGs of 256 threads.
kernel void glv_f32_to_bf16(
    const device float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint n = p.u[0];
    uint base = gid * 4u;
    if (base + 3u < n) {
        float4 v = *reinterpret_cast<const device float4 *>(src + base);
        *reinterpret_cast<device bfloat4 *>(dst + base) = bfloat4(v);
    } else {
        for (uint i = base; i < n && i < base + 4u; ++i) dst[i] = bfloat(src[i]);
    }
}

template <uint BM>
inline void glv_m4_bf16_nax_impl(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *b_buf,
    device float *y_buf,
    constant GLParams &p,
    uint tgid) {
    const uint R = p.u[0];
    const uint M = p.u[1];
    const uint N = p.u[2];
    const uint kind = p.u[3];
    const bool has_bias = (p.u[4] != 0u);
    const bool out_bf16 = (p.u[5] != 0u);
    if (R == 0u || M == 0u || N == 0u || (((ulong)W & 1ul) != 0ul)) return;

    const uint r_tiles = (R + BM - 1u) / BM;
    const uint m_tiles = (M + 63u) >> 6u;
    if (tgid >= r_tiles * m_tiles) return;

    uint tr = 0u, tm = 0u;
    glv_m4_swizzle(tgid, r_tiles, m_tiles, tr, tm);
    const uint r0 = tr * BM;
    const uint m0 = tm * 64u;
    if (r0 >= R || m0 >= M) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(int(N), int(R)));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W, dextents<int32_t, 2>(int(N), int(M)));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 64, static_cast<int>(metal::dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sX = tX.slice(0, int(r0));
    auto sW = tW.slice(0, int(m0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    op.run(sX, sW, acc);

    device bfloat *yb = reinterpret_cast<device bfloat *>(y_buf);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint col = m0 + uint(idx[0]);
        const uint row = r0 + uint(idx[1]);
        if (row < R && col < M) {
            float v = acc[i];
            if (has_bias) v += glv_m4_bf16_u(b_buf, ulong(col));
            if (kind == 1u) v = glv_m4_gelu(v);
            ulong out_idx = ulong(row) * ulong(M) + ulong(col);
            if (out_bf16 && kind != 2u) yb[out_idx] = bfloat(v);
            else if (kind == 2u)        y_buf[out_idx] += v;
            else                        y_buf[out_idx] = v;
        }
    }
}

// buf0: X_bf16[R, N], buf1: W_bf16[M, N], buf2: b_bf16[M], buf3: y[R, M] (f32 or bf16)
// u0=R, u1=M, u2=N, u3=kind(0=none, 1=gelu, 2=residual_add), u4=has_bias, u5=out_bf16
// Dispatch: ceil(R/128) * ceil(M/64) TGs of 128 threads.
kernel void glv_m4_bf16_nax_128x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *b_buf [[buffer(2)]],
    device float *y_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]]) {
    glv_m4_bf16_nax_impl<128u>(X, W, b_buf, y_buf, p, tgid);
}

// Dispatch: ceil(R/64) * ceil(M/64) TGs of 128 threads.
kernel void glv_m4_bf16_nax_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *b_buf [[buffer(2)]],
    device float *y_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]]) {
    glv_m4_bf16_nax_impl<64u>(X, W, b_buf, y_buf, p, tgid);
}

// buf0: x[R, N] (f32), buf1: w[N] (bf16), buf2: b[N] (bf16), buf3: y[R, N] (bf16)
// u0=R, u1=N, u2=eps_bits; Dispatch: R TGs of 256 threads.
kernel void glv_m4_layernorm_bf16(
    const device float *x_buf [[buffer(0)]],
    const device uchar *w_buf [[buffer(1)]],
    const device uchar *b_buf [[buffer(2)]],
    device bfloat *y_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint R = p.u[0], N = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (tgid >= R) return;
    threadgroup float partial[8];
    threadgroup float mean_s, inv_s;
    const device float *xr = x_buf + ulong(tgid) * N;
    device bfloat *yr = y_buf + ulong(tgid) * N;
    float s = 0.0f;
    for (uint c = lid; c < N; c += 256u) s += xr[c];
    s = simd_sum(s);
    if (lane == 0u) partial[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) mean_s = v / float(N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = mean_s;
    float vs = 0.0f;
    for (uint c = lid; c < N; c += 256u) { float d = xr[c] - mean; vs += d * d; }
    vs = simd_sum(vs);
    if (lane == 0u) partial[simd] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(N) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;
    for (uint c = lid; c < N; c += 256u) {
        yr[c] = bfloat((xr[c] - mean) * inv * glv_m4_bf16_u(w_buf, c) + glv_m4_bf16_u(b_buf, c));
    }
}

// Segmented multi-head FlashAttention (hd <= 128, exact per-row [lo, hi) masking).
// Tile: BQ=64 (4 SGs x 16 rows), BK=32, HD_PAD=128.
// buf0: q[S, H*hd] (f32), buf1: k[S, H*hd] (f32), buf2: v[S, H*hd] (f32),
// buf3: seg_bounds[S*2] (u32), buf4: o[S, H*hd] (f32 or bf16)
// u0=S, u1=H, u2=hd, u3=scale_bits, u4=out_bf16
// Dispatch: ceil(S/64) * H TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void glv_m4_attention_nax(
    const device float *q_buf [[buffer(0)]],
    const device float *k_buf [[buffer(1)]],
    const device float *v_buf [[buffer(2)]],
    const device uint *seg_bounds [[buffer(3)]],
    device float *o_buf [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint S = p.u[0];
    const uint H = p.u[1];
    const uint hd = p.u[2];
    const float scale = as_type<float>(p.u[3]) * M_LOG2E_F;
    const bool out_bf16 = (p.u[4] != 0u);
    if (S == 0u || H == 0u || hd == 0u || hd > 128u) return;

    const uint h = tgid % H;
    const uint q_blk = tgid / H;
    const uint q_tg0 = q_blk * 64u;
    if (q_tg0 >= S) return;

    threadgroup bfloat Qs[64u * 128u];
    threadgroup bfloat KVs[32u * 128u];
    threadgroup uint s_lo[128u];
    threadgroup uint s_hi[128u];

    const ulong row_stride = ulong(H) * ulong(hd);
    const ulong h_off = ulong(h) * ulong(hd);

    // Load [lo, hi) bounds across all rows in this 64-row Q tile to compute uniform [tile_lo, tile_hi).
    uint my_lo = 0xffffffffu;
    uint my_hi = 0u;
    if (lid < 64u) {
        const uint rr = q_tg0 + lid;
        if (rr < S) {
            my_lo = seg_bounds[rr * 2u + 0u];
            my_hi = min(seg_bounds[rr * 2u + 1u], S);
        }
    }
    s_lo[lid] = my_lo;
    s_hi[lid] = my_hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 32u; step > 0u; step >>= 1u) {
        if (lid < step) {
            s_lo[lid] = min(s_lo[lid], s_lo[lid + step]);
            s_hi[lid] = max(s_hi[lid], s_hi[lid + step]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint tile_lo = s_lo[0];
    const uint tile_hi = s_hi[0];

    if (tile_lo >= tile_hi) {
        device bfloat *ob = reinterpret_cast<device bfloat *>(o_buf);
        for (uint i = lid; i < 64u * hd; i += 128u) {
            const uint r = i / hd;
            const uint c = i % hd;
            const uint gr = q_tg0 + r;
            if (gr < S) {
                ulong oi = ulong(gr) * row_stride + h_off + c;
                if (out_bf16) ob[oi] = bfloat(0.0f);
                else          o_buf[oi] = 0.0f;
            }
        }
        return;
    }

    const bool hd_al4 = ((hd & 3u) == 0u) && (((ulong)q_buf & 15ul) == 0ul) && (((ulong)k_buf & 15ul) == 0ul) && (((ulong)v_buf & 15ul) == 0ul);
    // Load Q[64, 128] into TG BF16, zero-padding d >= hd.
    for (uint i = lid; i < 64u * 32u; i += 128u) {
        const uint r = i >> 5u;
        const uint c4 = i & 31u;
        const uint c = c4 << 2u;
        const uint gr = q_tg0 + r;
        bfloat4 qv = bfloat4(bfloat(0.0f));
        if (gr < S && c < hd) {
            const device float *qp = q_buf + ulong(gr) * row_stride + h_off + c;
            if (hd_al4) {
                qv = bfloat4(*reinterpret_cast<const device float4 *>(qp));
            } else {
                qv = bfloat4(
                    bfloat(qp[0]),
                    bfloat(c + 1u < hd ? qp[1] : 0.0f),
                    bfloat(c + 2u < hd ? qp[2] : 0.0f),
                    bfloat(c + 3u < hd ? qp[3] : 0.0f));
            }
        }
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + r * 128u + c) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q0 = q_tg0 + sg * 16u;
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        KVs, dextents<int32_t, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;
    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    auto ct_p = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_p)>, decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint r0 = q0 + fm;
    const uint r1 = r0 + 8u;
    const uint lo0 = (r0 < S) ? seg_bounds[r0 * 2u + 0u] : 0xffffffffu;
    const uint hi0 = (r0 < S) ? min(seg_bounds[r0 * 2u + 1u], S) : 0u;
    const uint lo1 = (r1 < S) ? seg_bounds[r1 * 2u + 0u] : 0xffffffffu;
    const uint hi1 = (r1 < S) ? min(seg_bounds[r1 * 2u + 1u], S) : 0u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    for (uint k0 = tile_lo; k0 < tile_hi; k0 += 32u) {
        // Load K[32, 128] into KVs.
        for (uint i = lid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5u;
            const uint c4 = i & 31u;
            const uint c = c4 << 2u;
            const uint gk = k0 + j;
            bfloat4 kv = bfloat4(bfloat(0.0f));
            if (gk < tile_hi && c < hd) {
                const device float *kp = k_buf + ulong(gk) * row_stride + h_off + c;
                if (hd_al4) {
                    kv = bfloat4(*reinterpret_cast<const device float4 *>(kp));
                } else {
                    kv = bfloat4(
                        bfloat(kp[0]),
                        bfloat(c + 1u < hd ? kp[1] : 0.0f),
                        bfloat(c + 2u < hd ? kp[2] : 0.0f),
                        bfloat(c + 3u < hd ? kp[3] : 0.0f));
                }
            }
            *reinterpret_cast<threadgroup bfloat4 *>(KVs + j * 128u + c) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ, tKV, ct_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[32, 128] into KVs while online softmax runs below.
        for (uint i = lid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5u;
            const uint c4 = i & 31u;
            const uint c = c4 << 2u;
            const uint gk = k0 + j;
            bfloat4 vv = bfloat4(bfloat(0.0f));
            if (gk < tile_hi && c < hd) {
                const device float *vp = v_buf + ulong(gk) * row_stride + h_off + c;
                if (hd_al4) {
                    vv = bfloat4(*reinterpret_cast<const device float4 *>(vp));
                } else {
                    vv = bfloat4(
                        bfloat(vp[0]),
                        bfloat(c + 1u < hd ? vp[1] : 0.0f),
                        bfloat(c + 2u < hd ? vp[2] : 0.0f),
                        bfloat(c + 3u < hd ? vp[3] : 0.0f));
                }
            }
            *reinterpret_cast<threadgroup bfloat4 *>(KVs + j * 128u + c) = vv;
        }

        const bool all_vis0 = (k0 >= lo0) && (k0 + 32u <= hi0);
        const bool all_vis1 = (k0 >= lo1) && (k0 + 32u <= hi1);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = k0 + b * 16u + fn + j;
                const bool vis0 = all_vis0 || (col >= lo0 && col < hi0);
                const bool vis1 = all_vis1 || (col >= lo1 && col < hi1);
                const float v0 = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                const float v1 = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                sv[b * 8u + j] = v0;
                sv[b * 8u + 4u + j] = v1;
                s0_max = max(s0_max, v0);
                s1_max = max(s1_max, v1);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 == -FLT_MAX || s0_max == -FLT_MAX) ? 0.0f : fast::exp2(m0 - s0_max);
        const float f1 = (m1 == -FLT_MAX || s1_max == -FLT_MAX) ? 0.0f : fast::exp2(m1 - s1_max);
        m0 = s0_max;
        m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float p0 = (m0 == -FLT_MAX || sv[b * 8u + j] == -FLT_MAX) ? 0.0f : fast::exp2(sv[b * 8u + j] - m0);
                const float p1 = (m1 == -FLT_MAX || sv[b * 8u + 4u + j] == -FLT_MAX) ? 0.0f : fast::exp2(sv[b * 8u + 4u + j] - m1);
                sum0 += p0;
                sum1 += p1;
                ct_p[b * 8u + j] = bfloat(p0);
                ct_p[b * 8u + 4u + j] = bfloat(p1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1));
        sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1));
        sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0;
        l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_o[nb * 8u + j] *= f0;
                ct_o[nb * 8u + 4u + j] *= f1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(ct_p, tKV, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    device bfloat *o_bf16 = reinterpret_cast<device bfloat *>(o_buf);
    if (r0 < S) {
        ulong base = ulong(r0) * row_stride + h_off;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                if (d < hd) {
                    float val = ct_o[nb * 8u + j] * inv_l0;
                    if (out_bf16) o_bf16[base + d] = bfloat(val);
                    else          o_buf[base + d] = val;
                }
            }
        }
    }
    if (r1 < S) {
        ulong base = ulong(r1) * row_stride + h_off;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                if (d < hd) {
                    float val = ct_o[nb * 8u + 4u + j] * inv_l1;
                    if (out_bf16) o_bf16[base + d] = bfloat(val);
                    else          o_buf[base + d] = val;
                }
            }
        }
    }
}
