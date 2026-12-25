// Pure MSL 3.2 kernels for Muse Glimmer Vision (50-layer BF16 ViT-G/14,
// hidden=1536, heads=16, head_dim=96, window=32 vs full attention, 2D axial
// 1-indexed RoPE, bilinear 32x32 pos_embed with use_ij_pos_encoding,
// 2x2 pixel shuffle, exact GELU VisionAdapter, projection, perception_emb_norm).
// Params bound by FireLang runtime at [[buffer(11)]]: struct GLParams { uint u[16]; }.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GLParams {
    uint u[16];
};

inline float glv_bf16_u(const device uchar *p, ulong idx) {
    ulong off = idx * 2ul;
    ushort b = ushort(p[off]) | (ushort(p[off + 1ul]) << 8u);
    return as_type<float>(uint(b) << 16u);
}

inline float glv_erf(float x) {
    float ax = fabs(x);
    if (ax > 6.0f) return x < 0.0f ? -1.0f : 1.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::precise::exp(-ax * ax);
    return x < 0.0f ? -y : y;
}

inline float glv_gelu(float x) {
    return 0.5f * x * (1.0f + glv_erf(x * 0.70710678118654752440f));
}

// buf0: x[R, N] (f32), buf1: w[M, N] (bf16), buf2: b[M] (bf16), buf3: y[R, M] (f32)
// u0=R, u1=M, u2=N, u3=kind(0=none, 1=gelu, 2=residual_add), u4=has_bias
// Dispatch: ceil(M/32) * ceil(R/32) TGs of 128 threads.
kernel void glv_linear_f32_32x32(
    const device float *x_buf [[buffer(0)]],
    const device uchar *w_buf [[buffer(1)]],
    const device uchar *b_buf [[buffer(2)]],
    device float *y_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint R = p.u[0], M = p.u[1], N = p.u[2], kind = p.u[3];
    if (R == 0u || M == 0u || N == 0u) return;
    bool has_bias = (p.u[4] != 0u);
    uint tiles_m = (M + 31u) / 32u;
    uint tm = tgid % tiles_m;
    uint tr = tgid / tiles_m;
    uint row_base = tr * 32u;
    uint col_base = tm * 32u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 1) * 16u;
    uint sg_c = (simd & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float As[32][36];
    threadgroup float Bs[32][36];
    uint lr = lid >> 2;
    uint lk = (lid & 3u) << 3;
    uint gr = row_base + lr;
    uint gm = col_base + lr;
    bool r_ok = gr < R;
    bool m_ok = gm < M;

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint gk = k0 + lk;
        if (r_ok && gk + 7u < N && ((N & 3u) == 0u) && (((ulong)x_buf & 15ul) == 0ul)) {
            const device float *xp = x_buf + ulong(gr) * N + gk;
            *(threadgroup float4 *)(&As[lr][lk + 0u]) = *(const device float4 *)(xp);
            *(threadgroup float4 *)(&As[lr][lk + 4u]) = *(const device float4 *)(xp + 4u);
        } else {
            for (uint t = 0u; t < 8u; ++t) {
                As[lr][lk + t] = (r_ok && gk + t < N) ? x_buf[ulong(gr) * N + gk + t] : 0.0f;
            }
        }
        if (m_ok && gk + 7u < N) {
            ulong base = ulong(gm) * N + gk;
            for (uint t = 0u; t < 8u; ++t) Bs[lr][lk + t] = glv_bf16_u(w_buf, base + t);
        } else {
            for (uint t = 0u; t < 8u; ++t) {
                Bs[lr][lk + t] = (m_ok && gk + t < N) ? glv_bf16_u(w_buf, ulong(gm) * N + gk + t) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_r + 0u][kk], 36);
            simdgroup_load(a1, &As[sg_r + 8u][kk], 36);
            simdgroup_load(b0, &Bs[sg_c + 0u][kk], 36, ulong2(0), true);
            simdgroup_load(b1, &Bs[sg_c + 8u][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][32];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            simdgroup_store(acc[i][j], &Cs[sg_r + i * 8u][sg_c + j * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 1024u; idx += 128u) {
        uint rr = idx >> 5;
        uint cc = idx & 31u;
        uint out_r = row_base + rr;
        uint out_c = col_base + cc;
        if (out_r < R && out_c < M) {
            float v = Cs[rr][cc];
            if (has_bias) v += glv_bf16_u(b_buf, out_c);
            if (kind == 1u) v = glv_gelu(v);
            ulong out_idx = ulong(out_r) * M + out_c;
            if (kind == 2u) y_buf[out_idx] += v;
            else            y_buf[out_idx] = v;
        }
    }
}

// buf0: h[S, D], buf1: pos_emb[side*side, D] (bf16)
// u0=S, u1=D, u2=gh, u3=gw, u4=side, u5=use_ij
// Dispatch: ceil(S*D/256) TGs of 256 threads.
kernel void glv_add_pos(
    device float *h_buf [[buffer(0)]],
    const device uchar *pos_buf [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint S = p.u[0], D = p.u[1], gh = p.u[2], gw = p.u[3], side = p.u[4], use_ij = p.u[5];
    uint total = S * D;
    if (gid >= total) return;
    uint r = gid / D;
    uint c = gid % D;

    uint h_idx = (use_ij != 0u) ? (r / gw) : (r / gh);
    uint w_idx = (use_ij != 0u) ? (r % gw) : (r % gh);
    float h_grid = (use_ij != 0u)
        ? (float(h_idx) + 0.5f) * (float(side) / float(gh)) - 0.5f
        : (float(h_idx) + 0.5f) * (float(side) / float(gw)) - 0.5f;
    float w_grid = (use_ij != 0u)
        ? (float(w_idx) + 0.5f) * (float(side) / float(gw)) - 0.5f
        : (float(w_idx) + 0.5f) * (float(side) / float(gh)) - 0.5f;
    int h0 = int(floor(h_grid)), w0 = int(floor(w_grid));
    int h1 = h0 + 1, w1 = w0 + 1;
    float dh = h_grid - float(h0), dw = w_grid - float(w0);
    bool vh0 = (h0 >= 0 && h0 < int(side)), vh1 = (h1 >= 0 && h1 < int(side));
    bool vw0 = (w0 >= 0 && w0 < int(side)), vw1 = (w1 >= 0 && w1 < int(side));
    uint ch0 = uint(clamp(h0, 0, int(side) - 1)), ch1 = uint(clamp(h1, 0, int(side) - 1));
    uint cw0 = uint(clamp(w0, 0, int(side) - 1)), cw1 = uint(clamp(w1, 0, int(side) - 1));

    float sum = 0.0f;
    if (vh0 && vw0) sum += (1.0f - dh) * (1.0f - dw) * glv_bf16_u(pos_buf, ulong(ch0 * side + cw0) * D + c);
    if (vh0 && vw1) sum += (1.0f - dh) * dw * glv_bf16_u(pos_buf, ulong(ch0 * side + cw1) * D + c);
    if (vh1 && vw0) sum += dh * (1.0f - dw) * glv_bf16_u(pos_buf, ulong(ch1 * side + cw0) * D + c);
    if (vh1 && vw1) sum += dh * dw * glv_bf16_u(pos_buf, ulong(ch1 * side + cw1) * D + c);
    h_buf[ulong(r) * D + c] += sum;
}

// buf0: x[R, N], buf1: w[N] (bf16), buf2: b[N] (bf16), buf3: y[R, N]
// u0=R, u1=N, u2=eps_bits; Dispatch: R TGs of 256 threads.
kernel void glv_layernorm(
    const device float *x_buf [[buffer(0)]],
    const device uchar *w_buf [[buffer(1)]],
    const device uchar *b_buf [[buffer(2)]],
    device float *y_buf [[buffer(3)]],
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
    device float *yr = y_buf + ulong(tgid) * N;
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
        yr[c] = (xr[c] - mean) * inv * glv_bf16_u(w_buf, c) + glv_bf16_u(b_buf, c);
    }
}

// buf0: src[R, N], buf1: map[R], buf2: dst[R, N]; u0=R, u1=N.
// Dispatch: ceil(R*N/256) TGs of 256 threads.
kernel void glv_gather_rows(
    const device float *src [[buffer(0)]],
    const device uint *map_buf [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint R = p.u[0], N = p.u[1];
    uint total = R * N;
    if (gid >= total) return;
    uint r = gid / N;
    uint c = gid % N;
    uint sr = map_buf[r];
    dst[ulong(r) * N + c] = src[ulong(sr) * N + c];
}

// buf0: q[S, H*hd], buf1: k[S, H*hd], buf2: pos_ids[S*2], buf3: inv_freq[hd/4]
// u0=S, u1=H, u2=hd; Dispatch: ceil(S*H*(hd/2)/256) TGs of 256 threads.
kernel void glv_rope2d(
    device float *q_buf [[buffer(0)]],
    device float *k_buf [[buffer(1)]],
    const device uint *pos_ids [[buffer(2)]],
    const device float *inv_freq [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint S = p.u[0], H = p.u[1], hd = p.u[2];
    uint half_d = hd >> 1u;
    uint quarter_d = hd >> 2u;
    uint per_row = H * half_d;
    uint total = S * per_row;
    if (gid >= total) return;
    uint r = gid / per_row;
    uint rem = gid % per_row;
    uint h = rem / half_d;
    uint j = rem % half_d;
    float coord = (j < quarter_d) ? float(pos_ids[r * 2u + 0u]) : float(pos_ids[r * 2u + 1u]);
    float angle = coord * inv_freq[j % quarter_d];
    float cs = metal::precise::cos(angle);
    float sn = metal::precise::sin(angle);
    ulong off = ulong(r) * ulong(H) * hd + ulong(h) * hd;
    float q0 = q_buf[off + j], q1 = q_buf[off + j + half_d];
    q_buf[off + j] = q0 * cs - q1 * sn;
    q_buf[off + j + half_d] = q1 * cs + q0 * sn;
    float k0 = k_buf[off + j], k1 = k_buf[off + j + half_d];
    k_buf[off + j] = k0 * cs - k1 * sn;
    k_buf[off + j + half_d] = k1 * cs + k0 * sn;
}

// buf0: q[S, H*hd], buf1: k[S, H*hd], buf2: v[S, H*hd], buf3: seg_bounds[S*2], buf4: o[S, H*hd]
// u0=S, u1=H, u2=hd, u3=scale_bits; Dispatch: S * H TGs of 128 threads.
kernel void glv_attention(
    const device float *q_buf [[buffer(0)]],
    const device float *k_buf [[buffer(1)]],
    const device float *v_buf [[buffer(2)]],
    const device uint *seg_bounds [[buffer(3)]],
    device float *o_buf [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0], H = p.u[1], hd = p.u[2];
    float scale = as_type<float>(p.u[3]);
    if (S == 0u || H == 0u || hd == 0u || hd > 128u) return;
    uint r = tgid / H;
    uint h = tgid % H;
    if (r >= S) return;
    uint lo = seg_bounds[r * 2u + 0u];
    uint hi = seg_bounds[r * 2u + 1u];
    uint E = (hd + 31u) / 32u;
    float q[4], o[4];
    const device float *qp = q_buf + ulong(r) * ulong(H) * hd + ulong(h) * hd;
    for (uint e = 0u; e < 4u; ++e) {
        uint d = lane + 32u * e;
        q[e] = (e < E && d < hd) ? scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = lo + simd; t < hi; t += 4u) {
        const device float *kp = k_buf + ulong(t) * ulong(H) * hd + ulong(h) * hd;
        const device float *vp = v_buf + ulong(t) * ulong(H) * hd + ulong(h) * hd;
        float dotv = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < hd) dotv += q[e] * kp[d];
        }
        dotv = simd_sum(dotv);
        float nm = max(m, dotv);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float beta = metal::precise::exp(dotv - nm);
        l = l * alpha + beta;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            o[e] = o[e] * alpha + (d < hd ? beta * vp[d] : 0.0f);
        }
        m = nm;
    }
    threadgroup float maxes[4], sums[4], outs[4][128];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d < hd) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        device float *op = o_buf + ulong(r) * ulong(H) * hd + ulong(h) * hd;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < hd) op[d] = (w0 * outs[0][d] + w1 * outs[1][d] + w2 * outs[2][d] + w3 * outs[3][d]) * inv_gs;
        }
    }
}

// buf0: src[S, D], buf1: dst[n_vis, D*4]; u0=n_vis, u1=D, u2=gw.
// Dispatch: ceil(n_vis*D*4/256) TGs of 256 threads.
kernel void glv_pixel_shuffle(
    const device float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint n_vis = p.u[0], D = p.u[1], gw = p.u[2];
    uint out_w = D * 4u;
    uint total = n_vis * out_w;
    if (gid >= total) return;
    uint vr = gid / out_w;
    uint vc = gid % out_w;
    uint bw = gw >> 1u;
    uint by = vr / bw, bx = vr % bw;
    uint d = vc >> 2u, m = vc & 3u;
    uint my = m >> 1u, mx = m & 1u;
    uint sr = (by * 2u + my) * gw + (bx * 2u + mx);
    dst[ulong(vr) * out_w + vc] = src[ulong(sr) * D + d];
}

// Scale-free perception_emb_norm (in-place RMSNormNoScale).
// buf0: x[R, N]; u0=R, u1=N, u2=eps_bits; Dispatch: R TGs of 256 threads.
kernel void glv_rmsnorm_noscale(
    device float *x [[buffer(0)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint R = p.u[0], N = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (tgid >= R) return;
    device float *xr = x + ulong(tgid) * N;
    float ss = 0.0f;
    for (uint c = lid; c < N; c += 256u) { float v = xr[c]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float partial[9];
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(N) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[8];
    for (uint c = lid; c < N; c += 256u) xr[c] *= inv;
}
