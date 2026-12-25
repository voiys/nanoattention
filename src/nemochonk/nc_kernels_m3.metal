#include <metal_stdlib>
using namespace metal;

struct NCParams {
    uint u[16];
};

struct NCExpertEntry {
    ulong w1_ptr;
    ulong w1_scale_ptr;
    ulong w2_ptr;
    ulong w2_scale_ptr;
};

inline float nc_ld_scalar(const device uchar *p, uint idx, bool is_f32) {
    return is_f32 ? reinterpret_cast<const device float *>(p)[idx]
                  : float(reinterpret_cast<const device bfloat *>(p)[idx]);
}

constant float E2M1_TABLE[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float clamped_relu2_bf16(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float v = x / clamp_scale;
    float av = abs(v);
    float t = (av > 18.0f) ? copysign(1.0f, v) : tanh(v);
    float c = float(bfloat(clamp_scale * t));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

inline float e8m0_to_f32(uchar s) {
    return (s == 0u) ? ldexp(1.0f, -127) : as_type<float>(uint(s) << 23);
}

inline float blockgroup_sum(float val, uint tid, threadgroup float *smem) {
    float s = simd_sum(val);
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? smem[tid] : 0.0f;
    if (sg == 0u) tot = simd_sum(tot);
    if (tid == 0u) smem[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float2 blockgroup_sum2(float v0, float v1, uint tid, threadgroup float *smem) {
    float s0 = simd_sum(v0);
    float s1 = simd_sum(v1);
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) {
        smem[sg] = s0;
        smem[8u + sg] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot0 = (tid < 8u) ? smem[tid] : 0.0f;
    float tot1 = (tid < 8u) ? smem[8u + tid] : 0.0f;
    if (sg == 0u) {
        tot0 = simd_sum(tot0);
        tot1 = simd_sum(tot1);
    }
    if (tid == 0u) {
        smem[0] = tot0;
        smem[8] = tot1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return float2(smem[0], smem[8]);
}

inline float4 load_bf4_any(const device bfloat *p, bool aligned8) {
    if (aligned8) return float4(*reinterpret_cast<const device bfloat4 *>(p));
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

// ---- 1. Embedding + Wide Residual Init ----
// buf0: tokens (int[T]), buf1: tok_embeddings (bfloat[vocab, dim]), buf2: streams (float[T, S, dim])
// u0=T, u1=dim, u2=num_streams
kernel void nc_embed_wide_init(
    const device int *tokens [[buffer(0)]],
    const device bfloat *emb [[buffer(1)]],
    device float *streams [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    uint vocab = p.u[3];
    if (t >= T || d >= dim) return;
    int tok = tokens[t];
    float v = (tok >= 0 && uint(tok) < vocab) ? float(emb[ulong(tok) * dim + d]) : 0.0f;
    for (uint s = 0u; s < nS; ++s) {
        streams[(ulong(t) * nS + s) * dim + d] = v;
    }
}

// ---- 2. Wide Residual Read + RMSNorm ----
// buf0: streams (float[T, S, dim]), buf1: read_logit (bfloat[S]),
// buf2: norm_w (bfloat[dim]), buf3: out (bfloat[T, dim])
// u0=T, u1=dim, u2=num_streams, u3=eps_bits
kernel void nc_wide_read_rmsnorm(
    const device float *streams [[buffer(0)]],
    const device uchar *read_logit [[buffer(1)]],
    const device bfloat *norm_w [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    float eps = as_type<float>(p.u[3]);
    bool is_f32 = (p.u[4] != 0u);
    if (t >= T) return;

    threadgroup float smem[8];
    threadgroup float f_arr[8];
    if (tid < nS && tid < 8u) {
        float lr = nc_ld_scalar(read_logit, tid, is_f32);
        f_arr[tid] = 1.0f / (1.0f + exp(-lr));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float *st_base = streams + ulong(t) * nS * dim;
    device bfloat *dst = out + ulong(t) * dim;
    float ss = 0.0f;
    if (((dim & 3u) == 0u) && (dim <= 4096u)) {
        uint dim4 = dim >> 2u;
        const device float4 *st4 = reinterpret_cast<const device float4 *>(st_base);
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
        bool al_nw = ((((ulong)norm_w) & 7ul) == 0ul);
        float4 mix_r[4];
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 mix = float4(0.0f);
            for (uint s = 0u; s < nS; ++s) {
                mix = fma(float4(f_arr[s]), st4[ulong(s) * dim4 + d4], mix);
            }
            mix_r[idx++] = mix;
            ss += dot(mix, mix);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(dim) + eps);
        idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            dst4[d4] = bfloat4(mix_r[idx++] * rstd * load_bf4_any(norm_w + (d4 << 2u), al_nw));
        }
    } else if (dim <= 4096u) {
        float mix_r[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint idx = 0u;
        for (uint d = tid; d < dim; d += 256u) {
            float mix = 0.0f;
            for (uint s = 0u; s < nS; ++s) {
                mix = fma(f_arr[s], st_base[ulong(s) * dim + d], mix);
            }
            mix_r[idx++] = mix;
            ss = fma(mix, mix, ss);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(dim) + eps);
        idx = 0u;
        for (uint d = tid; d < dim; d += 256u) {
            dst[d] = bfloat(mix_r[idx++] * rstd * float(norm_w[d]));
        }
    } else {
        for (uint d = tid; d < dim; d += 256u) {
            float mix = 0.0f;
            for (uint s = 0u; s < nS; ++s) {
                mix = fma(f_arr[s], st_base[ulong(s) * dim + d], mix);
            }
            ss = fma(mix, mix, ss);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(dim) + eps);

        for (uint d = tid; d < dim; d += 256u) {
            float mix = 0.0f;
            for (uint s = 0u; s < nS; ++s) {
                mix = fma(f_arr[s], st_base[ulong(s) * dim + d], mix);
            }
            dst[d] = bfloat(mix * rstd * float(norm_w[d]));
        }
    }
}

// ---- 3. Wide Residual Write (+ optional extra_update) ----
// buf0: streams (float[T, S, dim]), buf1: update (bfloat[T, dim]),
// buf2: write_logit (bfloat[S]), buf3: ret_logit (bfloat[S]), buf4: extra_update (bfloat[T, dim])
// u0=T, u1=dim, u2=num_streams, u3=max_forget_bits, u4=has_extra
kernel void nc_wide_write(
    device float *streams [[buffer(0)]],
    const device bfloat *update [[buffer(1)]],
    const device uchar *write_logit [[buffer(2)]],
    const device uchar *ret_logit [[buffer(3)]],
    const device bfloat *extra [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    float max_forget = as_type<float>(p.u[3]);
    bool has_extra = (p.u[4] != 0u);
    bool is_f32 = (p.u[5] != 0u);
    if (t >= T || d >= dim) return;

    ulong idx = ulong(t) * dim + d;
    float uval = float(update[idx]) + (has_extra ? float(extra[idx]) : 0.0f);
    device float *st_base = streams + ulong(t) * nS * dim + d;
    for (uint s = 0u; s < nS; ++s) {
        float wl = nc_ld_scalar(write_logit, s, is_f32);
        float rl = nc_ld_scalar(ret_logit, s, is_f32);
        float w = 2.0f / (1.0f + exp(-wl));
        float sig_neg_r = 1.0f / (1.0f + exp(rl));
        float gamma = 1.0f - max_forget * sig_neg_r;
        st_base[ulong(s) * dim] = fma(w, uval, gamma * st_base[ulong(s) * dim]);
    }
}

// ---- 3b. Fused Wide Residual Write + Next Layer Read(s) + RMSNorm ----
// buf0: streams (float[T, S, dim]), buf1: update (bfloat[T, dim]), buf2: extra (bfloat[T, dim]),
// buf3: write_logit (bfloat[S]), buf4: ret_logit (bfloat[S]),
// buf5: read_logit_a (bfloat[S]), buf6: norm_w_a (bfloat[dim]), buf7: out_a (bfloat[T, dim]),
// buf8: read_logit_b (bfloat[S]), buf9: norm_w_b (bfloat[dim]), buf10: out_b (bfloat[T, dim])
// u0=T, u1=dim, u2=nS, u3=max_forget_bits, u4=eps_bits, u5=flags (bit0=has_extra, bit1=has_read_a, bit2=has_read_b)
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_wide_write_read_rmsnorm(
    device float *streams [[buffer(0)]],
    const device bfloat *update [[buffer(1)]],
    const device bfloat *extra [[buffer(2)]],
    const device uchar *write_logit [[buffer(3)]],
    const device uchar *ret_logit [[buffer(4)]],
    const device uchar *read_logit_a [[buffer(5)]],
    const device bfloat *norm_w_a [[buffer(6)]],
    device bfloat *out_a [[buffer(7)]],
    const device uchar *read_logit_b [[buffer(8)]],
    const device bfloat *norm_w_b [[buffer(9)]],
    device bfloat *out_b [[buffer(10)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    float max_forget = as_type<float>(p.u[3]);
    float eps = as_type<float>(p.u[4]);
    uint flags = p.u[5];
    bool has_extra = (flags & 1u) != 0u;
    bool has_read_a = (flags & 2u) != 0u;
    bool has_read_b = (flags & 4u) != 0u;
    bool is_f32 = (flags & 8u) != 0u;
    if (t >= T) return;

    threadgroup float smem[16];
    threadgroup float f_w[8], f_g[8], f_ra[8], f_rb[8];
    if (tid < nS && tid < 8u) {
        f_w[tid] = 2.0f / (1.0f + exp(-nc_ld_scalar(write_logit, tid, is_f32)));
        float sig_neg_r = 1.0f / (1.0f + exp(nc_ld_scalar(ret_logit, tid, is_f32)));
        f_g[tid] = 1.0f - max_forget * sig_neg_r;
        f_ra[tid] = has_read_a ? (1.0f / (1.0f + exp(-nc_ld_scalar(read_logit_a, tid, is_f32)))) : 0.0f;
        f_rb[tid] = has_read_b ? (1.0f / (1.0f + exp(-nc_ld_scalar(read_logit_b, tid, is_f32)))) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *st_base = streams + ulong(t) * nS * dim;
    const device bfloat *up_row = update + ulong(t) * dim;
    const device bfloat *ex_row = has_extra ? (extra + ulong(t) * dim) : up_row;
    float ss_a = 0.0f, ss_b = 0.0f;

    if (((dim & 3u) == 0u) && (dim <= 4096u)) {
        uint dim4 = dim >> 2u;
        device float4 *st4 = reinterpret_cast<device float4 *>(st_base);
        const device bfloat4 *up4 = reinterpret_cast<const device bfloat4 *>(up_row);
        const device bfloat4 *ex4 = has_extra ? reinterpret_cast<const device bfloat4 *>(ex_row) : up4;
        float4 ma_r[4], mb_r[4];
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 uval = float4(up4[d4]) + (has_extra ? float4(ex4[d4]) : float4(0.0f));
            float4 ma = float4(0.0f), mb = float4(0.0f);
            for (uint s = 0u; s < nS; ++s) {
                ulong si = ulong(s) * dim4 + d4;
                float4 ns = fma(float4(f_w[s]), uval, f_g[s] * st4[si]);
                st4[si] = ns;
                if (has_read_a) ma = fma(float4(f_ra[s]), ns, ma);
                if (has_read_b) mb = fma(float4(f_rb[s]), ns, mb);
            }
            ma_r[idx] = ma;
            mb_r[idx] = mb;
            idx++;
            if (has_read_a) ss_a += dot(ma, ma);
            if (has_read_b) ss_b += dot(mb, mb);
        }
        if (has_read_a || has_read_b) {
            float2 tots = blockgroup_sum2(ss_a, ss_b, tid, smem);
            float rstd_a = rsqrt(tots.x / float(dim) + eps);
            float rstd_b = rsqrt(tots.y / float(dim) + eps);
            bool al_a = ((((ulong)norm_w_a) & 7ul) == 0ul);
            bool al_b = ((((ulong)norm_w_b) & 7ul) == 0ul);
            device bfloat4 *da = reinterpret_cast<device bfloat4 *>(out_a + ulong(t) * dim);
            device bfloat4 *db = reinterpret_cast<device bfloat4 *>(out_b + ulong(t) * dim);
            idx = 0u;
            for (uint d4 = tid; d4 < dim4; d4 += 256u) {
                uint d = d4 << 2u;
                if (has_read_a) da[d4] = bfloat4(ma_r[idx] * rstd_a * load_bf4_any(norm_w_a + d, al_a));
                if (has_read_b) db[d4] = bfloat4(mb_r[idx] * rstd_b * load_bf4_any(norm_w_b + d, al_b));
                idx++;
            }
        }
    } else if (dim <= 4096u) {
        float ma_r[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        float mb_r[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint idx = 0u;
        for (uint d = tid; d < dim; d += 256u) {
            float uval = float(up_row[d]) + (has_extra ? float(ex_row[d]) : 0.0f);
            float ma = 0.0f, mb = 0.0f;
            for (uint s = 0u; s < nS; ++s) {
                ulong si = ulong(s) * dim + d;
                float ns = fma(f_w[s], uval, f_g[s] * st_base[si]);
                st_base[si] = ns;
                if (has_read_a) ma = fma(f_ra[s], ns, ma);
                if (has_read_b) mb = fma(f_rb[s], ns, mb);
            }
            ma_r[idx] = ma;
            mb_r[idx] = mb;
            idx++;
            if (has_read_a) ss_a = fma(ma, ma, ss_a);
            if (has_read_b) ss_b = fma(mb, mb, ss_b);
        }
        if (has_read_a) {
            float rstd_a = rsqrt(blockgroup_sum(ss_a, tid, smem) / float(dim) + eps);
            device bfloat *da = out_a + ulong(t) * dim;
            idx = 0u;
            for (uint d = tid; d < dim; d += 256u) {
                da[d] = bfloat(ma_r[idx++] * rstd_a * float(norm_w_a[d]));
            }
        }
        if (has_read_b) {
            float rstd_b = rsqrt(blockgroup_sum(ss_b, tid, smem) / float(dim) + eps);
            device bfloat *db = out_b + ulong(t) * dim;
            idx = 0u;
            for (uint d = tid; d < dim; d += 256u) {
                db[d] = bfloat(mb_r[idx++] * rstd_b * float(norm_w_b[d]));
            }
        }
    } else {
        for (uint d = tid; d < dim; d += 256u) {
            float uval = float(up_row[d]) + (has_extra ? float(ex_row[d]) : 0.0f);
            float ma = 0.0f, mb = 0.0f;
            for (uint s = 0u; s < nS; ++s) {
                ulong si = ulong(s) * dim + d;
                float ns = fma(f_w[s], uval, f_g[s] * st_base[si]);
                st_base[si] = ns;
                if (has_read_a) ma = fma(f_ra[s], ns, ma);
                if (has_read_b) mb = fma(f_rb[s], ns, mb);
            }
            if (has_read_a) ss_a = fma(ma, ma, ss_a);
            if (has_read_b) ss_b = fma(mb, mb, ss_b);
        }
        if (has_read_a) {
            float rstd_a = rsqrt(blockgroup_sum(ss_a, tid, smem) / float(dim) + eps);
            device bfloat *da = out_a + ulong(t) * dim;
            for (uint d = tid; d < dim; d += 256u) {
                float ma = 0.0f;
                for (uint s = 0u; s < nS; ++s) ma = fma(f_ra[s], st_base[ulong(s) * dim + d], ma);
                da[d] = bfloat(ma * rstd_a * float(norm_w_a[d]));
            }
        }
        if (has_read_b) {
            float rstd_b = rsqrt(blockgroup_sum(ss_b, tid, smem) / float(dim) + eps);
            device bfloat *db = out_b + ulong(t) * dim;
            for (uint d = tid; d < dim; d += 256u) {
                float mb = 0.0f;
                for (uint s = 0u; s < nS; ++s) mb = fma(f_rb[s], st_base[ulong(s) * dim + d], mb);
                db[d] = bfloat(mb * rstd_b * float(norm_w_b[d]));
            }
        }
    }
}

// ---- 3c. Fused Plain Add (+ optional c) + RMSNorm for MTP ----
// buf0: a, buf1: b, buf2: c, buf3: out_sum, buf4: norm_w, buf5: out_norm
// u0=T, u1=dim, u2=eps_bits, u3=has_c. grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_plain_add_rmsnorm(
    const device bfloat *a [[buffer(0)]],
    const device bfloat *b [[buffer(1)]],
    const device bfloat *c [[buffer(2)]],
    device bfloat *out_sum [[buffer(3)]],
    const device bfloat *norm_w [[buffer(4)]],
    device bfloat *out_norm [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    bool has_c = (p.u[3] != 0u);
    if (t >= T) return;

    threadgroup float smem[8];
    ulong row_off = ulong(t) * dim;
    const device bfloat *pa = a + row_off;
    const device bfloat *pb = b + row_off;
    const device bfloat *pc = has_c ? (c + row_off) : pa;
    device bfloat *ps = out_sum + row_off;
    device bfloat *pn = out_norm + row_off;
    float ss = 0.0f;

    if (((dim & 3u) == 0u) && (dim <= 4096u)) {
        uint dim4 = dim >> 2u;
        ulong r4 = ulong(t) * dim4;
        const device bfloat4 *pa4 = reinterpret_cast<const device bfloat4 *>(a) + r4;
        const device bfloat4 *pb4 = reinterpret_cast<const device bfloat4 *>(b) + r4;
        const device bfloat4 *pc4 = has_c ? (reinterpret_cast<const device bfloat4 *>(c) + r4) : pa4;
        device bfloat4 *ps4 = reinterpret_cast<device bfloat4 *>(out_sum) + r4;
        device bfloat4 *pn4 = reinterpret_cast<device bfloat4 *>(out_norm) + r4;
        float4 vals[4];
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 s = float4(pa4[d4]) + float4(pb4[d4]);
            if (has_c) s += float4(pc4[d4]);
            bfloat4 bf = bfloat4(s);
            ps4[d4] = bf;
            float4 v = float4(bf);
            vals[idx++] = v;
            ss += dot(v, v);
        }
        float rstd = rsqrt(blockgroup_sum(ss, tid, smem) / float(dim) + eps);
        bool al_nw = ((((ulong)norm_w) & 7ul) == 0ul);
        idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            pn4[d4] = bfloat4(vals[idx++] * rstd * load_bf4_any(norm_w + (d4 << 2u), al_nw));
        }
    } else if (dim <= 4096u) {
        float vals[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint idx = 0u;
        for (uint d = tid; d < dim; d += 256u) {
            float s = float(pa[d]) + float(pb[d]);
            if (has_c) s += float(pc[d]);
            float v = float(bfloat(s));
            ps[d] = bfloat(v);
            vals[idx++] = v;
            ss = fma(v, v, ss);
        }
        float rstd = rsqrt(blockgroup_sum(ss, tid, smem) / float(dim) + eps);
        idx = 0u;
        for (uint d = tid; d < dim; d += 256u) {
            pn[d] = bfloat(vals[idx++] * rstd * float(norm_w[d]));
        }
    } else {
        for (uint d = tid; d < dim; d += 256u) {
            float s = float(pa[d]) + float(pb[d]);
            if (has_c) s += float(pc[d]);
            float v = float(bfloat(s));
            ps[d] = bfloat(v);
            ss = fma(v, v, ss);
        }
        float rstd = rsqrt(blockgroup_sum(ss, tid, smem) / float(dim) + eps);
        for (uint d = tid; d < dim; d += 256u) {
            pn[d] = bfloat(float(ps[d]) * rstd * float(norm_w[d]));
        }
    }
}

// ---- 4. Plain RMSNorm / Add / Concat EH RMSNorm ----
kernel void nc_plain_rmsnorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *norm_w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src = x + ulong(t) * dim;
    device bfloat *dst = out + ulong(t) * dim;
    float ss = 0.0f;
    if (((dim & 3u) == 0u) && (dim <= 4096u)) {
        uint dim4 = dim >> 2u;
        const device bfloat4 *src4 = reinterpret_cast<const device bfloat4 *>(src);
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
        bool al_nw = ((((ulong)norm_w) & 7ul) == 0ul);
        float4 vals[4];
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 v = float4(src4[d4]);
            vals[idx++] = v;
            ss += dot(v, v);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(dim) + eps);
        idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            dst4[d4] = bfloat4(vals[idx++] * rstd * load_bf4_any(norm_w + (d4 << 2u), al_nw));
        }
    } else {
        for (uint d = tid; d < dim; d += 256u) {
            float v = float(src[d]);
            ss = fma(v, v, ss);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(dim) + eps);
        for (uint d = tid; d < dim; d += 256u) {
            dst[d] = bfloat(float(src[d]) * rstd * float(norm_w[d]));
        }
    }
}

kernel void nc_plain_add(
    const device bfloat *a [[buffer(0)]],
    const device bfloat *b [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    const device bfloat *c [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = p.u[0];
    if (gid >= n) return;
    float s = float(a[gid]) + float(b[gid]);
    if (p.u[1] != 0u) s += float(c[gid]);
    out[gid] = bfloat(s);
}

// MTP input builder: embeds tokens[t] -> norm_e -> out[t, 0..dim), and h_in -> norm_h -> out[t, dim..2*dim)
kernel void nc_concat_eh_rmsnorm(
    const device int *tokens [[buffer(0)]],
    const device bfloat *emb [[buffer(1)]],
    const device bfloat *h_in [[buffer(2)]],
    const device bfloat *norm_e [[buffer(3)]],
    const device bfloat *norm_h [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint t = tgp.x;
    uint part = tgp.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    uint vocab = p.u[3];
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src = nullptr;
    const device bfloat *nw;
    bool tok_ok = true;
    if (part == 0u) {
        int tok = tokens[t];
        tok_ok = (tok >= 0 && uint(tok) < vocab);
        if (tok_ok) src = emb + ulong(tok) * dim;
        nw = norm_e;
    } else {
        src = h_in + ulong(t) * dim;
        nw = norm_h;
    }
    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = tok_ok ? float(src[d]) : 0.0f;
        ss = fma(v, v, ss);
    }
    float total_ss = blockgroup_sum(ss, tid, smem);
    float rstd = rsqrt(total_ss / float(dim) + eps);
    device bfloat *dst = out + ulong(t) * (2u * dim) + ulong(part) * dim;
    for (uint d = tid; d < dim; d += 256u) {
        float v = tok_ok ? float(src[d]) : 0.0f;
        dst[d] = bfloat(v * rstd * float(nw[d]));
    }
}

// ---- 5. Fast Zero-SMEM Zero-Barrier 128-bit All-Alignment BF16 GEMV (Metal 3) ----
// buf0: X (bfloat[T, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float [T, N])
// u0=T, u1=N, u2=K, u3=act_mode(0=none,1=clamped_relu2), u4=clamp_bits, u5=out_f32
inline float dot_u4_bf8(uint4 w, uint4 x) {
    return dot(float4(as_type<bfloat4>(w.xy)), float4(as_type<bfloat4>(x.xy))) +
           dot(float4(as_type<bfloat4>(w.zw)), float4(as_type<bfloat4>(x.zw)));
}

inline uint4 load_x_u4_unaligned(const device uint *x32, uint b, bool odd) {
    if (!odd) {
        return uint4(x32[b], x32[b + 1u], x32[b + 2u], x32[b + 3u]);
    }
    uint u0 = x32[b];
    uint u1 = x32[b + 1u];
    uint u2 = x32[b + 2u];
    uint u3 = x32[b + 3u];
    uint u4 = x32[b + 4u];
    return uint4(
        (u0 >> 16u) | (u1 << 16u),
        (u1 >> 16u) | (u2 << 16u),
        (u2 >> 16u) | (u3 << 16u),
        (u3 >> 16u) | (u4 << 16u));
}

template <uint STRIDE>
inline void nc_gemv_row_dot(
    const device bfloat *X_t0,
    const device bfloat *w_row,
    uint n_tok,
    uint K,
    uint idx0,
    thread float &acc0,
    thread float &acc1,
    thread float &acc2,
    thread float &acc3)
{
    if (((K & 7u) == 0u) && (K >= 16u) && ((((ulong)X_t0) & 3ul) == 0ul) && ((((ulong)w_row) & 1ul) == 0ul)) {
        uint lead = uint((((ulong)w_row) & 15ul) >> 1u);
        uint head = (8u - lead) & 7u;
        if (n_tok == 1u) {
            if (lead == 0u && ((((ulong)X_t0) & 15ul) == 0ul)) {
                const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row);
                const device uint4 *x16_0 = reinterpret_cast<const device uint4 *>(X_t0);
                uint K8 = K >> 3u;
                for (uint i = idx0; i < K8; i += STRIDE) {
                    acc0 += dot_u4_bf8(w16[i], x16_0[i]);
                }
            } else {
                if (idx0 < head) {
                    acc0 = fma(float(w_row[idx0]), float(X_t0[idx0]), acc0);
                }
                const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row + head);
                uint rem8 = (K - head) >> 3u;
                const device uint *x32_0 = reinterpret_cast<const device uint *>(X_t0 + (head & ~1u));
                if ((head & 1u) == 0u) {
                    for (uint i = idx0; i < rem8; i += STRIDE) {
                        uint b = i * 4u;
                        acc0 += dot_u4_bf8(w16[i], uint4(x32_0[b], x32_0[b + 1u], x32_0[b + 2u], x32_0[b + 3u]));
                    }
                } else {
                    for (uint i = idx0; i < rem8; i += STRIDE) {
                        uint b = i * 4u;
                        acc0 += dot_u4_bf8(w16[i], load_x_u4_unaligned(x32_0, b, true));
                    }
                }
                uint toff = head + (rem8 << 3u);
                if (toff + idx0 < K) {
                    uint idx = toff + idx0;
                    acc0 = fma(float(w_row[idx]), float(X_t0[idx]), acc0);
                }
            }
            return;
        }

        const device bfloat *xp1 = X_t0 + K;
        const device bfloat *xp2 = (n_tok > 2u) ? (X_t0 + 2ul * K) : X_t0;
        const device bfloat *xp3 = (n_tok > 3u) ? (X_t0 + 3ul * K) : X_t0;
        if (lead == 0u && ((((ulong)X_t0) & 15ul) == 0ul)) {
            const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row);
            const device uint4 *x16_0 = reinterpret_cast<const device uint4 *>(X_t0);
            const device uint4 *x16_1 = reinterpret_cast<const device uint4 *>(xp1);
            const device uint4 *x16_2 = reinterpret_cast<const device uint4 *>(xp2);
            const device uint4 *x16_3 = reinterpret_cast<const device uint4 *>(xp3);
            uint K8 = K >> 3u;
            for (uint i = idx0; i < K8; i += STRIDE) {
                uint4 wv = w16[i];
                acc0 += dot_u4_bf8(wv, x16_0[i]);
                acc1 += dot_u4_bf8(wv, x16_1[i]);
                if (n_tok > 2u) acc2 += dot_u4_bf8(wv, x16_2[i]);
                if (n_tok > 3u) acc3 += dot_u4_bf8(wv, x16_3[i]);
            }
        } else {
            if (idx0 < head) {
                float wv = float(w_row[idx0]);
                acc0 = fma(wv, float(X_t0[idx0]), acc0);
                acc1 = fma(wv, float(xp1[idx0]), acc1);
                if (n_tok > 2u) acc2 = fma(wv, float(xp2[idx0]), acc2);
                if (n_tok > 3u) acc3 = fma(wv, float(xp3[idx0]), acc3);
            }
            const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row + head);
            uint rem8 = (K - head) >> 3u;
            uint xoff_even = head & ~1u;
            const device uint *x32_0 = reinterpret_cast<const device uint *>(X_t0 + xoff_even);
            const device uint *x32_1 = reinterpret_cast<const device uint *>(xp1 + xoff_even);
            const device uint *x32_2 = reinterpret_cast<const device uint *>(xp2 + xoff_even);
            const device uint *x32_3 = reinterpret_cast<const device uint *>(xp3 + xoff_even);
            if ((head & 1u) == 0u) {
                for (uint i = idx0; i < rem8; i += STRIDE) {
                    uint4 wv = w16[i];
                    uint b = i * 4u;
                    acc0 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_0, b, false));
                    acc1 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_1, b, false));
                    if (n_tok > 2u) acc2 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_2, b, false));
                    if (n_tok > 3u) acc3 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_3, b, false));
                }
            } else {
                for (uint i = idx0; i < rem8; i += STRIDE) {
                    uint4 wv = w16[i];
                    uint b = i * 4u;
                    acc0 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_0, b, true));
                    acc1 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_1, b, true));
                    if (n_tok > 2u) acc2 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_2, b, true));
                    if (n_tok > 3u) acc3 += dot_u4_bf8(wv, load_x_u4_unaligned(x32_3, b, true));
                }
            }
            uint toff = head + (rem8 << 3u);
            if (toff + idx0 < K) {
                uint idx = toff + idx0;
                float wv = float(w_row[idx]);
                acc0 = fma(wv, float(X_t0[idx]), acc0);
                acc1 = fma(wv, float(xp1[idx]), acc1);
                if (n_tok > 2u) acc2 = fma(wv, float(xp2[idx]), acc2);
                if (n_tok > 3u) acc3 = fma(wv, float(xp3[idx]), acc3);
            }
        }
    } else {
        const device bfloat *xp1 = (n_tok > 1u) ? (X_t0 + K) : X_t0;
        const device bfloat *xp2 = (n_tok > 2u) ? (X_t0 + 2ul * K) : X_t0;
        const device bfloat *xp3 = (n_tok > 3u) ? (X_t0 + 3ul * K) : X_t0;
        for (uint k = idx0; k < K; k += STRIDE) {
            float wv = float(w_row[k]);
            acc0 = fma(wv, float(X_t0[k]), acc0);
            if (n_tok > 1u) acc1 = fma(wv, float(xp1[k]), acc1);
            if (n_tok > 2u) acc2 = fma(wv, float(xp2[k]), acc2);
            if (n_tok > 3u) acc3 = fma(wv, float(xp3[k]), acc3);
        }
    }
}

inline void nc_gemv_store_y(
    device uchar *Y,
    uint t0,
    uint n_tok,
    uint N,
    uint row,
    thread const float (&vals)[4],
    uint act_mode,
    float clamp_scale,
    bool out_f32)
{
    for (uint i = 0u; i < n_tok; ++i) {
        float v = vals[i];
        if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
        ulong out_idx = ulong(t0 + i) * N + row;
        if (out_f32) {
            reinterpret_cast<device float *>(Y)[out_idx] = v;
        } else {
            reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
        }
    }
}

// 2 simdgroups/TG (tg=64), 1 row/SG, 0 SMEM, 0 barriers -> peak bandwidth for N >= 3072
// grid = ((N + 1)/2, (T + 3)/4, 1), tg = (64, 1, 1)
kernel void nc_gemv_bf16(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tgp.x * 2u + sg;
    uint t0 = tgp.y * 4u;
    if (t0 >= T || row >= N) return;

    uint n_tok = min(4u, T - t0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    nc_gemv_row_dot<32u>(X + ulong(t0) * K, W + ulong(row) * K, n_tok, K, lane, acc0, acc1, acc2, acc3);

    float vals[4];
    vals[0] = simd_sum(acc0);
    vals[1] = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
    vals[2] = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
    vals[3] = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) nc_gemv_store_y(Y, t0, n_tok, N, row, vals, act_mode, clamp_scale, out_f32);
}

// 4 simdgroups collaborate on 1 row (tg=128) for high occupancy on small-N projections (N <= 4096)
// grid = (N, (T + 3)/4, 1), tg = (128, 1, 1)
kernel void nc_gemv_bf16_r1(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint row = tgp.x;
    uint t0 = tgp.y * 4u;
    if (t0 >= T || row >= N) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tok = min(4u, T - t0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    nc_gemv_row_dot<128u>(X + ulong(t0) * K, W + ulong(row) * K, n_tok, K, tid, acc0, acc1, acc2, acc3);

    threadgroup float sm[4][4];
    float s0 = simd_sum(acc0);
    float s1 = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
    float s2 = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
    float s3 = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = s0;
        sm[sg][1] = s1;
        sm[sg][2] = s2;
        sm[sg][3] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float vals[4];
        for (uint i = 0u; i < 4u; ++i) {
            vals[i] = sm[0][i] + sm[1][i] + sm[2][i] + sm[3][i];
        }
        nc_gemv_store_y(Y, t0, n_tok, N, row, vals, act_mode, clamp_scale, out_f32);
    }
}

// 2-rows-per-simdgroup (sharing x16 across 2 rows -> 4 rows/TG, tg=64) for large N
// grid = ((N + 3)/4, (T + 3)/4, 1), tg = (64, 1, 1)
kernel void nc_gemv_bf16_2r(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = (tgp.x * 2u + sg) * 2u;
    uint t0 = tgp.y * 4u;
    if (t0 >= T || row0 >= N) return;

    uint n_tok = min(4u, T - t0);
    const device bfloat *X_t0 = X + ulong(t0) * K;
    const device bfloat *w_r0 = W + ulong(row0) * K;
    bool has_r1 = (row0 + 1u < N);
    const device bfloat *w_r1 = has_r1 ? (W + ulong(row0 + 1u) * K) : w_r0;

    if (n_tok == 1u && has_r1 && ((K & 7u) == 0u) &&
        ((((ulong)X_t0) & 15ul) == 0ul) &&
        ((((ulong)w_r0) & 15ul) == 0ul) &&
        ((((ulong)w_r1) & 15ul) == 0ul))
    {
        const device uint4 *w16_0 = reinterpret_cast<const device uint4 *>(w_r0);
        const device uint4 *w16_1 = reinterpret_cast<const device uint4 *>(w_r1);
        const device uint4 *x16 = reinterpret_cast<const device uint4 *>(X_t0);
        uint K8 = K >> 3u;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = lane; i < K8; i += 32u) {
            uint4 xv = x16[i];
            a0 += dot_u4_bf8(w16_0[i], xv);
            a1 += dot_u4_bf8(w16_1[i], xv);
        }
        float v0 = simd_sum(a0);
        float v1 = simd_sum(a1);
        if (lane == 0u) {
            if (act_mode == 1u) {
                v0 = clamped_relu2_bf16(v0, clamp_scale);
                v1 = clamped_relu2_bf16(v1, clamp_scale);
            }
            if (out_f32) {
                reinterpret_cast<device float *>(Y)[ulong(t0) * N + row0] = v0;
                reinterpret_cast<device float *>(Y)[ulong(t0) * N + row0 + 1u] = v1;
            } else {
                reinterpret_cast<device bfloat *>(Y)[ulong(t0) * N + row0] = bfloat(v0);
                reinterpret_cast<device bfloat *>(Y)[ulong(t0) * N + row0 + 1u] = bfloat(v1);
            }
        }
        return;
    }

    for (uint dr = 0u; dr < 2u; ++dr) {
        uint r = row0 + dr;
        if (r >= N) break;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        nc_gemv_row_dot<32u>(X_t0, W + ulong(r) * K, n_tok, K, lane, acc0, acc1, acc2, acc3);
        float vals[4];
        vals[0] = simd_sum(acc0);
        vals[1] = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
        vals[2] = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
        vals[3] = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) nc_gemv_store_y(Y, t0, n_tok, N, r, vals, act_mode, clamp_scale, out_f32);
    }
}

// Fused 2-way or 3-way BF16 GEMV sharing X[T, K] across W0[N0, K], W1[N1, K], W2[N2, K] (set N2=0 for 2-way).
// buf0: X, buf1: W0, buf2: Y0, buf3: W1, buf4: Y1, buf5: W2, buf6: Y2
// u0=T, u1=K, u2=N0, u3=N1, u4=N2, u5=out_f32_mask
// multi3:    grid = ((N0+N1+N2 + 1)/2, (T + 3)/4, 1), tg = (64, 1, 1)
// multi3_r1: grid = (N0+N1+N2, (T + 3)/4, 1), tg = (128, 1, 1)
kernel void nc_gemv_bf16_multi3(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint K = p.u[1];
    uint N0 = p.u[2];
    uint N1 = p.u[3];
    uint N2 = p.u[4];
    uint out_mask = p.u[5];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint g = tgp.x * 2u + sg;
    uint t0 = tgp.y * 4u;
    uint n01 = N0 + N1;
    uint totN = n01 + N2;
    if (t0 >= T || g >= totN) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    uint row, N_loc;
    bool out_f32;
    if (g < N0) {
        W_ptr = W0; Y_ptr = Y0; row = g; N_loc = N0; out_f32 = (out_mask & 1u) != 0u;
    } else if (g < n01) {
        W_ptr = W1; Y_ptr = Y1; row = g - N0; N_loc = N1; out_f32 = (out_mask & 2u) != 0u;
    } else {
        W_ptr = W2; Y_ptr = Y2; row = g - n01; N_loc = N2; out_f32 = (out_mask & 4u) != 0u;
    }

    uint n_tok = min(4u, T - t0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    nc_gemv_row_dot<32u>(X + ulong(t0) * K, W_ptr + ulong(row) * K, n_tok, K, lane, acc0, acc1, acc2, acc3);

    float vals[4];
    vals[0] = simd_sum(acc0);
    vals[1] = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
    vals[2] = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
    vals[3] = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) nc_gemv_store_y(Y_ptr, t0, n_tok, N_loc, row, vals, 0u, 0.0f, out_f32);
}

kernel void nc_gemv_bf16_multi3_r1(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint K = p.u[1];
    uint N0 = p.u[2];
    uint N1 = p.u[3];
    uint N2 = p.u[4];
    uint out_mask = p.u[5];

    uint g = tgp.x;
    uint t0 = tgp.y * 4u;
    uint n01 = N0 + N1;
    uint totN = n01 + N2;
    if (t0 >= T || g >= totN) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    uint row, N_loc;
    bool out_f32;
    if (g < N0) {
        W_ptr = W0; Y_ptr = Y0; row = g; N_loc = N0; out_f32 = (out_mask & 1u) != 0u;
    } else if (g < n01) {
        W_ptr = W1; Y_ptr = Y1; row = g - N0; N_loc = N1; out_f32 = (out_mask & 2u) != 0u;
    } else {
        W_ptr = W2; Y_ptr = Y2; row = g - n01; N_loc = N2; out_f32 = (out_mask & 4u) != 0u;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tok = min(4u, T - t0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    nc_gemv_row_dot<128u>(X + ulong(t0) * K, W_ptr + ulong(row) * K, n_tok, K, tid, acc0, acc1, acc2, acc3);

    threadgroup float sm[4][4];
    float s0 = simd_sum(acc0);
    float s1 = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
    float s2 = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
    float s3 = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = s0; sm[sg][1] = s1; sm[sg][2] = s2; sm[sg][3] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float vals[4];
        for (uint i = 0u; i < 4u; ++i) vals[i] = sm[0][i] + sm[1][i] + sm[2][i] + sm[3][i];
        nc_gemv_store_y(Y_ptr, t0, n_tok, N_loc, row, vals, 0u, 0.0f, out_f32);
    }
}

// ---- 5b. Single-Pass 8-Token BF16 GEMV Kernels (100% Scalar Registers, Zero Stack Arrays) ----
inline uint4 nc_load_u4_2b(const device uchar *p) {
    const device packed_ushort4 *q = reinterpret_cast<const device packed_ushort4 *>(p);
    ushort4 lo = q[0];
    ushort4 hi = q[1];
    return uint4(
        uint(lo.x) | (uint(lo.y) << 16u),
        uint(lo.z) | (uint(lo.w) << 16u),
        uint(hi.x) | (uint(hi.y) << 16u),
        uint(hi.z) | (uint(hi.w) << 16u));
}

inline uint4 nc_load_u4_kind(const device uchar *p, uint kind) {
    if (kind == 0u) return *reinterpret_cast<const device uint4 *>(p);
    if (kind == 1u) return uint4(*reinterpret_cast<const device packed_uint4 *>(p));
    return nc_load_u4_2b(p);
}

inline uint nc_align_kind(const device void *p) {
    ulong a = (ulong)p;
    if ((a & 15ul) == 0ul) return 0u;
    if ((a & 3ul) == 0ul) return 1u;
    return 2u;
}

inline float nc_reduce4(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float nc_reduce16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

template <uint STRIDE, uint KIND>
inline void nc_gemv_row_dot8_kind(
    const device uint4 *x16,
    const device uchar *wb,
    uint n_tok,
    uint K8,
    uint idx0,
    thread float &a0, thread float &a1, thread float &a2, thread float &a3,
    thread float &a4, thread float &a5, thread float &a6, thread float &a7)
{
    ulong s2 = 2ul * K8, s3 = 3ul * K8, s4 = 4ul * K8, s5 = 5ul * K8, s6 = 6ul * K8, s7 = 7ul * K8;
    if (n_tok == 5u) {
        for (uint i = idx0; i < K8; i += STRIDE) {
            uint4 wv = nc_load_u4_kind(wb + ulong(i) * 16ul, KIND);
            a0 += dot_u4_bf8(wv, x16[i]);
            a1 += dot_u4_bf8(wv, x16[i + K8]);
            a2 += dot_u4_bf8(wv, x16[i + s2]);
            a3 += dot_u4_bf8(wv, x16[i + s3]);
            a4 += dot_u4_bf8(wv, x16[i + s4]);
        }
    } else if (n_tok == 4u) {
        for (uint i = idx0; i < K8; i += STRIDE) {
            uint4 wv = nc_load_u4_kind(wb + ulong(i) * 16ul, KIND);
            a0 += dot_u4_bf8(wv, x16[i]);
            a1 += dot_u4_bf8(wv, x16[i + K8]);
            a2 += dot_u4_bf8(wv, x16[i + s2]);
            a3 += dot_u4_bf8(wv, x16[i + s3]);
        }
    } else if (n_tok == 8u) {
        for (uint i = idx0; i < K8; i += STRIDE) {
            uint4 wv = nc_load_u4_kind(wb + ulong(i) * 16ul, KIND);
            a0 += dot_u4_bf8(wv, x16[i]);
            a1 += dot_u4_bf8(wv, x16[i + K8]);
            a2 += dot_u4_bf8(wv, x16[i + s2]);
            a3 += dot_u4_bf8(wv, x16[i + s3]);
            a4 += dot_u4_bf8(wv, x16[i + s4]);
            a5 += dot_u4_bf8(wv, x16[i + s5]);
            a6 += dot_u4_bf8(wv, x16[i + s6]);
            a7 += dot_u4_bf8(wv, x16[i + s7]);
        }
    } else {
        for (uint i = idx0; i < K8; i += STRIDE) {
            uint4 wv = nc_load_u4_kind(wb + ulong(i) * 16ul, KIND);
            a0 += dot_u4_bf8(wv, x16[i]);
            if (n_tok > 1u) a1 += dot_u4_bf8(wv, x16[i + K8]);
            if (n_tok > 2u) a2 += dot_u4_bf8(wv, x16[i + s2]);
            if (n_tok > 3u) a3 += dot_u4_bf8(wv, x16[i + s3]);
            if (n_tok > 4u) a4 += dot_u4_bf8(wv, x16[i + s4]);
            if (n_tok > 5u) a5 += dot_u4_bf8(wv, x16[i + s5]);
            if (n_tok > 6u) a6 += dot_u4_bf8(wv, x16[i + s6]);
            if (n_tok > 7u) a7 += dot_u4_bf8(wv, x16[i + s7]);
        }
    }
}

template <uint STRIDE>
inline void nc_gemv_row_dot8(
    const device bfloat *X_t0,
    const device bfloat *w_row,
    uint n_tok,
    uint K,
    uint idx0,
    thread float &a0, thread float &a1, thread float &a2, thread float &a3,
    thread float &a4, thread float &a5, thread float &a6, thread float &a7)
{
    if (((K & 7u) == 0u) && (K >= 16u) && ((((ulong)X_t0) & 15ul) == 0ul) && ((((ulong)w_row) & 1ul) == 0ul)) {
        const device uint4 *x16 = reinterpret_cast<const device uint4 *>(X_t0);
        const device uchar *wb = reinterpret_cast<const device uchar *>(w_row);
        uint K8 = K >> 3u;
        uint kind = nc_align_kind(w_row);
        if (kind == 0u) {
            nc_gemv_row_dot8_kind<STRIDE, 0u>(x16, wb, n_tok, K8, idx0, a0, a1, a2, a3, a4, a5, a6, a7);
        } else if (kind == 1u) {
            nc_gemv_row_dot8_kind<STRIDE, 1u>(x16, wb, n_tok, K8, idx0, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
            nc_gemv_row_dot8_kind<STRIDE, 2u>(x16, wb, n_tok, K8, idx0, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        for (uint k = idx0; k < K; k += STRIDE) {
            float wv = float(w_row[k]);
            a0 = fma(wv, float(X_t0[k]), a0);
            if (n_tok > 1u) a1 = fma(wv, float(X_t0[ulong(K) + k]), a1);
            if (n_tok > 2u) a2 = fma(wv, float(X_t0[2ul * K + k]), a2);
            if (n_tok > 3u) a3 = fma(wv, float(X_t0[3ul * K + k]), a3);
            if (n_tok > 4u) a4 = fma(wv, float(X_t0[4ul * K + k]), a4);
            if (n_tok > 5u) a5 = fma(wv, float(X_t0[5ul * K + k]), a5);
            if (n_tok > 6u) a6 = fma(wv, float(X_t0[6ul * K + k]), a6);
            if (n_tok > 7u) a7 = fma(wv, float(X_t0[7ul * K + k]), a7);
        }
    }
}

inline void nc_gemv_store_1(device uchar *Y, uint t, uint N, uint row, float v, uint act_mode, float clamp_scale, bool out_f32) {
    if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
    ulong out_idx = ulong(t) * N + row;
    if (out_f32) reinterpret_cast<device float *>(Y)[out_idx] = v;
    else reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
}

inline void nc_gemv_store_y8s(
    device uchar *Y, uint t0, uint n_tok, uint N, uint row,
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    uint act_mode, float clamp_scale, bool out_f32)
{
    nc_gemv_store_1(Y, t0, N, row, v0, act_mode, clamp_scale, out_f32);
    if (n_tok > 1u) nc_gemv_store_1(Y, t0 + 1u, N, row, v1, act_mode, clamp_scale, out_f32);
    if (n_tok > 2u) nc_gemv_store_1(Y, t0 + 2u, N, row, v2, act_mode, clamp_scale, out_f32);
    if (n_tok > 3u) nc_gemv_store_1(Y, t0 + 3u, N, row, v3, act_mode, clamp_scale, out_f32);
    if (n_tok > 4u) nc_gemv_store_1(Y, t0 + 4u, N, row, v4, act_mode, clamp_scale, out_f32);
    if (n_tok > 5u) nc_gemv_store_1(Y, t0 + 5u, N, row, v5, act_mode, clamp_scale, out_f32);
    if (n_tok > 6u) nc_gemv_store_1(Y, t0 + 6u, N, row, v6, act_mode, clamp_scale, out_f32);
    if (n_tok > 7u) nc_gemv_store_1(Y, t0 + 7u, N, row, v7, act_mode, clamp_scale, out_f32);
}

// Single-pass 8-token BF16 GEMV (2 SG/TG, 1 row/SG, 0 SMEM)
// grid = ((N + 1)/2, (T + 7)/8, 1), tg = (64, 1, 1)
kernel void nc_gemv_bf16_t8(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tgp.x * 2u + sg;
    uint t0 = tgp.y * 8u;
    if (t0 >= T || row >= N) return;

    uint n_tok = min(8u, T - t0);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    nc_gemv_row_dot8<32u>(X + ulong(t0) * K, W + ulong(row) * K, n_tok, K, lane, a0, a1, a2, a3, a4, a5, a6, a7);

    float v0 = simd_sum(a0);
    float v1 = (n_tok > 1u) ? simd_sum(a1) : 0.0f;
    float v2 = (n_tok > 2u) ? simd_sum(a2) : 0.0f;
    float v3 = (n_tok > 3u) ? simd_sum(a3) : 0.0f;
    float v4 = (n_tok > 4u) ? simd_sum(a4) : 0.0f;
    float v5 = (n_tok > 5u) ? simd_sum(a5) : 0.0f;
    float v6 = (n_tok > 6u) ? simd_sum(a6) : 0.0f;
    float v7 = (n_tok > 7u) ? simd_sum(a7) : 0.0f;
    if (lane == 0u) nc_gemv_store_y8s(Y, t0, n_tok, N, row, v0, v1, v2, v3, v4, v5, v6, v7, act_mode, clamp_scale, out_f32);
}

// Single-pass 8-token BF16 GEMV (4 SG/TG collaborating on 1 row for small-N projections)
// grid = (N, (T + 7)/8, 1), tg = (128, 1, 1)
kernel void nc_gemv_bf16_r1_t8(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint row = tgp.x;
    uint t0 = tgp.y * 8u;
    if (t0 >= T || row >= N) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tok = min(8u, T - t0);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    nc_gemv_row_dot8<128u>(X + ulong(t0) * K, W + ulong(row) * K, n_tok, K, tid, a0, a1, a2, a3, a4, a5, a6, a7);

    threadgroup float sm[4][8];
    float s0 = simd_sum(a0);
    float s1 = (n_tok > 1u) ? simd_sum(a1) : 0.0f;
    float s2 = (n_tok > 2u) ? simd_sum(a2) : 0.0f;
    float s3 = (n_tok > 3u) ? simd_sum(a3) : 0.0f;
    float s4 = (n_tok > 4u) ? simd_sum(a4) : 0.0f;
    float s5 = (n_tok > 5u) ? simd_sum(a5) : 0.0f;
    float s6 = (n_tok > 6u) ? simd_sum(a6) : 0.0f;
    float s7 = (n_tok > 7u) ? simd_sum(a7) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = s0; sm[sg][1] = s1; sm[sg][2] = s2; sm[sg][3] = s3;
        sm[sg][4] = s4; sm[sg][5] = s5; sm[sg][6] = s6; sm[sg][7] = s7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        nc_gemv_store_y8s(Y, t0, n_tok, N, row,
            sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0],
            sm[0][1] + sm[1][1] + sm[2][1] + sm[3][1],
            sm[0][2] + sm[1][2] + sm[2][2] + sm[3][2],
            sm[0][3] + sm[1][3] + sm[2][3] + sm[3][3],
            sm[0][4] + sm[1][4] + sm[2][4] + sm[3][4],
            sm[0][5] + sm[1][5] + sm[2][5] + sm[3][5],
            sm[0][6] + sm[1][6] + sm[2][6] + sm[3][6],
            sm[0][7] + sm[1][7] + sm[2][7] + sm[3][7],
            act_mode, clamp_scale, out_f32);
    }
}

// Single-pass 8-token fused 2/3-way BF16 GEMV
// multi3_t8:    grid = ((N0+N1+N2 + 1)/2, (T + 7)/8, 1), tg = (64, 1, 1)
// multi3_r1_t8: grid = (N0+N1+N2, (T + 7)/8, 1), tg = (128, 1, 1)
kernel void nc_gemv_bf16_multi3_t8(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint K = p.u[1];
    uint N0 = p.u[2];
    uint N1 = p.u[3];
    uint N2 = p.u[4];
    uint out_mask = p.u[5];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint g = tgp.x * 2u + sg;
    uint t0 = tgp.y * 8u;
    uint n01 = N0 + N1;
    uint totN = n01 + N2;
    if (t0 >= T || g >= totN) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    uint row, N_loc;
    bool out_f32;
    if (g < N0) {
        W_ptr = W0; Y_ptr = Y0; row = g; N_loc = N0; out_f32 = (out_mask & 1u) != 0u;
    } else if (g < n01) {
        W_ptr = W1; Y_ptr = Y1; row = g - N0; N_loc = N1; out_f32 = (out_mask & 2u) != 0u;
    } else {
        W_ptr = W2; Y_ptr = Y2; row = g - n01; N_loc = N2; out_f32 = (out_mask & 4u) != 0u;
    }

    uint n_tok = min(8u, T - t0);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    nc_gemv_row_dot8<32u>(X + ulong(t0) * K, W_ptr + ulong(row) * K, n_tok, K, lane, a0, a1, a2, a3, a4, a5, a6, a7);

    float v0 = simd_sum(a0);
    float v1 = (n_tok > 1u) ? simd_sum(a1) : 0.0f;
    float v2 = (n_tok > 2u) ? simd_sum(a2) : 0.0f;
    float v3 = (n_tok > 3u) ? simd_sum(a3) : 0.0f;
    float v4 = (n_tok > 4u) ? simd_sum(a4) : 0.0f;
    float v5 = (n_tok > 5u) ? simd_sum(a5) : 0.0f;
    float v6 = (n_tok > 6u) ? simd_sum(a6) : 0.0f;
    float v7 = (n_tok > 7u) ? simd_sum(a7) : 0.0f;
    if (lane == 0u) nc_gemv_store_y8s(Y_ptr, t0, n_tok, N_loc, row, v0, v1, v2, v3, v4, v5, v6, v7, 0u, 0.0f, out_f32);
}

kernel void nc_gemv_bf16_multi3_r1_t8(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint K = p.u[1];
    uint N0 = p.u[2];
    uint N1 = p.u[3];
    uint N2 = p.u[4];
    uint out_mask = p.u[5];

    uint g = tgp.x;
    uint t0 = tgp.y * 8u;
    uint n01 = N0 + N1;
    uint totN = n01 + N2;
    if (t0 >= T || g >= totN) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    uint row, N_loc;
    bool out_f32;
    if (g < N0) {
        W_ptr = W0; Y_ptr = Y0; row = g; N_loc = N0; out_f32 = (out_mask & 1u) != 0u;
    } else if (g < n01) {
        W_ptr = W1; Y_ptr = Y1; row = g - N0; N_loc = N1; out_f32 = (out_mask & 2u) != 0u;
    } else {
        W_ptr = W2; Y_ptr = Y2; row = g - n01; N_loc = N2; out_f32 = (out_mask & 4u) != 0u;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tok = min(8u, T - t0);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    nc_gemv_row_dot8<128u>(X + ulong(t0) * K, W_ptr + ulong(row) * K, n_tok, K, tid, a0, a1, a2, a3, a4, a5, a6, a7);

    threadgroup float sm[4][8];
    float s0 = simd_sum(a0);
    float s1 = (n_tok > 1u) ? simd_sum(a1) : 0.0f;
    float s2 = (n_tok > 2u) ? simd_sum(a2) : 0.0f;
    float s3 = (n_tok > 3u) ? simd_sum(a3) : 0.0f;
    float s4 = (n_tok > 4u) ? simd_sum(a4) : 0.0f;
    float s5 = (n_tok > 5u) ? simd_sum(a5) : 0.0f;
    float s6 = (n_tok > 6u) ? simd_sum(a6) : 0.0f;
    float s7 = (n_tok > 7u) ? simd_sum(a7) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = s0; sm[sg][1] = s1; sm[sg][2] = s2; sm[sg][3] = s3;
        sm[sg][4] = s4; sm[sg][5] = s5; sm[sg][6] = s6; sm[sg][7] = s7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        nc_gemv_store_y8s(Y_ptr, t0, n_tok, N_loc, row,
            sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0],
            sm[0][1] + sm[1][1] + sm[2][1] + sm[3][1],
            sm[0][2] + sm[1][2] + sm[2][2] + sm[3][2],
            sm[0][3] + sm[1][3] + sm[2][3] + sm[3][3],
            sm[0][4] + sm[1][4] + sm[2][4] + sm[3][4],
            sm[0][5] + sm[1][5] + sm[2][5] + sm[3][5],
            sm[0][6] + sm[1][6] + sm[2][6] + sm[3][6],
            sm[0][7] + sm[1][7] + sm[2][7] + sm[3][7],
            0u, 0.0f, out_f32);
    }
}

// ---- 6. GDP Causal Depthwise Conv1D (k=4) + SiLU + Snapshot Rollback ----
// buf0: q_conv (bfloat[q_dim, 4]), buf1: k_conv (bfloat[k_dim, 4]), buf2: v_conv (bfloat[v_dim, 4]),
// buf3: in_q (bfloat[T, q_dim]), buf4: in_k (bfloat[T, k_dim]), buf5: in_v (bfloat[T, v_dim]),
// buf6: conv_state (bfloat[5, 3, C]), buf7: out_qkv (bfloat[T, C])
// u0=T, u1=q_dim, u2=k_dim, u3=v_dim, u4=read_slot, u5=is_verify
kernel void nc_gdp_conv1d_silu(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    device bfloat *out_qkv [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint c [[thread_position_in_grid]])
{
    uint T = p.u[0];
    uint q_dim = p.u[1];
    uint k_dim = p.u[2];
    uint v_dim = p.u[3];
    uint C = q_dim + k_dim + v_dim;
    uint read_slot = p.u[4];
    bool is_verify = (p.u[5] != 0u);
    if (c >= C) return;

    const device bfloat *wrow;
    const device bfloat *in_src;
    uint in_stride;
    uint in_col;
    if (c < q_dim) {
        wrow = w_q + ulong(c) * 4u;
        in_src = in_q;
        in_stride = q_dim;
        in_col = c;
    } else if (c < q_dim + k_dim) {
        in_col = c - q_dim;
        wrow = w_k + ulong(in_col) * 4u;
        in_src = in_k;
        in_stride = k_dim;
    } else {
        in_col = c - q_dim - k_dim;
        wrow = w_v + ulong(in_col) * 4u;
        in_src = in_v;
        in_stride = v_dim;
    }

    float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
    ulong rs_base = ulong(read_slot) * 3u * C + c;
    float h0 = float(conv_state[rs_base + 0u * C]);
    float h1 = float(conv_state[rs_base + 1u * C]);
    float h2 = float(conv_state[rs_base + 2u * C]);

    for (uint t = 0u; t < T; ++t) {
        float x = float(in_src[ulong(t) * in_stride + in_col]);
        float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
        float act = y / (1.0f + exp(-y));
        out_qkv[ulong(t) * C + c] = bfloat(act);
        h0 = h1; h1 = h2; h2 = x;
        if (is_verify) {
            uint ws = (read_slot + 1u + t) % 5u;
            ulong ws_base = ulong(ws) * 3u * C + c;
            conv_state[ws_base + 0u * C] = bfloat(h0);
            conv_state[ws_base + 1u * C] = bfloat(h1);
            conv_state[ws_base + 2u * C] = bfloat(h2);
        }
    }
    if (!is_verify) {
        conv_state[rs_base + 0u * C] = bfloat(h0);
        conv_state[rs_base + 1u * C] = bfloat(h1);
        conv_state[rs_base + 2u * C] = bfloat(h2);
    }
}

// ---- 7. GDP 3-Householder Recurrence in FP32 with Verify Snapshots ----
// buf0: mixed_qkv (bfloat[T, C]), buf1: a (bfloat[T, H]), buf2: b (bfloat[T, H*hh]),
// buf3: A_log (bfloat[H]), buf4: dt_bias (bfloat[H]), buf5: state (float[5, H, dv, dk]),
// buf6: out (bfloat[T, H*dv])
// u0=T, u1=H, u2=dk, u3=dv, u4=hh, u5=read_slot, u6=is_verify, u7=q_scale_bits, u8=eps_bits
// grid = (H, (dv + 7)/8, 1), tg = (256, 1, 1)
kernel void nc_gdp_recur(
    const device bfloat *mixed_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint read_slot = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    float q_scale = as_type<float>(p.u[7]);
    float eps = as_type<float>(p.u[8]);
    bool is_f32 = (p.u[9] != 0u);

    uint h = tgp.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint r = tgp.y * 8u + sg;
    if (h >= H) return;

    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;

    float S_row[8];
    uint chunks = (dk + 31u) >> 5u;
    bool valid_row = (r < dv);
    ulong st_stride = ulong(H) * dv * dk;
    if (valid_row) {
        const device float *sr = state + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            S_row[c] = (col < dk) ? sr[col] : 0.0f;
        }
    }

    float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32));
    float dtb = nc_ld_scalar(dt_bias, h, is_f32);

    threadgroup float s_q[256];
    threadgroup float s_k[4][256];
    threadgroup float s_beta[4];
    threadgroup float s_alpha;

    for (uint t = 0u; t < T; ++t) {
        const device bfloat *tok_qkv = mixed_qkv + ulong(t) * C;
        // sg 0 computes L2Norm(q) * q_scale, sg 1..hh compute L2Norm(k[j])
        if (sg == 0u) {
            const device bfloat *q_src = tok_qkv + ulong(h) * dk;
            float q_local[8];
            float ss = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? float(q_src[col]) : 0.0f;
                q_local[c] = val;
                ss = fma(val, val, ss);
            }
            float sum_ss = simd_sum(ss);
            float inv = rsqrt(sum_ss + eps) * q_scale;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) s_q[col] = q_local[c] * inv;
            }
            if (lane == 0u) {
                float x = float(a[ulong(t) * H + h]) + dtb;
                float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
                s_alpha = exp(neg_exp_a * sp);
            }
        } else if (sg <= hh) {
            uint j = sg - 1u;
            const device bfloat *k_src = tok_qkv + q_dim + (ulong(h) * hh + j) * dk;
            float k_local[8];
            float ss = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? float(k_src[col]) : 0.0f;
                k_local[c] = val;
                ss = fma(val, val, ss);
            }
            float sum_ss = simd_sum(ss);
            float inv = rsqrt(sum_ss + eps);
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) s_k[j][col] = k_local[c] * inv;
            }
            if (lane == 0u) {
                float bv = float(b[ulong(t) * (H * hh) + ulong(h) * hh + j]);
                s_beta[j] = 1.0f / (1.0f + exp(-bv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            float al = s_alpha;
            for (uint c = 0u; c < chunks; ++c) S_row[c] *= al;

            for (uint j = 0u; j < hh; ++j) {
                float dot_k = 0.0f;
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    float kv = (col < dk) ? s_k[j][col] : 0.0f;
                    dot_k = fma(S_row[c], kv, dot_k);
                }
                dot_k = simd_sum(dot_k);
                float v_val = float(tok_qkv[q_dim + k_dim + (ulong(h) * hh + j) * dv + r]);
                float cf = (v_val - dot_k) * s_beta[j];
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    if (col < dk) S_row[c] = fma(s_k[j][col], cf, S_row[c]);
                }
            }

            float o_dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float qv = (col < dk) ? s_q[col] : 0.0f;
                o_dot = fma(S_row[c], qv, o_dot);
            }
            o_dot = simd_sum(o_dot);
            if (lane == 0u) {
                out[(ulong(t) * H + h) * dv + r] = bfloat(o_dot);
            }
            if (is_verify) {
                uint ws = (read_slot + 1u + t) % 5u;
                device float *dw = state + ulong(ws) * st_stride + (ulong(h) * dv + r) * dk;
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    if (col < dk) dw[col] = S_row[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_verify && valid_row) {
        device float *dw = state + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            if (col < dk) dw[col] = S_row[c];
        }
    }
}

// ---- 7b. Fused GDP Conv1D + SiLU + FP32 Q/K L2Norm + Fast 0-SMEM GDP Recurrence ----
// Fuses conv1d + SiLU (bfloat-rounded to match conv1d) + FP32 L2Norm of Q (with q_scale) & K into FP32 out_qkv.
// Requires dk <= 128. grid = (H + H*hh + ceilDiv(H*hh*dv, 128), 1, 1), tg = (128, 1, 1)
// u0=T, u1=H, u2=dk, u3=dv, u4=hh, u5=read_slot, u6=is_verify, u7=q_scale_bits, u8=eps_bits
kernel void nc_gdp_conv1d_silu_norm(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    device float *out_qkv [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint read_slot = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    float q_scale = as_type<float>(p.u[7]);
    float eps = as_type<float>(p.u[8]);

    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    uint n_qk_blocks = H + H * hh;

    if (b < n_qk_blocks) {
        bool is_q = (b < H);
        uint d = tid;
        bool active = (d < dk);
        uint in_col = is_q ? (b * dk + d) : ((b - H) * dk + d);
        ulong c = is_q ? ulong(in_col) : (ulong(q_dim) + in_col);
        const device bfloat *in_src = is_q ? in_q : in_k;
        uint in_stride = is_q ? q_dim : k_dim;
        float scale = is_q ? q_scale : 1.0f;

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (active) {
            const device bfloat *wrow = (is_q ? w_q : w_k) + ulong(in_col) * 4u;
            w0 = float(wrow[0]); w1 = float(wrow[1]); w2 = float(wrow[2]); w3 = float(wrow[3]);
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            h0 = float(conv_state[rs_base]);
            h1 = float(conv_state[rs_base + C]);
            h2 = float(conv_state[rs_base + 2u * C]);
        }

        threadgroup float sm[4];
        uint sg = tid >> 5u;
        uint lane = tid & 31u;
        for (uint t = 0u; t < T; ++t) {
            float act = 0.0f;
            if (active) {
                float x = float(in_src[ulong(t) * in_stride + in_col]);
                float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
                act = float(bfloat(y / (1.0f + exp(-y))));
                h0 = h1; h1 = h2; h2 = x;
                if (is_verify) {
                    uint ws = (read_slot + 1u + t) % 5u;
                    ulong ws_base = ulong(ws) * 3u * C + c;
                    conv_state[ws_base] = bfloat(h0);
                    conv_state[ws_base + C] = bfloat(h1);
                    conv_state[ws_base + 2u * C] = bfloat(h2);
                }
            }
            float ss = simd_sum(act * act);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = sm[0] + sm[1] + sm[2] + sm[3];
            float inv = rsqrt(tot_ss + eps) * scale;
            if (active) {
                out_qkv[ulong(t) * C + c] = act * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!is_verify && active) {
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            conv_state[rs_base] = bfloat(h0);
            conv_state[rs_base + C] = bfloat(h1);
            conv_state[rs_base + 2u * C] = bfloat(h2);
        }
    } else {
        uint vb = b - n_qk_blocks;
        uint in_col = vb * 128u + tid;
        if (in_col >= v_dim) return;
        ulong c = ulong(q_dim) + k_dim + in_col;
        const device bfloat *wrow = w_v + ulong(in_col) * 4u;
        float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
        ulong rs_base = ulong(read_slot) * 3u * C + c;
        float h0 = float(conv_state[rs_base]);
        float h1 = float(conv_state[rs_base + C]);
        float h2 = float(conv_state[rs_base + 2u * C]);
        for (uint t = 0u; t < T; ++t) {
            float x = float(in_v[ulong(t) * v_dim + in_col]);
            float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out_qkv[ulong(t) * C + c] = float(bfloat(y / (1.0f + exp(-y))));
            h0 = h1; h1 = h2; h2 = x;
            if (is_verify) {
                uint ws = (read_slot + 1u + t) % 5u;
                ulong ws_base = ulong(ws) * 3u * C + c;
                conv_state[ws_base] = bfloat(h0);
                conv_state[ws_base + C] = bfloat(h1);
                conv_state[ws_base + 2u * C] = bfloat(h2);
            }
        }
        if (!is_verify) {
            conv_state[rs_base] = bfloat(h0);
            conv_state[rs_base + C] = bfloat(h1);
            conv_state[rs_base + 2u * C] = bfloat(h2);
        }
    }
}

// 0-SMEM 0-barrier GDP Recurrence reading FP32 normalized Q/K/V from out_qkv.
// grid = (H, (dv + 3)/4, 1), tg = (128, 1, 1) -> 4 warps/TG, 1 row r/warp.
// u0=T, u1=H, u2=dk, u3=dv, u4=hh, u5=read_slot, u6=is_verify
template <bool STATE_F16>
static inline void nc_gdp_recur_fast_impl(
    const device float *norm_qkv,
    const device bfloat *a,
    const device bfloat *b,
    const device uchar *A_log,
    const device uchar *dt_bias,
    device uchar *state_raw,
    device bfloat *out,
    constant NCParams &p,
    uint2 tgp,
    uint tid)
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint read_slot = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    if (STATE_F16 && is_verify) return;

    uint h = tgp.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint r = tgp.y * 4u + sg;
    if (h >= H || r >= dv) return;

    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    ulong st_stride = ulong(H) * dv * dk;

    bool is_f32_sc = (p.u[7] != 0u);
    float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32_sc));
    float dtb = nc_ld_scalar(dt_bias, h, is_f32_sc);
    ulong row_off = ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;

    if (dk == 128u && ((C & 3u) == 0u) && ((q_dim & 3u) == 0u) && ((((ulong)norm_qkv) & 15ul) == 0ul) && ((((ulong)state_raw) & 15ul) == 0ul)) {
        float4 S;
        if (STATE_F16) S = float4(reinterpret_cast<const device half4 *>(reinterpret_cast<const device half *>(state_raw) + row_off)[lane]);
        else           S = reinterpret_cast<const device float4 *>(reinterpret_cast<const device float *>(state_raw) + row_off)[lane];
        for (uint t = 0u; t < T; ++t) {
            const device float *tok = norm_qkv + ulong(t) * C;
            float alpha = 0.0f;
            if (lane == 0u) {
                float x = float(a[ulong(t) * H + h]) + dtb;
                float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
                alpha = exp(neg_exp_a * sp);
            }
            S *= simd_broadcast(alpha, 0u);

            for (uint j = 0u; j < hh; ++j) {
                float bj = 0.0f;
                if (lane == 0u) {
                    float bv = float(b[ulong(t) * (H * hh) + ulong(h) * hh + j]);
                    bj = 1.0f / (1.0f + exp(-bv));
                }
                bj = simd_broadcast(bj, 0u);
                const device float4 *k4 = reinterpret_cast<const device float4 *>(tok + q_dim + (ulong(h) * hh + j) * 128u);
                float4 kv = k4[lane];
                float dot_k = simd_sum(dot(S, kv));
                float v_val = tok[q_dim + k_dim + (ulong(h) * hh + j) * dv + r];
                S = fma(kv, (v_val - dot_k) * bj, S);
            }

            const device float4 *q4 = reinterpret_cast<const device float4 *>(tok + ulong(h) * 128u);
            float4 qv = q4[lane];
            float o_dot = simd_sum(dot(S, qv));
            if (lane == 0u) out[(ulong(t) * H + h) * dv + r] = bfloat(o_dot);
            if (!STATE_F16 && is_verify) {
                uint ws = (read_slot + 1u + t) % 5u;
                device float4 *dw = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + ulong(ws) * st_stride + (ulong(h) * dv + r) * 128u);
                dw[lane] = S;
            }
        }
        if (!is_verify) {
            if (STATE_F16) reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off)[lane] = half4(clamp(S, -65504.0f, 65504.0f));
            else           reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off)[lane] = S;
        }
        return;
    }

    if (STATE_F16) return;
    device float *state = reinterpret_cast<device float *>(state_raw);
    const device float *sr = state + row_off;
    float S_row[8];
    uint chunks = (dk + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint col = lane + c * 32u;
        S_row[c] = (col < dk) ? sr[col] : 0.0f;
    }
    for (uint t = 0u; t < T; ++t) {
        const device float *tok = norm_qkv + ulong(t) * C;
        float alpha = 0.0f;
        if (lane == 0u) {
            float x = float(a[ulong(t) * H + h]) + dtb;
            float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            alpha = exp(neg_exp_a * sp);
        }
        float al = simd_broadcast(alpha, 0u);
        for (uint c = 0u; c < chunks; ++c) S_row[c] *= al;

        for (uint j = 0u; j < hh; ++j) {
            float bj = 0.0f;
            if (lane == 0u) {
                float bv = float(b[ulong(t) * (H * hh) + ulong(h) * hh + j]);
                bj = 1.0f / (1.0f + exp(-bv));
            }
            bj = simd_broadcast(bj, 0u);
            const device float *k_src = tok + q_dim + (ulong(h) * hh + j) * dk;
            float kv[8];
            float dot_k = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? k_src[col] : 0.0f;
                kv[c] = val;
                dot_k = fma(S_row[c], val, dot_k);
            }
            dot_k = simd_sum(dot_k);
            float v_val = tok[q_dim + k_dim + (ulong(h) * hh + j) * dv + r];
            float cf = (v_val - dot_k) * bj;
            for (uint c = 0u; c < chunks; ++c) S_row[c] = fma(kv[c], cf, S_row[c]);
        }

        const device float *q_src = tok + ulong(h) * dk;
        float o_dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            float qv = (col < dk) ? q_src[col] : 0.0f;
            o_dot = fma(S_row[c], qv, o_dot);
        }
        o_dot = simd_sum(o_dot);
        if (lane == 0u) out[(ulong(t) * H + h) * dv + r] = bfloat(o_dot);
        if (is_verify) {
            uint ws = (read_slot + 1u + t) % 5u;
            device float *dw = state + ulong(ws) * st_stride + (ulong(h) * dv + r) * dk;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) dw[col] = S_row[c];
            }
        }
    }
    if (!is_verify) {
        device float *dw = state + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            if (col < dk) dw[col] = S_row[c];
        }
    }
}

kernel void nc_gdp_recur_fast(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    nc_gdp_recur_fast_impl<false>(norm_qkv, a, b, A_log, dt_bias, state, out, p, tgp, tid);
}

kernel void nc_gdp_recur_fast_f16(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    nc_gdp_recur_fast_impl<true>(norm_qkv, a, b, A_log, dt_bias, state, out, p, tgp, tid);
}

// ---- 8. GDP Gated RMSNorm (norm_before_gate = false, group_size = dv) ----
// buf0: o (bfloat[T, H*dv]), buf1: gate (bfloat[T, H*dv]), buf2: o_norm (bfloat[H*dv]), buf3: out
// u0=T, u1=H, u2=dv, u3=eps_bits
// grid = ((H + 3)/4, T, 1), tg = (128, 1, 1)
kernel void nc_gdp_gated_rmsnorm(
    const device bfloat *o [[buffer(0)]],
    const device bfloat *gate [[buffer(1)]],
    const device bfloat *o_norm [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dv = p.u[2];
    float eps = as_type<float>(p.u[3]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint h = tgp.x * 4u + sg;
    uint t = tgp.y;
    if (h >= H || t >= T) return;

    ulong base = (ulong(t) * H + h) * dv;
    ulong w_base = ulong(h) * dv;
    float ss = 0.0f;
    float vals[4];
    uint chunks = (dv + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        float v = 0.0f;
        if (d < dv) {
            float g = float(gate[base + d]);
            float sg_act = g / (1.0f + exp(-g));
            v = float(o[base + d]) * sg_act;
            ss = fma(v, v, ss);
        }
        vals[c] = v;
    }
    float total_ss = simd_sum(ss);
    float rstd = rsqrt(total_ss / float(dv) + eps);
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < dv) {
            out[base + d] = bfloat(vals[c] * rstd * float(o_norm[w_base + d]));
        }
    }
}

// ---- 9. DSA LayerNorm (with weight & bias) ----
// buf0: x (bfloat[T, dim]), buf1: w (bfloat[dim]), buf2: b (bfloat[dim]), buf3: out (bfloat[T, dim])
// u0=T, u1=dim, u2=eps_bits
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_dsa_layernorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src = x + ulong(t) * dim;
    device bfloat *dst = out + ulong(t) * dim;
    if (((dim & 3u) == 0u) && (dim <= 4096u)) {
        uint dim4 = dim >> 2u;
        const device bfloat4 *src4 = reinterpret_cast<const device bfloat4 *>(src);
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
        bool al_w = ((((ulong)w) & 7ul) == 0ul);
        bool al_b = ((((ulong)b) & 7ul) == 0ul);
        float4 vals[4];
        float s = 0.0f;
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 v = float4(src4[d4]);
            vals[idx++] = v;
            s += v.x + v.y + v.z + v.w;
        }
        float mean = blockgroup_sum(s, tid, smem) / float(dim);
        float ss = 0.0f;
        for (uint j = 0u; j < idx; ++j) {
            float4 diff = vals[j] - mean;
            ss += dot(diff, diff);
        }
        float var = blockgroup_sum(ss, tid, smem) / float(dim);
        float rstd = rsqrt(var + eps);
        idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            uint d = d4 << 2u;
            float4 w4 = load_bf4_any(w + d, al_w);
            float4 b4 = load_bf4_any(b + d, al_b);
            dst4[d4] = bfloat4((vals[idx++] - mean) * rstd * w4 + b4);
        }
    } else {
        float s = 0.0f;
        for (uint d = tid; d < dim; d += 256u) s += float(src[d]);
        float mean = blockgroup_sum(s, tid, smem) / float(dim);

        float ss = 0.0f;
        for (uint d = tid; d < dim; d += 256u) {
            float diff = float(src[d]) - mean;
            ss = fma(diff, diff, ss);
        }
        float var = blockgroup_sum(ss, tid, smem) / float(dim);
        float rstd = rsqrt(var + eps);
        for (uint d = tid; d < dim; d += 256u) {
            dst[d] = bfloat((float(src[d]) - mean) * rstd * float(w[d]) + float(b[d]));
        }
    }
}

// ---- 10. DSA Indexer Helpers + Scores (Metal 3 path) ----
// Deinterleave idx_q [T, H_idx, dim] -> [H_idx, T, dim] for Metal 4 batched scorer.
// buf0: in_q, buf1: out_q, u0=T, u1=H_idx, u2=dim
kernel void nc_dsa_deinterleave_q(
    const device bfloat *in_q [[buffer(0)]],
    device bfloat *out_q [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint h = gid.z;
    uint T = p.u[0];
    uint H = p.u[1];
    uint dim = p.u[2];
    if (d >= dim || t >= T || h >= H) return;
    out_q[(ulong(h) * T + t) * dim + d] = in_q[(ulong(t) * H + h) * dim + d];
}

// buf0: idx_q (bfloat[T, H_idx, dim]), buf1: idx_w (bfloat[T, H_idx]),
// buf2: idx_k_cache (bfloat[kv_max, dim]), buf3: scores (float[T, stride_kv])
// u0=T, u1=start_pos, u2=H_idx, u3=dim, u4=stride_kv, u5=w_scale_bits
// grid = ((start_pos + T + 7)/8, T, 1), tg = (256, 1, 1)
kernel void nc_dsa_indexer_scores(
    const device bfloat *idx_q [[buffer(0)]],
    const device bfloat *idx_w [[buffer(1)]],
    const device bfloat *idx_k_cache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint H_idx = p.u[2];
    uint dim = p.u[3];
    uint stride_kv = p.u[4];
    float w_scale = as_type<float>(p.u[5]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint s = tgp.x * 8u + sg;
    uint t = tgp.y;
    uint causal_len = start_pos + t + 1u;
    if (t >= T || s >= stride_kv) return;
    if (s >= causal_len) {
        if (lane == 0u) scores[ulong(t) * stride_kv + s] = -INFINITY;
        return;
    }

    const device bfloat *kr = idx_k_cache + ulong(s) * dim;
    const device bfloat *qb = idx_q + ulong(t) * H_idx * dim;
    const device bfloat *wb = idx_w + ulong(t) * H_idx;
    uint chunks = (dim + 31u) >> 5u;

    float k_reg[8];
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        k_reg[c] = (d < dim) ? float(kr[d]) : 0.0f;
    }

    float total = 0.0f;
    for (uint h = 0u; h < H_idx; ++h) {
        const device bfloat *qh = qb + ulong(h) * dim;
        float dot_v = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float qv = (d < dim) ? float(qh[d]) : 0.0f;
            dot_v = fma(qv, k_reg[c], dot_v);
        }
        dot_v = simd_sum(dot_v);
        float w = float(wb[h]) * w_scale;
        if (dot_v > 0.0f) total = fma(w, dot_v, total);
    }
    if (lane == 0u) scores[ulong(t) * stride_kv + s] = total;
}

// ---- 11. Exact 4-Pass 8-Bit Radix Top-K Selector ----
// buf0: scores (float[T, stride_kv]), buf1: topk_idxs (int[T, topk])
// u0=T, u1=start_pos, u2=topk, u3=stride_kv
// grid = (T, 1, 1), tg = (256, 1, 1)
inline uint f32_to_sortable(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline void nc_dsa_emit_tied_range_scan(
    const device float *row,
    device int *dst,
    threadgroup uint *sg_cnt,
    uint emit_cur,
    uint kv_len,
    uint topk,
    uint full_pivot,
    uint tid)
{
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    for (uint base = 0u; base < kv_len && emit_cur < topk; base += 256u) {
        uint s = base + tid;
        uint flag = (s < kv_len && f32_to_sortable(row[s]) == full_pivot) ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(flag);
        uint sg_tot = simd_sum(flag);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint block_off = 0u;
        uint block_tot = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint c = sg_cnt[j];
            if (j < sg) block_off += c;
            block_tot += c;
        }
        if (flag != 0u) {
            uint pos = emit_cur + block_off + sg_off;
            if (pos < topk) dst[pos] = int(s);
        }
        emit_cur += block_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void nc_bitonic_sort_dst_i32(
    device int *dst,
    threadgroup int *s_idx,
    uint topk,
    uint tid)
{
    if (topk > 2048u) return;
    uint n_pad = 1u;
    while (n_pad < topk) n_pad <<= 1u;
    for (uint i = tid; i < n_pad; i += 256u) {
        s_idx[i] = (i < topk) ? dst[i] : 0x7FFFFFFF;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= n_pad; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < n_pad; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    int a = s_idx[i];
                    int b = s_idx[ixj];
                    bool asc = ((i & k) == 0u);
                    if (asc ? (a > b) : (a < b)) {
                        s_idx[i] = b;
                        s_idx[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < topk; i += 256u) {
        dst[i] = s_idx[i];
    }
}

kernel void nc_dsa_topk(
    const device float *scores [[buffer(0)]],
    device int *topk_idxs [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    if (t >= T) return;

    uint kv_len = start_pos + t + 1u;
    device int *dst = topk_idxs + ulong(t) * topk;
    if (kv_len <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            dst[i] = (i < kv_len) ? int(i) : -1;
        }
        return;
    }

    const device float *row = scores + ulong(t) * stride_kv;
    threadgroup atomic_uint hist[256];
    threadgroup uint pivot_shared;
    threadgroup uint rem_shared;
    threadgroup uint sg_eq[8];
    threadgroup uint sg_tk[8];

    if (tid == 0u) {
        pivot_shared = 0u;
        rem_shared = topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint shift = 24u - pass * 8u;
        uint cur_prefix = pivot_shared;
        uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));

        for (uint s = tid; s < kv_len; s += 256u) {
            uint sv = f32_to_sortable(row[s]);
            if ((sv & mask) == cur_prefix) {
                uint bucket = (sv >> shift) & 255u;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = rem_shared;
            uint win = 0u;
            for (int b = 255; b >= 0; --b) {
                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (rem <= cnt) {
                    win = uint(b);
                    break;
                }
                rem -= cnt;
            }
            pivot_shared = cur_prefix | (win << shift);
            rem_shared = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint pivot = pivot_shared;
    uint tie_need = rem_shared;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint emit_cur = 0u;
    uint tie_seen = 0u;

    for (uint base = 0u; base < kv_len && emit_cur < topk; base += 256u) {
        uint s = base + tid;
        uint sv = (s < kv_len) ? f32_to_sortable(row[s]) : 0u;
        uint is_gt = (s < kv_len && sv > pivot) ? 1u : 0u;
        uint is_eq = (s < kv_len && sv == pivot) ? 1u : 0u;

        uint eq_sg_off = simd_prefix_exclusive_sum(is_eq);
        uint eq_sg_tot = simd_sum(is_eq);
        if (lane == 0u) sg_eq[sg] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint block_eq_off = 0u;
        uint block_eq_tot = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint c = sg_eq[j];
            if (j < sg) block_eq_off += c;
            block_eq_tot += c;
        }
        uint eq_rank = tie_seen + block_eq_off + eq_sg_off;
        uint take = (is_gt != 0u || (is_eq != 0u && eq_rank < tie_need)) ? 1u : 0u;
        tie_seen += block_eq_tot;

        uint tk_sg_off = simd_prefix_exclusive_sum(take);
        uint tk_sg_tot = simd_sum(take);
        if (lane == 0u) sg_tk[sg] = tk_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint block_tk_off = 0u;
        uint block_tk_tot = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint c = sg_tk[j];
            if (j < sg) block_tk_off += c;
            block_tk_tot += c;
        }
        if (take != 0u) {
            uint pos = emit_cur + block_tk_off + tk_sg_off;
            if (pos < topk) dst[pos] = int(s);
        }
        emit_cur += block_tk_tot;
    }
}

// ---- 11b. Multi-TG Parallel Exact Radix Top-K for Large Contexts (kv_len > 16384) ----
// meta[T, 4] u32s: [0]=pivot_hi (top 12 bits), [1]=rem_in_bucket, [2]=emit_cnt, [3]=cand_cnt
// Zero hist[T * 4096] + meta[T * 4]. u0=T. grid=((T*4096 + 255)/256, 1, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_init(
    device uint *hist [[buffer(0)]],
    device uint *meta [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint T = p.u[0];
    if (gid < T * 4096u) hist[gid] = 0u;
    if (gid < T * 4u) meta[gid] = 0u;
}

// buf0: scores (float[T, stride_kv]), buf1: hist (atomic_uint[T * 4096])
// u0=T, u1=start_pos, u2=stride_kv. grid=(64, T, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_hist12(
    const device float *scores [[buffer(0)]],
    device atomic_uint *g_hist [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint stride_kv = p.u[2];
    uint t = tgp.y;
    if (t >= T) return;

    uint kv_len = start_pos + t + 1u;
    threadgroup atomic_uint l_hist[4096];
    for (uint i = tid; i < 4096u; i += 256u) {
        atomic_store_explicit(&l_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float *row = scores + ulong(t) * stride_kv;
    uint stride = 64u * 256u;
    uint kv4 = kv_len >> 2u;
    if (((stride_kv & 3u) == 0u) && ((((ulong)scores) & 15ul) == 0ul)) {
        const device float4 *row4 = reinterpret_cast<const device float4 *>(row);
        for (uint s4 = tgp.x * 256u + tid; s4 < kv4; s4 += stride) {
            float4 v4 = row4[s4];
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.x) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.y) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.z) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.w) >> 20u], 1u, memory_order_relaxed);
        }
        uint tail = (kv4 << 2u) + tgp.x * 256u + tid;
        if (tgp.x == 0u && tid < (kv_len & 3u)) {
            uint sv = f32_to_sortable(row[(kv4 << 2u) + tid]);
            atomic_fetch_add_explicit(&l_hist[sv >> 20u], 1u, memory_order_relaxed);
        }
        (void)tail;
    } else {
        for (uint s = tgp.x * 256u + tid; s < kv_len; s += stride) {
            uint sv = f32_to_sortable(row[s]);
            atomic_fetch_add_explicit(&l_hist[sv >> 20u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *dst = g_hist + ulong(t) * 4096u;
    for (uint i = tid; i < 4096u; i += 256u) {
        uint c = atomic_load_explicit(&l_hist[i], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&dst[i], c, memory_order_relaxed);
    }
}

// buf0: g_hist (uint[T, 4096]), buf1: meta (uint[T, 4])
// u0=T, u1=topk. grid=(T, 1, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_pivot12(
    const device uint *g_hist [[buffer(0)]],
    device uint *meta [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    if (t >= T) return;

    const device uint *h = g_hist + ulong(t) * 4096u;
    // Descending chunks of 16 buckets: chunk 0 = buckets 4095..4080, ..., chunk 255 = buckets 15..0
    uint base_b = (255u - tid) * 16u;
    uint csum = 0u;
    for (uint i = 0u; i < 16u; ++i) csum += h[base_b + i];

    threadgroup uint t_csum[256];
    t_csum[tid] = csum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint rem = topk;
        uint win = 0u;
        for (uint g = 0u; g < 256u; ++g) {
            uint cs = t_csum[g];
            if (rem <= cs) {
                uint gb = (255u - g) * 16u;
                for (int i = 15; i >= 0; --i) {
                    uint cnt = h[gb + uint(i)];
                    if (rem <= cnt) {
                        win = gb + uint(i);
                        break;
                    }
                    rem -= cnt;
                }
                break;
            }
            rem -= cs;
        }
        meta[ulong(t) * 4u + 0u] = win;
        meta[ulong(t) * 4u + 1u] = rem;
    }
}

// buf0: scores, buf1: meta, buf2: topk_idxs, buf3: cand_idx, buf4: cand_key
// u0=T, u1=start_pos, u2=topk, u3=stride_kv, u4=cand_cap. grid=(64, T, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_scatter12(
    const device float *scores [[buffer(0)]],
    device atomic_uint *meta [[buffer(1)]],
    device int *topk_idxs [[buffer(2)]],
    device int *cand_idx [[buffer(3)]],
    device uint *cand_key [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    uint cand_cap = p.u[4];
    uint t = tgp.y;
    if (t >= T) return;

    uint kv_len = start_pos + t + 1u;
    uint pivot_hi = atomic_load_explicit(&meta[ulong(t) * 4u + 0u], memory_order_relaxed);
    const device float *row = scores + ulong(t) * stride_kv;
    device int *dst = topk_idxs + ulong(t) * topk;
    device int *cidx = cand_idx + ulong(t) * cand_cap;
    device uint *ckey = cand_key + ulong(t) * cand_cap;
    device atomic_uint *emit_ptr = &meta[ulong(t) * 4u + 2u];
    device atomic_uint *cand_ptr = &meta[ulong(t) * 4u + 3u];

    uint stride = 64u * 256u;
    for (uint s = tgp.x * 256u + tid; s < kv_len; s += stride) {
        uint sv = f32_to_sortable(row[s]);
        uint hi = sv >> 20u;
        if (hi > pivot_hi) {
            uint pos = atomic_fetch_add_explicit(emit_ptr, 1u, memory_order_relaxed);
            if (pos < topk) dst[pos] = int(s);
        } else if (hi == pivot_hi) {
            uint cp = atomic_fetch_add_explicit(cand_ptr, 1u, memory_order_relaxed);
            if (cp < cand_cap) {
                cidx[cp] = int(s);
                ckey[cp] = sv & 0xFFFFFu;
            }
        }
    }
}

// buf0: scores, buf1: meta, buf2: topk_idxs, buf3: cand_idx, buf4: cand_key
// u0=T, u1=start_pos, u2=topk, u3=stride_kv, u4=cand_cap. grid=(T, 1, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_finish12(
    const device float *scores [[buffer(0)]],
    const device uint *meta [[buffer(1)]],
    device int *topk_idxs [[buffer(2)]],
    const device int *cand_idx [[buffer(3)]],
    const device uint *cand_key [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    uint cand_cap = p.u[4];
    if (t >= T) return;

    uint pivot_hi = meta[ulong(t) * 4u + 0u];
    uint emit_already = meta[ulong(t) * 4u + 2u];
    uint cand_cnt = meta[ulong(t) * 4u + 3u];
    device int *dst = topk_idxs + ulong(t) * topk;

    threadgroup atomic_uint hist[256];
    threadgroup uint pivot_shared;
    threadgroup uint rem_shared;
    threadgroup atomic_uint emit_cnt;
    threadgroup uint sg_cnt[8];
    threadgroup int s_idx[2048];

    if (emit_already < topk) {
        uint need = topk - emit_already;
        const device float *row = scores + ulong(t) * stride_kv;
        const device int *cidx = cand_idx + ulong(t) * cand_cap;
        const device uint *ckey = cand_key + ulong(t) * cand_cap;
        uint kv_len = start_pos + t + 1u;
        bool use_cand = (cand_cnt <= cand_cap);
        uint sg = tid >> 5u;
        uint lane = tid & 31u;

        if (tid == 0u) {
            pivot_shared = 0u;
            rem_shared = need;
            atomic_store_explicit(&emit_cnt, emit_already, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 3u; ++pass) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint shift = (pass == 0u) ? 12u : ((pass == 1u) ? 4u : 0u);
            uint n_buckets = (pass < 2u) ? 256u : 16u;
            uint bmask = (pass < 2u) ? 255u : 15u;
            uint cur_prefix = pivot_shared;
            uint mask = (pass == 0u) ? 0u : ((pass == 1u) ? 0xFF000u : 0xFFFF0u);

            if (use_cand) {
                for (uint c = tid; c < cand_cnt; c += 256u) {
                    uint sv = ckey[c];
                    if ((sv & mask) == cur_prefix) {
                        uint bucket = (sv >> shift) & bmask;
                        atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                    }
                }
            } else {
                for (uint s = tid; s < kv_len; s += 256u) {
                    uint full = f32_to_sortable(row[s]);
                    if ((full >> 20u) == pivot_hi) {
                        uint sv = full & 0xFFFFFu;
                        if ((sv & mask) == cur_prefix) {
                            uint bucket = (sv >> shift) & bmask;
                            atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared;
                uint win = 0u;
                for (int b = int(n_buckets) - 1; b >= 0; --b) {
                    uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (rem <= cnt) {
                        win = uint(b);
                        break;
                    }
                    rem -= cnt;
                }
                pivot_shared = cur_prefix | (win << shift);
                rem_shared = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint pivot = pivot_shared;
        if (use_cand) {
            for (uint c = tid; c < cand_cnt; c += 256u) {
                if (ckey[c] > pivot) {
                    uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                    if (pos < topk) dst[pos] = cidx[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint emit_gt = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
            uint tie_need = (emit_gt < topk) ? (topk - emit_gt) : 0u;
            if (tie_need > 0u) {
                uint my_ties = 0u;
                for (uint c = tid; c < cand_cnt; c += 256u) {
                    if (ckey[c] == pivot) ++my_ties;
                }
                uint sg_tot = simd_sum(my_ties);
                if (lane == 0u) sg_cnt[sg] = sg_tot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint total_ties = 0u;
                for (uint j = 0u; j < 8u; ++j) total_ties += sg_cnt[j];

                if (total_ties <= tie_need) {
                    for (uint c = tid; c < cand_cnt; c += 256u) {
                        if (ckey[c] == pivot) {
                            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                            if (pos < topk) dst[pos] = cidx[c];
                        }
                    }
                } else {
                    if (tid == 0u) {
                        pivot_shared = 0u;
                        rem_shared = tie_need;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint pass = 0u; pass < 3u; ++pass) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint shift = 16u - pass * 8u;
                        uint cur_prefix = pivot_shared;
                        uint mask = (pass == 0u) ? 0u : (~0u << (24u - pass * 8u));

                        for (uint c = tid; c < cand_cnt; c += 256u) {
                            if (ckey[c] == pivot) {
                                uint idx_u = uint(cidx[c]);
                                if ((idx_u & mask) == cur_prefix) {
                                    uint bucket = (idx_u >> shift) & 255u;
                                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (tid == 0u) {
                            uint rem = rem_shared;
                            uint win = 0u;
                            for (uint b = 0u; b < 256u; ++b) {
                                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                                if (rem <= cnt) {
                                    win = b;
                                    break;
                                }
                                rem -= cnt;
                            }
                            pivot_shared = cur_prefix | (win << shift);
                            rem_shared = rem;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    uint s_cut = pivot_shared;
                    for (uint c = tid; c < cand_cnt; c += 256u) {
                        if (ckey[c] == pivot && uint(cidx[c]) <= s_cut) {
                            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                            if (pos < topk) dst[pos] = cidx[c];
                        }
                    }
                }
            }
        } else {
            for (uint s = tid; s < kv_len; s += 256u) {
                uint full = f32_to_sortable(row[s]);
                if ((full >> 20u) == pivot_hi && (full & 0xFFFFFu) > pivot) {
                    uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                    if (pos < topk) dst[pos] = int(s);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint emit_cur = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
            nc_dsa_emit_tied_range_scan(row, dst, sg_cnt, emit_cur, kv_len, topk, (pivot_hi << 20u) | pivot, tid);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    nc_bitonic_sort_dst_i32(dst, s_idx, topk, tid);
}

// ---- 12. DSA NoPE MQA Attention (Causal & Sparse Top-K, 4-Split Online Softmax) ----
// buf0: q (bfloat[T, H_q, head_dim]), buf1: k_cache (bfloat[kv_max, head_dim]),
// buf2: v_cache (bfloat[kv_max, head_dim]), buf3: topk_idxs (int[T, topk]), buf4: out (bfloat[T, H_q, head_dim])
// u0=T, u1=start_pos, u2=H_q, u3=head_dim, u4=topk, u5=scale_bits
// grid = (H_q, T, 1), tg = (128, 1, 1)
kernel void nc_dsa_mqa_attn(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint H_q = p.u[2];
    uint head_dim = p.u[3];
    uint topk = p.u[4];
    float scale = as_type<float>(p.u[5]);

    uint h = tgp.x;
    uint t = tgp.y;
    if (h >= H_q || t >= T) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint kv_len = start_pos + t + 1u;
    bool sparse = (kv_len > topk);
    uint n_keys = sparse ? topk : kv_len;

    const device bfloat *qr = q + (ulong(t) * H_q + h) * head_dim;
    const device int *trow = sparse ? (topk_idxs + ulong(t) * topk) : nullptr;
    uint chunks = (head_dim + 31u) >> 5u;

    float q_reg[8];
    float o_reg[8];
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        q_reg[c] = (d < head_dim) ? float(qr[d]) : 0.0f;
        o_reg[c] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint i = sg; i < n_keys; i += 4u) {
        int pos = sparse ? trow[i] : int(i);
        if (pos < 0 || uint(pos) >= kv_len) continue;
        const device bfloat *kr = k_cache + ulong(pos) * head_dim;
        const device bfloat *vr = v_cache + ulong(pos) * head_dim;

        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float kv = (d < head_dim) ? float(kr[d]) : 0.0f;
            dot = fma(q_reg[c], kv, dot);
        }
        dot = simd_sum(dot) * scale;

        float new_m = max(m_val, dot);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float p_val = exp(dot - new_m);
        l_val = fma(alpha, l_val, p_val);
        m_val = new_m;

        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float vv = (d < head_dim) ? float(vr[d]) : 0.0f;
            o_reg[c] = fma(alpha, o_reg[c], p_val * vv);
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4][256];
    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < head_dim) tg_o[sg][d] = o_reg[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - m_all) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - m_all) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - m_all) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - m_all) : 0.0f;
        float l_all = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        device bfloat *dst = out + (ulong(t) * H_q + h) * head_dim;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < head_dim) {
                float acc = tg_o[0][d] * w0 + tg_o[1][d] * w1 + tg_o[2][d] * w2 + tg_o[3][d] * w3;
                dst[d] = bfloat(acc * inv_l);
            }
        }
    }
}

// ---- 12b. Split-K Head-Shared MQA Attention (8 warps share K/V uint4 loads across <=16 Q heads) ----
// buf0: q (bfloat[T, H_q, head_dim]), buf1: k_cache, buf2: v_cache, buf3: topk_idxs (int[T, topk]),
// buf4: out (bfloat[T, H_q, head_dim]) when n_splits == 1,
// buf5: part_m (float[T, n_splits, H_q]), buf6: part_l (float[T, n_splits, H_q]), buf7: part_o (float[T, n_splits, H_q, head_dim])
// u0=T, u1=start_pos, u2=H_q, u3=head_dim, u4=topk, u5=scale_bits, u6=n_splits
// grid = (n_splits, T, 1), tg = (256, 1, 1)
kernel void nc_dsa_mqa_attn_split(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device float *part_m [[buffer(5)]],
    device float *part_l [[buffer(6)]],
    device float *part_o [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint H_q = p.u[2];
    uint head_dim = p.u[3];
    uint topk = p.u[4];
    float scale = as_type<float>(p.u[5]);
    uint n_splits = p.u[6];

    uint split = tgp.x;
    uint t = tgp.y;
    if (split >= n_splits || t >= T) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint kv_len = start_pos + t + 1u;
    bool sparse = (kv_len > topk);
    uint n_keys = sparse ? topk : kv_len;

    uint keys_per = (n_keys + n_splits - 1u) / n_splits;
    uint k_beg = min(n_keys, split * keys_per);
    uint k_end = min(n_keys, k_beg + keys_per);
    const device int *trow = sparse ? (topk_idxs + ulong(t) * topk) : nullptr;

    uint vecs = head_dim >> 3u;
    uint h0 = sg;
    uint h1 = sg + 8u;

    float4 q0_lo = float4(0.0f), q0_hi = float4(0.0f);
    float4 q1_lo = float4(0.0f), q1_hi = float4(0.0f);
    float4 o0_lo = float4(0.0f), o0_hi = float4(0.0f);
    float4 o1_lo = float4(0.0f), o1_hi = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    if (h0 < H_q && lane < vecs) {
        const device uint4 *q16 = reinterpret_cast<const device uint4 *>(q + (ulong(t) * H_q + h0) * head_dim);
        uint4 qv = q16[lane];
        q0_lo = float4(as_type<bfloat4>(qv.xy));
        q0_hi = float4(as_type<bfloat4>(qv.zw));
    }
    if (h1 < H_q && lane < vecs) {
        const device uint4 *q16 = reinterpret_cast<const device uint4 *>(q + (ulong(t) * H_q + h1) * head_dim);
        uint4 qv = q16[lane];
        q1_lo = float4(as_type<bfloat4>(qv.xy));
        q1_hi = float4(as_type<bfloat4>(qv.zw));
    }

    threadgroup uint4 s_k[8][32];
    threadgroup uint4 s_v[8][32];
    threadgroup uchar s_valid[8];

    for (uint base = k_beg; base < k_end; base += 8u) {
        uint ki = base + sg;
        int pos = (ki < k_end) ? (sparse ? trow[ki] : int(ki)) : -1;
        bool ok = (ki < k_end && pos >= 0 && uint(pos) < kv_len);
        if (lane == 0u) s_valid[sg] = ok ? 1u : 0u;
        if (ok && lane < vecs) {
            const device uint4 *k16 = reinterpret_cast<const device uint4 *>(k_cache + ulong(pos) * head_dim);
            const device uint4 *v16 = reinterpret_cast<const device uint4 *>(v_cache + ulong(pos) * head_dim);
            s_k[sg][lane] = k16[lane];
            s_v[sg][lane] = v16[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < 8u; ++b) {
            if (s_valid[b] == 0u) continue;
            uint4 kv = (lane < vecs) ? s_k[b][lane] : uint4(0u);
            uint4 vv = (lane < vecs) ? s_v[b][lane] : uint4(0u);
            float4 klo = float4(as_type<bfloat4>(kv.xy));
            float4 khi = float4(as_type<bfloat4>(kv.zw));
            float4 vlo = float4(as_type<bfloat4>(vv.xy));
            float4 vhi = float4(as_type<bfloat4>(vv.zw));

            if (h0 < H_q) {
                float d0 = simd_sum(dot(q0_lo, klo) + dot(q0_hi, khi)) * scale;
                float nm0 = max(m0, d0);
                float al0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - nm0);
                float p0 = exp(d0 - nm0);
                l0 = fma(al0, l0, p0);
                m0 = nm0;
                o0_lo = fma(al0, o0_lo, p0 * vlo);
                o0_hi = fma(al0, o0_hi, p0 * vhi);
            }
            if (h1 < H_q) {
                float d1 = simd_sum(dot(q1_lo, klo) + dot(q1_hi, khi)) * scale;
                float nm1 = max(m1, d1);
                float al1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - nm1);
                float p1 = exp(d1 - nm1);
                l1 = fma(al1, l1, p1);
                m1 = nm1;
                o1_lo = fma(al1, o1_lo, p1 * vlo);
                o1_hi = fma(al1, o1_hi, p1 * vhi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        if (h0 < H_q && lane < vecs) {
            float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            bfloat4 rlo = bfloat4(o0_lo * inv_l);
            bfloat4 rhi = bfloat4(o0_hi * inv_l);
            reinterpret_cast<device uint4 *>(out + (ulong(t) * H_q + h0) * head_dim)[lane] =
                uint4(as_type<uint2>(rlo), as_type<uint2>(rhi));
        }
        if (h1 < H_q && lane < vecs) {
            float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            bfloat4 rlo = bfloat4(o1_lo * inv_l);
            bfloat4 rhi = bfloat4(o1_hi * inv_l);
            reinterpret_cast<device uint4 *>(out + (ulong(t) * H_q + h1) * head_dim)[lane] =
                uint4(as_type<uint2>(rlo), as_type<uint2>(rhi));
        }
    } else {
        if (h0 < H_q) {
            ulong slot0 = (ulong(t) * n_splits + split) * H_q + h0;
            if (lane == 0u) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            if (lane < vecs) {
                ulong obase = slot0 * head_dim + ulong(lane) * 8u;
                *reinterpret_cast<device float4 *>(part_o + obase) = o0_lo;
                *reinterpret_cast<device float4 *>(part_o + obase + 4u) = o0_hi;
            }
        }
        if (h1 < H_q) {
            ulong slot1 = (ulong(t) * n_splits + split) * H_q + h1;
            if (lane == 0u) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            if (lane < vecs) {
                ulong obase = slot1 * head_dim + ulong(lane) * 8u;
                *reinterpret_cast<device float4 *>(part_o + obase) = o1_lo;
                *reinterpret_cast<device float4 *>(part_o + obase + 4u) = o1_hi;
            }
        }
    }
}

// buf0: part_m (float[T, n_splits, H_q]), buf1: part_l, buf2: part_o, buf3: out (bfloat[T, H_q, head_dim])
// u0=T, u1=H_q, u2=head_dim, u3=n_splits
// grid = (H_q, T, 1), tg = (32, 1, 1)
kernel void nc_dsa_mqa_attn_merge(
    const device float *part_m [[buffer(0)]],
    const device float *part_l [[buffer(1)]],
    const device float *part_o [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H_q = p.u[1];
    uint head_dim = p.u[2];
    uint n_splits = p.u[3];
    uint h = tgp.x;
    uint t = tgp.y;
    if (h >= H_q || t >= T) return;

    float lm = (lane < n_splits) ? part_m[(ulong(t) * n_splits + lane) * H_q + h] : -INFINITY;
    float ll = (lane < n_splits) ? part_l[(ulong(t) * n_splits + lane) * H_q + h] : 0.0f;
    float m_all = simd_max(lm);
    float w = (ll > 0.0f && m_all > -INFINITY) ? exp(lm - m_all) : 0.0f;
    float l_all = simd_sum(ll * w);
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    uint vecs = head_dim >> 3u;
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        float ws = simd_broadcast(w, s);
        if (ws > 0.0f && lane < vecs) {
            ulong obase = ((ulong(t) * n_splits + s) * H_q + h) * head_dim + ulong(lane) * 8u;
            acc_lo = fma(ws, *reinterpret_cast<const device float4 *>(part_o + obase), acc_lo);
            acc_hi = fma(ws, *reinterpret_cast<const device float4 *>(part_o + obase + 4u), acc_hi);
        }
    }
    if (lane < vecs) {
        bfloat4 rlo = bfloat4(acc_lo * inv_l);
        bfloat4 rhi = bfloat4(acc_hi * inv_l);
        reinterpret_cast<device uint4 *>(out + (ulong(t) * H_q + h) * head_dim)[lane] =
            uint4(as_type<uint2>(rlo), as_type<uint2>(rhi));
    }
}

// ---- 13. MoE Router Top-K (Normalized Sigmoid + Score/Logit Bias) ----
// buf0: logits (float[T, E]), buf1: bias (float[E]), buf2: topk_ids (int[T, topk]), buf3: topk_weights (float[T, topk])
// u0=T, u1=E, u2=topk, u3=routed_scale_bits, u4=bias_on_logits
// grid = (T, 1, 1), tg = (32, 1, 1)
kernel void nc_moe_router_topk(
    const device float *logits [[buffer(0)]],
    const device ushort *bias_u16 [[buffer(1)]],
    device int *topk_ids [[buffer(2)]],
    device float *topk_weights [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint E = p.u[1];
    uint topk = p.u[2];
    float routed_scale = as_type<float>(p.u[3]);
    bool bias_on_logits = (p.u[4] != 0u);
    if (t >= T) return;

    const device float *lrow = logits + ulong(t) * E;
    threadgroup float s_prob[1024];
    threadgroup float s_key[1024];
    threadgroup uchar s_used[1024];
    for (uint e = lane; e < E; e += 32u) {
        float lg = lrow[e];
        float pr = 1.0f / (1.0f + exp(-lg));
        float bv = as_type<float>(uint(bias_u16[2u * e]) | (uint(bias_u16[2u * e + 1u]) << 16u));
        s_prob[e] = pr;
        s_key[e] = (bias_on_logits ? lg : pr) + bv;
        s_used[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    float picked_w[16];
    int picked_id[16];
    for (uint k = 0u; k < topk; ++k) {
        float best_k = -INFINITY;
        uint best_e = E;
        for (uint e = lane; e < E; e += 32u) {
            if (s_used[e] != 0u) continue;
            float kv = s_key[e];
            if (isnan(kv)) continue;
            if (best_e == E || kv > best_k || (kv == best_k && e < best_e)) {
                best_k = kv;
                best_e = e;
            }
        }
        float g_max = simd_max(best_k);
        uint cand_e = (best_e < E && best_k == g_max) ? best_e : E;
        uint win_e = simd_min(cand_e);
        if (lane == 0u) {
            bool valid = (win_e < E);
            if (!valid) {
                for (uint fe = 0u; fe < E; ++fe) {
                    if (s_used[fe] == 0u) { win_e = fe; break; }
                }
                if (win_e >= E) win_e = k % E;
            }
            picked_id[k] = int(win_e);
            float pw = valid ? s_prob[win_e] : 0.0f;
            if (!isfinite(pw)) pw = 0.0f;
            picked_w[k] = pw;
            w_sum += pw;
            s_used[win_e] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float norm = routed_scale / (w_sum + 1e-20f);
        device int *id_out = topk_ids + ulong(t) * topk;
        device float *w_out = topk_weights + ulong(t) * topk;
        for (uint k = 0u; k < topk; ++k) {
            id_out[k] = picked_id[k];
            w_out[k] = picked_w[k] * norm;
        }
    }
}

// ---- 13b. Fused MoE Router Top-K + Active Expert Grouping (E <= 512, topk <= 16, T=4..16) ----
// buf0: logits (float[T, E]), buf1: bias_u16 (float[E]), buf2: topk_ids (int[T, topk]),
// buf3: topk_weights (float[T, topk]), buf4: active_eids (int[E + 1]),
// buf5: group_off (uint[E + 1]), buf6: pair_tok (uint[T*topk]), buf7: pair_k (uint[T*topk])
// u0=T, u1=E, u2=topk, u3=routed_scale_bits, u4=bias_on_logits. grid=(1, 1, 1), tg=(256, 1, 1)
kernel void nc_moe_router_topk_group(
    const device float *logits [[buffer(0)]],
    const device ushort *bias_u16 [[buffer(1)]],
    device int *topk_ids [[buffer(2)]],
    device float *topk_weights [[buffer(3)]],
    device int *active_eids [[buffer(4)]],
    device uint *group_off [[buffer(5)]],
    device uint *pair_tok [[buffer(6)]],
    device uint *pair_k [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint E = p.u[1];
    uint topk = p.u[2];
    float rs = as_type<float>(p.u[3]);
    bool bol = (p.u[4] != 0u);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup float s_bias[512];
    threadgroup atomic_uint tg_c[512];
    threadgroup uint sg_act[8];
    threadgroup uint sg_off[8];

    for (uint e = tid; e < E; e += 256u) {
        s_bias[e] = as_type<float>(uint(bias_u16[2u * e]) | (uint(bias_u16[2u * e + 1u]) << 16u));
        atomic_store_explicit(&tg_c[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < T; t += 8u) {
        const device float *lr = logits + ulong(t) * E;
        float probs[16], keys[16];
        bool used[16];
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane + j * 32u;
            if (e < E) {
                float lg = lr[e];
                float pr = 1.0f / (1.0f + exp(-lg));
                probs[j] = pr;
                keys[j] = (bol ? lg : pr) + s_bias[e];
                used[j] = false;
            } else {
                probs[j] = 0.0f;
                keys[j] = -INFINITY;
                used[j] = true;
            }
        }
        float w_sum = 0.0f;
        float pw[16];
        int pid[16];
        for (uint k = 0u; k < topk; ++k) {
            float bk = -INFINITY;
            uint be = E;
            for (uint j = 0u; j < 16u; ++j) {
                if (used[j]) continue;
                float kv = keys[j];
                if (isnan(kv)) continue;
                uint e = lane + j * 32u;
                if (be == E || kv > bk || (kv == bk && e < be)) {
                    bk = kv;
                    be = e;
                }
            }
            float gm = simd_max(bk);
            uint win = simd_min((be < E && bk == gm) ? be : E);
            uint valid_u = (win < E) ? 1u : 0u;
            if (lane == 0u && valid_u == 0u) {
                uint fb = k % E;
                for (uint fe = 0u; fe < E; ++fe) {
                    bool seen = false;
                    for (uint pk = 0u; pk < k; ++pk) {
                        if (pid[pk] == int(fe)) { seen = true; break; }
                    }
                    if (!seen) { fb = fe; break; }
                }
                win = fb;
            }
            win = simd_broadcast(win, 0u);
            bool valid = (simd_broadcast(valid_u, 0u) != 0u);
            uint wj = win >> 5u;
            uint wl = win & 31u;
            float wprob = 0.0f;
            if (lane == wl) {
                wprob = valid ? probs[wj] : 0.0f;
                if (!isfinite(wprob)) wprob = 0.0f;
                used[wj] = true;
            }
            wprob = simd_broadcast(wprob, wl);
            if (lane == 0u) {
                pid[k] = int(win);
                pw[k] = wprob;
                w_sum += wprob;
                atomic_fetch_add_explicit(&tg_c[win], 1u, memory_order_relaxed);
            }
        }
        if (lane == 0u) {
            float norm = rs / (w_sum + 1e-20f);
            for (uint k = 0u; k < topk; ++k) {
                topk_ids[ulong(t) * topk + k] = pid[k];
                topk_weights[ulong(t) * topk + k] = pw[k] * norm;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint g_act = 0u, g_off = 0u;
    for (uint base = 0u; base < E; base += 256u) {
        uint e = base + tid;
        uint c = (e < E) ? atomic_load_explicit(&tg_c[e], memory_order_relaxed) : 0u;
        uint ia = (c > 0u) ? 1u : 0u;
        uint ap = simd_prefix_exclusive_sum(ia);
        uint at = simd_sum(ia);
        uint cp = simd_prefix_exclusive_sum(c);
        uint ct = simd_sum(c);
        if (lane == 0u) {
            sg_act[sg] = at;
            sg_off[sg] = ct;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ab = 0u, at2 = 0u, cb = 0u, ct2 = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            if (j < sg) { ab += sg_act[j]; cb += sg_off[j]; }
            at2 += sg_act[j];
            ct2 += sg_off[j];
        }
        if (ia != 0u) {
            uint ai = g_act + ab + ap;
            uint go = g_off + cb + cp;
            active_eids[ai] = int(e);
            group_off[ai] = go;
            atomic_store_explicit(&tg_c[e], go, memory_order_relaxed);
        }
        g_act += at2;
        g_off += ct2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        group_off[g_act] = g_off;
        active_eids[E] = int(g_act);
        uint total = T * topk;
        for (uint idx = 0u; idx < total; ++idx) {
            int eid = topk_ids[idx];
            if (eid >= 0 && uint(eid) < E) {
                uint pos = atomic_fetch_add_explicit(&tg_c[eid], 1u, memory_order_relaxed);
                pair_tok[pos] = idx / topk;
                pair_k[pos] = idx % topk;
            }
        }
    }
}

// ---- 14a. Routed MXFP4 Expert W1 + Clamped ReLU2 (4 rows/simdgroup, 32 rows/TG sharing sx) ----
inline uint load_mxfp4_u32_warp(
    const device uchar *w_row,
    uint base_word,
    uint lane,
    uint n_words)
{
    uint wi = base_word + lane;
    if ((((ulong)w_row) & 3ul) == 0ul) {
        return (wi < n_words) ? reinterpret_cast<const device uint *>(w_row)[wi] : 0u;
    }
    const device uint *w32 = reinterpret_cast<const device uint *>(w_row + 2u);
    uint cur = (wi + 1u < n_words)
        ? w32[wi]
        : ((wi + 1u == n_words)
            ? uint(reinterpret_cast<const device ushort *>(w_row + (n_words << 2u) - 2u)[0])
            : 0u);
    uint prev = simd_shuffle_up(cur, 1);
    if (lane == 0u) {
        prev = (base_word == 0u)
            ? (uint(reinterpret_cast<const device ushort *>(w_row)[0]) << 16u)
            : w32[base_word - 1u];
    }
    return (wi < n_words) ? ((prev >> 16u) | (cur << 16u)) : 0u;
}

inline float unpack_u32_dot8(uint word, float4 xlo, float4 xhi)
{
    float4 wlo = float4(
        E2M1_TABLE[word & 0xFu],
        E2M1_TABLE[(word >> 4u) & 0xFu],
        E2M1_TABLE[(word >> 8u) & 0xFu],
        E2M1_TABLE[(word >> 12u) & 0xFu]);
    float4 whi = float4(
        E2M1_TABLE[(word >> 16u) & 0xFu],
        E2M1_TABLE[(word >> 20u) & 0xFu],
        E2M1_TABLE[(word >> 24u) & 0xFu],
        E2M1_TABLE[word >> 28u]);
    return dot(wlo, xlo) + dot(whi, xhi);
}

inline float unpack_u32_bf8(uint word, uint4 xv) {
    float4 wlo = float4(
        E2M1_TABLE[word & 0xFu],
        E2M1_TABLE[(word >> 4u) & 0xFu],
        E2M1_TABLE[(word >> 8u) & 0xFu],
        E2M1_TABLE[(word >> 12u) & 0xFu]);
    float4 whi = float4(
        E2M1_TABLE[(word >> 16u) & 0xFu],
        E2M1_TABLE[(word >> 20u) & 0xFu],
        E2M1_TABLE[(word >> 24u) & 0xFu],
        E2M1_TABLE[word >> 28u]);
    return dot(wlo, float4(as_type<bfloat4>(xv.xy))) + dot(whi, float4(as_type<bfloat4>(xv.zw)));
}

inline float unpack_u32_f4(uint word, float4 xlo, float4 xhi) {
    float4 wlo = float4(
        E2M1_TABLE[word & 0xFu],
        E2M1_TABLE[(word >> 4u) & 0xFu],
        E2M1_TABLE[(word >> 8u) & 0xFu],
        E2M1_TABLE[(word >> 12u) & 0xFu]);
    float4 whi = float4(
        E2M1_TABLE[(word >> 16u) & 0xFu],
        E2M1_TABLE[(word >> 20u) & 0xFu],
        E2M1_TABLE[(word >> 24u) & 0xFu],
        E2M1_TABLE[word >> 28u]);
    return dot(wlo, xlo) + dot(whi, xhi);
}

inline uint4 combine_u4_bytes(uint4 a, uint4 b, uint lead_bytes) {
    uint wshift = lead_bytes >> 2u;
    uint bshift = (lead_bytes & 2u) << 3u;
    uint s0, s1, s2, s3, s4;
    if (wshift == 0u)      { s0 = a.x; s1 = a.y; s2 = a.z; s3 = a.w; s4 = b.x; }
    else if (wshift == 1u) { s0 = a.y; s1 = a.z; s2 = a.w; s3 = b.x; s4 = b.y; }
    else if (wshift == 2u) { s0 = a.z; s1 = a.w; s2 = b.x; s3 = b.y; s4 = b.z; }
    else                   { s0 = a.w; s1 = b.x; s2 = b.y; s3 = b.z; s4 = b.w; }
    if (bshift == 0u) return uint4(s0, s1, s2, s3);
    return uint4(
        (s0 >> 16u) | (s1 << 16u),
        (s1 >> 16u) | (s2 << 16u),
        (s2 >> 16u) | (s3 << 16u),
        (s3 >> 16u) | (s4 << 16u));
}

inline uint4 load_mxfp4_blk16_warp(
    const device uchar *w_row,
    uint blk0,
    uint lane,
    uint n_blocks)
{
    uint blk = blk0 + lane;
    uint lead = uint(((ulong)w_row) & 15ul);
    if (lead == 0u) {
        return (blk < n_blocks) ? reinterpret_cast<const device uint4 *>(w_row)[blk] : uint4(0u);
    }
    const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row - lead);
    uint4 cur = (blk < n_blocks) ? w16[blk] : uint4(0u);
    uint4 nxt = simd_shuffle_down(cur, 1);
    if (lane == 31u || blk + 1u == n_blocks) {
        if (blk + 1u < n_blocks) {
            nxt = w16[blk + 1u];
        } else if (blk < n_blocks) {
            const device ushort *tp = reinterpret_cast<const device ushort *>(w_row + ulong(n_blocks) * 16ul - lead);
            uint nh = lead >> 1u;
            ushort hs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint i = 0u; i < nh; ++i) hs[i] = tp[i];
            nxt = uint4(
                uint(hs[0]) | (uint(hs[1]) << 16u),
                uint(hs[2]) | (uint(hs[3]) << 16u),
                uint(hs[4]) | (uint(hs[5]) << 16u),
                uint(hs[6]) | (uint(hs[7]) << 16u));
        }
    }
    return (blk < n_blocks) ? combine_u4_bytes(cur, nxt, lead) : uint4(0u);
}

// buf0..buf3: shard0..shard3, buf4: latent_x (bfloat[T, K]),
// buf5: topk_ids (int[T, topk]), buf6: expert_table (NCExpertEntry[E]), buf7: out (bfloat[T*topk, N])
// u0=T, u1=topk, u2=N(inter), u3=K(latent_dim), u4=clamp_bits
// grid = ((N + 7)/8, topk, T), tg = (128, 1, 1) -> 0 SMEM, 0 barriers, 16B/lane L1 X!
kernel void nc_mxfp4_moe_w1_relu2(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *topk_ids [[buffer(1)]],
    const device NCExpertEntry *table [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = (tgp.x * 4u + sg) * 2u;
    uint k_slot = tgp.y;
    uint t = tgp.z;
    if (t >= T || k_slot >= topk || row0 >= N) return;

    int eid = topk_ids[ulong(t) * topk + k_slot];
    if (eid < 0) return;

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    uint r_lim = min(2u, N - row0);
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    const device bfloat *xp = latent_x + ulong(t) * K;
    bool fast_blk16 = ((K & 31u) == 0u) && ((((ulong)xp) & 15ul) == 0ul) && ((((ulong)exp_base) & 15ul) == 0ul);

    if (fast_blk16) {
        const device uint4 *x16 = reinterpret_cast<const device uint4 *>(xp);
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = exp_base + ulong(row) * K2;
            const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint b0 = 0u; b0 < n_blocks; b0 += 32u) {
                uint blk = b0 + lane;
                uint4 bw = load_mxfp4_blk16_warp(w_row, b0, lane, n_blocks);
                if (blk < n_blocks) {
                    uint x0 = blk * 4u;
                    float bs = unpack_u32_bf8(bw.x, x16[x0]) +
                               unpack_u32_bf8(bw.y, x16[x0 + 1u]) +
                               unpack_u32_bf8(bw.z, x16[x0 + 2u]) +
                               unpack_u32_bf8(bw.w, x16[x0 + 3u]);
                    acc = fma(e8m0_to_f32(sc_row[blk]), bs, acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    } else {
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = exp_base + ulong(row) * K2;
            const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                const device bfloat *xb = xp + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                }
                acc = fma(sc, bsum, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    }
}

// ---- 14a-fast. Shared-X 4-row/warp MXFP4 W1 + Clamped ReLU2 for K <= 1024 (e.g. lat=768, 64) ----
// grid = ((N + 15)/16, topk, T), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w1_relu2_r4(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *topk_ids [[buffer(1)]],
    const device NCExpertEntry *table [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = (tgp.x * 4u + sg) * 4u;
    uint k_slot = tgp.y;
    uint t = tgp.z;
    if (t >= T || k_slot >= topk || row0 >= N) return;

    int eid = topk_ids[ulong(t) * topk + k_slot];
    if (eid < 0) return;

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    uint r_lim = min(4u, N - row0);
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    const device bfloat *xp = latent_x + ulong(t) * K;
    bool fast_blk16 = (n_blocks <= 32u) && ((K & 31u) == 0u) &&
                      ((((ulong)xp) & 15ul) == 0ul) && ((((ulong)exp_base) & 15ul) == 0ul);

    if (fast_blk16) {
        const device uint4 *x16 = reinterpret_cast<const device uint4 *>(xp);
        bool valid_b = (lane < n_blocks);
        uint4 xv0 = valid_b ? x16[lane * 4u]      : uint4(0u);
        uint4 xv1 = valid_b ? x16[lane * 4u + 1u] : uint4(0u);
        uint4 xv2 = valid_b ? x16[lane * 4u + 2u] : uint4(0u);
        uint4 xv3 = valid_b ? x16[lane * 4u + 3u] : uint4(0u);
        float4 x0lo = float4(as_type<bfloat4>(xv0.xy)), x0hi = float4(as_type<bfloat4>(xv0.zw));
        float4 x1lo = float4(as_type<bfloat4>(xv1.xy)), x1hi = float4(as_type<bfloat4>(xv1.zw));
        float4 x2lo = float4(as_type<bfloat4>(xv2.xy)), x2hi = float4(as_type<bfloat4>(xv2.zw));
        float4 x3lo = float4(as_type<bfloat4>(xv3.xy)), x3hi = float4(as_type<bfloat4>(xv3.zw));

        uint lead = uint(((ulong)exp_base) & 15ul);
        const device uchar *wr[4];
        const device uchar *sr[4];
        for (uint dr = 0u; dr < 4u; ++dr) {
            uint row = (dr < r_lim) ? (row0 + dr) : row0;
            wr[dr] = exp_base + ulong(row) * K2;
            sr[dr] = sc_base + ulong(row) * n_blocks;
        }
        uint4 bw[4];
        uchar sc[4];
        if (lead == 0u) {
            for (uint dr = 0u; dr < 4u; ++dr) {
                bw[dr] = (valid_b && dr < r_lim) ? reinterpret_cast<const device uint4 *>(wr[dr])[lane] : uint4(0u);
                sc[dr] = (valid_b && dr < r_lim) ? sr[dr][lane] : 0u;
            }
        } else {
            uint4 cs[4];
            for (uint dr = 0u; dr < 4u; ++dr) {
                cs[dr] = (valid_b && dr < r_lim) ? reinterpret_cast<const device uint4 *>(wr[dr] - lead)[lane] : uint4(0u);
                sc[dr] = (valid_b && dr < r_lim) ? sr[dr][lane] : 0u;
            }
            uint nh = lead >> 1u;
            for (uint dr = 0u; dr < 4u; ++dr) {
                uint4 cur = cs[dr];
                uint4 nxt = simd_shuffle_down(cur, 1);
                if (dr < r_lim && (lane == 31u || lane + 1u == n_blocks)) {
                    if (lane + 1u < n_blocks) {
                        nxt = reinterpret_cast<const device uint4 *>(wr[dr] - lead)[lane + 1u];
                    } else if (lane < n_blocks) {
                        const device ushort *tp = reinterpret_cast<const device ushort *>(wr[dr] + ulong(n_blocks) * 16ul - lead);
                        ushort hs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        for (uint i = 0u; i < nh; ++i) hs[i] = tp[i];
                        nxt = uint4(
                            uint(hs[0]) | (uint(hs[1]) << 16u),
                            uint(hs[2]) | (uint(hs[3]) << 16u),
                            uint(hs[4]) | (uint(hs[5]) << 16u),
                            uint(hs[6]) | (uint(hs[7]) << 16u));
                    }
                }
                bw[dr] = (valid_b && dr < r_lim) ? combine_u4_bytes(cur, nxt, lead) : uint4(0u);
            }
        }
        for (uint dr = 0u; dr < r_lim; ++dr) {
            float acc = 0.0f;
            if (valid_b) {
                float bs = unpack_u32_f4(bw[dr].x, x0lo, x0hi) +
                           unpack_u32_f4(bw[dr].y, x1lo, x1hi) +
                           unpack_u32_f4(bw[dr].z, x2lo, x2hi) +
                           unpack_u32_f4(bw[dr].w, x3lo, x3hi);
                acc = e8m0_to_f32(sc[dr]) * bs;
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row0 + dr] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    } else {
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = exp_base + ulong(row) * K2;
            const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                const device bfloat *xb = xp + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                }
                acc = fma(sc, bsum, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    }
}

// ---- 14b. Routed MXFP4 Expert W2 Split Across Top-K (T <= 8 Path, 2-row shared-X, 0 SMEM, 16B/lane) ----
// buf0..buf3: shard0..shard3, buf4: mid_x (bfloat[T*topk, K]),
// buf5: topk_ids (int[T, topk]), buf6: expert_table (NCExpertEntry[E]), buf7: w2_part (float[T*topk, N])
// u0=T, u1=topk, u2=N(latent_dim), u3=K(inter)
// grid = ((N + 7)/8, topk, T), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w2_split(
    const device bfloat *mid_x [[buffer(0)]],
    const device int *topk_ids [[buffer(1)]],
    const device NCExpertEntry *table [[buffer(2)]],
    device float *w2_part [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = (tgp.x * 4u + sg) * 2u;
    uint k_slot = tgp.y;
    uint t = tgp.z;
    if (t >= T || k_slot >= topk || row0 >= N) return;

    ulong slot_idx = ulong(t) * topk + k_slot;
    uint r_lim = min(2u, N - row0);
    int eid = topk_ids[slot_idx];
    if (eid < 0) {
        if (lane == 0u) {
            for (uint dr = 0u; dr < r_lim; ++dr) w2_part[slot_idx * N + row0 + dr] = 0.0f;
        }
        return;
    }

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w2_scale_ptr);
    const device bfloat *xk = mid_x + slot_idx * K;
    bool fast_blk16 = ((K & 31u) == 0u) && ((((ulong)xk) & 15ul) == 0ul) && ((((ulong)exp_base) & 15ul) == 0ul);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (fast_blk16) {
        const device uint4 *x16 = reinterpret_cast<const device uint4 *>(xk);
        const device uchar *wr0 = exp_base + ulong(row0) * K2;
        const device uchar *sr0 = sc_base + ulong(row0) * n_blocks;
        bool has_r1 = (r_lim > 1u);
        const device uchar *wr1 = has_r1 ? (exp_base + ulong(row0 + 1u) * K2) : wr0;
        const device uchar *sr1 = has_r1 ? (sc_base + ulong(row0 + 1u) * n_blocks) : sr0;
        uint lead = uint(((ulong)exp_base) & 15ul);
        uint nh = lead >> 1u;
        for (uint b0 = 0u; b0 < n_blocks; b0 += 32u) {
            uint blk = b0 + lane;
            bool valid_b = (blk < n_blocks);
            uint4 xv0 = valid_b ? x16[blk * 4u]      : uint4(0u);
            uint4 xv1 = valid_b ? x16[blk * 4u + 1u] : uint4(0u);
            uint4 xv2 = valid_b ? x16[blk * 4u + 2u] : uint4(0u);
            uint4 xv3 = valid_b ? x16[blk * 4u + 3u] : uint4(0u);
            float4 x0lo = float4(as_type<bfloat4>(xv0.xy)), x0hi = float4(as_type<bfloat4>(xv0.zw));
            float4 x1lo = float4(as_type<bfloat4>(xv1.xy)), x1hi = float4(as_type<bfloat4>(xv1.zw));
            float4 x2lo = float4(as_type<bfloat4>(xv2.xy)), x2hi = float4(as_type<bfloat4>(xv2.zw));
            float4 x3lo = float4(as_type<bfloat4>(xv3.xy)), x3hi = float4(as_type<bfloat4>(xv3.zw));

            uint4 bw0, bw1;
            uchar sc0, sc1;
            if (lead == 0u) {
                bw0 = valid_b ? reinterpret_cast<const device uint4 *>(wr0)[blk] : uint4(0u);
                bw1 = (valid_b && has_r1) ? reinterpret_cast<const device uint4 *>(wr1)[blk] : uint4(0u);
                sc0 = valid_b ? sr0[blk] : 0u;
                sc1 = (valid_b && has_r1) ? sr1[blk] : 0u;
            } else {
                uint4 c0 = valid_b ? reinterpret_cast<const device uint4 *>(wr0 - lead)[blk] : uint4(0u);
                uint4 c1 = (valid_b && has_r1) ? reinterpret_cast<const device uint4 *>(wr1 - lead)[blk] : uint4(0u);
                sc0 = valid_b ? sr0[blk] : 0u;
                sc1 = (valid_b && has_r1) ? sr1[blk] : 0u;
                uint4 n0 = simd_shuffle_down(c0, 1);
                uint4 n1 = simd_shuffle_down(c1, 1);
                if (lane == 31u || blk + 1u == n_blocks) {
                    if (blk + 1u < n_blocks) {
                        n0 = reinterpret_cast<const device uint4 *>(wr0 - lead)[blk + 1u];
                        if (has_r1) n1 = reinterpret_cast<const device uint4 *>(wr1 - lead)[blk + 1u];
                    } else if (blk < n_blocks) {
                        const device ushort *tp0 = reinterpret_cast<const device ushort *>(wr0 + ulong(n_blocks) * 16ul - lead);
                        ushort h0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        for (uint i = 0u; i < nh; ++i) h0[i] = tp0[i];
                        n0 = uint4(uint(h0[0]) | (uint(h0[1]) << 16u), uint(h0[2]) | (uint(h0[3]) << 16u),
                                   uint(h0[4]) | (uint(h0[5]) << 16u), uint(h0[6]) | (uint(h0[7]) << 16u));
                        if (has_r1) {
                            const device ushort *tp1 = reinterpret_cast<const device ushort *>(wr1 + ulong(n_blocks) * 16ul - lead);
                            ushort h1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            for (uint i = 0u; i < nh; ++i) h1[i] = tp1[i];
                            n1 = uint4(uint(h1[0]) | (uint(h1[1]) << 16u), uint(h1[2]) | (uint(h1[3]) << 16u),
                                       uint(h1[4]) | (uint(h1[5]) << 16u), uint(h1[6]) | (uint(h1[7]) << 16u));
                        }
                    }
                }
                bw0 = valid_b ? combine_u4_bytes(c0, n0, lead) : uint4(0u);
                bw1 = (valid_b && has_r1) ? combine_u4_bytes(c1, n1, lead) : uint4(0u);
            }
            if (valid_b) {
                float bs0 = unpack_u32_f4(bw0.x, x0lo, x0hi) + unpack_u32_f4(bw0.y, x1lo, x1hi) +
                            unpack_u32_f4(bw0.z, x2lo, x2hi) + unpack_u32_f4(bw0.w, x3lo, x3hi);
                acc0 = fma(e8m0_to_f32(sc0), bs0, acc0);
                if (has_r1) {
                    float bs1 = unpack_u32_f4(bw1.x, x0lo, x0hi) + unpack_u32_f4(bw1.y, x1lo, x1hi) +
                                unpack_u32_f4(bw1.z, x2lo, x2hi) + unpack_u32_f4(bw1.w, x3lo, x3hi);
                    acc1 = fma(e8m0_to_f32(sc1), bs1, acc1);
                }
            }
        }
    } else {
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = exp_base + ulong(row) * K2;
            const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                const device bfloat *xb = xk + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                }
                acc = fma(sc, bsum, acc);
            }
            if (dr == 0u) acc0 = acc; else acc1 = acc;
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) w2_part[slot_idx * N + row0] = acc0;
    if (r_lim > 1u) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) w2_part[slot_idx * N + row0 + 1u] = acc1;
    }
}

// ---- 14c. Expert-Grouped Batched MXFP4 MoE for T >= 2 (MTP Verify & Prefill) ----
// Builds active expert list (with n_active stored in active_eids[E]) + grouped (tok, k_slot) pairs.
// buf0: topk_ids (int[T*topk]), buf1: counts (atomic_uint[E]), buf2: active_eids (int[E + 1]),
// buf3: group_off (uint[E + 1]), buf4: pair_tok (uint[T*topk]), buf5: pair_k (uint[T*topk])
// u0=T, u1=topk, u2=E. grid=(1, 1, 1), tg=(256, 1, 1)
kernel void nc_moe_group_tokens(
    const device int *topk_ids [[buffer(0)]],
    device atomic_uint *counts [[buffer(1)]],
    device int *active_eids [[buffer(2)]],
    device uint *group_off [[buffer(3)]],
    device uint *pair_tok [[buffer(4)]],
    device uint *pair_k [[buffer(5)]],
    device uint *inv_pos [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint E = p.u[2];
    bool write_inv = (p.u[3] != 0u);
    uint total = T * topk;

    if (E <= 1024u) {
        threadgroup atomic_uint tg_c[1024];
        threadgroup uint sg_act[8];
        threadgroup uint sg_off[8];

        for (uint e = tid; e < E; e += 256u) {
            atomic_store_explicit(&tg_c[e], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < total; idx += 256u) {
            int eid = topk_ids[idx];
            if (eid >= 0 && uint(eid) < E) {
                atomic_fetch_add_explicit(&tg_c[eid], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg = tid >> 5u;
        uint lane = tid & 31u;
        uint g_act = 0u;
        uint g_off = 0u;
        for (uint base = 0u; base < E; base += 256u) {
            uint e = base + tid;
            uint c = (e < E) ? atomic_load_explicit(&tg_c[e], memory_order_relaxed) : 0u;
            uint is_a = (c > 0u) ? 1u : 0u;

            uint a_sg_pre = simd_prefix_exclusive_sum(is_a);
            uint a_sg_tot = simd_sum(is_a);
            uint c_sg_pre = simd_prefix_exclusive_sum(c);
            uint c_sg_tot = simd_sum(c);
            if (lane == 0u) {
                sg_act[sg] = a_sg_tot;
                sg_off[sg] = c_sg_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint a_blk = 0u, a_tot = 0u;
            uint c_blk = 0u, c_tot = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                uint aj = sg_act[j];
                uint cj = sg_off[j];
                if (j < sg) { a_blk += aj; c_blk += cj; }
                a_tot += aj;
                c_tot += cj;
            }
            if (is_a != 0u) {
                uint aidx = g_act + a_blk + a_sg_pre;
                uint goff = g_off + c_blk + c_sg_pre;
                active_eids[aidx] = int(e);
                group_off[aidx] = goff;
                atomic_store_explicit(&tg_c[e], goff, memory_order_relaxed);
            }
            g_act += a_tot;
            g_off += c_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            group_off[g_act] = g_off;
            active_eids[E] = int(g_act);
        }

        for (uint idx = tid; idx < total; idx += 256u) {
            int eid = topk_ids[idx];
            if (eid >= 0 && uint(eid) < E) {
                uint pos = atomic_fetch_add_explicit(&tg_c[eid], 1u, memory_order_relaxed);
                pair_tok[pos] = idx / topk;
                pair_k[pos] = idx % topk;
                if (write_inv) inv_pos[idx] = pos;
            }
        }
        return;
    }

    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint idx = tid; idx < total; idx += 256u) {
        int eid = topk_ids[idx];
        if (eid >= 0 && uint(eid) < E) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        uint n_act = 0u;
        uint off = 0u;
        for (uint e = 0u; e < E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u) {
                active_eids[n_act] = int(e);
                group_off[n_act] = off;
                atomic_store_explicit(&counts[e], off, memory_order_relaxed);
                n_act++;
                off += c;
            }
        }
        group_off[n_act] = off;
        active_eids[E] = int(n_act);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint idx = tid; idx < total; idx += 256u) {
        int eid = topk_ids[idx];
        if (eid >= 0 && uint(eid) < E) {
            uint pos = atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
            pair_tok[pos] = idx / topk;
            pair_k[pos] = idx % topk;
            if (write_inv) inv_pos[idx] = pos;
        }
    }
}

inline void nc_mxfp4_blk16_accum4(
    uint4 bw,
    float sc,
    uint x0,
    const device uint4 *x16_0,
    const device uint4 *x16_1,
    const device uint4 *x16_2,
    const device uint4 *x16_3,
    uint b_n,
    thread float (&acc)[4])
{
    uint words[4] = {bw.x, bw.y, bw.z, bw.w};
    for (uint wi = 0u; wi < 4u; ++wi) {
        uint word = words[wi];
        float4 wlo = float4(
            E2M1_TABLE[word & 0xFu],
            E2M1_TABLE[(word >> 4u) & 0xFu],
            E2M1_TABLE[(word >> 8u) & 0xFu],
            E2M1_TABLE[(word >> 12u) & 0xFu]);
        float4 whi = float4(
            E2M1_TABLE[(word >> 16u) & 0xFu],
            E2M1_TABLE[(word >> 20u) & 0xFu],
            E2M1_TABLE[(word >> 24u) & 0xFu],
            E2M1_TABLE[word >> 28u]);
        uint4 xv0 = x16_0[x0 + wi];
        acc[0] = fma(sc, dot(wlo, float4(as_type<bfloat4>(xv0.xy))) + dot(whi, float4(as_type<bfloat4>(xv0.zw))), acc[0]);
        if (b_n > 1u) {
            uint4 xv1 = x16_1[x0 + wi];
            acc[1] = fma(sc, dot(wlo, float4(as_type<bfloat4>(xv1.xy))) + dot(whi, float4(as_type<bfloat4>(xv1.zw))), acc[1]);
        }
        if (b_n > 2u) {
            uint4 xv2 = x16_2[x0 + wi];
            acc[2] = fma(sc, dot(wlo, float4(as_type<bfloat4>(xv2.xy))) + dot(whi, float4(as_type<bfloat4>(xv2.zw))), acc[2]);
        }
        if (b_n > 3u) {
            uint4 xv3 = x16_3[x0 + wi];
            acc[3] = fma(sc, dot(wlo, float4(as_type<bfloat4>(xv3.xy))) + dot(whi, float4(as_type<bfloat4>(xv3.zw))), acc[3]);
        }
    }
}

// buf0..3: s0..s3, buf4: latent_x, buf5: active_eids (active_eids[E]=n_active), buf6: group_off,
// buf7: pair_tok, buf8: pair_k, buf9: table, buf10: out (bfloat[T*topk, N])
// u0=T, u1=topk, u2=N(inter), u3=K(latent_dim), u4=clamp_bits, u5=E
// grid = ((N + 7)/8, gy, 1), tg = (128, 1, 1) -> 0 SMEM, 0 barriers, 16B/lane L1 X!
kernel void nc_mxfp4_moe_w1_grouped(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    uint E = p.u[5];

    uint n_active = uint(active_eids[E]);
    uint ag = tgp.y;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = (tgp.x * 4u + sg) * 2u;
    if (ag >= n_active || row0 >= N) return;

    int eid = active_eids[ag];
    uint g_beg = group_off[ag];
    uint g_end = group_off[ag + 1u];
    uint r_lim = min(2u, N - row0);

    NCExpertEntry ent = table[eid];
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    bool fast_blk16 = ((K & 31u) == 0u) && ((((ulong)latent_x) & 15ul) == 0ul) && ((((ulong)exp_base) & 15ul) == 0ul);

    if (fast_blk16) {
        for (uint b0 = g_beg; b0 < g_end; b0 += 4u) {
            uint b_n = min(4u, g_end - b0);
            const device uint4 *x16_0 = reinterpret_cast<const device uint4 *>(latent_x + ulong(pair_tok[b0]) * K);
            const device uint4 *x16_1 = (b_n > 1u) ? reinterpret_cast<const device uint4 *>(latent_x + ulong(pair_tok[b0 + 1u]) * K) : x16_0;
            const device uint4 *x16_2 = (b_n > 2u) ? reinterpret_cast<const device uint4 *>(latent_x + ulong(pair_tok[b0 + 2u]) * K) : x16_0;
            const device uint4 *x16_3 = (b_n > 3u) ? reinterpret_cast<const device uint4 *>(latent_x + ulong(pair_tok[b0 + 3u]) * K) : x16_0;

            for (uint dr = 0u; dr < r_lim; ++dr) {
                uint row = row0 + dr;
                const device uchar *w_row = exp_base + ulong(row) * K2;
                const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
                float acc[4] = {0, 0, 0, 0};
                for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 32u) {
                    uint blk = blk0 + lane;
                    uint4 bw = load_mxfp4_blk16_warp(w_row, blk0, lane, n_blocks);
                    if (blk < n_blocks) {
                        nc_mxfp4_blk16_accum4(bw, e8m0_to_f32(sc_row[blk]), blk * 4u, x16_0, x16_1, x16_2, x16_3, b_n, acc);
                    }
                }
                for (uint bi = 0u; bi < b_n; ++bi) {
                    float v = simd_sum(acc[bi]);
                    if (lane == 0u) {
                        ulong out_slot = ulong(pair_tok[b0 + bi]) * topk + pair_k[b0 + bi];
                        out[out_slot * N + row] = bfloat(clamped_relu2_bf16(v, clamp_scale));
                    }
                }
            }
        }
    } else {
        for (uint b = g_beg; b < g_end; ++b) {
            const device bfloat *xp = latent_x + ulong(pair_tok[b]) * K;
            for (uint dr = 0u; dr < r_lim; ++dr) {
                uint row = row0 + dr;
                const device uchar *w_row = exp_base + ulong(row) * K2;
                const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
                float acc = 0.0f;
                for (uint blk = lane; blk < n_blocks; blk += 32u) {
                    float sc = e8m0_to_f32(sc_row[blk]);
                    const device uchar *p16 = w_row + ulong(blk) * 16u;
                    const device bfloat *xb = xp + blk * 32u;
                    float bsum = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        uchar byte_v = p16[j];
                        bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                        bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                    }
                    acc = fma(sc, bsum, acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    out[(ulong(pair_tok[b]) * topk + pair_k[b]) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
                }
            }
        }
    }
}

// buf0..3: s0..s3, buf4: mid_x, buf5: active_eids (active_eids[E]=n_active), buf6: group_off,
// buf7: pair_tok, buf8: pair_k, buf9: table, buf10: w2_part (float[T*topk, N])
// u0=T, u1=topk, u2=N(latent_dim), u3=K(inter), u4=E
// grid = ((N + 3)/4, gy, 1), tg = (128, 1, 1) -> 0 SMEM, 0 barriers, 16B/lane L1 X!
kernel void nc_mxfp4_moe_w2_grouped(
    const device bfloat *mid_x [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device float *w2_part [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    uint E = p.u[4];

    uint n_active = uint(active_eids[E]);
    uint ag = tgp.y;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tgp.x * 4u + sg;
    if (ag >= n_active || row >= N) return;

    int eid = active_eids[ag];
    uint g_beg = group_off[ag];
    uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    const device uchar *w_row = reinterpret_cast<const device uchar *>(ent.w2_ptr) + ulong(row) * K2;
    const device uchar *sc_row = reinterpret_cast<const device uchar *>(ent.w2_scale_ptr) + ulong(row) * n_blocks;
    bool fast_blk16 = ((K & 31u) == 0u) && ((((ulong)mid_x) & 15ul) == 0ul) && ((((ulong)w_row) & 15ul) == 0ul);

    if (fast_blk16) {
        for (uint b0 = g_beg; b0 < g_end; b0 += 4u) {
            uint b_n = min(4u, g_end - b0);
            const device uint4 *x16_0 = reinterpret_cast<const device uint4 *>(mid_x + (ulong(pair_tok[b0]) * topk + pair_k[b0]) * K);
            const device uint4 *x16_1 = (b_n > 1u) ? reinterpret_cast<const device uint4 *>(mid_x + (ulong(pair_tok[b0 + 1u]) * topk + pair_k[b0 + 1u]) * K) : x16_0;
            const device uint4 *x16_2 = (b_n > 2u) ? reinterpret_cast<const device uint4 *>(mid_x + (ulong(pair_tok[b0 + 2u]) * topk + pair_k[b0 + 2u]) * K) : x16_0;
            const device uint4 *x16_3 = (b_n > 3u) ? reinterpret_cast<const device uint4 *>(mid_x + (ulong(pair_tok[b0 + 3u]) * topk + pair_k[b0 + 3u]) * K) : x16_0;

            float acc[4] = {0, 0, 0, 0};
            for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 32u) {
                uint blk = blk0 + lane;
                uint4 bw = load_mxfp4_blk16_warp(w_row, blk0, lane, n_blocks);
                if (blk < n_blocks) {
                    nc_mxfp4_blk16_accum4(bw, e8m0_to_f32(sc_row[blk]), blk * 4u, x16_0, x16_1, x16_2, x16_3, b_n, acc);
                }
            }
            for (uint bi = 0u; bi < b_n; ++bi) {
                float v = simd_sum(acc[bi]);
                if (lane == 0u) {
                    ulong slot_idx = ulong(pair_tok[b0 + bi]) * topk + pair_k[b0 + bi];
                    w2_part[slot_idx * N + row] = v;
                }
            }
        }
    } else {
        for (uint b = g_beg; b < g_end; ++b) {
            ulong slot_idx = ulong(pair_tok[b]) * topk + pair_k[b];
            const device bfloat *xp = mid_x + slot_idx * K;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                const device bfloat *xb = xp + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                }
                acc = fma(sc, bsum, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                w2_part[slot_idx * N + row] = acc;
            }
        }
    }
}

inline float nc_reduce2(float v) {
    return v + simd_shuffle_xor(v, 1u);
}

inline float4 nc_e2m1_lut4(ushort u) {
    return float4(
        E2M1_TABLE[u & 0xFu],
        E2M1_TABLE[(u >> 4u) & 0xFu],
        E2M1_TABLE[(u >> 8u) & 0xFu],
        E2M1_TABLE[(u >> 12u) & 0xFu]);
}

inline float nc_dot_lut_u16(ushort u, float4 x) {
    return dot(nc_e2m1_lut4(u), x);
}

// Direct 2-lane/row MXFP4 W1 + Clamped ReLU2 (64 rows/TG, packed_ushort4, zero SMEM/shuffles).
// grid = ((N + 63)/64, topk, T), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w1_relu2_s2(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *topk_ids [[buffer(1)]],
    const device NCExpertEntry *table [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);

    uint row = tgp.x * 64u + (tid >> 1u);
    uint lane = tid & 1u;
    uint k_slot = tgp.y;
    uint t = tgp.z;
    if (t >= T || k_slot >= topk || row >= N) return;

    ulong slot = ulong(t) * topk + k_slot;
    int eid = topk_ids[slot];
    if (eid < 0) return;

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    const device bfloat *xp = latent_x + ulong(t) * K;
    const device uchar *w_row = exp_base + ulong(row) * K2;
    const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
    float acc = 0.0f;

    if (((K & 31u) == 0u) && ((((ulong)xp) & 7ul) == 0ul) && ((((ulong)exp_base) & 1ul) == 0ul)) {
        const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(xp);
        for (uint blk = lane; blk < n_blocks; blk += 2u) {
            const device uchar *wp = w_row + ulong(blk) * 16u;
            ushort4 h0 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp));
            ushort4 h1 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp + 8u));
            const device bfloat4 *xb = x4 + blk * 8u;
            float d = nc_dot_lut_u16(h0.x, float4(xb[0])) + nc_dot_lut_u16(h0.y, float4(xb[1])) +
                      nc_dot_lut_u16(h0.z, float4(xb[2])) + nc_dot_lut_u16(h0.w, float4(xb[3])) +
                      nc_dot_lut_u16(h1.x, float4(xb[4])) + nc_dot_lut_u16(h1.y, float4(xb[5])) +
                      nc_dot_lut_u16(h1.z, float4(xb[6])) + nc_dot_lut_u16(h1.w, float4(xb[7]));
            acc = fma(e8m0_to_f32(sc_row[blk]), d, acc);
        }
    } else {
        for (uint blk = lane; blk < n_blocks; blk += 2u) {
            float sc = e8m0_to_f32(sc_row[blk]);
            const device uchar *p16 = w_row + ulong(blk) * 16u;
            const device bfloat *xb = xp + blk * 32u;
            float bsum = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar byte_v = p16[j];
                bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
            }
            acc = fma(sc, bsum, acc);
        }
    }
    acc = nc_reduce2(acc);
    if (lane == 0u) out[slot * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
}

inline float nc_reduce8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    return v + simd_shuffle_xor(v, 1u);
}

// Expert-Grouped 2-Lane/Row SMEM-X MXFP4 W1 + Clamped ReLU2 (64 rows/TG, K<=768 fast path + scalar fallback)
// grid = ((N + 63)/64, gy, 1), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w1_grouped_s2(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    uint E = p.u[5];

    uint n_active = uint(active_eids[E]);
    uint ag = tgp.y;
    uint row_tg = tgp.x * 64u;
    if (ag >= n_active || row_tg >= N) return;

    int eid = active_eids[ag];
    uint g_beg = group_off[ag];
    uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;

    uint sub_id = tid >> 1u;
    uint sub_lane = tid & 1u;
    uint row = row_tg + sub_id;
    bool valid_row = (row < N);

    bool fast_ok = (n_blocks <= 24u) && ((K & 31u) == 0u) &&
                   ((((ulong)latent_x) & 7ul) == 0ul) && ((((ulong)exp_base) & 1ul) == 0ul);

    if (fast_ok) {
        const device uchar *w_row = valid_row ? (exp_base + ulong(row) * K2) : exp_base;
        const device uchar *sc_row = valid_row ? (sc_base + ulong(row) * n_blocks) : sc_base;
        uint n_x4 = n_blocks * 8u;
        threadgroup bfloat4 sX[4 * 192];

        for (uint b0 = g_beg; b0 < g_end; b0 += 4u) {
            uint b_n = min(4u, g_end - b0);
            for (uint bi = 0u; bi < b_n; ++bi) {
                const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(latent_x + ulong(pair_tok[b0 + bi]) * K);
                for (uint i = tid; i < n_x4; i += 128u) sX[bi * 192u + i] = x4[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (b_n == 1u) {
                float acc = 0.0f;
                if (valid_row) {
                    for (uint blk = sub_lane; blk < n_blocks; blk += 2u) {
                        const device uchar *wp = w_row + ulong(blk) * 16u;
                        ushort4 h0 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp));
                        ushort4 h1 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp + 8u));
                        uint xo = blk * 8u;
                        float d = nc_dot_lut_u16(h0.x, float4(sX[xo])) +
                                  nc_dot_lut_u16(h0.y, float4(sX[xo + 1u])) +
                                  nc_dot_lut_u16(h0.z, float4(sX[xo + 2u])) +
                                  nc_dot_lut_u16(h0.w, float4(sX[xo + 3u])) +
                                  nc_dot_lut_u16(h1.x, float4(sX[xo + 4u])) +
                                  nc_dot_lut_u16(h1.y, float4(sX[xo + 5u])) +
                                  nc_dot_lut_u16(h1.z, float4(sX[xo + 6u])) +
                                  nc_dot_lut_u16(h1.w, float4(sX[xo + 7u]));
                        acc = fma(e8m0_to_f32(sc_row[blk]), d, acc);
                    }
                }
                acc = nc_reduce2(acc);
                if (valid_row && sub_lane == 0u) {
                    out[(ulong(pair_tok[b0]) * topk + pair_k[b0]) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
                }
            } else {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (valid_row) {
                    for (uint blk = sub_lane; blk < n_blocks; blk += 2u) {
                        const device uchar *wp = w_row + ulong(blk) * 16u;
                        ushort4 h0 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp));
                        ushort4 h1 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp + 8u));
                        float sc = e8m0_to_f32(sc_row[blk]);
                        float4 w0 = nc_e2m1_lut4(h0.x), w1 = nc_e2m1_lut4(h0.y), w2 = nc_e2m1_lut4(h0.z), w3 = nc_e2m1_lut4(h0.w);
                        float4 w4 = nc_e2m1_lut4(h1.x), w5 = nc_e2m1_lut4(h1.y), w6 = nc_e2m1_lut4(h1.z), w7 = nc_e2m1_lut4(h1.w);
                        for (uint bi = 0u; bi < b_n; ++bi) {
                            uint xo = bi * 192u + blk * 8u;
                            float d = dot(w0, float4(sX[xo])) + dot(w1, float4(sX[xo + 1u])) +
                                      dot(w2, float4(sX[xo + 2u])) + dot(w3, float4(sX[xo + 3u])) +
                                      dot(w4, float4(sX[xo + 4u])) + dot(w5, float4(sX[xo + 5u])) +
                                      dot(w6, float4(sX[xo + 6u])) + dot(w7, float4(sX[xo + 7u]));
                            if (bi == 0u)      acc0 = fma(sc, d, acc0);
                            else if (bi == 1u) acc1 = fma(sc, d, acc1);
                            else if (bi == 2u) acc2 = fma(sc, d, acc2);
                            else               acc3 = fma(sc, d, acc3);
                        }
                    }
                }
                acc0 = nc_reduce2(acc0);
                if (b_n > 1u) acc1 = nc_reduce2(acc1);
                if (b_n > 2u) acc2 = nc_reduce2(acc2);
                if (b_n > 3u) acc3 = nc_reduce2(acc3);
                if (valid_row && sub_lane == 0u) {
                    out[(ulong(pair_tok[b0]) * topk + pair_k[b0]) * N + row] = bfloat(clamped_relu2_bf16(acc0, clamp_scale));
                    if (b_n > 1u) out[(ulong(pair_tok[b0 + 1u]) * topk + pair_k[b0 + 1u]) * N + row] = bfloat(clamped_relu2_bf16(acc1, clamp_scale));
                    if (b_n > 2u) out[(ulong(pair_tok[b0 + 2u]) * topk + pair_k[b0 + 2u]) * N + row] = bfloat(clamped_relu2_bf16(acc2, clamp_scale));
                    if (b_n > 3u) out[(ulong(pair_tok[b0 + 3u]) * topk + pair_k[b0 + 3u]) * N + row] = bfloat(clamped_relu2_bf16(acc3, clamp_scale));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = g_beg; b < g_end; ++b) {
            const device bfloat *xp = latent_x + ulong(pair_tok[b]) * K;
            ulong out_slot = ulong(pair_tok[b]) * topk + pair_k[b];
            float acc = 0.0f;
            if (valid_row) {
                const device uchar *w_row = exp_base + ulong(row) * K2;
                const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
                for (uint blk = sub_lane; blk < n_blocks; blk += 2u) {
                    float sc = e8m0_to_f32(sc_row[blk]);
                    const device uchar *p16 = w_row + ulong(blk) * 16u;
                    const device bfloat *xb = xp + blk * 32u;
                    float bsum = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        uchar byte_v = p16[j];
                        bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                        bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                    }
                    acc = fma(sc, bsum, acc);
                }
            }
            acc = nc_reduce2(acc);
            if (valid_row && sub_lane == 0u) out[out_slot * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
        }
    }
}

// Expert-Grouped 1-Row/4-Lane SMEM-X MXFP4 W1 + Clamped ReLU2 (32 rows/TG, K=768 fast path + scalar fallback)
// grid = ((N + 31)/32, gy, 1), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w1_grouped_r4(
    const device bfloat *latent_x [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    uint E = p.u[5];

    uint n_active = uint(active_eids[E]);
    uint ag = tgp.y;
    uint row_tg = tgp.x * 32u;
    if (ag >= n_active || row_tg >= N) return;

    int eid = active_eids[ag];
    uint g_beg = group_off[ag];
    uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w1_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w1_scale_ptr);
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;

    uint sub_id = tid >> 2u;
    uint sub_lane = tid & 3u;
    uint row = row_tg + sub_id;
    bool valid_row = (row < N);

    bool fast_ok = (n_blocks == 24u) && ((K & 31u) == 0u) &&
                   ((((ulong)latent_x) & 15ul) == 0ul) && ((((ulong)exp_base) & 15ul) == 0ul);

    if (fast_ok) {
        uint w_kind = nc_align_kind(exp_base);
        const device uchar *w_row = valid_row ? (exp_base + ulong(row) * K2) : exp_base;
        const device uchar *sc_row = valid_row ? (sc_base + ulong(row) * n_blocks) : sc_base;
        threadgroup uint4 sX[384];

        for (uint b0 = g_beg; b0 < g_end; b0 += 4u) {
            uint b_n = min(4u, g_end - b0);
            for (uint bi = 0u; bi < b_n; ++bi) {
                uint tok = pair_tok[b0 + bi];
                const device uint4 *x16 = reinterpret_cast<const device uint4 *>(latent_x + ulong(tok) * K);
                if (tid < 96u) sX[bi * 96u + tid] = x16[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (b_n == 1u) {
                float acc = 0.0f;
                for (uint c = 0u; c < 6u; ++c) {
                    uint blk = c * 4u + sub_lane;
                    if (valid_row) {
                        uint4 bw = nc_load_u4_kind(w_row + ulong(blk) * 16u, w_kind);
                        float sc = e8m0_to_f32(sc_row[blk]);
                        uint4 xv0 = sX[blk * 4u];
                        uint4 xv1 = sX[blk * 4u + 1u];
                        uint4 xv2 = sX[blk * 4u + 2u];
                        uint4 xv3 = sX[blk * 4u + 3u];
                        float bs = unpack_u32_f4(bw.x, float4(as_type<bfloat4>(xv0.xy)), float4(as_type<bfloat4>(xv0.zw))) +
                                   unpack_u32_f4(bw.y, float4(as_type<bfloat4>(xv1.xy)), float4(as_type<bfloat4>(xv1.zw))) +
                                   unpack_u32_f4(bw.z, float4(as_type<bfloat4>(xv2.xy)), float4(as_type<bfloat4>(xv2.zw))) +
                                   unpack_u32_f4(bw.w, float4(as_type<bfloat4>(xv3.xy)), float4(as_type<bfloat4>(xv3.zw)));
                        acc = fma(sc, bs, acc);
                    }
                }
                acc = nc_reduce4(acc);
                if (valid_row && sub_lane == 0u) {
                    ulong out_slot = ulong(pair_tok[b0]) * topk + pair_k[b0];
                    out[out_slot * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
                }
            } else {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint c = 0u; c < 6u; ++c) {
                    uint blk = c * 4u + sub_lane;
                    if (valid_row) {
                        uint4 bw = nc_load_u4_kind(w_row + ulong(blk) * 16u, w_kind);
                        float sc = e8m0_to_f32(sc_row[blk]);
                        for (uint bi = 0u; bi < b_n; ++bi) {
                            uint xo = bi * 96u + blk * 4u;
                            uint4 xv0 = sX[xo];
                            uint4 xv1 = sX[xo + 1u];
                            uint4 xv2 = sX[xo + 2u];
                            uint4 xv3 = sX[xo + 3u];
                            float bs = unpack_u32_f4(bw.x, float4(as_type<bfloat4>(xv0.xy)), float4(as_type<bfloat4>(xv0.zw))) +
                                       unpack_u32_f4(bw.y, float4(as_type<bfloat4>(xv1.xy)), float4(as_type<bfloat4>(xv1.zw))) +
                                       unpack_u32_f4(bw.z, float4(as_type<bfloat4>(xv2.xy)), float4(as_type<bfloat4>(xv2.zw))) +
                                       unpack_u32_f4(bw.w, float4(as_type<bfloat4>(xv3.xy)), float4(as_type<bfloat4>(xv3.zw)));
                            if (bi == 0u) acc0 = fma(sc, bs, acc0);
                            else if (bi == 1u) acc1 = fma(sc, bs, acc1);
                            else if (bi == 2u) acc2 = fma(sc, bs, acc2);
                            else acc3 = fma(sc, bs, acc3);
                        }
                    }
                }
                acc0 = nc_reduce4(acc0);
                acc1 = nc_reduce4(acc1);
                acc2 = (b_n > 2u) ? nc_reduce4(acc2) : 0.0f;
                acc3 = (b_n > 3u) ? nc_reduce4(acc3) : 0.0f;
                if (valid_row && sub_lane == 0u) {
                    ulong s0i = ulong(pair_tok[b0]) * topk + pair_k[b0];
                    out[s0i * N + row] = bfloat(clamped_relu2_bf16(acc0, clamp_scale));
                    ulong s1i = ulong(pair_tok[b0 + 1u]) * topk + pair_k[b0 + 1u];
                    out[s1i * N + row] = bfloat(clamped_relu2_bf16(acc1, clamp_scale));
                    if (b_n > 2u) {
                        ulong s2i = ulong(pair_tok[b0 + 2u]) * topk + pair_k[b0 + 2u];
                        out[s2i * N + row] = bfloat(clamped_relu2_bf16(acc2, clamp_scale));
                    }
                    if (b_n > 3u) {
                        ulong s3i = ulong(pair_tok[b0 + 3u]) * topk + pair_k[b0 + 3u];
                        out[s3i * N + row] = bfloat(clamped_relu2_bf16(acc3, clamp_scale));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = g_beg; b < g_end; ++b) {
            const device bfloat *xp = latent_x + ulong(pair_tok[b]) * K;
            ulong out_slot = ulong(pair_tok[b]) * topk + pair_k[b];
            float acc = 0.0f;
            if (valid_row) {
                const device uchar *w_row = exp_base + ulong(row) * K2;
                const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
                for (uint blk = sub_lane; blk < n_blocks; blk += 4u) {
                    float sc = e8m0_to_f32(sc_row[blk]);
                    const device uchar *p16 = w_row + ulong(blk) * 16u;
                    const device bfloat *xb = xp + blk * 32u;
                    float bsum = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        uchar byte_v = p16[j];
                        bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                        bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                    }
                    acc = fma(sc, bsum, acc);
                }
            }
            acc = nc_reduce4(acc);
            if (valid_row && sub_lane == 0u) {
                out[out_slot * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    }
}

// Expert-Grouped 1-Row/16-Lane MXFP4 W2 (coalesced 16-block reads, zero stack arrays)
// grid = ((N + 7)/8, gy, 1), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w2_grouped_r2(
    const device bfloat *mid_x [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device float *w2_part [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    uint E = p.u[4];

    uint n_active = uint(active_eids[E]);
    uint ag = tgp.y;
    uint sub_id = tid >> 4u;
    uint sub_lane = tid & 15u;
    uint row = tgp.x * 8u + sub_id;
    if (ag >= n_active || tgp.x * 8u >= N) return;
    bool valid_row = (row < N);

    int eid = active_eids[ag];
    uint g_beg = group_off[ag];
    uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(ent.w2_scale_ptr);
    bool fast_ok = ((K & 31u) == 0u) && ((((ulong)mid_x) & 7ul) == 0ul) && ((((ulong)exp_base) & 1ul) == 0ul);

    if (fast_ok) {
        const device uchar *w_row = valid_row ? (exp_base + ulong(row) * K2) : exp_base;
        const device uchar *sc_row = valid_row ? (sc_base + ulong(row) * n_blocks) : sc_base;

        for (uint b0 = g_beg; b0 < g_end; b0 += 4u) {
            uint b_n = min(4u, g_end - b0);
            if (b_n == 1u) {
                ulong slot_idx = ulong(pair_tok[b0]) * topk + pair_k[b0];
                const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(mid_x + slot_idx * K);
                float acc = 0.0f;
                if (valid_row) {
                    for (uint blk = sub_lane; blk < n_blocks; blk += 16u) {
                        const device uchar *wp = w_row + ulong(blk) * 16u;
                        ushort4 h0 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp));
                        ushort4 h1 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp + 8u));
                        float sc = e8m0_to_f32(sc_row[blk]);
                        const device bfloat4 *xb = x4 + blk * 8u;
                        float d = (nc_dot_lut_u16(h0.x, float4(xb[0])) + nc_dot_lut_u16(h0.y, float4(xb[1])) +
                                   nc_dot_lut_u16(h0.z, float4(xb[2])) + nc_dot_lut_u16(h0.w, float4(xb[3]))) +
                                  (nc_dot_lut_u16(h1.x, float4(xb[4])) + nc_dot_lut_u16(h1.y, float4(xb[5])) +
                                   nc_dot_lut_u16(h1.z, float4(xb[6])) + nc_dot_lut_u16(h1.w, float4(xb[7])));
                        acc = fma(sc, d, acc);
                    }
                }
                acc = nc_reduce16(acc);
                if (valid_row && sub_lane == 0u) w2_part[slot_idx * N + row] = acc;
            } else {
                ulong slots[4];
                const device bfloat4 *xp[4];
                for (uint bi = 0u; bi < 4u; ++bi) {
                    uint bi_cl = (bi < b_n) ? bi : 0u;
                    slots[bi] = ulong(pair_tok[b0 + bi_cl]) * topk + pair_k[b0 + bi_cl];
                    xp[bi] = reinterpret_cast<const device bfloat4 *>(mid_x + slots[bi] * K);
                }
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (valid_row) {
                    for (uint blk = sub_lane; blk < n_blocks; blk += 16u) {
                        const device uchar *wp = w_row + ulong(blk) * 16u;
                        ushort4 h0 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp));
                        ushort4 h1 = ushort4(*reinterpret_cast<const device packed_ushort4 *>(wp + 8u));
                        float sc = e8m0_to_f32(sc_row[blk]);
                        float4 w0 = nc_e2m1_lut4(h0.x), w1 = nc_e2m1_lut4(h0.y), w2 = nc_e2m1_lut4(h0.z), w3 = nc_e2m1_lut4(h0.w);
                        float4 w4 = nc_e2m1_lut4(h1.x), w5 = nc_e2m1_lut4(h1.y), w6 = nc_e2m1_lut4(h1.z), w7 = nc_e2m1_lut4(h1.w);
                        uint xo = blk * 8u;
                        for (uint bi = 0u; bi < b_n; ++bi) {
                            const device bfloat4 *xb = xp[bi] + xo;
                            float d = (dot(w0, float4(xb[0])) + dot(w1, float4(xb[1])) +
                                       dot(w2, float4(xb[2])) + dot(w3, float4(xb[3]))) +
                                      (dot(w4, float4(xb[4])) + dot(w5, float4(xb[5])) +
                                       dot(w6, float4(xb[6])) + dot(w7, float4(xb[7])));
                            if (bi == 0u)      acc0 = fma(sc, d, acc0);
                            else if (bi == 1u) acc1 = fma(sc, d, acc1);
                            else if (bi == 2u) acc2 = fma(sc, d, acc2);
                            else               acc3 = fma(sc, d, acc3);
                        }
                    }
                }
                float v0 = nc_reduce16(acc0);
                float v1 = nc_reduce16(acc1);
                float v2 = (b_n > 2u) ? nc_reduce16(acc2) : 0.0f;
                float v3 = (b_n > 3u) ? nc_reduce16(acc3) : 0.0f;
                if (valid_row && sub_lane == 0u) {
                    w2_part[slots[0] * N + row] = v0;
                    w2_part[slots[1] * N + row] = v1;
                    if (b_n > 2u) w2_part[slots[2] * N + row] = v2;
                    if (b_n > 3u) w2_part[slots[3] * N + row] = v3;
                }
            }
        }
    } else {
        for (uint b = g_beg; b < g_end; ++b) {
            ulong slot_idx = ulong(pair_tok[b]) * topk + pair_k[b];
            const device bfloat *xp = mid_x + slot_idx * K;
            float acc = 0.0f;
            if (valid_row) {
                const device uchar *w_row = exp_base + ulong(row) * K2;
                const device uchar *sc_row = sc_base + ulong(row) * n_blocks;
                for (uint blk = sub_lane; blk < n_blocks; blk += 16u) {
                    float sc = e8m0_to_f32(sc_row[blk]);
                    const device uchar *p16 = w_row + ulong(blk) * 16u;
                    const device bfloat *xb = xp + blk * 32u;
                    float bsum = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        uchar byte_v = p16[j];
                        bsum = fma(E2M1_TABLE[byte_v & 0xFu], float(xb[2u * j]), bsum);
                        bsum = fma(E2M1_TABLE[byte_v >> 4u], float(xb[2u * j + 1u]), bsum);
                    }
                    acc = fma(sc, bsum, acc);
                }
            }
            acc = nc_reduce16(acc);
            if (valid_row && sub_lane == 0u) {
                w2_part[slot_idx * N + row] = acc;
            }
        }
    }
}

// buf0: w2_part (float[T*topk, N]), buf1: topk_weights (float[T, topk]), buf2: norm_w (bfloat[N]), buf3: out (bfloat[T, N])
// u0=T, u1=topk, u2=N(latent_dim), u3=eps_bits. grid=(T, 1, 1), tg=(256, 1, 1)
kernel void nc_moe_w2_reduce_rmsnorm(
    const device float *w2_part [[buffer(0)]],
    const device float *topk_weights [[buffer(1)]],
    const device bfloat *norm_w [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    const device uint *inv_pos [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    float eps = as_type<float>(p.u[3]);
    bool use_inv = (p.u[4] != 0u);
    if (t >= T) return;

    threadgroup float smem[8];
    device bfloat *dst = out + ulong(t) * N;
    float ss = 0.0f;

    if (((N & 3u) == 0u) && (N <= 2048u) && (topk <= 16u)) {
        threadgroup float tw[16];
        if (tid < topk) tw[tid] = topk_weights[ulong(t) * topk + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint N4 = N >> 2u;
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
        bool al_nw = ((((ulong)norm_w) & 7ul) == 0ul);
        float4 vals[4];
        uint idx = 0u;
        for (uint d4 = tid; d4 < N4; d4 += 256u) {
            float4 sum = float4(0.0f);
            for (uint k = 0u; k < topk; ++k) {
                ulong row = use_inv ? ulong(inv_pos[ulong(t) * topk + k]) : (ulong(t) * topk + k);
                const device float4 *pv4 = reinterpret_cast<const device float4 *>(w2_part + row * N);
                sum = fma(float4(tw[k]), pv4[d4], sum);
            }
            float4 vf = float4(bfloat4(sum));
            vals[idx++] = vf;
            ss += dot(vf, vf);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(N) + eps);
        idx = 0u;
        for (uint d4 = tid; d4 < N4; d4 += 256u) {
            dst4[d4] = bfloat4(vals[idx++] * rstd * load_bf4_any(norm_w + (d4 << 2u), al_nw));
        }
    } else if (N <= 2048u) {
        float vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint idx = 0u;
        for (uint d = tid; d < N; d += 256u) {
            float sum = 0.0f;
            for (uint k = 0u; k < topk; ++k) {
                float w = topk_weights[ulong(t) * topk + k];
                ulong row = use_inv ? ulong(inv_pos[ulong(t) * topk + k]) : (ulong(t) * topk + k);
                float pv = w2_part[row * N + d];
                sum = fma(w, pv, sum);
            }
            float v = float(bfloat(sum));
            vals[idx++] = v;
            ss = fma(v, v, ss);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(N) + eps);
        idx = 0u;
        for (uint d = tid; d < N; d += 256u) {
            dst[d] = bfloat(vals[idx++] * rstd * float(norm_w[d]));
        }
    } else {
        for (uint d = tid; d < N; d += 256u) {
            float sum = 0.0f;
            for (uint k = 0u; k < topk; ++k) {
                float w = topk_weights[ulong(t) * topk + k];
                ulong row = use_inv ? ulong(inv_pos[ulong(t) * topk + k]) : (ulong(t) * topk + k);
                float pv = w2_part[row * N + d];
                sum = fma(w, pv, sum);
            }
            float v = float(bfloat(sum));
            ss = fma(v, v, ss);
        }
        float total_ss = blockgroup_sum(ss, tid, smem);
        float rstd = rsqrt(total_ss / float(N) + eps);
        for (uint d = tid; d < N; d += 256u) {
            float sum = 0.0f;
            for (uint k = 0u; k < topk; ++k) {
                float w = topk_weights[ulong(t) * topk + k];
                ulong row = use_inv ? ulong(inv_pos[ulong(t) * topk + k]) : (ulong(t) * topk + k);
                float pv = w2_part[row * N + d];
                sum = fma(w, pv, sum);
            }
            float v = float(bfloat(sum));
            dst[d] = bfloat(v * rstd * float(norm_w[d]));
        }
    }
}

// ---- 15. Optional GPU Argmax (for batched verify steps or CPU bypass) ----
// buf0: logits (float[T, V]), buf1: out_tokens (int[T])
// u0=T, u1=V
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_argmax_f32(
    const device float *logits [[buffer(0)]],
    device int *out_tokens [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint V = p.u[1];
    if (t >= T) return;

    const device float *row = logits + ulong(t) * V;
    float best_v = -INFINITY;
    uint best_i = V;
    if (((V & 3u) == 0u) && ((((ulong)row) & 15ul) == 0ul)) {
        const uint V4 = V >> 2u;
        const device float4 *row4 = reinterpret_cast<const device float4 *>(row);
        for (uint i4 = tid; i4 < V4; i4 += 256u) {
            const float4 v4 = row4[i4];
            const uint b = i4 << 2u;
            if (v4.x > best_v || (v4.x == best_v && b < best_i))        { best_v = v4.x; best_i = b; }
            if (v4.y > best_v || (v4.y == best_v && (b + 1u) < best_i)) { best_v = v4.y; best_i = b + 1u; }
            if (v4.z > best_v || (v4.z == best_v && (b + 2u) < best_i)) { best_v = v4.z; best_i = b + 2u; }
            if (v4.w > best_v || (v4.w == best_v && (b + 3u) < best_i)) { best_v = v4.w; best_i = b + 3u; }
        }
    } else {
        for (uint i = tid; i < V; i += 256u) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint cand = (best_v == sg_max) ? best_i : V;
    uint sg_idx = simd_min(cand);
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint li = (lane < 8u) ? s_i[lane] : V;
        float gmax = simd_max(lv);
        uint gcand = (lv == gmax) ? li : V;
        uint gidx = simd_min(gcand);
        if (lane == 0u) out_tokens[t] = int(gidx);
    }
}

// ---- 15b. 2-Stage Parallel Argmax (64 TGs across V + 1-warp merge) ----
// p1: buf0=logits (float[T, V]), buf1=part_v (float[T, 64]), buf2=part_i (uint[T, 64]), u0=T, u1=V
// grid = (64, T, 1), tg = (256, 1, 1)
kernel void nc_argmax_f32_p1(
    const device float *logits [[buffer(0)]],
    device float *part_v [[buffer(1)]],
    device uint *part_i [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint V = p.u[1];
    uint blk = tgp.x;
    uint t = tgp.y;
    if (t >= T || blk >= 64u) return;

    const device float *row = logits + ulong(t) * V;
    float best_v = -INFINITY;
    uint best_i = V;
    uint stride = 64u * 256u;
    if (((V & 3u) == 0u) && ((((ulong)row) & 15ul) == 0ul)) {
        uint V4 = V >> 2u;
        const device float4 *row4 = reinterpret_cast<const device float4 *>(row);
        for (uint i4 = blk * 256u + tid; i4 < V4; i4 += stride) {
            float4 v4 = row4[i4];
            uint b = i4 << 2u;
            if (v4.x > best_v || (v4.x == best_v && b < best_i))        { best_v = v4.x; best_i = b; }
            if (v4.y > best_v || (v4.y == best_v && (b + 1u) < best_i)) { best_v = v4.y; best_i = b + 1u; }
            if (v4.z > best_v || (v4.z == best_v && (b + 2u) < best_i)) { best_v = v4.z; best_i = b + 2u; }
            if (v4.w > best_v || (v4.w == best_v && (b + 3u) < best_i)) { best_v = v4.w; best_i = b + 3u; }
        }
    } else {
        for (uint i = blk * 256u + tid; i < V; i += stride) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint sg_idx = simd_min((best_v == sg_max) ? best_i : V);
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint li = (lane < 8u) ? s_i[lane] : V;
        float gmax = simd_max(lv);
        uint gidx = simd_min((lv == gmax) ? li : V);
        if (lane == 0u) {
            part_v[ulong(t) * 64u + blk] = gmax;
            part_i[ulong(t) * 64u + blk] = gidx;
        }
    }
}

// p2: buf0=part_v, buf1=part_i, buf2=out_tokens, u0=T, u1=V. grid=(T, 1, 1), tg=(32, 1, 1)
kernel void nc_argmax_f32_p2(
    const device float *part_v [[buffer(0)]],
    const device uint *part_i [[buffer(1)]],
    device int *out_tokens [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint V = p.u[1];
    if (t >= T) return;

    ulong base = ulong(t) * 64u;
    float v0 = part_v[base + lane];
    uint i0 = part_i[base + lane];
    float v1 = part_v[base + 32u + lane];
    uint i1 = part_i[base + 32u + lane];
    bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
    float bv = pick1 ? v1 : v0;
    uint bi = pick1 ? i1 : i0;
    float gmax = simd_max(bv);
    uint gidx = simd_min((bv == gmax) ? bi : V);
    if (lane == 0u) out_tokens[t] = int(gidx);
}

// ---- 16. GPU MTP Pipeline Chaining Helpers ----
// buf0: src (bfloat), buf1: dst (bfloat); u0=src_row, u1=dst_row, u2=dim
kernel void nc_copy_bf16_row(
    const device bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint d [[thread_position_in_grid]])
{
    uint dim = p.u[2];
    if (d >= dim) return;
    dst[ulong(p.u[1]) * dim + d] = src[ulong(p.u[0]) * dim + d];
}

// buf0: argmax_buf (int), buf1: tok_buf_a (int), buf2: tok_buf_b (int); u0=dst_slot
kernel void nc_store_token_from_argmax(
    const device int *argmax_buf [[buffer(0)]],
    device int *tok_a [[buffer(1)]],
    device int *tok_b [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        int tok = argmax_buf[0];
        tok_a[p.u[0]] = tok;
        tok_b[p.u[0]] = tok;
    }
}

// ---- 17. Ragged Multi-Agent Batched Kernels (B = 1..8) ----

// 17a. Batched Fused GDP Conv1D + SiLU + FP32 Q/K L2Norm
// buf0..2: w_q/k/v, buf3..5: in_q/k/v, buf6: conv_state (bfloat[maxB, 5, 3, C]),
// buf7: out_qkv (float[activeB * K_seq, C]), buf8: seq_read_slot (uint[activeB]), buf9: seq_phys_slot (uint[activeB])
// u0=K_seq, u1=H, u2=dk, u3=dv, u4=hh, u5=activeB, u6=is_verify, u7=q_scale_bits, u8=eps_bits
// grid = (H + H*hh + ceilDiv(v_dim, 128), activeB, 1), tg = (128, 1, 1)
kernel void nc_gdp_conv1d_silu_norm_batched(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    device float *out_qkv [[buffer(7)]],
    const device uint *seq_read_slot [[buffer(8)]],
    const device uint *seq_phys_slot [[buffer(9)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint K_seq = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint activeB = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    float q_scale = as_type<float>(p.u[7]);
    float eps = as_type<float>(p.u[8]);

    uint b = tgp.x;
    uint a = tgp.y;
    if (a >= activeB) return;

    uint phys = seq_phys_slot[a];
    uint read_slot = seq_read_slot[a];
    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    uint n_slots = (p.u[9] != 0u) ? p.u[9] : 5u;
    if (is_verify && n_slots < 5u) return;
    device bfloat *cs = conv_state + ulong(phys) * ulong(n_slots) * 3ul * ulong(C);
    uint n_qk_blocks = H + H * hh;

    if (b < n_qk_blocks) {
        bool is_q = (b < H);
        uint d = tid;
        bool active = (d < dk);
        uint in_col = is_q ? (b * dk + d) : ((b - H) * dk + d);
        ulong c = is_q ? ulong(in_col) : (ulong(q_dim) + in_col);
        const device bfloat *in_src = is_q ? in_q : in_k;
        uint in_stride = is_q ? q_dim : k_dim;
        float scale = is_q ? q_scale : 1.0f;

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (active) {
            const device bfloat *wrow = (is_q ? w_q : w_k) + ulong(in_col) * 4u;
            w0 = float(wrow[0]); w1 = float(wrow[1]); w2 = float(wrow[2]); w3 = float(wrow[3]);
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            h0 = float(cs[rs_base]);
            h1 = float(cs[rs_base + C]);
            h2 = float(cs[rs_base + 2u * C]);
        }

        threadgroup float sm[4];
        uint sg = tid >> 5u;
        uint lane = tid & 31u;
        for (uint kt = 0u; kt < K_seq; ++kt) {
            ulong t = ulong(a) * K_seq + kt;
            float act = 0.0f;
            if (active) {
                float x = float(in_src[t * in_stride + in_col]);
                float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
                act = float(bfloat(y / (1.0f + exp(-y))));
                h0 = h1; h1 = h2; h2 = x;
                if (is_verify) {
                    uint ws = (read_slot + 1u + kt) % 5u;
                    ulong ws_base = ulong(ws) * 3u * C + c;
                    cs[ws_base] = bfloat(h0);
                    cs[ws_base + C] = bfloat(h1);
                    cs[ws_base + 2u * C] = bfloat(h2);
                }
            }
            float ss = simd_sum(act * act);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = sm[0] + sm[1] + sm[2] + sm[3];
            float inv = rsqrt(tot_ss + eps) * scale;
            if (active) {
                out_qkv[t * C + c] = act * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!is_verify && active) {
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            cs[rs_base] = bfloat(h0);
            cs[rs_base + C] = bfloat(h1);
            cs[rs_base + 2u * C] = bfloat(h2);
        }
    } else {
        uint vb = b - n_qk_blocks;
        uint in_col = vb * 128u + tid;
        if (in_col >= v_dim) return;
        ulong c = ulong(q_dim) + k_dim + in_col;
        const device bfloat *wrow = w_v + ulong(in_col) * 4u;
        float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
        ulong rs_base = ulong(read_slot) * 3u * C + c;
        float h0 = float(cs[rs_base]);
        float h1 = float(cs[rs_base + C]);
        float h2 = float(cs[rs_base + 2u * C]);
        for (uint kt = 0u; kt < K_seq; ++kt) {
            ulong t = ulong(a) * K_seq + kt;
            float x = float(in_v[t * v_dim + in_col]);
            float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out_qkv[t * C + c] = float(bfloat(y / (1.0f + exp(-y))));
            h0 = h1; h1 = h2; h2 = x;
            if (is_verify) {
                uint ws = (read_slot + 1u + kt) % 5u;
                ulong ws_base = ulong(ws) * 3u * C + c;
                cs[ws_base] = bfloat(h0);
                cs[ws_base + C] = bfloat(h1);
                cs[ws_base + 2u * C] = bfloat(h2);
            }
        }
        if (!is_verify) {
            cs[rs_base] = bfloat(h0);
            cs[rs_base + C] = bfloat(h1);
            cs[rs_base + 2u * C] = bfloat(h2);
        }
    }
}

// 17b. Batched 0-SMEM GDP Recurrence
// buf0: norm_qkv, buf1: a, buf2: b, buf3: A_log, buf4: dt_bias,
// buf5: state (float[maxB, 5, H, dv, dk]), buf6: out, buf7: seq_read_slot, buf8: seq_phys_slot
// u0=K_seq, u1=H, u2=dk, u3=dv, u4=hh, u5=activeB, u6=is_verify
// grid = (H, ceilDiv(dv, 4), activeB), tg = (128, 1, 1)
kernel void nc_gdp_recur_fast_batched(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    const device uint *seq_read_slot [[buffer(7)]],
    const device uint *seq_phys_slot [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint K_seq = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint activeB = p.u[5];
    bool is_verify = (p.u[6] != 0u);

    uint h = tgp.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint r = tgp.y * 4u + sg;
    uint a_idx = tgp.z;
    if (a_idx >= activeB || h >= H || r >= dv) return;

    uint phys = seq_phys_slot[a_idx];
    uint read_slot = seq_read_slot[a_idx];
    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    ulong st_stride = ulong(H) * dv * dk;
    uint n_slots = (p.u[8] != 0u) ? p.u[8] : 5u;
    if (is_verify && n_slots < 5u) return;
    device float *st = state + ulong(phys) * ulong(n_slots) * st_stride;

    bool is_f32_sc = (p.u[7] != 0u);
    float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32_sc));
    float dtb = nc_ld_scalar(dt_bias, h, is_f32_sc);
    const device float *sr = st + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;

    if (dk == 128u && ((C & 3u) == 0u) && ((q_dim & 3u) == 0u) && ((((ulong)norm_qkv) & 15ul) == 0ul) && ((((ulong)st) & 15ul) == 0ul)) {
        float4 S = reinterpret_cast<const device float4 *>(sr)[lane];
        for (uint kt = 0u; kt < K_seq; ++kt) {
            ulong t = ulong(a_idx) * K_seq + kt;
            const device float *tok = norm_qkv + t * C;
            float alpha = 0.0f;
            if (lane == 0u) {
                float x = float(a[t * H + h]) + dtb;
                float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
                alpha = exp(neg_exp_a * sp);
            }
            S *= simd_broadcast(alpha, 0u);

            for (uint j = 0u; j < hh; ++j) {
                float bj = 0.0f;
                if (lane == 0u) {
                    float bv = float(b[t * (H * hh) + ulong(h) * hh + j]);
                    bj = 1.0f / (1.0f + exp(-bv));
                }
                bj = simd_broadcast(bj, 0u);
                const device float4 *k4 = reinterpret_cast<const device float4 *>(tok + q_dim + (ulong(h) * hh + j) * 128u);
                float4 kv = k4[lane];
                float dot_k = simd_sum(dot(S, kv));
                float v_val = tok[q_dim + k_dim + (ulong(h) * hh + j) * dv + r];
                S = fma(kv, (v_val - dot_k) * bj, S);
            }

            const device float4 *q4 = reinterpret_cast<const device float4 *>(tok + ulong(h) * 128u);
            float4 qv = q4[lane];
            float o_dot = simd_sum(dot(S, qv));
            if (lane == 0u) out[(t * H + h) * dv + r] = bfloat(o_dot);
            if (is_verify) {
                uint ws = (read_slot + 1u + kt) % 5u;
                device float4 *dw = reinterpret_cast<device float4 *>(st + ulong(ws) * st_stride + (ulong(h) * dv + r) * 128u);
                dw[lane] = S;
            }
        }
        if (!is_verify) {
            device float4 *dw = reinterpret_cast<device float4 *>(st + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * 128u);
            dw[lane] = S;
        }
        return;
    }

    float S_row[8];
    uint chunks = (dk + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint col = lane + c * 32u;
        S_row[c] = (col < dk) ? sr[col] : 0.0f;
    }
    for (uint kt = 0u; kt < K_seq; ++kt) {
        ulong t = ulong(a_idx) * K_seq + kt;
        const device float *tok = norm_qkv + t * C;
        float alpha = 0.0f;
        if (lane == 0u) {
            float x = float(a[t * H + h]) + dtb;
            float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            alpha = exp(neg_exp_a * sp);
        }
        float al = simd_broadcast(alpha, 0u);
        for (uint c = 0u; c < chunks; ++c) S_row[c] *= al;

        for (uint j = 0u; j < hh; ++j) {
            float bj = 0.0f;
            if (lane == 0u) {
                float bv = float(b[t * (H * hh) + ulong(h) * hh + j]);
                bj = 1.0f / (1.0f + exp(-bv));
            }
            bj = simd_broadcast(bj, 0u);
            const device float *k_src = tok + q_dim + (ulong(h) * hh + j) * dk;
            float kv[8];
            float dot_k = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? k_src[col] : 0.0f;
                kv[c] = val;
                dot_k = fma(S_row[c], val, dot_k);
            }
            dot_k = simd_sum(dot_k);
            float v_val = tok[q_dim + k_dim + (ulong(h) * hh + j) * dv + r];
            float cf = (v_val - dot_k) * bj;
            for (uint c = 0u; c < chunks; ++c) S_row[c] = fma(kv[c], cf, S_row[c]);
        }

        const device float *q_src = tok + ulong(h) * dk;
        float o_dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            float qv = (col < dk) ? q_src[col] : 0.0f;
            o_dot = fma(S_row[c], qv, o_dot);
        }
        o_dot = simd_sum(o_dot);
        if (lane == 0u) out[(t * H + h) * dv + r] = bfloat(o_dot);
        if (is_verify) {
            uint ws = (read_slot + 1u + kt) % 5u;
            device float *dw = st + ulong(ws) * st_stride + (ulong(h) * dv + r) * dk;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) dw[col] = S_row[c];
            }
        }
    }
    if (!is_verify) {
        device float *dw = st + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            if (col < dk) dw[col] = S_row[c];
        }
    }
}

// 17b2. 1-Step DB=32 SMEM-Cached Batched GDP Recurrence (K_seq=1, !is_verify, dk=128, hh=3, dv%32==0)
// grid = (dv / 32, H, activeB), tg = (256, 1, 1) -> 8x fewer TGs & 8x fewer norm_qkv reads
template <bool STATE_F16>
static inline void nc_gdp_recur_ar1_batched_impl(
    const device float *norm_qkv,
    const device bfloat *a,
    const device bfloat *b,
    const device uchar *A_log,
    const device uchar *dt_bias,
    device uchar *state_raw,
    device bfloat *out,
    const device uint *seq_read_slot,
    const device uint *seq_phys_slot,
    constant NCParams &p,
    threadgroup float (*k_s)[128],
    threadgroup float *q_s,
    threadgroup float *sc_s,
    uint3 tgp,
    uint lid)
{
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;
    const uint K_seq = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint activeB = p.u[5];
    const bool is_verify = (p.u[6] != 0u);
    const bool is_f32_sc = (p.u[7] != 0u);
    const uint n_slots = (p.u[8] != 0u) ? p.u[8] : 5u;

    const uint v0 = tgp.x * DB;
    const uint h = tgp.y;
    const uint t = tgp.z;
    if (K_seq != 1u || is_verify || t >= activeB || h >= H || dk != DK || hh != HS || (dv & 31u) != 0u || v0 >= dv) return;

    const uint q_dim = H * DK;
    const uint k_dim = H * HS * DK;
    const uint v_dim = H * HS * dv;
    const ulong C = ulong(q_dim) + ulong(k_dim) + ulong(v_dim);
    const device float *tok = norm_qkv + ulong(t) * C;

    if (lid < 96u) {
        const uint j = lid >> 5u;
        const uint c4 = lid & 31u;
        const device float4 *k4 = reinterpret_cast<const device float4 *>(tok + ulong(q_dim) + (ulong(h) * HS + j) * DK);
        reinterpret_cast<threadgroup float4 *>(k_s[j])[c4] = k4[c4];
    } else if (lid < 128u) {
        const uint c4 = lid - 96u;
        const device float4 *q4 = reinterpret_cast<const device float4 *>(tok + ulong(h) * DK);
        reinterpret_cast<threadgroup float4 *>(q_s)[c4] = q4[c4];
    } else if (lid == 128u) {
        const float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32_sc));
        const float dtb = nc_ld_scalar(dt_bias, h, is_f32_sc);
        const float x = float(a[ulong(t) * H + h]) + dtb;
        const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
        sc_s[0] = exp(neg_exp_a * sp);
    } else if (lid <= 131u) {
        const uint j = lid - 129u;
        const float bv = float(b[ulong(t) * (H * HS) + ulong(h) * HS + j]);
        sc_s[1u + j] = 1.0f / (1.0f + exp(-bv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint phys = seq_phys_slot[t];
    const uint read_slot = seq_read_slot[t];
    const ulong st_stride = ulong(H) * ulong(dv) * ulong(DK);
    const uint v_loc = lid >> 3u;
    const uint l8 = lid & 7u;
    const uint vr = v0 + v_loc;
    const ulong row_off = (ulong(phys) * ulong(n_slots) + ulong(read_slot)) * st_stride + (ulong(h) * ulong(dv) + ulong(vr)) * ulong(DK);

    float4 st[4];
    const float alpha = sc_s[0];
    if (STATE_F16) {
        device half4 *st_rowh = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st[i] = float4(st_rowh[l8 + 8u * i]) * alpha;
    } else {
        device float4 *st_row4 = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st[i] = st_row4[l8 + 8u * i] * alpha;
    }

    const device float *v_base = tok + ulong(q_dim) + ulong(k_dim) + (ulong(h) * HS) * ulong(dv) + ulong(vr);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < HS; ++j) {
        const threadgroup float4 *k4 = reinterpret_cast<const threadgroup float4 *>(k_s[j]);
        const float4 k0 = k4[l8];
        const float4 k1 = k4[l8 + 8u];
        const float4 k2 = k4[l8 + 16u];
        const float4 k3 = k4[l8 + 24u];
        const float d = nc_reduce8(dot(st[0], k0) + dot(st[1], k1) + dot(st[2], k2) + dot(st[3], k3));
        const float delta = (v_base[ulong(j) * ulong(dv)] - d) * sc_s[1u + j];
        st[0] = fma(k0, delta, st[0]);
        st[1] = fma(k1, delta, st[1]);
        st[2] = fma(k2, delta, st[2]);
        st[3] = fma(k3, delta, st[3]);
    }

    const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(q_s);
    const float y = nc_reduce8(dot(st[0], q4[l8]) + dot(st[1], q4[l8 + 8u]) +
                               dot(st[2], q4[l8 + 16u]) + dot(st[3], q4[l8 + 24u]));
    if (l8 == 0u) out[(ulong(t) * H + h) * ulong(dv) + ulong(vr)] = bfloat(y);

    if (STATE_F16) {
        device half4 *st_rowh = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st_rowh[l8 + 8u * i] = half4(clamp(st[i], -65504.0f, 65504.0f));
    } else {
        device float4 *st_row4 = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st_row4[l8 + 8u * i] = st[i];
    }
}

kernel void nc_gdp_recur_ar1_batched(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    const device uint *seq_read_slot [[buffer(7)]],
    const device uint *seq_phys_slot [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup float k_s[3][128];
    alignas(16) threadgroup float q_s[128];
    threadgroup float sc_s[4];
    nc_gdp_recur_ar1_batched_impl<false>(norm_qkv, a, b, A_log, dt_bias, state, out, seq_read_slot, seq_phys_slot, p, k_s, q_s, sc_s, tgp, lid);
}

kernel void nc_gdp_recur_ar1_batched_f16(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    const device uint *seq_read_slot [[buffer(7)]],
    const device uint *seq_phys_slot [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup float k_s[3][128];
    alignas(16) threadgroup float q_s[128];
    threadgroup float sc_s[4];
    nc_gdp_recur_ar1_batched_impl<true>(norm_qkv, a, b, A_log, dt_bias, state, out, seq_read_slot, seq_phys_slot, p, k_s, q_s, sc_s, tgp, lid);
}

// 17c. Batched DSA KV Scatter + Indexer K LayerNorm
// buf0: tmp_k, buf1: tmp_v, buf2: tmp_ik, buf3: kn_w, buf4: kn_b,
// buf5: k_cache, buf6: v_cache, buf7: ik_cache, buf8: tok_seq, buf9: tok_pos
// u0=T, u1=hDim, u2=dsaDim, u3=kvMax, u4=dsaEpsBits
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_dsa_kv_scatter_ln_batched(
    const device bfloat *tmp_k [[buffer(0)]],
    const device bfloat *tmp_v [[buffer(1)]],
    const device bfloat *tmp_ik [[buffer(2)]],
    const device bfloat *kn_w [[buffer(3)]],
    const device bfloat *kn_b [[buffer(4)]],
    device bfloat *k_cache [[buffer(5)]],
    device bfloat *v_cache [[buffer(6)]],
    device bfloat *ik_cache [[buffer(7)]],
    const device uint *tok_seq [[buffer(8)]],
    const device uint *tok_pos [[buffer(9)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint hDim = p.u[1];
    uint dsaDim = p.u[2];
    uint kvMax = p.u[3];
    float eps = as_type<float>(p.u[4]);
    if (t >= T) return;

    ulong dst_slot = ulong(tok_seq[t]) * ulong(kvMax) + ulong(tok_pos[t]);
    const device bfloat *sk = tmp_k + ulong(t) * hDim;
    const device bfloat *sv = tmp_v + ulong(t) * hDim;
    device bfloat *dk_ptr = k_cache + dst_slot * hDim;
    device bfloat *dv_ptr = v_cache + dst_slot * hDim;
    for (uint d = tid; d < hDim; d += 256u) {
        dk_ptr[d] = sk[d];
        dv_ptr[d] = sv[d];
    }

    threadgroup float smem[8];
    const device bfloat *src = tmp_ik + ulong(t) * dsaDim;
    device bfloat *dst = ik_cache + dst_slot * dsaDim;
    if (((dsaDim & 3u) == 0u) && (dsaDim <= 4096u)) {
        uint dim4 = dsaDim >> 2u;
        const device bfloat4 *src4 = reinterpret_cast<const device bfloat4 *>(src);
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
        bool al_w = ((((ulong)kn_w) & 7ul) == 0ul);
        bool al_b = ((((ulong)kn_b) & 7ul) == 0ul);
        float4 vals[4];
        float s = 0.0f;
        uint idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            float4 v = float4(src4[d4]);
            vals[idx++] = v;
            s += v.x + v.y + v.z + v.w;
        }
        float mean = blockgroup_sum(s, tid, smem) / float(dsaDim);
        float ss = 0.0f;
        for (uint j = 0u; j < idx; ++j) {
            float4 diff = vals[j] - mean;
            ss += dot(diff, diff);
        }
        float var = blockgroup_sum(ss, tid, smem) / float(dsaDim);
        float rstd = rsqrt(var + eps);
        idx = 0u;
        for (uint d4 = tid; d4 < dim4; d4 += 256u) {
            uint d = d4 << 2u;
            float4 w4 = load_bf4_any(kn_w + d, al_w);
            float4 b4 = load_bf4_any(kn_b + d, al_b);
            dst4[d4] = bfloat4((vals[idx++] - mean) * rstd * w4 + b4);
        }
    } else {
        float s = 0.0f;
        for (uint d = tid; d < dsaDim; d += 256u) s += float(src[d]);
        float mean = blockgroup_sum(s, tid, smem) / float(dsaDim);

        float ss = 0.0f;
        for (uint d = tid; d < dsaDim; d += 256u) {
            float diff = float(src[d]) - mean;
            ss = fma(diff, diff, ss);
        }
        float var = blockgroup_sum(ss, tid, smem) / float(dsaDim);
        float rstd = rsqrt(var + eps);
        for (uint d = tid; d < dsaDim; d += 256u) {
            dst[d] = bfloat((float(src[d]) - mean) * rstd * float(kn_w[d]) + float(kn_b[d]));
        }
    }
}

// 17d. Batched DSA Indexer Scores
// buf0: idx_q, buf1: idx_w, buf2: idx_k_cache (bfloat[maxB, kvMax, dim]),
// buf3: scores (float[T, kvMax]), buf4: tok_seq, buf5: tok_pos
// u0=T, u1=max_kv_end, u2=H_idx, u3=dim, u4=kvMax, u5=w_scale_bits, u6=topk
// grid = (ceilDiv(max_kv_end, 8), T, 1), tg = (256, 1, 1)
kernel void nc_dsa_indexer_scores_batched(
    const device bfloat *idx_q [[buffer(0)]],
    const device bfloat *idx_w [[buffer(1)]],
    const device bfloat *idx_k_cache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    const device uint *tok_seq [[buffer(4)]],
    const device uint *tok_pos [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H_idx = p.u[2];
    uint dim = p.u[3];
    uint kvMax = p.u[4];
    float w_scale = as_type<float>(p.u[5]);
    uint topk = p.u[6];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint s = tgp.x * 8u + sg;
    uint t = tgp.y;
    if (t >= T || s >= kvMax) return;

    uint causal_len = tok_pos[t] + 1u;
    if (causal_len <= topk) return;
    if (s >= causal_len) {
        if (lane == 0u) scores[ulong(t) * kvMax + s] = -INFINITY;
        return;
    }

    const device bfloat *kr = idx_k_cache + (ulong(tok_seq[t]) * kvMax + ulong(s)) * dim;
    const device bfloat *qb = idx_q + ulong(t) * H_idx * dim;
    const device bfloat *wb = idx_w + ulong(t) * H_idx;
    if (dim == 128u && ((((ulong)idx_k_cache) & 7ul) == 0ul) && ((((ulong)idx_q) & 7ul) == 0ul)) {
        const float4 k4 = float4(reinterpret_cast<const device bfloat4 *>(kr)[lane]);
        float total = 0.0f;
        for (uint h = 0u; h < H_idx; ++h) {
            const float4 q4 = float4(reinterpret_cast<const device bfloat4 *>(qb + ulong(h) * 128ul)[lane]);
            const float dot_v = simd_sum(dot(q4, k4));
            if (dot_v > 0.0f) total = fma(float(wb[h]) * w_scale, dot_v, total);
        }
        if (lane == 0u) scores[ulong(t) * kvMax + s] = total;
        return;
    }
    uint chunks = (dim + 31u) >> 5u;

    float k_reg[8];
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        k_reg[c] = (d < dim) ? float(kr[d]) : 0.0f;
    }

    float total = 0.0f;
    for (uint h = 0u; h < H_idx; ++h) {
        const device bfloat *qh = qb + ulong(h) * dim;
        float dot_v = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float qv = (d < dim) ? float(qh[d]) : 0.0f;
            dot_v = fma(qv, k_reg[c], dot_v);
        }
        dot_v = simd_sum(dot_v);
        float w = float(wb[h]) * w_scale;
        if (dot_v > 0.0f) total = fma(w, dot_v, total);
    }
    if (lane == 0u) scores[ulong(t) * kvMax + s] = total;
}

// 17e. Batched Exact 4-Pass 8-Bit Radix Top-K (kv_len <= 16384)
// buf0: scores, buf1: topk_idxs, buf2: tok_pos; u0=T, u1=topk, u2=kvMax
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_dsa_topk_batched(
    const device float *scores [[buffer(0)]],
    device int *topk_idxs [[buffer(1)]],
    const device uint *tok_pos [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint stride_kv = p.u[2];
    if (t >= T) return;

    uint kv_len = tok_pos[t] + 1u;
    device int *dst = topk_idxs + ulong(t) * topk;
    if (kv_len <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            dst[i] = (i < kv_len) ? int(i) : -1;
        }
        return;
    }

    const device float *row = scores + ulong(t) * stride_kv;
    threadgroup atomic_uint hist[256];
    threadgroup uint pivot_shared;
    threadgroup uint rem_shared;
    threadgroup uint sg_eq[8];
    threadgroup uint sg_tk[8];

    if (tid == 0u) {
        pivot_shared = 0u;
        rem_shared = topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint shift = 24u - pass * 8u;
        uint cur_prefix = pivot_shared;
        uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));

        for (uint s = tid; s < kv_len; s += 256u) {
            uint sv = f32_to_sortable(row[s]);
            if ((sv & mask) == cur_prefix) {
                uint bucket = (sv >> shift) & 255u;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = rem_shared;
            uint win = 0u;
            for (int b = 255; b >= 0; --b) {
                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (rem <= cnt) {
                    win = uint(b);
                    break;
                }
                rem -= cnt;
            }
            pivot_shared = cur_prefix | (win << shift);
            rem_shared = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint pivot = pivot_shared;
    uint tie_need = rem_shared;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint emit_cur = 0u;
    uint tie_seen = 0u;

    for (uint base = 0u; base < kv_len && emit_cur < topk; base += 256u) {
        uint s = base + tid;
        uint sv = (s < kv_len) ? f32_to_sortable(row[s]) : 0u;
        uint is_gt = (s < kv_len && sv > pivot) ? 1u : 0u;
        uint is_eq = (s < kv_len && sv == pivot) ? 1u : 0u;

        uint eq_sg_off = simd_prefix_exclusive_sum(is_eq);
        uint eq_sg_tot = simd_sum(is_eq);
        if (lane == 0u) sg_eq[sg] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint block_eq_off = 0u;
        uint block_eq_tot = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint c = sg_eq[j];
            if (j < sg) block_eq_off += c;
            block_eq_tot += c;
        }
        uint eq_rank = tie_seen + block_eq_off + eq_sg_off;
        uint take = (is_gt != 0u || (is_eq != 0u && eq_rank < tie_need)) ? 1u : 0u;
        tie_seen += block_eq_tot;

        uint tk_sg_off = simd_prefix_exclusive_sum(take);
        uint tk_sg_tot = simd_sum(take);
        if (lane == 0u) sg_tk[sg] = tk_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint block_tk_off = 0u;
        uint block_tk_tot = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint c = sg_tk[j];
            if (j < sg) block_tk_off += c;
            block_tk_tot += c;
        }
        if (take != 0u) {
            uint pos = emit_cur + block_tk_off + tk_sg_off;
            if (pos < topk) dst[pos] = int(s);
        }
        emit_cur += block_tk_tot;
    }
}

// 17f-h. Batched Multi-TG Radix Top-K for Large Contexts (max_kv_end > 16384)
// hist12_batched: buf0=scores, buf1=g_hist, buf2=tok_pos; u0=T, u1=topk, u2=stride_kv
kernel void nc_dsa_topk_hist12_batched(
    const device float *scores [[buffer(0)]],
    device atomic_uint *g_hist [[buffer(1)]],
    const device uint *tok_pos [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint stride_kv = p.u[2];
    uint t = tgp.y;
    if (t >= T) return;

    uint kv_len = tok_pos[t] + 1u;
    if (kv_len <= topk) return;

    threadgroup atomic_uint l_hist[4096];
    for (uint i = tid; i < 4096u; i += 256u) {
        atomic_store_explicit(&l_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float *row = scores + ulong(t) * stride_kv;
    uint stride = 64u * 256u;
    uint kv4 = kv_len >> 2u;
    if (((stride_kv & 3u) == 0u) && ((((ulong)scores) & 15ul) == 0ul)) {
        const device float4 *row4 = reinterpret_cast<const device float4 *>(row);
        for (uint s4 = tgp.x * 256u + tid; s4 < kv4; s4 += stride) {
            float4 v4 = row4[s4];
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.x) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.y) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.z) >> 20u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&l_hist[f32_to_sortable(v4.w) >> 20u], 1u, memory_order_relaxed);
        }
        if (tgp.x == 0u && tid < (kv_len & 3u)) {
            uint sv = f32_to_sortable(row[(kv4 << 2u) + tid]);
            atomic_fetch_add_explicit(&l_hist[sv >> 20u], 1u, memory_order_relaxed);
        }
    } else {
        for (uint s = tgp.x * 256u + tid; s < kv_len; s += stride) {
            uint sv = f32_to_sortable(row[s]);
            atomic_fetch_add_explicit(&l_hist[sv >> 20u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *dst = g_hist + ulong(t) * 4096u;
    for (uint i = tid; i < 4096u; i += 256u) {
        uint c = atomic_load_explicit(&l_hist[i], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&dst[i], c, memory_order_relaxed);
    }
}

// scatter12_batched: buf0=scores, buf1=meta, buf2=topk_idxs, buf3=cand_idx, buf4=cand_key, buf5=tok_pos
// u0=T, u1=0, u2=topk, u3=stride_kv, u4=cand_cap. grid=(64, T, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_scatter12_batched(
    const device float *scores [[buffer(0)]],
    device atomic_uint *meta [[buffer(1)]],
    device int *topk_idxs [[buffer(2)]],
    device int *cand_idx [[buffer(3)]],
    device uint *cand_key [[buffer(4)]],
    const device uint *tok_pos [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    uint cand_cap = p.u[4];
    uint t = tgp.y;
    if (t >= T) return;

    uint kv_len = tok_pos[t] + 1u;
    if (kv_len <= topk) return;

    uint pivot_hi = atomic_load_explicit(&meta[ulong(t) * 4u + 0u], memory_order_relaxed);
    const device float *row = scores + ulong(t) * stride_kv;
    device int *dst = topk_idxs + ulong(t) * topk;
    device int *cidx = cand_idx + ulong(t) * cand_cap;
    device uint *ckey = cand_key + ulong(t) * cand_cap;
    device atomic_uint *emit_ptr = &meta[ulong(t) * 4u + 2u];
    device atomic_uint *cand_ptr = &meta[ulong(t) * 4u + 3u];

    uint stride = 64u * 256u;
    for (uint s = tgp.x * 256u + tid; s < kv_len; s += stride) {
        uint sv = f32_to_sortable(row[s]);
        uint hi = sv >> 20u;
        if (hi > pivot_hi) {
            uint pos = atomic_fetch_add_explicit(emit_ptr, 1u, memory_order_relaxed);
            if (pos < topk) dst[pos] = int(s);
        } else if (hi == pivot_hi) {
            uint cp = atomic_fetch_add_explicit(cand_ptr, 1u, memory_order_relaxed);
            if (cp < cand_cap) {
                cidx[cp] = int(s);
                ckey[cp] = sv & 0xFFFFFu;
            }
        }
    }
}

// finish12_batched: buf0=scores, buf1=meta, buf2=topk_idxs, buf3=cand_idx, buf4=cand_key, buf5=tok_pos
// u0=T, u1=0, u2=topk, u3=stride_kv, u4=cand_cap. grid=(T, 1, 1), tg=(256, 1, 1)
kernel void nc_dsa_topk_finish12_batched(
    const device float *scores [[buffer(0)]],
    const device uint *meta [[buffer(1)]],
    device int *topk_idxs [[buffer(2)]],
    const device int *cand_idx [[buffer(3)]],
    const device uint *cand_key [[buffer(4)]],
    const device uint *tok_pos [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    uint cand_cap = p.u[4];
    if (t >= T) return;

    uint kv_len = tok_pos[t] + 1u;
    device int *dst = topk_idxs + ulong(t) * topk;
    if (kv_len <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            dst[i] = (i < kv_len) ? int(i) : -1;
        }
        return;
    }

    uint pivot_hi = meta[ulong(t) * 4u + 0u];
    uint emit_already = meta[ulong(t) * 4u + 2u];
    uint cand_cnt = meta[ulong(t) * 4u + 3u];

    threadgroup atomic_uint hist[256];
    threadgroup uint pivot_shared;
    threadgroup uint rem_shared;
    threadgroup atomic_uint emit_cnt;
    threadgroup uint sg_cnt[8];
    threadgroup int s_idx[2048];

    if (emit_already < topk) {
        uint need = topk - emit_already;
        const device float *row = scores + ulong(t) * stride_kv;
        const device int *cidx = cand_idx + ulong(t) * cand_cap;
        const device uint *ckey = cand_key + ulong(t) * cand_cap;
        bool use_cand = (cand_cnt <= cand_cap);
        uint sg = tid >> 5u;
        uint lane = tid & 31u;

        if (tid == 0u) {
            pivot_shared = 0u;
            rem_shared = need;
            atomic_store_explicit(&emit_cnt, emit_already, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 3u; ++pass) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint shift = (pass == 0u) ? 12u : ((pass == 1u) ? 4u : 0u);
            uint n_buckets = (pass < 2u) ? 256u : 16u;
            uint bmask = (pass < 2u) ? 255u : 15u;
            uint cur_prefix = pivot_shared;
            uint mask = (pass == 0u) ? 0u : ((pass == 1u) ? 0xFF000u : 0xFFFF0u);

            if (use_cand) {
                for (uint c = tid; c < cand_cnt; c += 256u) {
                    uint sv = ckey[c];
                    if ((sv & mask) == cur_prefix) {
                        uint bucket = (sv >> shift) & bmask;
                        atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                    }
                }
            } else {
                for (uint s = tid; s < kv_len; s += 256u) {
                    uint full = f32_to_sortable(row[s]);
                    if ((full >> 20u) == pivot_hi) {
                        uint sv = full & 0xFFFFFu;
                        if ((sv & mask) == cur_prefix) {
                            uint bucket = (sv >> shift) & bmask;
                            atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = rem_shared;
                uint win = 0u;
                for (int b = int(n_buckets) - 1; b >= 0; --b) {
                    uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (rem <= cnt) {
                        win = uint(b);
                        break;
                    }
                    rem -= cnt;
                }
                pivot_shared = cur_prefix | (win << shift);
                rem_shared = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint pivot = pivot_shared;
        if (use_cand) {
            for (uint c = tid; c < cand_cnt; c += 256u) {
                if (ckey[c] > pivot) {
                    uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                    if (pos < topk) dst[pos] = cidx[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint emit_gt = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
            uint tie_need = (emit_gt < topk) ? (topk - emit_gt) : 0u;
            if (tie_need > 0u) {
                uint my_ties = 0u;
                for (uint c = tid; c < cand_cnt; c += 256u) {
                    if (ckey[c] == pivot) ++my_ties;
                }
                uint sg_tot = simd_sum(my_ties);
                if (lane == 0u) sg_cnt[sg] = sg_tot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint total_ties = 0u;
                for (uint j = 0u; j < 8u; ++j) total_ties += sg_cnt[j];

                if (total_ties <= tie_need) {
                    for (uint c = tid; c < cand_cnt; c += 256u) {
                        if (ckey[c] == pivot) {
                            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                            if (pos < topk) dst[pos] = cidx[c];
                        }
                    }
                } else {
                    if (tid == 0u) {
                        pivot_shared = 0u;
                        rem_shared = tie_need;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint pass = 0u; pass < 3u; ++pass) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint shift = 16u - pass * 8u;
                        uint cur_prefix = pivot_shared;
                        uint mask = (pass == 0u) ? 0u : (~0u << (24u - pass * 8u));

                        for (uint c = tid; c < cand_cnt; c += 256u) {
                            if (ckey[c] == pivot) {
                                uint idx_u = uint(cidx[c]);
                                if ((idx_u & mask) == cur_prefix) {
                                    uint bucket = (idx_u >> shift) & 255u;
                                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (tid == 0u) {
                            uint rem = rem_shared;
                            uint win = 0u;
                            for (uint b = 0u; b < 256u; ++b) {
                                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                                if (rem <= cnt) {
                                    win = b;
                                    break;
                                }
                                rem -= cnt;
                            }
                            pivot_shared = cur_prefix | (win << shift);
                            rem_shared = rem;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    uint s_cut = pivot_shared;
                    for (uint c = tid; c < cand_cnt; c += 256u) {
                        if (ckey[c] == pivot && uint(cidx[c]) <= s_cut) {
                            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                            if (pos < topk) dst[pos] = cidx[c];
                        }
                    }
                }
            }
        } else {
            for (uint s = tid; s < kv_len; s += 256u) {
                uint full = f32_to_sortable(row[s]);
                if ((full >> 20u) == pivot_hi && (full & 0xFFFFFu) > pivot) {
                    uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
                    if (pos < topk) dst[pos] = int(s);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint emit_cur = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
            nc_dsa_emit_tied_range_scan(row, dst, sg_cnt, emit_cur, kv_len, topk, (pivot_hi << 20u) | pivot, tid);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    nc_bitonic_sort_dst_i32(dst, s_idx, topk, tid);
}

// 17i. Batched Split-K Head-Shared MQA Attention
// buf0: q, buf1: k_cache (bfloat[maxB, kvMax, head_dim]), buf2: v_cache, buf3: topk_idxs,
// buf4: out, buf5: part_m, buf6: part_l, buf7: part_o, buf8: tok_seq, buf9: tok_pos
// u0=T, u1=kvMax, u2=H_q, u3=head_dim, u4=topk, u5=scale_bits, u6=n_splits
// grid = (n_splits, T, 1), tg = (256, 1, 1)
kernel void nc_dsa_mqa_attn_split_batched(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device float *part_m [[buffer(5)]],
    device float *part_l [[buffer(6)]],
    device float *part_o [[buffer(7)]],
    const device uint *tok_seq [[buffer(8)]],
    const device uint *tok_pos [[buffer(9)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint kvMax = p.u[1];
    uint H_q = p.u[2];
    uint head_dim = p.u[3];
    uint topk = p.u[4];
    float scale = as_type<float>(p.u[5]);
    uint n_splits = p.u[6];

    uint split = tgp.x;
    uint t = tgp.y;
    if (split >= n_splits || t >= T) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint kv_len = tok_pos[t] + 1u;
    ulong slot_base = ulong(tok_seq[t]) * ulong(kvMax);
    bool sparse = (kv_len > topk);
    uint n_keys = sparse ? topk : kv_len;

    uint keys_per = (n_keys + n_splits - 1u) / n_splits;
    uint k_beg = min(n_keys, split * keys_per);
    uint k_end = min(n_keys, k_beg + keys_per);
    const device int *trow = sparse ? (topk_idxs + ulong(t) * topk) : nullptr;

    uint vecs = head_dim >> 3u;
    uint h0 = sg;
    uint h1 = sg + 8u;

    float4 q0_lo = float4(0.0f), q0_hi = float4(0.0f);
    float4 q1_lo = float4(0.0f), q1_hi = float4(0.0f);
    float4 o0_lo = float4(0.0f), o0_hi = float4(0.0f);
    float4 o1_lo = float4(0.0f), o1_hi = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    if (h0 < H_q && lane < vecs) {
        const device uint4 *q16 = reinterpret_cast<const device uint4 *>(q + (ulong(t) * H_q + h0) * head_dim);
        uint4 qv = q16[lane];
        q0_lo = float4(as_type<bfloat4>(qv.xy));
        q0_hi = float4(as_type<bfloat4>(qv.zw));
    }
    if (h1 < H_q && lane < vecs) {
        const device uint4 *q16 = reinterpret_cast<const device uint4 *>(q + (ulong(t) * H_q + h1) * head_dim);
        uint4 qv = q16[lane];
        q1_lo = float4(as_type<bfloat4>(qv.xy));
        q1_hi = float4(as_type<bfloat4>(qv.zw));
    }

    threadgroup uint4 s_k[8][32];
    threadgroup uint4 s_v[8][32];
    threadgroup uchar s_valid[8];

    for (uint base = k_beg; base < k_end; base += 8u) {
        uint ki = base + sg;
        int pos = (ki < k_end) ? (sparse ? trow[ki] : int(ki)) : -1;
        bool ok = (ki < k_end && pos >= 0 && uint(pos) < kv_len);
        if (lane == 0u) s_valid[sg] = ok ? 1u : 0u;
        if (ok && lane < vecs) {
            ulong kv_row = slot_base + ulong(pos);
            const device uint4 *k16 = reinterpret_cast<const device uint4 *>(k_cache + kv_row * head_dim);
            const device uint4 *v16 = reinterpret_cast<const device uint4 *>(v_cache + kv_row * head_dim);
            s_k[sg][lane] = k16[lane];
            s_v[sg][lane] = v16[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < 8u; ++b) {
            if (s_valid[b] == 0u) continue;
            uint4 kv = (lane < vecs) ? s_k[b][lane] : uint4(0u);
            uint4 vv = (lane < vecs) ? s_v[b][lane] : uint4(0u);
            float4 klo = float4(as_type<bfloat4>(kv.xy));
            float4 khi = float4(as_type<bfloat4>(kv.zw));
            float4 vlo = float4(as_type<bfloat4>(vv.xy));
            float4 vhi = float4(as_type<bfloat4>(vv.zw));

            if (h0 < H_q) {
                float d0 = simd_sum(dot(q0_lo, klo) + dot(q0_hi, khi)) * scale;
                float nm0 = max(m0, d0);
                float al0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - nm0);
                float p0 = exp(d0 - nm0);
                l0 = fma(al0, l0, p0);
                m0 = nm0;
                o0_lo = fma(al0, o0_lo, p0 * vlo);
                o0_hi = fma(al0, o0_hi, p0 * vhi);
            }
            if (h1 < H_q) {
                float d1 = simd_sum(dot(q1_lo, klo) + dot(q1_hi, khi)) * scale;
                float nm1 = max(m1, d1);
                float al1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - nm1);
                float p1 = exp(d1 - nm1);
                l1 = fma(al1, l1, p1);
                m1 = nm1;
                o1_lo = fma(al1, o1_lo, p1 * vlo);
                o1_hi = fma(al1, o1_hi, p1 * vhi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        if (h0 < H_q && lane < vecs) {
            float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            bfloat4 rlo = bfloat4(o0_lo * inv_l);
            bfloat4 rhi = bfloat4(o0_hi * inv_l);
            reinterpret_cast<device uint4 *>(out + (ulong(t) * H_q + h0) * head_dim)[lane] =
                uint4(as_type<uint2>(rlo), as_type<uint2>(rhi));
        }
        if (h1 < H_q && lane < vecs) {
            float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            bfloat4 rlo = bfloat4(o1_lo * inv_l);
            bfloat4 rhi = bfloat4(o1_hi * inv_l);
            reinterpret_cast<device uint4 *>(out + (ulong(t) * H_q + h1) * head_dim)[lane] =
                uint4(as_type<uint2>(rlo), as_type<uint2>(rhi));
        }
    } else {
        if (h0 < H_q) {
            ulong slot0 = (ulong(t) * n_splits + split) * H_q + h0;
            if (lane == 0u) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            if (lane < vecs) {
                ulong obase = slot0 * head_dim + ulong(lane) * 8u;
                *reinterpret_cast<device float4 *>(part_o + obase) = o0_lo;
                *reinterpret_cast<device float4 *>(part_o + obase + 4u) = o0_hi;
            }
        }
        if (h1 < H_q) {
            ulong slot1 = (ulong(t) * n_splits + split) * H_q + h1;
            if (lane == 0u) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            if (lane < vecs) {
                ulong obase = slot1 * head_dim + ulong(lane) * 8u;
                *reinterpret_cast<device float4 *>(part_o + obase) = o1_lo;
                *reinterpret_cast<device float4 *>(part_o + obase + 4u) = o1_hi;
            }
        }
    }
}

// 17j. Batched BF16 Row Gather (for h_last and ragged MTP catchup)
// buf0: src, buf1: dst, buf2: src_rows (uint[N]); u0=N, u1=dim
// grid = (ceilDiv(dim, 256), N, 1), tg = (256, 1, 1)
kernel void nc_gather_bf16_rows(
    const device bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    const device uint *src_rows [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint r = gid.y;
    uint N = p.u[0];
    uint dim = p.u[1];
    if (r >= N || d >= dim) return;
    dst[ulong(r) * dim + d] = src[ulong(src_rows[r]) * dim + d];
}

// 17k. Batched Store Argmax Tokens into MTP Draft Token Buffer + Strided Verify Token Buffer
// buf0: argmax_buf (int[activeB]), buf1: mtp_tok (int[activeB]), buf2: ver_tok (int[activeB * stride])
// u0=activeB, u1=stride, u2=col. grid=(ceilDiv(activeB, 32), 1, 1), tg=(32, 1, 1)
kernel void nc_store_tokens_from_argmax_strided(
    const device int *argmax_buf [[buffer(0)]],
    device int *mtp_tok [[buffer(1)]],
    device int *ver_tok [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    uint activeB = p.u[0];
    uint stride = p.u[1];
    uint col = p.u[2];
    if (tid < activeB) {
        int tok = argmax_buf[tid];
        mtp_tok[tid] = tok;
        ver_tok[ulong(tid) * stride + col] = tok;
    }
}

// 17l. Ragged Batched GDP Conv1D + SiLU + FP32 Q/K L2Norm (heterogeneous segment lengths)
// buf0..2: w_q/k/v, buf3..5: in_q/k/v, buf6: conv_state (bfloat[maxB, 5, 3, C]),
// buf7: out_qkv (float[sum_T, C]), buf8: seq_read_slot (uint[nSeg]), buf9: seq_phys_slot (uint[nSeg]),
// buf10: seq_span (uint2[nSeg], .x=tok_off, .y=tok_len)
// u1=H, u2=dk, u3=dv, u4=hh, u5=nSeg, u6=is_verify, u7=q_scale_bits, u8=eps_bits
// grid = (H + H*hh + ceilDiv(v_dim, 128), nSeg, 1), tg = (128, 1, 1)
kernel void nc_gdp_conv1d_silu_norm_ragged(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    device float *out_qkv [[buffer(7)]],
    const device uint *seq_read_slot [[buffer(8)]],
    const device uint *seq_phys_slot [[buffer(9)]],
    const device uint2 *seq_span [[buffer(10)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint nSeg = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    float q_scale = as_type<float>(p.u[7]);
    float eps = as_type<float>(p.u[8]);

    uint b = tgp.x;
    uint a = tgp.y;
    if (a >= nSeg) return;

    uint2 sp = seq_span[a];
    uint t_off = sp.x;
    uint k_len = sp.y;
    if (k_len == 0u) return;

    uint phys = seq_phys_slot[a];
    uint read_slot = seq_read_slot[a];
    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    uint n_slots = (p.u[9] != 0u) ? p.u[9] : 5u;
    if (is_verify && n_slots < 5u) return;
    device bfloat *cs = conv_state + ulong(phys) * ulong(n_slots) * 3ul * ulong(C);
    uint n_qk_blocks = H + H * hh;

    if (b < n_qk_blocks) {
        bool is_q = (b < H);
        uint d = tid;
        bool active = (d < dk);
        uint in_col = is_q ? (b * dk + d) : ((b - H) * dk + d);
        ulong c = is_q ? ulong(in_col) : (ulong(q_dim) + in_col);
        const device bfloat *in_src = is_q ? in_q : in_k;
        uint in_stride = is_q ? q_dim : k_dim;
        float scale = is_q ? q_scale : 1.0f;

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (active) {
            const device bfloat *wrow = (is_q ? w_q : w_k) + ulong(in_col) * 4u;
            w0 = float(wrow[0]); w1 = float(wrow[1]); w2 = float(wrow[2]); w3 = float(wrow[3]);
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            h0 = float(cs[rs_base]);
            h1 = float(cs[rs_base + C]);
            h2 = float(cs[rs_base + 2u * C]);
        }

        threadgroup float sm[4];
        uint sg = tid >> 5u;
        uint lane = tid & 31u;
        for (uint kt = 0u; kt < k_len; ++kt) {
            ulong t = ulong(t_off) + kt;
            float act = 0.0f;
            if (active) {
                float x = float(in_src[t * in_stride + in_col]);
                float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
                act = float(bfloat(y / (1.0f + exp(-y))));
                h0 = h1; h1 = h2; h2 = x;
                if (is_verify) {
                    uint ws = (read_slot + 1u + kt) % 5u;
                    ulong ws_base = ulong(ws) * 3u * C + c;
                    cs[ws_base] = bfloat(h0);
                    cs[ws_base + C] = bfloat(h1);
                    cs[ws_base + 2u * C] = bfloat(h2);
                }
            }
            float ss = simd_sum(act * act);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = sm[0] + sm[1] + sm[2] + sm[3];
            float inv = rsqrt(tot_ss + eps) * scale;
            if (active) {
                out_qkv[t * C + c] = act * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!is_verify && active) {
            ulong rs_base = ulong(read_slot) * 3u * C + c;
            cs[rs_base] = bfloat(h0);
            cs[rs_base + C] = bfloat(h1);
            cs[rs_base + 2u * C] = bfloat(h2);
        }
    } else {
        uint vb = b - n_qk_blocks;
        uint in_col = vb * 128u + tid;
        if (in_col >= v_dim) return;
        ulong c = ulong(q_dim) + k_dim + in_col;
        const device bfloat *wrow = w_v + ulong(in_col) * 4u;
        float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
        ulong rs_base = ulong(read_slot) * 3u * C + c;
        float h0 = float(cs[rs_base]);
        float h1 = float(cs[rs_base + C]);
        float h2 = float(cs[rs_base + 2u * C]);
        for (uint kt = 0u; kt < k_len; ++kt) {
            ulong t = ulong(t_off) + kt;
            float x = float(in_v[t * v_dim + in_col]);
            float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out_qkv[t * C + c] = float(bfloat(y / (1.0f + exp(-y))));
            h0 = h1; h1 = h2; h2 = x;
            if (is_verify) {
                uint ws = (read_slot + 1u + kt) % 5u;
                ulong ws_base = ulong(ws) * 3u * C + c;
                cs[ws_base] = bfloat(h0);
                cs[ws_base + C] = bfloat(h1);
                cs[ws_base + 2u * C] = bfloat(h2);
            }
        }
        if (!is_verify) {
            cs[rs_base] = bfloat(h0);
            cs[rs_base + C] = bfloat(h1);
            cs[rs_base + 2u * C] = bfloat(h2);
        }
    }
}

// 17m. Ragged Batched SMEM-Cached GDP Recurrence (8 rows/TG for dk=128, hh=3 + generic fallback)
// buf0: norm_qkv, buf1: a, buf2: b, buf3: A_log, buf4: dt_bias,
// buf5: state (float[maxB, 5, H, dv, dk]), buf6: out,
// buf7: seq_read_slot, buf8: seq_phys_slot, buf9: seq_span (uint2[nSeg])
// u1=H, u2=dk, u3=dv, u4=hh, u5=nSeg, u6=is_verify
// grid = (H, ceilDiv(dv, 8), nSeg), tg = (256, 1, 1)
template <bool STATE_F16>
static inline void nc_gdp_recur_fast_ragged_impl(
    const device float *norm_qkv,
    const device bfloat *a,
    const device bfloat *b,
    const device uchar *A_log,
    const device uchar *dt_bias,
    device uchar *state_raw,
    device bfloat *out,
    const device uint *seq_read_slot,
    const device uint *seq_phys_slot,
    const device uint2 *seq_span,
    constant NCParams &p,
    threadgroup float4 (*sm_qk)[4][32],
    threadgroup float (*sm_ab)[4],
    uint3 tgp,
    uint tid)
{
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint nSeg = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    if (STATE_F16 && is_verify) return;

    uint h = tgp.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint r = tgp.y * 8u + sg;
    uint a_idx = tgp.z;
    if (a_idx >= nSeg || h >= H) return;

    uint2 sp = seq_span[a_idx];
    uint t_off = sp.x;
    uint k_len = sp.y;
    if (k_len == 0u) return;

    uint phys = seq_phys_slot[a_idx];
    uint read_slot = seq_read_slot[a_idx];
    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;
    ulong st_stride = ulong(H) * dv * dk;
    uint n_slots = (p.u[8] != 0u) ? p.u[8] : 5u;
    if (is_verify && n_slots < 5u) return;
    ulong slot_base = (ulong(phys) * ulong(n_slots) + ulong(read_slot)) * st_stride;

    bool is_f32_sc = (p.u[7] != 0u);
    float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32_sc));
    float dtb = nc_ld_scalar(dt_bias, h, is_f32_sc);

    if (dk == 128u && hh == 3u && ((C & 3u) == 0u) && ((q_dim & 3u) == 0u) &&
        ((((ulong)norm_qkv) & 15ul) == 0ul) && ((((ulong)state_raw) & 15ul) == 0ul))
    {
        bool r_valid = (r < dv);
        ulong row_off = slot_base + (ulong(h) * dv + min(r, dv - 1u)) * 128u;
        float4 S = float4(0.0f);
        if (r_valid) {
            if (STATE_F16) S = float4(reinterpret_cast<const device half4 *>(reinterpret_cast<const device half *>(state_raw) + row_off)[lane]);
            else           S = reinterpret_cast<const device float4 *>(reinterpret_cast<const device float *>(state_raw) + row_off)[lane];
        }
        for (uint kb = 0u; kb < k_len; kb += 4u) {
            uint chunk = min(4u, k_len - kb);
            uint n_vecs = chunk * 128u;
            for (uint idx = tid; idx < n_vecs; idx += 256u) {
                uint jt = idx >> 7u;
                uint rem = idx & 127u;
                uint kind_k = rem >> 5u;
                uint vec_l = rem & 31u;
                ulong t = ulong(t_off) + kb + jt;
                const device float *tok = norm_qkv + t * C;
                const device float *src = (kind_k == 0u) ? (tok + ulong(h) * 128u)
                                                         : (tok + q_dim + (ulong(h) * hh + (kind_k - 1u)) * 128u);
                sm_qk[jt][kind_k][vec_l] = reinterpret_cast<const device float4 *>(src)[vec_l];
                if (vec_l == 0u) {
                    if (kind_k == 0u) {
                        float x = float(a[t * H + h]) + dtb;
                        float spv = (x > 20.0f) ? x : log(1.0f + exp(x));
                        sm_ab[jt][0] = exp(neg_exp_a * spv);
                    } else {
                        float bv = float(b[t * (H * hh) + ulong(h) * hh + (kind_k - 1u)]);
                        sm_ab[jt][kind_k] = 1.0f / (1.0f + exp(-bv));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r_valid) {
                for (uint jt = 0u; jt < chunk; ++jt) {
                    ulong t = ulong(t_off) + kb + jt;
                    const device float *tok = norm_qkv + t * C;
                    S *= sm_ab[jt][0];
                    for (uint j = 0u; j < 3u; ++j) {
                        float bj = sm_ab[jt][1u + j];
                        float4 kv = sm_qk[jt][1u + j][lane];
                        float dot_k = simd_sum(dot(S, kv));
                        float v_val = tok[q_dim + k_dim + (ulong(h) * 3u + j) * dv + r];
                        S = fma(kv, (v_val - dot_k) * bj, S);
                    }
                    float4 qv = sm_qk[jt][0][lane];
                    float o_dot = simd_sum(dot(S, qv));
                    if (lane == 0u) out[(t * H + h) * dv + r] = bfloat(o_dot);
                    if (!STATE_F16 && is_verify) {
                        uint ws = (read_slot + 1u + kb + jt) % 5u;
                        device float4 *dw = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + (ulong(phys) * ulong(n_slots) + ulong(ws)) * st_stride + (ulong(h) * dv + r) * 128u);
                        dw[lane] = S;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!is_verify && r_valid) {
            if (STATE_F16) reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off)[lane] = half4(clamp(S, -65504.0f, 65504.0f));
            else           reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off)[lane] = S;
        }
        return;
    }

    if (STATE_F16 || r >= dv) return;
    device float *st = reinterpret_cast<device float *>(state_raw) + ulong(phys) * ulong(n_slots) * st_stride;
    const device float *sr = st + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
    float S_row[8];
    uint chunks = (dk + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint col = lane + c * 32u;
        S_row[c] = (col < dk) ? sr[col] : 0.0f;
    }
    for (uint kt = 0u; kt < k_len; ++kt) {
        ulong t = ulong(t_off) + kt;
        const device float *tok = norm_qkv + t * C;
        float alpha = 0.0f;
        if (lane == 0u) {
            float x = float(a[t * H + h]) + dtb;
            float spv = (x > 20.0f) ? x : log(1.0f + exp(x));
            alpha = exp(neg_exp_a * spv);
        }
        float al = simd_broadcast(alpha, 0u);
        for (uint c = 0u; c < chunks; ++c) S_row[c] *= al;

        for (uint j = 0u; j < hh; ++j) {
            float bj = 0.0f;
            if (lane == 0u) {
                float bv = float(b[t * (H * hh) + ulong(h) * hh + j]);
                bj = 1.0f / (1.0f + exp(-bv));
            }
            bj = simd_broadcast(bj, 0u);
            const device float *k_src = tok + q_dim + (ulong(h) * hh + j) * dk;
            float kv[8];
            float dot_k = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? k_src[col] : 0.0f;
                kv[c] = val;
                dot_k = fma(S_row[c], val, dot_k);
            }
            dot_k = simd_sum(dot_k);
            float v_val = tok[q_dim + k_dim + (ulong(h) * hh + j) * dv + r];
            float cf = (v_val - dot_k) * bj;
            for (uint c = 0u; c < chunks; ++c) S_row[c] = fma(kv[c], cf, S_row[c]);
        }

        const device float *q_src = tok + ulong(h) * dk;
        float o_dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            float qv = (col < dk) ? q_src[col] : 0.0f;
            o_dot = fma(S_row[c], qv, o_dot);
        }
        o_dot = simd_sum(o_dot);
        if (lane == 0u) out[(t * H + h) * dv + r] = bfloat(o_dot);
        if (is_verify) {
            uint ws = (read_slot + 1u + kt) % 5u;
            device float *dw = st + ulong(ws) * st_stride + (ulong(h) * dv + r) * dk;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) dw[col] = S_row[c];
            }
        }
    }
    if (!is_verify) {
        device float *dw = st + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            if (col < dk) dw[col] = S_row[c];
        }
    }
}

kernel void nc_gdp_recur_fast_ragged(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    const device uint *seq_read_slot [[buffer(7)]],
    const device uint *seq_phys_slot [[buffer(8)]],
    const device uint2 *seq_span [[buffer(9)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 sm_qk[4][4][32];
    threadgroup float sm_ab[4][4];
    nc_gdp_recur_fast_ragged_impl<false>(norm_qkv, a, b, A_log, dt_bias, state, out, seq_read_slot, seq_phys_slot, seq_span, p, sm_qk, sm_ab, tgp, tid);
}

kernel void nc_gdp_recur_fast_ragged_f16(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    const device uint *seq_read_slot [[buffer(7)]],
    const device uint *seq_phys_slot [[buffer(8)]],
    const device uint2 *seq_span [[buffer(9)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 sm_qk[4][4][32];
    threadgroup float sm_ab[4][4];
    nc_gdp_recur_fast_ragged_impl<true>(norm_qkv, a, b, A_log, dt_bias, state, out, seq_read_slot, seq_phys_slot, seq_span, p, sm_qk, sm_ab, tgp, tid);
}

// 17n. Flatten Active MoE Groups into (ag, m_beg, m_end) Tile Records for Prefill Load Balance
// buf0: active_eids (active_eids[E]=n_active), buf1: group_off (uint[E+1]), buf2: tile_recs (uint4[max_tiles + 1])
// u0=E, u1=BM. grid=(1, 1, 1), tg=(256, 1, 1)
kernel void nc_moe_build_tile_recs(
    const device int *active_eids [[buffer(0)]],
    const device uint *group_off [[buffer(1)]],
    device uint4 *tile_recs [[buffer(2)]],
    device uint *ind_args [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint E = p.u[0];
    uint BM = p.u[1];
    uint n_act = uint(active_eids[E]);
    threadgroup uint sg_tot[8];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint g_tiles = 0u;

    for (uint base = 0u; base < n_act; base += 256u) {
        uint ag = base + tid;
        uint c = (ag < n_act) ? (group_off[ag + 1u] - group_off[ag]) : 0u;
        uint nt = (c == 0u) ? 0u : ((c + BM - 1u) / BM);
        uint sg_pre = simd_prefix_exclusive_sum(nt);
        uint sg_sum = simd_sum(nt);
        if (lane == 0u) sg_tot[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk_pre = 0u, blk_sum = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            uint v = sg_tot[j];
            if (j < sg) blk_pre += v;
            blk_sum += v;
        }
        uint out0 = g_tiles + blk_pre + sg_pre;
        uint g_beg = (ag < n_act) ? group_off[ag] : 0u;
        uint g_end = g_beg + c;
        for (uint ti = 0u; ti < nt; ++ti) {
            uint pos = out0 + ti;
            uint tb = g_beg + ti * BM;
            tile_recs[pos + 1u] = uint4(ag, tb, min(g_end, tb + BM), 0u);
        }
        g_tiles += blk_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        tile_recs[0] = uint4(g_tiles, 0u, 0u, 0u);
        if (p.u[2] != 0u) {
            uint gy = (g_tiles > 0u) ? g_tiles : 1u;
            ind_args[0] = p.u[2]; ind_args[1] = gy; ind_args[2] = 1u; ind_args[3] = 0u;
            ind_args[4] = p.u[3]; ind_args[5] = gy; ind_args[6] = 1u; ind_args[7] = 0u;
        }
    }
}

// ---- 19b. Gather BF16 MoE Latent Activations into Contiguous FP16 Grouped Layout ----
// buf0: X (bfloat[T, K]), buf1: pair_tok (uint[T*topk]), buf2: out_half (half[T*topk, K])
// u0=total_pairs (T*topk), u1=K (multiple of 8). grid=(ceilDiv(total_pairs*(K/8), 256), 1, 1), tg=(256, 1, 1)
kernel void nc_moe_gather_x_half(
    const device bfloat *X [[buffer(0)]],
    const device uint *pair_tok [[buffer(1)]],
    device half *out_half [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total_pairs = p.u[0];
    const uint K = p.u[1];
    const uint k_vecs = K >> 3u;
    if (k_vecs == 0u) return;
    const uint pos = gid / k_vecs;
    if (pos >= total_pairs) return;
    const uint k8 = gid - pos * k_vecs;
    const uint tok = pair_tok[pos];
    const uint4 v = *reinterpret_cast<const device uint4 *>(X + ulong(tok) * ulong(K) + ulong(k8) * 8ul);
    const float4 f0 = clamp(float4(as_type<bfloat4>(v.xy)), -65504.0f, 65504.0f);
    const float4 f1 = clamp(float4(as_type<bfloat4>(v.zw)), -65504.0f, 65504.0f);
    *reinterpret_cast<device uint4 *>(out_half + ulong(pos) * ulong(K) + ulong(k8) * 8ul) =
        uint4(as_type<uint2>(half4(f0)), as_type<uint2>(half4(f1)));
}

// ---- 19c. Parallel Read-Only-State GDP Conv1D + SiLU + FP32 Q/K L2Norm (T >= 16, !is_verify) ----
// grid=(H + H*hh + ceilDiv(v_dim, 128), ceilDiv(T, 8), 1), tg=(128, 1, 1)
kernel void nc_gdp_conv_parallel(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    const device bfloat *conv_state [[buffer(6)]],
    device float *out_qkv [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint T = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint read_slot = p.u[5];
    const float q_scale = as_type<float>(p.u[7]);
    const float eps = as_type<float>(p.u[8]);

    const uint b = tgp.x;
    const uint t0 = tgp.y * 8u;
    if (t0 >= T) return;
    const uint t_end = min(t0 + 8u, T);

    const uint q_dim = H * dk;
    const uint k_dim = H * hh * dk;
    const uint v_dim = H * hh * dv;
    const uint C = q_dim + k_dim + v_dim;
    const uint n_qk_blocks = H + H * hh;

    if (b < n_qk_blocks) {
        const bool is_q = (b < H);
        const uint d = tid;
        const bool active = (d < dk);
        const uint in_col = is_q ? (b * dk + d) : ((b - H) * dk + d);
        const ulong c = is_q ? ulong(in_col) : (ulong(q_dim) + in_col);
        const device bfloat *in_src = is_q ? in_q : in_k;
        const uint in_stride = is_q ? q_dim : k_dim;
        const float scale = is_q ? q_scale : 1.0f;

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (active) {
            const device bfloat *wrow = (is_q ? w_q : w_k) + ulong(in_col) * 4u;
            w0 = float(wrow[0]); w1 = float(wrow[1]); w2 = float(wrow[2]); w3 = float(wrow[3]);
            if (t0 == 0u) {
                const ulong rs_base = ulong(read_slot) * 3u * C + c;
                h0 = float(conv_state[rs_base]);
                h1 = float(conv_state[rs_base + C]);
                h2 = float(conv_state[rs_base + 2u * C]);
            } else {
                h0 = float(in_src[ulong(t0 - 3u) * in_stride + in_col]);
                h1 = float(in_src[ulong(t0 - 2u) * in_stride + in_col]);
                h2 = float(in_src[ulong(t0 - 1u) * in_stride + in_col]);
            }
        }

        threadgroup float sm[4];
        const uint sg = tid >> 5u;
        const uint lane = tid & 31u;
        for (uint t = t0; t < t_end; ++t) {
            float act = 0.0f;
            if (active) {
                const float x = float(in_src[ulong(t) * in_stride + in_col]);
                const float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
                act = float(bfloat(y / (1.0f + exp(-y))));
                h0 = h1; h1 = h2; h2 = x;
            }
            const float ss = simd_sum(act * act);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_ss = sm[0] + sm[1] + sm[2] + sm[3];
            const float inv = rsqrt(tot_ss + eps) * scale;
            if (active) {
                out_qkv[ulong(t) * C + c] = act * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint vb = b - n_qk_blocks;
        const uint in_col = vb * 128u + tid;
        if (in_col >= v_dim) return;
        const ulong c = ulong(q_dim) + k_dim + in_col;
        const device bfloat *wrow = w_v + ulong(in_col) * 4u;
        const float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
        float h0, h1, h2;
        if (t0 == 0u) {
            const ulong rs_base = ulong(read_slot) * 3u * C + c;
            h0 = float(conv_state[rs_base]);
            h1 = float(conv_state[rs_base + C]);
            h2 = float(conv_state[rs_base + 2u * C]);
        } else {
            h0 = float(in_v[ulong(t0 - 3u) * v_dim + in_col]);
            h1 = float(in_v[ulong(t0 - 2u) * v_dim + in_col]);
            h2 = float(in_v[ulong(t0 - 1u) * v_dim + in_col]);
        }
        for (uint t = t0; t < t_end; ++t) {
            const float x = float(in_v[ulong(t) * v_dim + in_col]);
            const float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out_qkv[ulong(t) * C + c] = float(bfloat(y / (1.0f + exp(-y))));
            h0 = h1; h1 = h2; h2 = x;
        }
    }
}

// ---- 19d. GDP Conv1D Tail State Saver (runs in parallel with nc_gdp_recur_wy8) ----
// buf3=in_q, buf4=in_k, buf5=in_v, buf6=conv_state; u0=T (>=3), u1=q_dim, u2=k_dim, u3=v_dim, u4=read_slot
// grid=(ceilDiv(C, 256), 1, 1), tg=(256, 1, 1)
kernel void nc_gdp_conv_save_tail(
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    const uint T = p.u[0];
    const uint q_dim = p.u[1];
    const uint k_dim = p.u[2];
    const uint v_dim = p.u[3];
    const uint read_slot = p.u[4];
    const uint C = q_dim + k_dim + v_dim;
    if (T < 3u || gid >= C) return;

    const device bfloat *src;
    uint col, stride;
    if (gid < q_dim) {
        src = in_q; col = gid; stride = q_dim;
    } else if (gid < q_dim + k_dim) {
        src = in_k; col = gid - q_dim; stride = k_dim;
    } else {
        src = in_v; col = gid - q_dim - k_dim; stride = v_dim;
    }
    const ulong rs_base = ulong(read_slot) * 3u * C + gid;
    conv_state[rs_base] = src[ulong(T - 3u) * stride + col];
    conv_state[rs_base + C] = src[ulong(T - 2u) * stride + col];
    conv_state[rs_base + 2u * C] = src[ulong(T - 1u) * stride + col];
}

// ---- 19e. 1-Wave DB=32 TB=8 FP32-SRAM GDP Recurrence (dk=128, hh=3, dv%32==0) ----
// Exact same buffers [0..6] and u[0..7] as nc_gdp_recur_fast.
// grid=(H, dv/32, 1), tg=(256, 1, 1) (8 SGs/TG, 8 lanes/v-row, 32 v-rows/TG, 20,608 B TG SRAM).
template <bool STATE_F16>
static inline void nc_gdp_recur_wy8_impl(
    const device float *norm_qkv,
    const device bfloat *a,
    const device bfloat *b,
    const device uchar *A_log,
    const device uchar *dt_bias,
    device uchar *state_raw,
    device bfloat *out,
    constant NCParams &p,
    threadgroup float (*k_s)[3][128],
    threadgroup float (*q_s)[128],
    threadgroup float (*v_s)[3][32],
    threadgroup float (*sc_s)[4],
    threadgroup float (*y_s)[32],
    uint2 tgp,
    uint lid)
{
    constexpr uint TB = 8u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;

    const uint T = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint read_slot = p.u[5];
    const bool is_f32_sc = (p.u[7] != 0u);

    const uint h = tgp.x;
    const uint v0 = tgp.y * DB;
    if (T == 0u || h >= H || dk != DK || hh != HS || (dv & (DB - 1u)) != 0u || v0 >= dv) return;

    const uint q_dim = H * DK;
    const uint k_dim = H * HS * DK;
    const uint v_dim = H * HS * dv;
    const ulong C = ulong(q_dim) + ulong(k_dim) + ulong(v_dim);
    const ulong st_stride = ulong(H) * ulong(dv) * ulong(DK);

    const uint v_loc = lid >> 3u;
    const uint l8 = lid & 7u;

    const float neg_exp_a = -exp(nc_ld_scalar(A_log, h, is_f32_sc));
    const float dtb = nc_ld_scalar(dt_bias, h, is_f32_sc);

    const ulong row_off = ulong(read_slot) * st_stride + (ulong(h) * ulong(dv) + ulong(v0 + v_loc)) * ulong(DK);
    float4 st[4];
    if (STATE_F16) {
        device half4 *st_rowh = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st[i] = float4(st_rowh[l8 + 8u * i]);
    } else {
        device float4 *st_row4 = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st[i] = st_row4[l8 + 8u * i];
    }

    for (uint t0 = 0u; t0 < T; t0 += TB) {
        const uint tt = min(TB, T - t0);

        const uint k_vecs = tt * HS * 32u;
        for (uint idx = lid; idx < k_vecs; idx += 256u) {
            const uint r = idx / (HS * 32u);
            const uint rem = idx - r * (HS * 32u);
            const uint j = rem >> 5u;
            const uint c4 = rem & 31u;
            const device float *kp = norm_qkv + ulong(t0 + r) * C + ulong(q_dim) + (ulong(h) * HS + j) * DK;
            reinterpret_cast<threadgroup float4 *>(k_s[r][j])[c4] = reinterpret_cast<const device float4 *>(kp)[c4];
        }

        const uint q_vecs = tt * 32u;
        for (uint idx = lid; idx < q_vecs; idx += 256u) {
            const uint r = idx >> 5u;
            const uint c4 = idx & 31u;
            const device float *qp = norm_qkv + ulong(t0 + r) * C + ulong(h) * DK;
            reinterpret_cast<threadgroup float4 *>(q_s[r])[c4] = reinterpret_cast<const device float4 *>(qp)[c4];
        }

        const uint v_elems = tt * HS * DB;
        for (uint idx = lid; idx < v_elems; idx += 256u) {
            const uint r = idx / (HS * DB);
            const uint rem = idx - r * (HS * DB);
            const uint j = rem >> 5u;
            const uint c = rem & 31u;
            v_s[r][j][c] = norm_qkv[ulong(t0 + r) * C + ulong(q_dim) + ulong(k_dim) + (ulong(h) * HS + j) * ulong(dv) + ulong(v0 + c)];
        }

        if (lid < tt) {
            const uint t = t0 + lid;
            const float x = float(a[ulong(t) * H + h]) + dtb;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            sc_s[lid][0] = exp(neg_exp_a * sp);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < HS; ++j) {
                const float bv = float(b[ulong(t) * (H * HS) + ulong(h) * HS + j]);
                sc_s[lid][1u + j] = 1.0f / (1.0f + exp(-bv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < tt; ++r) {
            const float alpha = sc_s[r][0];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) st[i] *= alpha;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < HS; ++j) {
                const threadgroup float4 *k4 = reinterpret_cast<const threadgroup float4 *>(k_s[r][j]);
                const float4 k0 = k4[l8];
                const float4 k1 = k4[l8 + 8u];
                const float4 k2 = k4[l8 + 16u];
                const float4 k3 = k4[l8 + 24u];
                const float dk_sum = dot(st[0], k0) + dot(st[1], k1) + dot(st[2], k2) + dot(st[3], k3);
                const float d = nc_reduce8(dk_sum);
                const float delta = (v_s[r][j][v_loc] - d) * sc_s[r][1u + j];
                st[0] = fma(k0, delta, st[0]);
                st[1] = fma(k1, delta, st[1]);
                st[2] = fma(k2, delta, st[2]);
                st[3] = fma(k3, delta, st[3]);
            }

            const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(q_s[r]);
            const float q_sum = dot(st[0], q4[l8]) + dot(st[1], q4[l8 + 8u]) +
                                dot(st[2], q4[l8 + 16u]) + dot(st[3], q4[l8 + 24u]);
            const float y = nc_reduce8(q_sum);
            if (l8 == 0u) y_s[r][v_loc] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < tt * DB) {
            const uint r = lid >> 5u;
            const uint c = lid & 31u;
            out[(ulong(t0 + r) * H + h) * ulong(dv) + ulong(v0 + c)] = bfloat(y_s[r][c]);
        }
        if (t0 + TB < T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (STATE_F16) {
        device half4 *st_rowh = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st_rowh[l8 + 8u * i] = half4(clamp(st[i], -65504.0f, 65504.0f));
    } else {
        device float4 *st_row4 = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(state_raw) + row_off);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) st_row4[l8 + 8u * i] = st[i];
    }
}

kernel void nc_gdp_recur_wy8(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup float k_s[8][3][128];
    alignas(16) threadgroup float q_s[8][128];
    threadgroup float v_s[8][3][32];
    threadgroup float sc_s[8][4];
    threadgroup float y_s[8][32];
    nc_gdp_recur_wy8_impl<false>(norm_qkv, a, b, A_log, dt_bias, state, out, p, k_s, q_s, v_s, sc_s, y_s, tgp, lid);
}

kernel void nc_gdp_recur_wy8_f16(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup float k_s[8][3][128];
    alignas(16) threadgroup float q_s[8][128];
    threadgroup float v_s[8][3][32];
    threadgroup float sc_s[8][4];
    threadgroup float y_s[8][32];
    nc_gdp_recur_wy8_impl<true>(norm_qkv, a, b, A_log, dt_bias, state, out, p, k_s, q_s, v_s, sc_s, y_s, tgp, lid);
}

// ---- 20. GPU Byte Copy (16B-aligned staging slab builder for unaligned shards) ----
// buf0: src, buf1: dst; u0=nbytes_lo, u1=nbytes_hi
kernel void nc_copy_bytes(
    const device uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong nbytes = ulong(p.u[0]) | (ulong(p.u[1]) << 32u);
    const ulong idx = ulong(gid) * 16ul;
    if (idx >= nbytes) return;
    if (((((ulong)src) | ((ulong)dst)) & 15ul) == 0ul && idx + 16ul <= nbytes) {
        *reinterpret_cast<device uint4 *>(dst + idx) = *reinterpret_cast<const device uint4 *>(src + idx);
    } else {
        for (uint i = 0u; i < 16u && idx + i < nbytes; ++i) {
            dst[idx + i] = src[idx + i];
        }
    }
}

// ---- 21. Q8 Affine gs=64 Embedding + Wide Residual Init ----
// buf0: tokens, buf1: emb_w (uchar[V, dim]), buf2: streams (float[T, S, dim]),
// buf3: emb_s (bfloat[V, dim/64]), buf4: emb_b (bfloat[V, dim/64]); u0=T, u1=dim, u2=nS
kernel void nc_embed_wide_init_q8(
    const device int *tokens [[buffer(0)]],
    const device uchar *emb_w [[buffer(1)]],
    device float *streams [[buffer(2)]],
    const device bfloat *emb_s [[buffer(3)]],
    const device bfloat *emb_b [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    const uint T = p.u[0];
    const uint dim = p.u[1];
    const uint nS = p.u[2];
    const uint vocab = p.u[3];
    if (t >= T || d >= dim) return;
    const int tok = tokens[t];
    float v = 0.0f;
    if (tok >= 0 && uint(tok) < vocab) {
        const ulong g = ulong(d >> 6u);
        const ulong sb_idx = ulong(tok) * ulong(dim >> 6u) + g;
        const float q = float(emb_w[ulong(tok) * ulong(dim) + ulong(d)]);
        v = fma(q, float(emb_s[sb_idx]), float(emb_b[sb_idx]));
    }
    for (uint s = 0u; s < nS; ++s) {
        streams[(ulong(t) * nS + s) * dim + d] = v;
    }
}

// ---- 22. Q8 Affine gs=64 MTP Input Builder ----
// buf0: tokens, buf1: emb_w, buf2: h_in, buf3: norm_e, buf4: norm_h, buf5: out,
// buf6: emb_s, buf7: emb_b; u0=T, u1=dim, u2=eps_bits
kernel void nc_concat_eh_rmsnorm_q8(
    const device int *tokens [[buffer(0)]],
    const device uchar *emb_w [[buffer(1)]],
    const device bfloat *h_in [[buffer(2)]],
    const device bfloat *norm_e [[buffer(3)]],
    const device bfloat *norm_h [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    const device bfloat *emb_s [[buffer(6)]],
    const device bfloat *emb_b [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = tgp.x;
    const uint part = tgp.y;
    const uint T = p.u[0];
    const uint dim = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const uint vocab = p.u[3];
    if (t >= T) return;

    threadgroup float smem[8];
    const uint groups = dim >> 6u;
    const int tok = (part == 0u) ? tokens[t] : 0;
    const bool tok_ok = (part != 0u) || (tok >= 0 && uint(tok) < vocab);
    const device uchar *ew = (part == 0u && tok_ok) ? (emb_w + ulong(tok) * ulong(dim)) : nullptr;
    const device bfloat *es = (part == 0u && tok_ok) ? (emb_s + ulong(tok) * ulong(groups)) : nullptr;
    const device bfloat *eb = (part == 0u && tok_ok) ? (emb_b + ulong(tok) * ulong(groups)) : nullptr;
    const device bfloat *src = (part == 1u) ? (h_in + ulong(t) * ulong(dim)) : nullptr;
    const device bfloat *nw = (part == 0u) ? norm_e : norm_h;

    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v;
        if (part == 0u) {
            if (tok_ok) {
                const uint g = d >> 6u;
                v = fma(float(ew[d]), float(es[g]), float(eb[g]));
            } else {
                v = 0.0f;
            }
        } else {
            v = float(src[d]);
        }
        ss = fma(v, v, ss);
    }
    const float total_ss = blockgroup_sum(ss, tid, smem);
    const float rstd = rsqrt(total_ss / float(dim) + eps);
    device bfloat *dst = out + ulong(t) * (2ul * ulong(dim)) + ulong(part) * ulong(dim);
    for (uint d = tid; d < dim; d += 256u) {
        float v;
        if (part == 0u) {
            if (tok_ok) {
                const uint g = d >> 6u;
                v = fma(float(ew[d]), float(es[g]), float(eb[g]));
            } else {
                v = 0.0f;
            }
        } else {
            v = float(src[d]);
        }
        dst[d] = bfloat(v * rstd * float(nw[d]));
    }
}

// ---- 23. Q8 Affine gs=64 FP16-0x6400 GEMV / Head / Multi-Row Verify ----
// buf0: X (bfloat[T, K]), buf1: W (uchar[N, K]), buf2: Y (uchar*),
// buf3: S (bfloat[N, K/64]), buf4: B (bfloat[N, K/64])
// u0=T, u1=N, u2=K, u3=act_mode, u4=clamp_bits, u5=out_f32
template <bool XAl16>
inline void nc_q8_load_x16(const device bfloat *xp,
                           thread float2 (&xv_ev)[4],
                           thread float2 (&xv_od)[4],
                           thread float &xsum) {
    float4 v0, v1, v2, v3;
    if (XAl16) {
        const device uint4 *u = reinterpret_cast<const device uint4 *>(xp);
        const uint4 a = u[0];
        const uint4 b = u[1];
        v0 = float4(as_type<bfloat4>(a.xy));
        v1 = float4(as_type<bfloat4>(a.zw));
        v2 = float4(as_type<bfloat4>(b.xy));
        v3 = float4(as_type<bfloat4>(b.zw));
    } else {
        v0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
        v1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        v2 = float4(float(xp[8]), float(xp[9]), float(xp[10]), float(xp[11]));
        v3 = float4(float(xp[12]), float(xp[13]), float(xp[14]), float(xp[15]));
    }
    xv_ev[0] = float2(v0.x, v0.z); xv_od[0] = float2(v0.y, v0.w);
    xv_ev[1] = float2(v1.x, v1.z); xv_od[1] = float2(v1.y, v1.w);
    xv_ev[2] = float2(v2.x, v2.z); xv_od[2] = float2(v2.y, v2.w);
    xv_ev[3] = float2(v3.x, v3.z); xv_od[3] = float2(v3.y, v3.w);
    const float s0 = (v0.x + v0.z) + (v1.x + v1.z) + (v2.x + v2.z) + (v3.x + v3.z);
    const float s1 = (v0.y + v0.w) + (v1.y + v1.w) + (v2.y + v2.w) + (v3.y + v3.w);
    xsum = s0 + s1;
}

inline float nc_q8_dot16(uint4 cw, thread const float2 (&xv_ev)[4], thread const float2 (&xv_od)[4]) {
    const uint w[4] = {cw.x, cw.y, cw.z, cw.w};
    float2 acc = float2(0.0f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const half2 ev = as_type<half2>((w[i] & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        const half2 od = as_type<half2>(((w[i] >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        acc = fma(float2(ev), xv_ev[i], acc);
        acc = fma(float2(od), xv_od[i], acc);
    }
    return acc.x + acc.y;
}

inline void nc_q8_store(device uchar *Y, ulong out_idx, float v, uint act_mode, float clamp_scale, bool out_f32) {
    if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
    if (out_f32) reinterpret_cast<device float *>(Y)[out_idx] = v;
    else         reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
}

// T=1 split-K=2 trunk GEMV: grid=(N, 1, 1), tg=(64, 1, 1) (2 SGs/TG, 1 row/TG)
kernel void nc_q8_gemv_r1_sk2(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    if (row >= N || K == 0u || (K & 63u) != 0u) return;
    const uint segs = K >> 4u;
    const uint groups = K >> 6u;
    const device uchar *wr = W + ulong(row) * ulong(K);
    const device bfloat *sr = S + ulong(row) * ulong(groups);
    const device bfloat *br = B + ulong(row) * ulong(groups);
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al16 = ((((ulong)wr) & 15ul) == 0ul);

    float acc = 0.0f;
    for (uint seg_base = sg * 32u; seg_base < segs; seg_base += 64u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const uint g = seg >> 2u;
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            if (x_al16) nc_q8_load_x16<true>(X + seg * 16u, xv_ev, xv_od, xsum);
            else        nc_q8_load_x16<false>(X + seg * 16u, xv_ev, xv_od, xsum);
            uint4 cw;
            if (w_al16) {
                cw = *reinterpret_cast<const device uint4 *>(wr + ulong(seg) * 16ul);
            } else {
                const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wr + ulong(seg) * 16ul);
                cw = uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                           as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
            }
            const float d = nc_q8_dot16(cw, xv_ev, xv_od);
            acc = fma(sc, d, fma(bi, xsum, acc));
        }
    }
    threadgroup float red[2];
    const float ss = simd_sum(acc);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        nc_q8_store(Y, ulong(row), red[0] + red[1], p.u[3], as_type<float>(p.u[4]), p.u[5] != 0u);
    }
}

// T=1 LM head: grid=(ceilDiv(N, 4), 1, 1), tg=(128, 1, 1) (4 SGs/TG, 1 row/SG, 0 SMEM, 0 barriers)
kernel void nc_q8_head(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint row = tgid * 4u + sg;
    if (row >= N || K == 0u || (K & 63u) != 0u) return;
    const uint segs = K >> 4u;
    const uint groups = K >> 6u;
    const device uchar *wr = W + ulong(row) * ulong(K);
    const device bfloat *sr = S + ulong(row) * ulong(groups);
    const device bfloat *br = B + ulong(row) * ulong(groups);
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al16 = ((((ulong)wr) & 15ul) == 0ul);

    float acc = 0.0f;
    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const uint g = seg >> 2u;
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            if (x_al16) nc_q8_load_x16<true>(X + seg * 16u, xv_ev, xv_od, xsum);
            else        nc_q8_load_x16<false>(X + seg * 16u, xv_ev, xv_od, xsum);
            uint4 cw;
            if (w_al16) {
                cw = *reinterpret_cast<const device uint4 *>(wr + ulong(seg) * 16ul);
            } else {
                const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wr + ulong(seg) * 16ul);
                cw = uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                           as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
            }
            const float d = nc_q8_dot16(cw, xv_ev, xv_od);
            acc = fma(sc, d, fma(bi, xsum, acc));
        }
    }
    const float v = simd_sum(acc);
    if (lane == 0u) {
        nc_q8_store(Y, ulong(row), v, p.u[3], as_type<float>(p.u[4]), p.u[5] != 0u);
    }
}

template <uint Rows, bool XAl16, bool WAl16>
inline void nc_q8_gemv_m2to4_tile(
    const device bfloat *X,
    const device uchar *W,
    device uchar *Y,
    const device bfloat *S,
    const device bfloat *B,
    constant NCParams &p,
    uint row,
    uint t0,
    uint lane)
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint segs = K >> 4u;
    const uint groups = K >> 6u;
    const device uchar *wr = W + ulong(row) * ulong(K);
    const device bfloat *sr = S + ulong(row) * ulong(groups);
    const device bfloat *br = B + ulong(row) * ulong(groups);
    const device bfloat *x_base = X + ulong(t0) * ulong(K);

    float acc[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) acc[t] = 0.0f;

    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const uint g = seg >> 2u;
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            uint4 cw;
            if (WAl16) {
                cw = *reinterpret_cast<const device uint4 *>(wr + ulong(seg) * 16ul);
            } else {
                const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wr + ulong(seg) * 16ul);
                cw = uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                           as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
            }
            float2 xv_ev[4], xv_od[4];
            float xsum;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                nc_q8_load_x16<XAl16>(x_base + ulong(t) * ulong(K) + ulong(seg) * 16ul, xv_ev, xv_od, xsum);
                const float d = nc_q8_dot16(cw, xv_ev, xv_od);
                acc[t] = fma(sc, d, fma(bi, xsum, acc[t]));
            }
        }
    }
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0u) {
            nc_q8_store(Y, ulong(t0 + t) * ulong(N) + ulong(row), v, act_mode, clamp_scale, out_f32);
        }
    }
}

// Multi-row Q8 GEMV: grid=(ceilDiv(N, 4), ceilDiv(T, 8), 1), tg=(128, 1, 1) (4 SGs/TG, 1 row/SG)
kernel void nc_q8_gemv_m2to8(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint T = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint row = tgp.x * 4u + sg;
    const uint t0 = tgp.y * 8u;
    if (row >= N || t0 >= T || K == 0u || (K & 63u) != 0u) return;
    const uint rem = min(8u, T - t0);
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al16 = ((((ulong)W) & 15ul) == 0ul);
    if (x_al16 && w_al16) {
        switch (rem) {
            case 8u: nc_q8_gemv_m2to4_tile<8u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 7u: nc_q8_gemv_m2to4_tile<7u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 6u: nc_q8_gemv_m2to4_tile<6u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 5u: nc_q8_gemv_m2to4_tile<5u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 4u: nc_q8_gemv_m2to4_tile<4u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 3u: nc_q8_gemv_m2to4_tile<3u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            case 2u: nc_q8_gemv_m2to4_tile<2u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
            default: nc_q8_gemv_m2to4_tile<1u, true, true>(X, W, Y, S, B, p, row, t0, lane); break;
        }
    } else {
        switch (rem) {
            case 8u: nc_q8_gemv_m2to4_tile<8u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 7u: nc_q8_gemv_m2to4_tile<7u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 6u: nc_q8_gemv_m2to4_tile<6u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 5u: nc_q8_gemv_m2to4_tile<5u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 4u: nc_q8_gemv_m2to4_tile<4u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 3u: nc_q8_gemv_m2to4_tile<3u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            case 2u: nc_q8_gemv_m2to4_tile<2u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
            default: nc_q8_gemv_m2to4_tile<1u, false, false>(X, W, Y, S, B, p, row, t0, lane); break;
        }
    }
}

// Fused 4-way split Q8 decode: u0=T, u1=N_tot, u2=K, u3=n0, u4=n1, u5=n2, u6=n3
inline void nc_q8_split4_store(
    device bfloat *Y0, device bfloat *Y1, device bfloat *Y2, device bfloat *Y3,
    uint n0, uint n1, uint n2, uint n3, uint row, uint tok, float v)
{
    if (row < n0) {
        Y0[ulong(tok) * ulong(n0) + ulong(row)] = bfloat(v);
    } else if (row < n0 + n1) {
        Y1[ulong(tok) * ulong(n1) + ulong(row - n0)] = bfloat(v);
    } else if (row < n0 + n1 + n2) {
        Y2[ulong(tok) * ulong(n2) + ulong(row - n0 - n1)] = bfloat(v);
    } else {
        Y3[ulong(tok) * ulong(n3) + ulong(row - n0 - n1 - n2)] = bfloat(v);
    }
}

// T=1 fused 4-way split Q8: grid=(ceilDiv(N_tot, 4), 1, 1), tg=(128, 1, 1)
kernel void nc_q8_gemv_split4_t1(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device bfloat *Y0 [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    device bfloat *Y1 [[buffer(5)]],
    device bfloat *Y2 [[buffer(6)]],
    device bfloat *Y3 [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint row = tgid * 4u + sg;
    if (row >= N || K == 0u || (K & 63u) != 0u) return;
    const uint segs = K >> 4u;
    const uint groups = K >> 6u;
    const device uchar *wr = W + ulong(row) * ulong(K);
    const device bfloat *sr = S + ulong(row) * ulong(groups);
    const device bfloat *br = B + ulong(row) * ulong(groups);
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al16 = ((((ulong)wr) & 15ul) == 0ul);

    float acc = 0.0f;
    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const uint g = seg >> 2u;
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            if (x_al16) nc_q8_load_x16<true>(X + seg * 16u, xv_ev, xv_od, xsum);
            else        nc_q8_load_x16<false>(X + seg * 16u, xv_ev, xv_od, xsum);
            uint4 cw;
            if (w_al16) {
                cw = *reinterpret_cast<const device uint4 *>(wr + ulong(seg) * 16ul);
            } else {
                const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wr + ulong(seg) * 16ul);
                cw = uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                           as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
            }
            const float d = nc_q8_dot16(cw, xv_ev, xv_od);
            acc = fma(sc, d, fma(bi, xsum, acc));
        }
    }
    const float v = simd_sum(acc);
    if (lane == 0u) nc_q8_split4_store(Y0, Y1, Y2, Y3, p.u[3], p.u[4], p.u[5], p.u[6], row, 0u, v);
}

template <uint Rows, bool XAl16, bool WAl16>
inline void nc_q8_gemv_split4_tile(
    const device bfloat *X, const device uchar *W,
    device bfloat *Y0, device bfloat *Y1, device bfloat *Y2, device bfloat *Y3,
    const device bfloat *S, const device bfloat *B,
    constant NCParams &p, uint row, uint t0, uint lane)
{
    const uint K = p.u[2];
    const uint segs = K >> 4u;
    const uint groups = K >> 6u;
    const device uchar *wr = W + ulong(row) * ulong(K);
    const device bfloat *sr = S + ulong(row) * ulong(groups);
    const device bfloat *br = B + ulong(row) * ulong(groups);
    const device bfloat *x_base = X + ulong(t0) * ulong(K);

    float acc[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) acc[t] = 0.0f;

    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const uint g = seg >> 2u;
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            uint4 cw;
            if (WAl16) {
                cw = *reinterpret_cast<const device uint4 *>(wr + ulong(seg) * 16ul);
            } else {
                const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wr + ulong(seg) * 16ul);
                cw = uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                           as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
            }
            float2 xv_ev[4], xv_od[4];
            float xsum;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                nc_q8_load_x16<XAl16>(x_base + ulong(t) * ulong(K) + ulong(seg) * 16ul, xv_ev, xv_od, xsum);
                const float d = nc_q8_dot16(cw, xv_ev, xv_od);
                acc[t] = fma(sc, d, fma(bi, xsum, acc[t]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0u) nc_q8_split4_store(Y0, Y1, Y2, Y3, p.u[3], p.u[4], p.u[5], p.u[6], row, t0 + t, v);
    }
}

// T=2..8 fused 4-way split Q8: grid=(ceilDiv(N_tot, 4), ceilDiv(T, 8), 1), tg=(128, 1, 1)
kernel void nc_q8_gemv_m2to8_split4(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device bfloat *Y0 [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    device bfloat *Y1 [[buffer(5)]],
    device bfloat *Y2 [[buffer(6)]],
    device bfloat *Y3 [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint T = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint row = tgp.x * 4u + sg;
    const uint t0 = tgp.y * 8u;
    if (row >= N || t0 >= T || K == 0u || (K & 63u) != 0u) return;
    const uint rem = min(8u, T - t0);
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al16 = ((((ulong)W) & 15ul) == 0ul);
    if (x_al16 && w_al16) {
        switch (rem) {
            case 8u: nc_q8_gemv_split4_tile<8u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 7u: nc_q8_gemv_split4_tile<7u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 6u: nc_q8_gemv_split4_tile<6u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 5u: nc_q8_gemv_split4_tile<5u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 4u: nc_q8_gemv_split4_tile<4u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 3u: nc_q8_gemv_split4_tile<3u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 2u: nc_q8_gemv_split4_tile<2u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            default: nc_q8_gemv_split4_tile<1u, true, true>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
        }
    } else {
        switch (rem) {
            case 8u: nc_q8_gemv_split4_tile<8u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 7u: nc_q8_gemv_split4_tile<7u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 6u: nc_q8_gemv_split4_tile<6u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 5u: nc_q8_gemv_split4_tile<5u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 4u: nc_q8_gemv_split4_tile<4u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 3u: nc_q8_gemv_split4_tile<3u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            case 2u: nc_q8_gemv_split4_tile<2u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
            default: nc_q8_gemv_split4_tile<1u, false, false>(X, W, Y0, Y1, Y2, Y3, S, B, p, row, t0, lane); break;
        }
    }
}

// ---- 24. Dynamic Per-Group-64 Symmetric INT8 Activation Quantizer (W8A8 Stage A) ----
// buf0: X (bfloat[T, K]), buf5: qa (signed char[T, K]),
// buf6: sa (float[K/64, sa_stride]), buf7: ra (short[K/64, sa_stride])
// u0=T, u1=K, u2=sa_stride; grid=(ceilDiv(T*(K/64), 8), 1, 1), tg=(256, 1, 1)
kernel void nc_a8_quant_g64(
    const device bfloat *X [[buffer(0)]],
    device signed char *qa [[buffer(5)]],
    device float *sa [[buffer(6)]],
    device short *ra [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint T = p.u[0];
    const uint K = p.u[1];
    const uint sa_stride = p.u[2];
    if (T == 0u || K == 0u || (K & 63u) != 0u || sa_stride < T) return;
    const uint groups = K >> 6u;
    const ulong sg_global = ulong(tgid) * 8ul + ulong(sg);
    const ulong total_sg = ulong(T) * ulong(groups);
    if (sg_global >= total_sg) return;

    const uint r = uint(sg_global / ulong(groups));
    const uint g = uint(sg_global - ulong(r) * ulong(groups));
    const ulong x_off = ulong(r) * ulong(K) + ulong(g) * 64ul + ulong(lane) * 2ul;
    const float x0 = float(X[x_off]);
    const float x1 = float(X[x_off + 1ul]);

    const float amax = simd_max(max(fabs(x0), fabs(x1)));
    const bool has_bad = simd_any(!isfinite(x0) || !isfinite(x1));
    const bool finite_nz = !has_bad && (amax > 0.0f) && isfinite(amax);
    const float inv_raw = finite_nz ? (127.0f / amax) : 0.0f;
    const bool ok = finite_nz && isfinite(inv_raw);
    const float scale = ok ? (amax / 127.0f) : 0.0f;
    const float inv_s = ok ? inv_raw : 0.0f;

    const int q0 = ok ? int(clamp(rint(x0 * inv_s), -127.0f, 127.0f)) : 0;
    const int q1 = ok ? int(clamp(rint(x1 * inv_s), -127.0f, 127.0f)) : 0;

    const ushort packed = ushort(uint(uchar(q0 & 0xff)) | (uint(uchar(q1 & 0xff)) << 8u));
    *reinterpret_cast<device ushort *>(qa + x_off) = packed;

    const int rsum = simd_sum(q0 + q1);
    if (lane == 0u) {
        const ulong m_idx = ulong(g) * ulong(sa_stride) + ulong(r);
        sa[m_idx] = scale;
        ra[m_idx] = short(rsum);
    }
}

// ---- 25. CLS Stage-1 Telemetry Kernel ----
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
