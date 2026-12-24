// Pure MSL 3.2 kernel suite for LFM3-1.7B, LFM3-VL-2B, Batched/Cascade, and Tree-DFlash2.
// FireLang buffer ABI: LfmParams is always bound at [[buffer(11)]]; data buffers use [[buffer(0)]]..[[buffer(10)]].
// BF16 weights and metadata are decoded manually via ushort bit-shifts and encoded via RNE.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct LfmParams {
    uint u[64];
};

// ---- Scalar / BF16 / Activation / Safe-Load Helpers -------------------------

inline float lfm_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline ushort lfm_f32_to_bf16_rne(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

inline float lfm_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float lfm_silu(float x) {
    return x * lfm_sigmoid(x);
}

inline uint lfm_ld_u32_u(const device uchar *p, ulong byte_off) {
    const device uchar *q = p + byte_off;
    return uint(q[0]) | (uint(q[1]) << 8u) | (uint(q[2]) << 16u) | (uint(q[3]) << 24u);
}

inline uint2 lfm_ld_u2_safe(const device uchar *p, ulong byte_off) {
    const ulong addr = ulong(p) + byte_off;
    if ((addr & 7ul) == 0ul) {
        return *reinterpret_cast<const device uint2 *>(p + byte_off);
    }
    if ((addr & 3ul) == 0ul) {
        const device uint *q = reinterpret_cast<const device uint *>(p + byte_off);
        return uint2(q[0], q[1]);
    }
    return uint2(lfm_ld_u32_u(p, byte_off), lfm_ld_u32_u(p, byte_off + 4ul));
}

inline uint4 lfm_ld_u4_safe(const device uchar *p, ulong byte_off) {
    const ulong addr = ulong(p) + byte_off;
    if ((addr & 15ul) == 0ul) {
        return *reinterpret_cast<const device uint4 *>(p + byte_off);
    }
    if ((addr & 7ul) == 0ul) {
        const device uint2 *q = reinterpret_cast<const device uint2 *>(p + byte_off);
        return uint4(q[0], q[1]);
    }
    if ((addr & 3ul) == 0ul) {
        const device uint *q = reinterpret_cast<const device uint *>(p + byte_off);
        return uint4(q[0], q[1], q[2], q[3]);
    }
    return uint4(
        lfm_ld_u32_u(p, byte_off + 0ul),
        lfm_ld_u32_u(p, byte_off + 4ul),
        lfm_ld_u32_u(p, byte_off + 8ul),
        lfm_ld_u32_u(p, byte_off + 12ul));
}

inline uchar4 lfm_ld_uc4_safe(const device uchar *p, ulong byte_off) {
    const ulong addr = ulong(p) + byte_off;
    if ((addr & 3ul) == 0ul) {
        return *reinterpret_cast<const device uchar4 *>(p + byte_off);
    }
    const device uchar *q = p + byte_off;
    return uchar4(q[0], q[1], q[2], q[3]);
}

inline float4 lfm_ld_f4_safe(const device float *p, ulong elem_off) {
    const ulong addr = ulong(p + elem_off);
    if ((addr & 15ul) == 0ul) {
        return *reinterpret_cast<const device float4 *>(p + elem_off);
    }
    const device float *q = p + elem_off;
    return float4(q[0], q[1], q[2], q[3]);
}

inline float4 lfm_ld_bf16_4_safe(const device ushort *p, ulong elem_off) {
    const ulong addr = ulong(p + elem_off);
    if ((addr & 7ul) == 0ul) {
        ushort4 h = *reinterpret_cast<const device ushort4 *>(p + elem_off);
        return float4(
            lfm_bf16_to_f32(h.x),
            lfm_bf16_to_f32(h.y),
            lfm_bf16_to_f32(h.z),
            lfm_bf16_to_f32(h.w));
    }
    const device ushort *q = p + elem_off;
    return float4(
        lfm_bf16_to_f32(q[0]),
        lfm_bf16_to_f32(q[1]),
        lfm_bf16_to_f32(q[2]),
        lfm_bf16_to_f32(q[3]));
}

inline uint lfm_group_idx(uint k, uint group_size) {
    if (group_size == 64u) return k >> 6u;
    if (group_size == 32u) return k >> 5u;
    return k / group_size;
}

// Exact FP16 bit-cast Q4 nibble decode (0..15) with FP32 accumulation.
inline float2 lfm_q4_dot8_f2(uint w, float2 x04, float2 x15, float2 x26, float2 x37, float2 acc) {
    const uint wh = w >> 8u;
    acc = fma(float2(as_type<half2>((w  & 0x000f000fu) | 0x64006400u) - 1024.0h), x04, acc);
    acc = fma(float2(as_type<half2>((w  & 0x00f000f0u) | 0x54005400u) - 64.0h),   x15, acc);
    acc = fma(float2(as_type<half2>((wh & 0x000f000fu) | 0x64006400u) - 1024.0h), x26, acc);
    acc = fma(float2(as_type<half2>((wh & 0x00f000f0u) | 0x54005400u) - 64.0h),   x37, acc);
    return acc;
}

inline float lfm_q4_dot32_u4(
    uint4 cw,
    thread const float2 (&x04)[4],
    thread const float2 (&x15)[4],
    thread const float2 (&x26)[4],
    thread const float2 (&x37)[4]) {
    float2 acc = float2(0.0f);
    acc = lfm_q4_dot8_f2(cw.x, x04[0], x15[0], x26[0], x37[0], acc);
    acc = lfm_q4_dot8_f2(cw.y, x04[1], x15[1], x26[1], x37[1], acc);
    acc = lfm_q4_dot8_f2(cw.z, x04[2], x15[2], x26[2], x37[2], acc);
    acc = lfm_q4_dot8_f2(cw.w, x04[3], x15[3], x26[3], x37[3], acc);
    return acc.x + acc.y;
}

inline float lfm_q4_dot16_u2(
    uint2 cw,
    thread const float2 (&x04)[2],
    thread const float2 (&x15)[2],
    thread const float2 (&x26)[2],
    thread const float2 (&x37)[2]) {
    float2 acc = float2(0.0f);
    acc = lfm_q4_dot8_f2(cw.x, x04[0], x15[0], x26[0], x37[0], acc);
    acc = lfm_q4_dot8_f2(cw.y, x04[1], x15[1], x26[1], x37[1], acc);
    return acc.x + acc.y;
}

inline void lfm_online_update_f4(
    float score, float4 vv,
    thread float &m, thread float &l, thread float4 &o) {
    if (score > m) {
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - score);
        m = score;
        l = l * f + 1.0f;
        o = o * f + vv;
    } else if (isfinite(score) && isfinite(m)) {
        float es = metal::precise::exp(score - m);
        l += es;
        o += es * vv;
    }
}

inline float lfm_lse_diff(float lse_top, float lse_all) {
    if (lse_all == -INFINITY) return (lse_top == -INFINITY) ? 0.0f : -INFINITY;
    if (lse_all == INFINITY) return (lse_top == INFINITY) ? 0.0f : -INFINITY;
    if (lse_top == -INFINITY) return -INFINITY;
    return min(0.0f, lse_top - lse_all);
}

inline float lfm_logsumexp_arr(thread const float *vals, uint count) {
    float mx = -INFINITY;
    for (uint i = 0u; i < count; ++i) mx = max(mx, vals[i]);
    if (mx == -INFINITY) return -INFINITY;
    if (mx == INFINITY) return INFINITY;
    float s = 0.0f;
    for (uint i = 0u; i < count; ++i) {
        if (vals[i] > -INFINITY) s += metal::precise::exp(vals[i] - mx);
    }
    return (s > 0.0f) ? (mx + metal::precise::log(s)) : -INFINITY;
}

// Philox-4x32-10 deterministic RNG returning uniform float in [0, 1).
inline uint4 lfm_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) {
        uint hi0 = mulhi(M0, ctr.x);
        uint lo0 = M0 * ctr.x;
        uint hi1 = mulhi(M1, ctr.z);
        uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline float lfm_tg_max_256(float v, uint simd, uint lane, threadgroup float *sm) {
    v = simd_max(v);
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float w = (lane < 8u) ? sm[lane] : -INFINITY;
        w = simd_max(w);
        if (lane == 0u) sm[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float lfm_tg_sum_256(float v, uint simd, uint lane, threadgroup float *sm) {
    v = simd_sum(v);
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) sm[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ============================================================================
// 1. lfm_copy_bytes
// Buffers: 0=src(uchar), 1=dst(uchar), 11=LfmParams
// Params: u0=bytes, u1=srcOff, u2=dstOff
// Grid: (ceil(ceil(bytes / 4) / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_copy_bytes(
    const device uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong n = ulong(p.u[0]);
    const ulong base = ulong(gid) * 4ul;
    if (base >= n) return;
    const ulong s_off = ulong(p.u[1]) + base;
    const ulong d_off = ulong(p.u[2]) + base;
    const bool aligned = (base + 4ul <= n) &&
                         (((ulong(src) + s_off) & 3ul) == 0ul) &&
                         (((ulong(dst) + d_off) & 3ul) == 0ul);
    if (aligned) {
        *reinterpret_cast<device uint *>(dst + d_off) =
            *reinterpret_cast<const device uint *>(src + s_off);
    } else {
        for (ulong i = 0ul; i < 4ul && base + i < n; ++i) {
            dst[d_off + i] = src[s_off + i];
        }
    }
}

// ============================================================================
// 2. lfm_f32_to_bf16
// Buffers: 0=src(float), 1=dst(ushort), 11=LfmParams
// Params: u0=count, u1=srcElemOff, u2=dstElemOff
// Grid: (ceil(ceil(count / 4) / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_f32_to_bf16(
    const device float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong count = ulong(p.u[0]);
    const ulong base = ulong(gid) * 4ul;
    if (base >= count) return;
    const ulong s_off = ulong(p.u[1]) + base;
    const ulong d_off = ulong(p.u[2]) + base;
    const bool aligned = (base + 4ul <= count) &&
                         ((ulong(src + s_off) & 15ul) == 0ul) &&
                         ((ulong(dst + d_off) & 7ul) == 0ul);
    if (aligned) {
        const float4 v = *reinterpret_cast<const device float4 *>(src + s_off);
        *reinterpret_cast<device ushort4 *>(dst + d_off) = ushort4(
            lfm_f32_to_bf16_rne(v.x),
            lfm_f32_to_bf16_rne(v.y),
            lfm_f32_to_bf16_rne(v.z),
            lfm_f32_to_bf16_rne(v.w));
    } else {
        for (ulong i = 0ul; i < 4ul && base + i < count; ++i) {
            dst[d_off + i] = lfm_f32_to_bf16_rne(src[s_off + i]);
        }
    }
}

// ============================================================================
// 3. lfm_capture_rows
// Buffers: 0=src(float), 1=dst(float), 11=LfmParams
// Params: u0=rows, u1=H, u2=srcRowOff, u3=dstRowOff, u4=dstRowStride
// Grid: (ceil(H / 256), rows, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_capture_rows(
    const device float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint rows = p.u[0];
    const uint H = p.u[1];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= rows || c >= H) return;
    const ulong s_idx = (ulong(p.u[2]) + ulong(r)) * ulong(H) + ulong(c);
    const ulong d_idx = (ulong(p.u[3]) + ulong(r)) * ulong(p.u[4]) + ulong(c);
    dst[d_idx] = src[s_idx];
}

// ============================================================================
// 4. lfm_scatter_feats
// Buffers: 0=hidden(float), 1=feats(float), 2=pos_ids(uint), 11=LfmParams
// Params: u0=n_feats, u1=H, u2=srcOffFloats
// Grid: (ceil(H / 256), n_feats, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_scatter_feats(
    device float *hidden [[buffer(0)]],
    const device float *feats [[buffer(1)]],
    const device uint *pos_ids [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint n_feats = p.u[0];
    const uint H = p.u[1];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= n_feats || c >= H) return;
    const ulong dst_row = ulong(pos_ids[r]);
    const ulong src_idx = ulong(p.u[2]) + ulong(r) * ulong(H) + ulong(c);
    hidden[dst_row * ulong(H) + ulong(c)] = feats[src_idx];
}

// ============================================================================
// 5. lfm_embed_q4 (affine Q4 MLX layout: low nibble=2k, high nibble=2k+1)
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=tokens(uint), 4=out(float), 11=LfmParams
// Params: u0=M, u1=H, u2=group_size(32|64), u3=tokOff
// Grid: (ceil(H / 256), M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_embed_q4(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device uint *tokens [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint gs = p.u[2];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= M || c >= H || gs == 0u) return;
    const ulong tok = ulong(tokens[ulong(p.u[3]) + ulong(r)]);
    const ulong row_wb = ulong(H) >> 1u;
    const ulong ng = ulong(H) / ulong(gs);
    const uchar byte = W[tok * row_wb + ulong(c >> 1u)];
    const uint q = ((c & 1u) == 0u) ? (uint(byte) & 0xfu) : (uint(byte) >> 4u);
    const ulong g = ulong(lfm_group_idx(c, gs));
    const float sc = lfm_bf16_to_f32(S[tok * ng + g]);
    const float bi = lfm_bf16_to_f32(B[tok * ng + g]);
    out[ulong(r) * ulong(H) + ulong(c)] = fma(float(q), sc, bi);
}

// ============================================================================
// 6. lfm_embed_q8 (affine Q8 MLX layout: byte q in [0..255])
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=tokens(uint), 4=out(float), 11=LfmParams
// Params: u0=M, u1=H, u2=group_size(32|64), u3=tokOff
// Grid: (ceil(H / 256), M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_embed_q8(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device uint *tokens [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint gs = p.u[2];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= M || c >= H || gs == 0u) return;
    const ulong tok = ulong(tokens[ulong(p.u[3]) + ulong(r)]);
    const ulong ng = ulong(H) / ulong(gs);
    const uint q = uint(W[tok * ulong(H) + ulong(c)]);
    const ulong g = ulong(lfm_group_idx(c, gs));
    const float sc = lfm_bf16_to_f32(S[tok * ng + g]);
    const float bi = lfm_bf16_to_f32(B[tok * ng + g]);
    out[ulong(r) * ulong(H) + ulong(c)] = fma(float(q), sc, bi);
}

// ============================================================================
// 7. lfm_rmsnorm (1 TG of 256 threads per row; in-place safe)
// Buffers: 0=x(float), 1=w(ushort), 2=out(float), 11=LfmParams
// Params: u0=M, u1=width, u2=as_bits(eps)
// Grid: (M, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_rmsnorm(
    const device float *x [[buffer(0)]],
    const device ushort *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[9];
    const uint M = p.u[0];
    const uint width = p.u[1];
    if (r >= M || width == 0u) return;
    const float eps = as_type<float>(p.u[2]);
    const ulong row_off = ulong(r) * ulong(width);
    const device float *xr = x + row_off;
    device float *yr = out + row_off;
    const bool vec4 = ((width & 3u) == 0u) &&
                      ((ulong(xr) & 15ul) == 0ul) &&
                      ((ulong(yr) & 15ul) == 0ul) &&
                      ((ulong(w) & 7ul) == 0ul);
    float ss = 0.0f;
    if (vec4) {
        const uint w4 = width >> 2u;
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xr);
        for (uint i = lid; i < w4; i += 256u) {
            const float4 v = x4[i];
            ss = fma(dot(v, v), 1.0f, ss);
        }
    } else {
        for (uint i = lid; i < width; i += 256u) {
            const float v = xr[i];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(width) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[8];
    if (vec4) {
        const uint w4 = width >> 2u;
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xr);
        device float4 *y4 = reinterpret_cast<device float4 *>(yr);
        const device ushort4 *w4p = reinterpret_cast<const device ushort4 *>(w);
        for (uint i = lid; i < w4; i += 256u) {
            const float4 v = x4[i] * inv;
            const ushort4 wh = w4p[i];
            const float4 wv = float4(
                lfm_bf16_to_f32(wh.x), lfm_bf16_to_f32(wh.y),
                lfm_bf16_to_f32(wh.z), lfm_bf16_to_f32(wh.w));
            y4[i] = v * wv;
        }
    } else {
        for (uint i = lid; i < width; i += 256u) {
            yr[i] = (xr[i] * inv) * lfm_bf16_to_f32(w[i]);
        }
    }
}

// ============================================================================
// 8. lfm_post_norm_add_pre_norm
// Fused: x[r] += rmsnorm(op_out[r], w_post); norm_out[r] = rmsnorm(x[r], w_pre);
// Buffers: 0=x(float in/out), 1=op_out(float), 2=w_post(ushort), 3=w_pre(ushort),
//          4=norm_out(float), 11=LfmParams
// Params: u0=M, u1=H, u2=as_bits(eps)
// Grid: (M, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_post_norm_add_pre_norm(
    device float *x [[buffer(0)]],
    const device float *op_out [[buffer(1)]],
    const device ushort *w_post [[buffer(2)]],
    const device ushort *w_pre [[buffer(3)]],
    device float *norm_out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[9];
    const uint M = p.u[0];
    const uint H = p.u[1];
    if (r >= M || H == 0u) return;
    const float eps = as_type<float>(p.u[2]);
    const ulong row_off = ulong(r) * ulong(H);
    device float *xr = x + row_off;
    const device float *opr = op_out + row_off;
    device float *nr = norm_out + row_off;

    const bool fast = ((H & 3u) == 0u) && (H <= 4096u) &&
                      ((ulong(xr) & 15ul) == 0ul) &&
                      ((ulong(opr) & 15ul) == 0ul) &&
                      ((ulong(nr) & 15ul) == 0ul) &&
                      ((ulong(w_post) & 7ul) == 0ul) &&
                      ((ulong(w_pre) & 7ul) == 0ul);
    if (fast) {
        const uint H4 = H >> 2u;
        device float4 *x4 = reinterpret_cast<device float4 *>(xr);
        const device float4 *op4 = reinterpret_cast<const device float4 *>(opr);
        device float4 *n4 = reinterpret_cast<device float4 *>(nr);
        const device ushort4 *wp4 = reinterpret_cast<const device ushort4 *>(w_post);
        const device ushort4 *wn4 = reinterpret_cast<const device ushort4 *>(w_pre);
        float4 op_reg[4];
        float ss_op = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint i = lid + k * 256u;
            if (i < H4) {
                op_reg[k] = op4[i];
                ss_op += dot(op_reg[k], op_reg[k]);
            } else {
                op_reg[k] = float4(0.0f);
            }
        }
        ss_op = simd_sum(ss_op);
        if (lane == 0u) partial[simd] = ss_op;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_op = partial[8];

        float4 x_reg[4];
        float ss_x = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint i = lid + k * 256u;
            if (i < H4) {
                const ushort4 wh = wp4[i];
                const float4 wv = float4(
                    lfm_bf16_to_f32(wh.x), lfm_bf16_to_f32(wh.y),
                    lfm_bf16_to_f32(wh.z), lfm_bf16_to_f32(wh.w));
                const float4 xv = x4[i] + (op_reg[k] * inv_op) * wv;
                x_reg[k] = xv;
                x4[i] = xv;
                ss_x += dot(xv, xv);
            } else {
                x_reg[k] = float4(0.0f);
            }
        }
        ss_x = simd_sum(ss_x);
        if (lane == 0u) partial[simd] = ss_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_x = partial[8];

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint i = lid + k * 256u;
            if (i < H4) {
                const ushort4 wh = wn4[i];
                const float4 wv = float4(
                    lfm_bf16_to_f32(wh.x), lfm_bf16_to_f32(wh.y),
                    lfm_bf16_to_f32(wh.z), lfm_bf16_to_f32(wh.w));
                n4[i] = (x_reg[k] * inv_x) * wv;
            }
        }
        return;
    }

    // Generic fallback for any H and alignment.
    float ss_op = 0.0f;
    for (uint i = lid; i < H; i += 256u) {
        const float v = opr[i];
        ss_op = fma(v, v, ss_op);
    }
    ss_op = simd_sum(ss_op);
    if (lane == 0u) partial[simd] = ss_op;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_op = partial[8];

    float ss_x = 0.0f;
    for (uint i = lid; i < H; i += 256u) {
        const float xv = xr[i] + (opr[i] * inv_op) * lfm_bf16_to_f32(w_post[i]);
        xr[i] = xv;
        ss_x = fma(xv, xv, ss_x);
    }
    ss_x = simd_sum(ss_x);
    if (lane == 0u) partial[simd] = ss_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_x = partial[8];

    for (uint i = lid; i < H; i += 256u) {
        nr[i] = (xr[i] * inv_x) * lfm_bf16_to_f32(w_pre[i]);
    }
}

// ============================================================================
// 9. lfm_rmsnorm_head (in-place per-head RMSNorm; works for any headDim)
// Buffers: 0=x(float in/out), 1=w(ushort), 11=LfmParams
// Params: u0=M, u1=nHeads, u2=headDim, u3=as_bits(eps)
// Grid: (M * nHeads, 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_rmsnorm_head(
    device float *x [[buffer(0)]],
    const device ushort *w [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[5];
    const uint total = p.u[0] * p.u[1];
    const uint D = p.u[2];
    if (tgid >= total || D == 0u) return;
    const float eps = as_type<float>(p.u[3]);
    device float *hp = x + ulong(tgid) * ulong(D);

    float ss = 0.0f;
    for (uint d = lid; d < D; d += 128u) {
        const float v = hp[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[4];
    for (uint d = lid; d < D; d += 128u) {
        hp[d] = (hp[d] * inv) * lfm_bf16_to_f32(w[d]);
    }
}

// ============================================================================
// 10. lfm_swiglu_mul: out[i] = silu(w1[i]) * w3[i]
// Buffers: 0=w1(float), 1=w3(float), 2=out(float), 11=LfmParams
// Params: u0=count
// Grid: (ceil(count / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_swiglu_mul(
    const device float *w1 [[buffer(0)]],
    const device float *w3 [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.u[0]) return;
    out[gid] = lfm_silu(w1[gid]) * w3[gid];
}

// ============================================================================
// 11. lfm_attn_gate_mul: att[(r*nH+h)*D+d] *= sigmoid(gate[r*nH+h])
// Buffers: 0=att(float in/out), 1=gate(float), 11=LfmParams
// Params: u0=M, u1=nHeads, u2=headDim
// Grid: (M * nHeads, 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_attn_gate_mul(
    device float *att [[buffer(0)]],
    const device float *gate [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint total = p.u[0] * p.u[1];
    const uint D = p.u[2];
    if (tgid >= total || D == 0u) return;
    const float g = lfm_sigmoid(gate[tgid]);
    device float *hp = att + ulong(tgid) * ulong(D);
    for (uint d = lid; d < D; d += 128u) {
        hp[d] *= g;
    }
}

// ============================================================================
// 12. lfm_q4_gemv (fast M=1 affine Q4 GEMV, g=32|64, alignment-safe)
// 4 SGs/TG (128 threads), 2 output rows per SG -> 8 output rows/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=N, u1=K, u2=group_size(32|64), u3=xOff(elem), u4=yOff(elem)
// Grid: (ceil(N / 8), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_gemv(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint gs = p.u[2];
    const uint col0 = tgid * 8u + simd * 2u;
    if (col0 >= N || K == 0u || gs == 0u) return;
    const bool has1 = (col0 + 1u) < N;
    const device float *xr = x + ulong(p.u[3]);
    device float *yr = y + ulong(p.u[4]);
    const ulong row_wb = ulong(K) >> 1u;
    const ulong ng = ulong(K) / ulong(gs);
    float acc0 = 0.0f, acc1 = 0.0f;

    const bool fast_g = (gs == 64u || gs == 32u);
    const uint g_shift = (gs == 64u) ? 6u : 5u;

    if (fast_g && K >= 1024u && ((K & 31u) == 0u)) {
        const ulong wb0 = ulong(col0) * row_wb;
        const ulong wb1 = ulong(col0 + (has1 ? 1u : 0u)) * row_wb;
        const ulong sb0 = ulong(col0) * ng;
        const ulong sb1 = ulong(col0 + (has1 ? 1u : 0u)) * ng;
        const bool w_al16 = ((ulong(W) & 15ul) == 0ul) && ((row_wb & 15ul) == 0ul);
        const bool x_al16 = ((ulong(xr) & 15ul) == 0ul);
        for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(xr + kk)
                                        : lfm_ld_f4_safe(xr, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(xr + kk + 4u)
                                        : lfm_ld_f4_safe(xr, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint4 wv0 = w_al16 ? *reinterpret_cast<const device uint4 *>(W + wb0 + wk)
                                     : lfm_ld_u4_safe(W, wb0 + wk);
            const float d0 = lfm_q4_dot32_u4(wv0, x04, x15, x26, x37);
            acc0 = fma(lfm_bf16_to_f32(S[sb0 + g]), d0, fma(lfm_bf16_to_f32(B[sb0 + g]), xsum, acc0));
            if (has1) {
                const uint4 wv1 = w_al16 ? *reinterpret_cast<const device uint4 *>(W + wb1 + wk)
                                         : lfm_ld_u4_safe(W, wb1 + wk);
                const float d1 = lfm_q4_dot32_u4(wv1, x04, x15, x26, x37);
                acc1 = fma(lfm_bf16_to_f32(S[sb1 + g]), d1, fma(lfm_bf16_to_f32(B[sb1 + g]), xsum, acc1));
            }
        }
    } else if (fast_g && ((K & 15u) == 0u)) {
        const ulong wb0 = ulong(col0) * row_wb;
        const ulong wb1 = ulong(col0 + (has1 ? 1u : 0u)) * row_wb;
        const ulong sb0 = ulong(col0) * ng;
        const ulong sb1 = ulong(col0 + (has1 ? 1u : 0u)) * ng;
        const bool w_al8 = ((ulong(W) & 7ul) == 0ul) && ((row_wb & 7ul) == 0ul);
        const bool x_al16 = ((ulong(xr) & 15ul) == 0ul);
        for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
            float2 x04[2], x15[2], x26[2], x37[2];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(xr + kk)
                                        : lfm_ld_f4_safe(xr, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(xr + kk + 4u)
                                        : lfm_ld_f4_safe(xr, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint2 wv0 = w_al8 ? *reinterpret_cast<const device uint2 *>(W + wb0 + wk)
                                    : lfm_ld_u2_safe(W, wb0 + wk);
            const float d0 = lfm_q4_dot16_u2(wv0, x04, x15, x26, x37);
            acc0 = fma(lfm_bf16_to_f32(S[sb0 + g]), d0, fma(lfm_bf16_to_f32(B[sb0 + g]), xsum, acc0));
            if (has1) {
                const uint2 wv1 = w_al8 ? *reinterpret_cast<const device uint2 *>(W + wb1 + wk)
                                        : lfm_ld_u2_safe(W, wb1 + wk);
                const float d1 = lfm_q4_dot16_u2(wv1, x04, x15, x26, x37);
                acc1 = fma(lfm_bf16_to_f32(S[sb1 + g]), d1, fma(lfm_bf16_to_f32(B[sb1 + g]), xsum, acc1));
            }
        }
    } else {
        const ulong wb0 = ulong(col0) * row_wb;
        const ulong wb1 = ulong(col0 + (has1 ? 1u : 0u)) * row_wb;
        const ulong sb0 = ulong(col0) * ng;
        const ulong sb1 = ulong(col0 + (has1 ? 1u : 0u)) * ng;
        for (uint k = lane; k < K; k += 32u) {
            const float xv = xr[k];
            const ulong g = ulong(lfm_group_idx(k, gs));
            const uchar b0 = W[wb0 + ulong(k >> 1u)];
            const uint q0 = ((k & 1u) == 0u) ? (uint(b0) & 0xfu) : (uint(b0) >> 4u);
            acc0 = fma(fma(float(q0), lfm_bf16_to_f32(S[sb0 + g]), lfm_bf16_to_f32(B[sb0 + g])), xv, acc0);
            if (has1) {
                const uchar b1 = W[wb1 + ulong(k >> 1u)];
                const uint q1 = ((k & 1u) == 0u) ? (uint(b1) & 0xfu) : (uint(b1) >> 4u);
                acc1 = fma(fma(float(q1), lfm_bf16_to_f32(S[sb1 + g]), lfm_bf16_to_f32(B[sb1 + g])), xv, acc1);
            }
        }
    }

    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (lane == 0u) {
        yr[col0] = tot0;
        if (has1) yr[col0 + 1u] = tot1;
    }
}

// ============================================================================
// 13. lfm_q8_gemv (fast M=1 affine Q8 GEMV, g=32|64, uchar4 fast path)
// 4 SGs/TG (128 threads), 2 output rows per SG -> 8 output rows/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=N, u1=K, u2=group_size(32|64), u3=xOff(elem), u4=yOff(elem)
// Grid: (ceil(N / 8), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q8_gemv(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint gs = p.u[2];
    const uint col0 = tgid * 8u + simd * 2u;
    if (col0 >= N || K == 0u || gs == 0u) return;
    const bool has1 = (col0 + 1u) < N;
    const device float *xr = x + ulong(p.u[3]);
    device float *yr = y + ulong(p.u[4]);
    const ulong ng = ulong(K) / ulong(gs);
    const ulong wb0 = ulong(col0) * ulong(K);
    const ulong wb1 = ulong(col0 + (has1 ? 1u : 0u)) * ulong(K);
    const ulong sb0 = ulong(col0) * ng;
    const ulong sb1 = ulong(col0 + (has1 ? 1u : 0u)) * ng;
    float acc0 = 0.0f, acc1 = 0.0f;

    const bool fast_g = (gs == 64u || gs == 32u);
    const uint g_shift = (gs == 64u) ? 6u : 5u;

    if (fast_g && ((K & 31u) == 0u)) {
        const bool w_al4 = ((ulong(W) & 3ul) == 0ul) && ((K & 3u) == 0u);
        const bool x_al16 = ((ulong(xr) & 15ul) == 0ul);
        for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
            float4 xv[8];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint kk = k0 + i * 4u;
                xv[i] = x_al16 ? *reinterpret_cast<const device float4 *>(xr + kk)
                               : lfm_ld_f4_safe(xr, ulong(kk));
                xsum += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
            }
            const ulong g = ulong(k0 >> g_shift);
            float d0 = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uchar4 q4 = w_al4
                    ? *reinterpret_cast<const device uchar4 *>(W + wb0 + ulong(k0 + i * 4u))
                    : lfm_ld_uc4_safe(W, wb0 + ulong(k0 + i * 4u));
                d0 += dot(float4(q4), xv[i]);
            }
            acc0 = fma(lfm_bf16_to_f32(S[sb0 + g]), d0, fma(lfm_bf16_to_f32(B[sb0 + g]), xsum, acc0));
            if (has1) {
                float d1 = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uchar4 q4 = w_al4
                        ? *reinterpret_cast<const device uchar4 *>(W + wb1 + ulong(k0 + i * 4u))
                        : lfm_ld_uc4_safe(W, wb1 + ulong(k0 + i * 4u));
                    d1 += dot(float4(q4), xv[i]);
                }
                acc1 = fma(lfm_bf16_to_f32(S[sb1 + g]), d1, fma(lfm_bf16_to_f32(B[sb1 + g]), xsum, acc1));
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float xv = xr[k];
            const ulong g = ulong(lfm_group_idx(k, gs));
            acc0 = fma(fma(float(W[wb0 + k]), lfm_bf16_to_f32(S[sb0 + g]), lfm_bf16_to_f32(B[sb0 + g])), xv, acc0);
            if (has1) {
                acc1 = fma(fma(float(W[wb1 + k]), lfm_bf16_to_f32(S[sb1 + g]), lfm_bf16_to_f32(B[sb1 + g])), xv, acc1);
            }
        }
    }

    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (lane == 0u) {
        yr[col0] = tot0;
        if (has1) yr[col0 + 1u] = tot1;
    }
}

// ============================================================================
// 14. lfm_q4_gate_up_swiglu_gemv: fused M=1 silu(W1@x) * (W3@x)
// 4 SGs/TG (128 threads), 1 output element (row of W1 + row of W3) per SG.
// Buffers: 0=W1, 1=S1, 2=B1, 3=W3, 4=S3, 5=B3, 6=x(float), 7=out(float), 11=LfmParams
// Params: u0=N, u1=K, u2=group_size(32|64)
// Grid: (ceil(N / 4), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_gate_up_swiglu_gemv(
    const device uchar *W1 [[buffer(0)]],
    const device ushort *S1 [[buffer(1)]],
    const device ushort *B1 [[buffer(2)]],
    const device uchar *W3 [[buffer(3)]],
    const device ushort *S3 [[buffer(4)]],
    const device ushort *B3 [[buffer(5)]],
    const device float *x [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint gs = p.u[2];
    const uint col = tgid * 4u + simd;
    if (col >= N || K == 0u || gs == 0u) return;
    const ulong row_wb = ulong(K) >> 1u;
    const ulong ng = ulong(K) / ulong(gs);
    const ulong wb = ulong(col) * row_wb;
    const ulong sb = ulong(col) * ng;
    float g_acc = 0.0f, u_acc = 0.0f;

    const bool fast_g = (gs == 64u || gs == 32u);
    const uint g_shift = (gs == 64u) ? 6u : 5u;

    if (fast_g && K >= 1024u && ((K & 31u) == 0u)) {
        const bool w1_al16 = ((ulong(W1) & 15ul) == 0ul) && ((row_wb & 15ul) == 0ul);
        const bool w3_al16 = ((ulong(W3) & 15ul) == 0ul) && ((row_wb & 15ul) == 0ul);
        const bool x_al16 = ((ulong(x) & 15ul) == 0ul);
        for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk)
                                        : lfm_ld_f4_safe(x, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk + 4u)
                                        : lfm_ld_f4_safe(x, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint4 wv1 = w1_al16 ? *reinterpret_cast<const device uint4 *>(W1 + wb + wk)
                                      : lfm_ld_u4_safe(W1, wb + wk);
            const float d1 = lfm_q4_dot32_u4(wv1, x04, x15, x26, x37);
            g_acc = fma(lfm_bf16_to_f32(S1[sb + g]), d1, fma(lfm_bf16_to_f32(B1[sb + g]), xsum, g_acc));

            const uint4 wv3 = w3_al16 ? *reinterpret_cast<const device uint4 *>(W3 + wb + wk)
                                      : lfm_ld_u4_safe(W3, wb + wk);
            const float d3 = lfm_q4_dot32_u4(wv3, x04, x15, x26, x37);
            u_acc = fma(lfm_bf16_to_f32(S3[sb + g]), d3, fma(lfm_bf16_to_f32(B3[sb + g]), xsum, u_acc));
        }
    } else if (fast_g && ((K & 15u) == 0u)) {
        const bool w1_al8 = ((ulong(W1) & 7ul) == 0ul) && ((row_wb & 7ul) == 0ul);
        const bool w3_al8 = ((ulong(W3) & 7ul) == 0ul) && ((row_wb & 7ul) == 0ul);
        const bool x_al16 = ((ulong(x) & 15ul) == 0ul);
        for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
            float2 x04[2], x15[2], x26[2], x37[2];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk)
                                        : lfm_ld_f4_safe(x, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk + 4u)
                                        : lfm_ld_f4_safe(x, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint2 wv1 = w1_al8 ? *reinterpret_cast<const device uint2 *>(W1 + wb + wk)
                                     : lfm_ld_u2_safe(W1, wb + wk);
            const float d1 = lfm_q4_dot16_u2(wv1, x04, x15, x26, x37);
            g_acc = fma(lfm_bf16_to_f32(S1[sb + g]), d1, fma(lfm_bf16_to_f32(B1[sb + g]), xsum, g_acc));

            const uint2 wv3 = w3_al8 ? *reinterpret_cast<const device uint2 *>(W3 + wb + wk)
                                     : lfm_ld_u2_safe(W3, wb + wk);
            const float d3 = lfm_q4_dot16_u2(wv3, x04, x15, x26, x37);
            u_acc = fma(lfm_bf16_to_f32(S3[sb + g]), d3, fma(lfm_bf16_to_f32(B3[sb + g]), xsum, u_acc));
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float xv = x[k];
            const ulong g = ulong(lfm_group_idx(k, gs));
            const uchar b1 = W1[wb + ulong(k >> 1u)];
            const uint q1 = ((k & 1u) == 0u) ? (uint(b1) & 0xfu) : (uint(b1) >> 4u);
            const uchar b3 = W3[wb + ulong(k >> 1u)];
            const uint q3 = ((k & 1u) == 0u) ? (uint(b3) & 0xfu) : (uint(b3) >> 4u);
            g_acc = fma(fma(float(q1), lfm_bf16_to_f32(S1[sb + g]), lfm_bf16_to_f32(B1[sb + g])), xv, g_acc);
            u_acc = fma(fma(float(q3), lfm_bf16_to_f32(S3[sb + g]), lfm_bf16_to_f32(B3[sb + g])), xv, u_acc);
        }
    }

    const float g_tot = simd_sum(g_acc);
    const float u_tot = simd_sum(u_acc);
    if (lane == 0u) out[col] = lfm_silu(g_tot) * u_tot;
}

// ============================================================================
// 15. lfm_q4_dspark_m16 (pure MSL 3.2 simdgroup_float8x8 M<=16 Q4 g=32|64)
// Zero-TG-staging weights-as-operand-A algorithm reusing W/S/B across 2 row-banks (0..7, 8..15).
// NT=2, S=4 -> 16 output columns/TG, 128 threads/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=M(1..16), u1=N, u2=K, u3=group_size(32|64)
// Grid: (ceil(N / 16), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_dspark_m16(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NT = 2u;
    constexpr uint S_SG = 4u;
    threadgroup float part[S_SG * NT * 128u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint gs = p.u[3];
    const uint n0 = tgid * (8u * NT);
    if (M == 0u || N == 0u || K == 0u || gs == 0u || n0 >= N) return;

    const bool fast = (M <= 16u) && ((gs == 64u) || (gs == 32u)) && ((K % gs) == 0u);
    if (!fast) {
        // General fallback for M > 16 or unusual K/group_size.
        const ulong row_wb = ulong(K) >> 1u;
        const ulong ng = ulong(K) / ulong(gs);
        for (uint t = simd; t < 8u * NT; t += S_SG) {
            const uint col = n0 + t;
            if (col >= N) continue;
            const ulong wb = ulong(col) * row_wb;
            const ulong sb = ulong(col) * ng;
            for (uint r = 0u; r < M; ++r) {
                const device float *xr = x + ulong(r) * ulong(K);
                float acc = 0.0f;
                for (uint k = lane; k < K; k += 32u) {
                    const uchar byte = W[wb + ulong(k >> 1u)];
                    const uint q = ((k & 1u) == 0u) ? (uint(byte) & 0xfu) : (uint(byte) >> 4u);
                    const ulong g = ulong(lfm_group_idx(k, gs));
                    const float wv = fma(float(q), lfm_bf16_to_f32(S[sb + g]), lfm_bf16_to_f32(B[sb + g]));
                    acc = fma(wv, xr[k], acc);
                }
                const float tot = simd_sum(acc);
                if (lane == 0u) y[ulong(r) * ulong(N) + ulong(col)] = tot;
            }
        }
        return;
    }

    const uint is_g64 = (gs == 64u) ? 1u : 0u;
    const uint NG = is_g64 ? (K >> 6u) : (K >> 5u);
    const uint G64 = is_g64 ? NG : ((NG + 1u) >> 1u);
    const ulong row_wb = ulong(K) >> 1u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint g_half = fn >> 2u;
    const uint rows0 = min(M, 8u);
    const bool has_r1 = (M > 8u);
    const uint rows1 = has_r1 ? (M - 8u) : 1u;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, N - 1u);

    const device float *x0 = x + ulong(min(fn, rows0 - 1u)) * ulong(K);
    const device float *x1 = x + ulong(min(fn + 1u, rows0 - 1u)) * ulong(K);
    const device float *x2 = has_r1 ? (x + ulong(8u + min(fn, rows1 - 1u)) * ulong(K)) : x0;
    const device float *x3 = has_r1 ? (x + ulong(8u + min(fn + 1u, rows1 - 1u)) * ulong(K)) : x1;
    const bool x_al16 = ((ulong(x) & 15ul) == 0ul) && ((K & 3u) == 0u);

    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
        acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    for (uint g = simd; g < G64; g += S_SG) {
        const bool has_hi = is_g64 ? true : ((2u * g + 1u) < NG);
        const bool load_x = is_g64 ? true : (has_hi || (fm < 4u));
        const bool load_w = is_g64 ? true : (has_hi || (g_half == 0u));

        uint2 w[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            if (load_w) {
                const ulong wo = ulong(nrow[t]) * row_wb + ulong(g) * 32ul + ulong(fn) * 4ul;
                w[t] = lfm_ld_u2_safe(W, wo);
                const uint g_idx = is_g64 ? g : (2u * g + g_half);
                const ulong sbo = ulong(nrow[t]) * ulong(NG) + ulong(g_idx);
                sc[t] = lfm_bf16_to_f32(S[sbo]);
                bi[t] = lfm_bf16_to_f32(B[sbo]);
            } else {
                w[t] = uint2(0u);
                sc[t] = 0.0f;
                bi[t] = 0.0f;
            }
        }

        const uint xo = 64u * g + 8u * fm;
        if (is_g64) {
            simdgroup_float8x8 P0[NT];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) P0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const float4 xa0 = x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo) : lfm_ld_f4_safe(x0, xo);
            const float4 xa1 = x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo + 4u) : lfm_ld_f4_safe(x0, xo + 4u);
            const float4 xb0 = x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo) : lfm_ld_f4_safe(x1, xo);
            const float4 xb1 = x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo + 4u) : lfm_ld_f4_safe(x1, xo + 4u);
            float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
            float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);
            const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
            const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                const uint mask = 0xFu << (4u * s);
                const float pre = as_type<float>((127u - 4u * s) << 23u);
                simdgroup_float8x8 b;
                b.thread_elements()[0] = xv0[s] * pre;
                b.thread_elements()[1] = xv1[s] * pre;
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_float8x8 a;
                    a.thread_elements()[0] = float(w[t].x & mask);
                    a.thread_elements()[1] = float(w[t].y & mask);
                    simdgroup_multiply_accumulate(P0[t], a, b, P0[t]);
                }
            }
            sum0 += simd_shuffle_xor(sum0, ushort(2));
            sum0 += simd_shuffle_xor(sum0, ushort(4));
            sum0 += simd_shuffle_xor(sum0, ushort(16));
            sum1 += simd_shuffle_xor(sum1, ushort(2));
            sum1 += simd_shuffle_xor(sum1, ushort(4));
            sum1 += simd_shuffle_xor(sum1, ushort(16));
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                acc0[t] = fma(bi[t], sum0, fma(sc[t], P0[t].thread_elements()[0], acc0[t]));
                acc1[t] = fma(bi[t], sum1, fma(sc[t], P0[t].thread_elements()[1], acc1[t]));
            }
            if (has_r1) {
                simdgroup_float8x8 P1[NT];
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) P1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const float4 xc0 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo) : lfm_ld_f4_safe(x2, xo);
                const float4 xc1 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo + 4u) : lfm_ld_f4_safe(x2, xo + 4u);
                const float4 xd0 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo) : lfm_ld_f4_safe(x3, xo);
                const float4 xd1 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo + 4u) : lfm_ld_f4_safe(x3, xo + 4u);
                float sum2 = (xc0.x + xc0.y) + (xc0.z + xc0.w) + (xc1.x + xc1.y) + (xc1.z + xc1.w);
                float sum3 = (xd0.x + xd0.y) + (xd0.z + xd0.w) + (xd1.x + xd1.y) + (xd1.z + xd1.w);
                const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
                const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    const uint mask = 0xFu << (4u * s);
                    const float pre = as_type<float>((127u - 4u * s) << 23u);
                    simdgroup_float8x8 b;
                    b.thread_elements()[0] = xv2[s] * pre;
                    b.thread_elements()[1] = xv3[s] * pre;
                    #pragma unroll
                    for (uint t = 0u; t < NT; ++t) {
                        simdgroup_float8x8 a;
                        a.thread_elements()[0] = float(w[t].x & mask);
                        a.thread_elements()[1] = float(w[t].y & mask);
                        simdgroup_multiply_accumulate(P1[t], a, b, P1[t]);
                    }
                }
                sum2 += simd_shuffle_xor(sum2, ushort(2));
                sum2 += simd_shuffle_xor(sum2, ushort(4));
                sum2 += simd_shuffle_xor(sum2, ushort(16));
                sum3 += simd_shuffle_xor(sum3, ushort(2));
                sum3 += simd_shuffle_xor(sum3, ushort(4));
                sum3 += simd_shuffle_xor(sum3, ushort(16));
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) {
                    acc2[t] = fma(bi[t], sum2, fma(sc[t], P1[t].thread_elements()[0], acc2[t]));
                    acc3[t] = fma(bi[t], sum3, fma(sc[t], P1[t].thread_elements()[1], acc3[t]));
                }
            }
        } else {
            // g=32: dequantize each 4-bit nibble directly with its half-group (scale, bias).
            const float4 xa0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo) : lfm_ld_f4_safe(x0, xo)) : float4(0.0f);
            const float4 xa1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo + 4u) : lfm_ld_f4_safe(x0, xo + 4u)) : float4(0.0f);
            const float4 xb0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo) : lfm_ld_f4_safe(x1, xo)) : float4(0.0f);
            const float4 xb1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo + 4u) : lfm_ld_f4_safe(x1, xo + 4u)) : float4(0.0f);
            const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
            const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
            simdgroup_float8x8 P0[NT];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) P0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                const uint sh = 4u * s;
                simdgroup_float8x8 b;
                b.thread_elements()[0] = xv0[s];
                b.thread_elements()[1] = xv1[s];
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_float8x8 a;
                    a.thread_elements()[0] = fma(float((w[t].x >> sh) & 0xFu), sc[t], bi[t]);
                    a.thread_elements()[1] = fma(float((w[t].y >> sh) & 0xFu), sc[t], bi[t]);
                    simdgroup_multiply_accumulate(P0[t], a, b, P0[t]);
                }
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                acc0[t] += P0[t].thread_elements()[0];
                acc1[t] += P0[t].thread_elements()[1];
            }
            if (has_r1) {
                const float4 xc0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo) : lfm_ld_f4_safe(x2, xo)) : float4(0.0f);
                const float4 xc1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo + 4u) : lfm_ld_f4_safe(x2, xo + 4u)) : float4(0.0f);
                const float4 xd0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo) : lfm_ld_f4_safe(x3, xo)) : float4(0.0f);
                const float4 xd1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo + 4u) : lfm_ld_f4_safe(x3, xo + 4u)) : float4(0.0f);
                const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
                const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
                simdgroup_float8x8 P1[NT];
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) P1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    const uint sh = 4u * s;
                    simdgroup_float8x8 b;
                    b.thread_elements()[0] = xv2[s];
                    b.thread_elements()[1] = xv3[s];
                    #pragma unroll
                    for (uint t = 0u; t < NT; ++t) {
                        simdgroup_float8x8 a;
                        a.thread_elements()[0] = fma(float((w[t].x >> sh) & 0xFu), sc[t], bi[t]);
                        a.thread_elements()[1] = fma(float((w[t].y >> sh) & 0xFu), sc[t], bi[t]);
                        simdgroup_multiply_accumulate(P1[t], a, b, P1[t]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) {
                    acc2[t] += P1[t].thread_elements()[0];
                    acc3[t] += P1[t].thread_elements()[1];
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint base = (simd * NT + t) * 128u + fm * 8u + fn;
        part[base + 0u] = acc0[t];
        part[base + 1u] = acc1[t];
        if (has_r1) {
            part[base + 64u + 0u] = acc2[t];
            part[base + 64u + 1u] = acc3[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < NT * 64u; i += S_SG * 32u) {
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows0 && col < N) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S_SG; ++q) v += part[(q * NT + t) * 128u + e];
            y[ulong(row_i) * ulong(N) + ulong(col)] = v;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < M && col < N) {
                float v = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S_SG; ++q) v += part[(q * NT + t) * 128u + 64u + e];
                y[ulong(row_j) * ulong(N) + ulong(col)] = v;
            }
        }
    }
}

// ============================================================================
// 16. lfm_q8_dspark_m16 (pure MSL 3.2 simdgroup_float8x8 M<=16 Q8 g=32|64)
// 16 output columns/TG (2 sub-tiles of 8 cols), S=4 SGs -> 128 threads/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=M(1..16), u1=N, u2=K, u3=group_size(32|64)
// Grid: (ceil(N / 16), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q8_dspark_m16(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint S_SG = 4u;
    constexpr uint NSUB = 2u;
    threadgroup float part[S_SG * NSUB * 128u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint gs = p.u[3];
    const uint n0 = tgid * (8u * NSUB);
    if (M == 0u || N == 0u || K == 0u || gs == 0u || n0 >= N) return;

    const bool fast = (M <= 16u) && ((gs == 64u) || (gs == 32u)) && ((K % gs) == 0u);
    if (!fast) {
        const ulong ng = ulong(K) / ulong(gs);
        for (uint sub = simd; sub < 8u * NSUB; sub += S_SG) {
            const uint col = n0 + sub;
            if (col >= N) continue;
            const ulong wb = ulong(col) * ulong(K);
            const ulong sb = ulong(col) * ng;
            for (uint r = 0u; r < M; ++r) {
                const device float *xr = x + ulong(r) * ulong(K);
                float acc = 0.0f;
                for (uint k = lane; k < K; k += 32u) {
                    const ulong g = ulong(lfm_group_idx(k, gs));
                    const float wv = fma(float(W[wb + k]), lfm_bf16_to_f32(S[sb + g]), lfm_bf16_to_f32(B[sb + g]));
                    acc = fma(wv, xr[k], acc);
                }
                const float tot = simd_sum(acc);
                if (lane == 0u) y[ulong(r) * ulong(N) + ulong(col)] = tot;
            }
        }
        return;
    }

    const uint is_g64 = (gs == 64u) ? 1u : 0u;
    const uint NG = is_g64 ? (K >> 6u) : (K >> 5u);
    const uint G64 = is_g64 ? NG : ((NG + 1u) >> 1u);
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint g_half = fn >> 2u;
    const uint rows0 = min(M, 8u);
    const bool has_r1 = (M > 8u);
    const uint rows1 = has_r1 ? (M - 8u) : 1u;

    uint nrow[NSUB];
    #pragma unroll
    for (uint sub = 0u; sub < NSUB; ++sub) nrow[sub] = min(n0 + 8u * sub + fm, N - 1u);

    const device float *x0 = x + ulong(min(fn, rows0 - 1u)) * ulong(K);
    const device float *x1 = x + ulong(min(fn + 1u, rows0 - 1u)) * ulong(K);
    const device float *x2 = has_r1 ? (x + ulong(8u + min(fn, rows1 - 1u)) * ulong(K)) : x0;
    const device float *x3 = has_r1 ? (x + ulong(8u + min(fn + 1u, rows1 - 1u)) * ulong(K)) : x1;
    const bool x_al16 = ((ulong(x) & 15ul) == 0ul) && ((K & 3u) == 0u);

    float acc0[NSUB], acc1[NSUB], acc2[NSUB], acc3[NSUB];
    #pragma unroll
    for (uint sub = 0u; sub < NSUB; ++sub) {
        acc0[sub] = 0.0f; acc1[sub] = 0.0f;
        acc2[sub] = 0.0f; acc3[sub] = 0.0f;
    }

    for (uint g = simd; g < G64; g += S_SG) {
        const bool has_hi = is_g64 ? true : ((2u * g + 1u) < NG);
        const bool load_x = is_g64 ? true : (has_hi || (fm < 4u));
        const bool load_w = is_g64 ? true : (has_hi || (g_half == 0u));
        const uint xo = 64u * g + 8u * fm;

        const float4 xa0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo) : lfm_ld_f4_safe(x0, xo)) : float4(0.0f);
        const float4 xa1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo + 4u) : lfm_ld_f4_safe(x0, xo + 4u)) : float4(0.0f);
        const float4 xb0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo) : lfm_ld_f4_safe(x1, xo)) : float4(0.0f);
        const float4 xb1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo + 4u) : lfm_ld_f4_safe(x1, xo + 4u)) : float4(0.0f);
        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        if (is_g64) {
            sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
            sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);
            sum0 += simd_shuffle_xor(sum0, ushort(2));
            sum0 += simd_shuffle_xor(sum0, ushort(4));
            sum0 += simd_shuffle_xor(sum0, ushort(16));
            sum1 += simd_shuffle_xor(sum1, ushort(2));
            sum1 += simd_shuffle_xor(sum1, ushort(4));
            sum1 += simd_shuffle_xor(sum1, ushort(16));
        }

        float xv2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float xv3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (has_r1 && load_x) {
            const float4 xc0 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo) : lfm_ld_f4_safe(x2, xo);
            const float4 xc1 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo + 4u) : lfm_ld_f4_safe(x2, xo + 4u);
            const float4 xd0 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo) : lfm_ld_f4_safe(x3, xo);
            const float4 xd1 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo + 4u) : lfm_ld_f4_safe(x3, xo + 4u);
            xv2[0] = xc0.x; xv2[1] = xc0.y; xv2[2] = xc0.z; xv2[3] = xc0.w;
            xv2[4] = xc1.x; xv2[5] = xc1.y; xv2[6] = xc1.z; xv2[7] = xc1.w;
            xv3[0] = xd0.x; xv3[1] = xd0.y; xv3[2] = xd0.z; xv3[3] = xd0.w;
            xv3[4] = xd1.x; xv3[5] = xd1.y; xv3[6] = xd1.z; xv3[7] = xd1.w;
            if (is_g64) {
                sum2 = (xc0.x + xc0.y) + (xc0.z + xc0.w) + (xc1.x + xc1.y) + (xc1.z + xc1.w);
                sum3 = (xd0.x + xd0.y) + (xd0.z + xd0.w) + (xd1.x + xd1.y) + (xd1.z + xd1.w);
                sum2 += simd_shuffle_xor(sum2, ushort(2));
                sum2 += simd_shuffle_xor(sum2, ushort(4));
                sum2 += simd_shuffle_xor(sum2, ushort(16));
                sum3 += simd_shuffle_xor(sum3, ushort(2));
                sum3 += simd_shuffle_xor(sum3, ushort(4));
                sum3 += simd_shuffle_xor(sum3, ushort(16));
            }
        }

        uint4 w[NSUB];
        float sc[NSUB], bi[NSUB];
        #pragma unroll
        for (uint sub = 0u; sub < NSUB; ++sub) {
            if (load_w) {
                const ulong wo = ulong(nrow[sub]) * ulong(K) + ulong(g) * 64ul + ulong(fn) * 8ul;
                w[sub] = lfm_ld_u4_safe(W, wo);
                const uint g_idx = is_g64 ? g : (2u * g + g_half);
                const ulong sbo = ulong(nrow[sub]) * ulong(NG) + ulong(g_idx);
                sc[sub] = lfm_bf16_to_f32(S[sbo]);
                bi[sub] = lfm_bf16_to_f32(B[sbo]);
            } else {
                w[sub] = uint4(0u);
                sc[sub] = 0.0f;
                bi[sub] = 0.0f;
            }
        }

        simdgroup_float8x8 P0[NSUB];
        #pragma unroll
        for (uint sub = 0u; sub < NSUB; ++sub) P0[sub] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint sh = 8u * s;
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s];
            b.thread_elements()[1] = xv1[s];
            #pragma unroll
            for (uint sub = 0u; sub < NSUB; ++sub) {
                simdgroup_float8x8 a;
                float q0 = float((w[sub].x >> sh) & 0xffu);
                float q1 = float((w[sub].z >> sh) & 0xffu);
                a.thread_elements()[0] = is_g64 ? q0 : fma(q0, sc[sub], bi[sub]);
                a.thread_elements()[1] = is_g64 ? q1 : fma(q1, sc[sub], bi[sub]);
                simdgroup_multiply_accumulate(P0[sub], a, b, P0[sub]);
            }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint sh = 8u * s;
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s + 4u];
            b.thread_elements()[1] = xv1[s + 4u];
            #pragma unroll
            for (uint sub = 0u; sub < NSUB; ++sub) {
                simdgroup_float8x8 a;
                float q0 = float((w[sub].y >> sh) & 0xffu);
                float q1 = float((w[sub].w >> sh) & 0xffu);
                a.thread_elements()[0] = is_g64 ? q0 : fma(q0, sc[sub], bi[sub]);
                a.thread_elements()[1] = is_g64 ? q1 : fma(q1, sc[sub], bi[sub]);
                simdgroup_multiply_accumulate(P0[sub], a, b, P0[sub]);
            }
        }
        #pragma unroll
        for (uint sub = 0u; sub < NSUB; ++sub) {
            if (is_g64) {
                acc0[sub] = fma(bi[sub], sum0, fma(sc[sub], P0[sub].thread_elements()[0], acc0[sub]));
                acc1[sub] = fma(bi[sub], sum1, fma(sc[sub], P0[sub].thread_elements()[1], acc1[sub]));
            } else {
                acc0[sub] += P0[sub].thread_elements()[0];
                acc1[sub] += P0[sub].thread_elements()[1];
            }
        }

        if (has_r1) {
            simdgroup_float8x8 P1[NSUB];
            #pragma unroll
            for (uint sub = 0u; sub < NSUB; ++sub) P1[sub] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint sh = 8u * s;
                simdgroup_float8x8 b;
                b.thread_elements()[0] = xv2[s];
                b.thread_elements()[1] = xv3[s];
                #pragma unroll
                for (uint sub = 0u; sub < NSUB; ++sub) {
                    simdgroup_float8x8 a;
                    float q0 = float((w[sub].x >> sh) & 0xffu);
                    float q1 = float((w[sub].z >> sh) & 0xffu);
                    a.thread_elements()[0] = is_g64 ? q0 : fma(q0, sc[sub], bi[sub]);
                    a.thread_elements()[1] = is_g64 ? q1 : fma(q1, sc[sub], bi[sub]);
                    simdgroup_multiply_accumulate(P1[sub], a, b, P1[sub]);
                }
            }
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint sh = 8u * s;
                simdgroup_float8x8 b;
                b.thread_elements()[0] = xv2[s + 4u];
                b.thread_elements()[1] = xv3[s + 4u];
                #pragma unroll
                for (uint sub = 0u; sub < NSUB; ++sub) {
                    simdgroup_float8x8 a;
                    float q0 = float((w[sub].y >> sh) & 0xffu);
                    float q1 = float((w[sub].w >> sh) & 0xffu);
                    a.thread_elements()[0] = is_g64 ? q0 : fma(q0, sc[sub], bi[sub]);
                    a.thread_elements()[1] = is_g64 ? q1 : fma(q1, sc[sub], bi[sub]);
                    simdgroup_multiply_accumulate(P1[sub], a, b, P1[sub]);
                }
            }
            #pragma unroll
            for (uint sub = 0u; sub < NSUB; ++sub) {
                if (is_g64) {
                    acc2[sub] = fma(bi[sub], sum2, fma(sc[sub], P1[sub].thread_elements()[0], acc2[sub]));
                    acc3[sub] = fma(bi[sub], sum3, fma(sc[sub], P1[sub].thread_elements()[1], acc3[sub]));
                } else {
                    acc2[sub] += P1[sub].thread_elements()[0];
                    acc3[sub] += P1[sub].thread_elements()[1];
                }
            }
        }
    }

    #pragma unroll
    for (uint sub = 0u; sub < NSUB; ++sub) {
        const uint base = (simd * NSUB + sub) * 128u + fm * 8u + fn;
        part[base + 0u] = acc0[sub];
        part[base + 1u] = acc1[sub];
        if (has_r1) {
            part[base + 64u + 0u] = acc2[sub];
            part[base + 64u + 1u] = acc3[sub];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < NSUB * 64u; i += S_SG * 32u) {
        const uint sub = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * sub + (e >> 3u);
        if (row_i < rows0 && col < N) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S_SG; ++q) v += part[(q * NSUB + sub) * 128u + e];
            y[ulong(row_i) * ulong(N) + ulong(col)] = v;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < M && col < N) {
                float v = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S_SG; ++q) v += part[(q * NSUB + sub) * 128u + 64u + e];
                y[ulong(row_j) * ulong(N) + ulong(col)] = v;
            }
        }
    }
}

// ============================================================================
// 17. lfm_q4_gemm_tiled (arbitrary M, N, K tiled simdgroup_float8x8 Q4 GEMM)
// Tile: BM=32, BN=32, BK=32; 4 SGs (2x2 of 16x16), 128 threads/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=M, u1=N, u2=K, u3=group_size(32|64)
// Grid: (ceil(N / 32), ceil(M / 32), 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_gemm_tiled(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[32u * 36u];
    alignas(16) threadgroup float Bs[32u * 36u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint gs = p.u[3];
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (M == 0u || N == 0u || K == 0u || gs == 0u || m0 >= M || n0 >= N) return;

    const ulong row_wb = ulong(K) >> 1u;
    const ulong ng = ulong(K) / ulong(gs);
    const uint sg_m = (simd >> 1u) * 16u;
    const uint sg_n = (simd & 1u) * 16u;
    const bool even_gs = (gs == 32u || gs == 64u || (gs & 1u) == 0u);

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        // Load As [32, 32] from x[m0..m0+31, k0..k0+31].
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint rr = idx >> 5u;
            const uint kk = idx & 31u;
            const uint gm = m0 + rr;
            const uint gk = k0 + kk;
            As[rr * 36u + kk] = (gm < M && gk < K) ? x[ulong(gm) * ulong(K) + ulong(gk)] : 0.0f;
        }
        // Dequantize Bs [32, 32] from W[n0..n0+31, k0..k0+31] (4 nibble-pairs per thread).
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint pidx = tid + i * 128u;
            const uint nr = pidx >> 4u;
            const uint kp = (pidx & 15u) << 1u;
            const uint gn = n0 + nr;
            const uint gk = k0 + kp;
            float v0 = 0.0f, v1 = 0.0f;
            if (gn < N && gk < K) {
                const uchar byte = W[ulong(gn) * row_wb + ulong(gk >> 1u)];
                const uint q0 = uint(byte) & 0xfu;
                const uint g0 = lfm_group_idx(gk, gs);
                const ulong sbo0 = ulong(gn) * ng + ulong(g0);
                v0 = fma(float(q0), lfm_bf16_to_f32(S[sbo0]), lfm_bf16_to_f32(B[sbo0]));
                if (gk + 1u < K) {
                    const uint q1 = uint(byte) >> 4u;
                    const ulong sbo1 = even_gs ? sbo0 : (ulong(gn) * ng + ulong(lfm_group_idx(gk + 1u, gs)));
                    v1 = fma(float(q1), lfm_bf16_to_f32(S[sbo1]), lfm_bf16_to_f32(B[sbo1]));
                }
            }
            Bs[nr * 36u + kp] = v0;
            Bs[nr * 36u + kp + 1u] = v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 32u; kf += 8u) {
            simdgroup_float8x8 af[2], bf[2];
            simdgroup_load(af[0], As + (sg_m + 0u) * 36u + kf, 36u);
            simdgroup_load(af[1], As + (sg_m + 8u) * 36u + kf, 36u);
            simdgroup_load(bf[0], Bs + (sg_n + 0u) * 36u + kf, 36u, ulong2(0ul), true);
            simdgroup_load(bf[1], Bs + (sg_n + 8u) * 36u + kf, 36u, ulong2(0ul), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni)
                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint gm = m0 + sg_m + mi * 8u + fm;
        if (gm >= M) continue;
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = n0 + sg_n + ni * 8u + fn;
            if (gn < N) y[ulong(gm) * ulong(N) + ulong(gn)] = acc[mi][ni].thread_elements()[0];
            if (gn + 1u < N) y[ulong(gm) * ulong(N) + ulong(gn + 1u)] = acc[mi][ni].thread_elements()[1];
        }
    }
}

// ============================================================================
// 18. lfm_q8_gemm_tiled (arbitrary M, N, K tiled simdgroup_float8x8 Q8 GEMM)
// Tile: BM=32, BN=32, BK=32; 4 SGs (2x2 of 16x16), 128 threads/TG.
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=y(float), 11=LfmParams
// Params: u0=M, u1=N, u2=K, u3=group_size(32|64)
// Grid: (ceil(N / 32), ceil(M / 32), 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q8_gemm_tiled(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[32u * 36u];
    alignas(16) threadgroup float Bs[32u * 36u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint gs = p.u[3];
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (M == 0u || N == 0u || K == 0u || gs == 0u || m0 >= M || n0 >= N) return;

    const ulong ng = ulong(K) / ulong(gs);
    const uint sg_m = (simd >> 1u) * 16u;
    const uint sg_n = (simd & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint rr = idx >> 5u;
            const uint kk = idx & 31u;
            const uint gm = m0 + rr;
            const uint gk = k0 + kk;
            As[rr * 36u + kk] = (gm < M && gk < K) ? x[ulong(gm) * ulong(K) + ulong(gk)] : 0.0f;
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint nr = idx >> 5u;
            const uint kk = idx & 31u;
            const uint gn = n0 + nr;
            const uint gk = k0 + kk;
            float wv = 0.0f;
            if (gn < N && gk < K) {
                const uint q = uint(W[ulong(gn) * ulong(K) + ulong(gk)]);
                const ulong sbo = ulong(gn) * ng + ulong(lfm_group_idx(gk, gs));
                wv = fma(float(q), lfm_bf16_to_f32(S[sbo]), lfm_bf16_to_f32(B[sbo]));
            }
            Bs[nr * 36u + kk] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 32u; kf += 8u) {
            simdgroup_float8x8 af[2], bf[2];
            simdgroup_load(af[0], As + (sg_m + 0u) * 36u + kf, 36u);
            simdgroup_load(af[1], As + (sg_m + 8u) * 36u + kf, 36u);
            simdgroup_load(bf[0], Bs + (sg_n + 0u) * 36u + kf, 36u, ulong2(0ul), true);
            simdgroup_load(bf[1], Bs + (sg_n + 8u) * 36u + kf, 36u, ulong2(0ul), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni)
                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint gm = m0 + sg_m + mi * 8u + fm;
        if (gm >= M) continue;
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = n0 + sg_n + ni * 8u + fn;
            if (gn < N) y[ulong(gm) * ulong(N) + ulong(gn)] = acc[mi][ni].thread_elements()[0];
            if (gn + 1u < N) y[ulong(gm) * ulong(N) + ulong(gn + 1u)] = acc[mi][ni].thread_elements()[1];
        }
    }
}

// ============================================================================
// 19. lfm_conv_step_b1 (bcx layout: [B=0..H, C=H..2H, X=2H..3H])
// Buffers: 0=bcx(float), 1=ring(float), 2=w(ushort), 3=out(float), 11=LfmParams
// Params: u0=H, u1=taps, u2=cap, u3=pos, u4=ringLayerOff(elem)
// Grid: (ceil(H / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_step_b1(
    const device float *bcx [[buffer(0)]],
    device float *ring [[buffer(1)]],
    const device ushort *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant LfmParams &p [[buffer(11)]],
    uint c [[thread_position_in_grid]]) {
    const uint H = p.u[0];
    const uint taps = p.u[1];
    const uint cap = p.u[2];
    const uint pos = p.u[3];
    const ulong l_off = ulong(p.u[4]);
    if (c >= H || cap == 0u) return;

    const float u = bcx[c] * bcx[2ul * ulong(H) + ulong(c)];
    ring[l_off + ulong(pos % cap) * ulong(H) + ulong(c)] = u;

    float cv = 0.0f;
    const ulong w_base = ulong(c) * ulong(taps);
    for (uint k = 0u; k < taps; ++k) {
        const long q = long(pos) - long(taps) + 1l + long(k);
        const float rv = (q < 0l) ? 0.0f : ring[l_off + ulong(uint(q) % cap) * ulong(H) + ulong(c)];
        cv = fma(lfm_bf16_to_f32(w[w_base + ulong(k)]), rv, cv);
    }
    out[c] = bcx[ulong(H) + ulong(c)] * cv;
}

// ============================================================================
// 20. lfm_conv_prefill (1 thread per channel c, sequential across M rows)
// Buffers: 0=bcx(float [M,3H]), 1=ring(float), 2=w(ushort), 3=out(float [M,H]), 11=LfmParams
// Params: u0=M, u1=H, u2=taps, u3=cap, u4=pos0, u5=ringLayerOff(elem)
// Grid: (ceil(H / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_prefill(
    const device float *bcx [[buffer(0)]],
    device float *ring [[buffer(1)]],
    const device ushort *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant LfmParams &p [[buffer(11)]],
    uint c [[thread_position_in_grid]]) {
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint taps = p.u[2];
    const uint cap = p.u[3];
    const uint pos0 = p.u[4];
    const ulong l_off = ulong(p.u[5]);
    if (c >= H || cap == 0u) return;

    const ulong stride_bcx = 3ul * ulong(H);
    const ulong w_base = ulong(c) * ulong(taps);

    if (taps <= 16u) {
        float wv[16];
        float hist[16];
        for (uint k = 0u; k < taps; ++k) {
            wv[k] = lfm_bf16_to_f32(w[w_base + ulong(k)]);
            const long q = long(pos0) - long(taps) + 1l + long(k);
            hist[k] = (k + 1u < taps && q >= 0l)
                ? ring[l_off + ulong(uint(q) % cap) * ulong(H) + ulong(c)]
                : 0.0f;
        }
        for (uint r = 0u; r < M; ++r) {
            const ulong br = ulong(r) * stride_bcx;
            const float u = bcx[br + ulong(c)] * bcx[br + 2ul * ulong(H) + ulong(c)];
            ring[l_off + ulong((pos0 + r) % cap) * ulong(H) + ulong(c)] = u;
            if (taps > 0u) hist[taps - 1u] = u;
            float cv = 0.0f;
            for (uint k = 0u; k < taps; ++k) cv = fma(wv[k], hist[k], cv);
            out[ulong(r) * ulong(H) + ulong(c)] = bcx[br + ulong(H) + ulong(c)] * cv;
            for (uint k = 0u; k + 1u < taps; ++k) hist[k] = hist[k + 1u];
        }
        return;
    }

    for (uint r = 0u; r < M; ++r) {
        const ulong br = ulong(r) * stride_bcx;
        const uint pos = pos0 + r;
        const float u = bcx[br + ulong(c)] * bcx[br + 2ul * ulong(H) + ulong(c)];
        ring[l_off + ulong(pos % cap) * ulong(H) + ulong(c)] = u;
        float cv = 0.0f;
        for (uint k = 0u; k < taps; ++k) {
            const long q = long(pos) - long(taps) + 1l + long(k);
            const float rv = (q < 0l) ? 0.0f : ring[l_off + ulong(uint(q) % cap) * ulong(H) + ulong(c)];
            cv = fma(lfm_bf16_to_f32(w[w_base + ulong(k)]), rv, cv);
        }
        out[ulong(r) * ulong(H) + ulong(c)] = bcx[br + ulong(H) + ulong(c)] * cv;
    }
}

// ============================================================================
// 21. lfm_conv_batch_step
// Buffers: 0=bcx(float [B,3H]), 1=ring(float), 2=w(ushort), 3=pos(uint [B]),
//          4=out(float [B,H]), 5=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=H, u2=taps, u3=cap, u4=slotStride(elem), u5=layerOff(elem)
// Grid: (ceil(B * H / 256), 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_batch_step(
    const device float *bcx [[buffer(0)]],
    device float *ring [[buffer(1)]],
    const device ushort *w [[buffer(2)]],
    const device uint *pos [[buffer(3)]],
    device float *out [[buffer(4)]],
    const device uint *slotIds [[buffer(5)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint B_cnt = p.u[0];
    const uint H = p.u[1];
    const uint taps = p.u[2];
    const uint cap = p.u[3];
    if (H == 0u || cap == 0u) return;
    const ulong total = ulong(B_cnt) * ulong(H);
    if (ulong(gid) >= total) return;

    const uint b = gid / H;
    const uint c = gid % H;
    const uint slot = slotIds[b];
    const uint ps = pos[b];
    const ulong r_base = ulong(slot) * ulong(p.u[4]) + ulong(p.u[5]);
    const ulong br = ulong(b) * 3ul * ulong(H);
    const float u = bcx[br + ulong(c)] * bcx[br + 2ul * ulong(H) + ulong(c)];
    ring[r_base + ulong(ps % cap) * ulong(H) + ulong(c)] = u;

    float cv = 0.0f;
    const ulong w_base = ulong(c) * ulong(taps);
    for (uint k = 0u; k < taps; ++k) {
        const long q = long(ps) - long(taps) + 1l + long(k);
        const float rv = (q < 0l) ? 0.0f : ring[r_base + ulong(uint(q) % cap) * ulong(H) + ulong(c)];
        cv = fma(lfm_bf16_to_f32(w[w_base + ulong(k)]), rv, cv);
    }
    out[ulong(b) * ulong(H) + ulong(c)] = bcx[br + ulong(H) + ulong(c)] * cv;
}

// ============================================================================
// 22. lfm_conv_copy_prefix_tail
// Copies last min(pfxLen, taps) positions [pfxLen - keep, pfxLen) to every batch slot.
// Buffers: 0=pfx_ring(float), 1=batch_ring(float), 11=LfmParams
// Params: u0=B, u1=H, u2=taps, u3=cap, u4=pfxLen, u5=slotStride(elem), u6=layerOff(elem)
// Grid: (ceil(H / 256), B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_copy_prefix_tail(
    const device float *pfx_ring [[buffer(0)]],
    device float *batch_ring [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint B_cnt = p.u[0];
    const uint H = p.u[1];
    const uint taps = p.u[2];
    const uint cap = p.u[3];
    const uint pfx_len = p.u[4];
    const uint s = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (s >= B_cnt || c >= H || cap == 0u || taps == 0u || pfx_len == 0u) return;

    const uint keep = min(pfx_len, taps);
    const uint t0 = pfx_len - keep;
    const ulong l_off = ulong(p.u[6]);
    const ulong dst_base = ulong(s) * ulong(p.u[5]) + l_off;
    for (uint i = 0u; i < keep; ++i) {
        const ulong off = ulong((t0 + i) % cap) * ulong(H) + ulong(c);
        batch_ring[dst_base + off] = pfx_ring[l_off + off];
    }
}

// ============================================================================
// 23. lfm_conv_tree_verify (does NOT modify ring; stores u=B*X in gated[t*H+c])
// Buffers: 0=bcx(float [M,3H]), 1=ring(float), 2=w(ushort), 3=parent(int),
//          4=depth(uint), 5=gated(float [M,H]), 6=out(float [M,H]), 11=LfmParams
// Params: u0=M, u1=H, u2=taps, u3=cap, u4=pos0, u5=ringLayerOff(elem)
// Grid: (ceil(H / 256), M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_tree_verify(
    const device float *bcx [[buffer(0)]],
    const device float *ring [[buffer(1)]],
    const device ushort *w [[buffer(2)]],
    const device int *parent [[buffer(3)]],
    const device uint *depth [[buffer(4)]],
    device float *gated [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint taps = p.u[2];
    const uint cap = p.u[3];
    const uint pos0 = p.u[4];
    const ulong l_off = ulong(p.u[5]);
    const uint t = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (t >= M || c >= H || cap == 0u) return;

    const ulong stride_bcx = 3ul * ulong(H);
    const ulong br_t = ulong(t) * stride_bcx;
    const float self_u = bcx[br_t + ulong(c)] * bcx[br_t + 2ul * ulong(H) + ulong(c)];
    gated[ulong(t) * ulong(H) + ulong(c)] = self_u;

    const uint d = depth[t];
    const ulong w_base = ulong(c) * ulong(taps);
    float acc = 0.0f;

    if (taps <= 16u) {
        float win[16];
        int node = int(t);
        for (uint i = 0u; i < taps; ++i) {
            const uint j = taps - 1u - i;
            if (node >= 0) {
                if (node == int(t)) {
                    win[j] = self_u;
                } else {
                    const ulong br_n = ulong(uint(node)) * stride_bcx;
                    win[j] = bcx[br_n + ulong(c)] * bcx[br_n + 2ul * ulong(H) + ulong(c)];
                }
                node = parent[node];
            } else {
                const uint back = i - d - 1u;
                win[j] = (back >= pos0)
                    ? 0.0f
                    : ring[l_off + ulong((pos0 - 1u - back) % cap) * ulong(H) + ulong(c)];
            }
        }
        for (uint j = 0u; j < taps; ++j) {
            acc = fma(lfm_bf16_to_f32(w[w_base + ulong(j)]), win[j], acc);
        }
    } else {
        for (uint j = 0u; j < taps; ++j) {
            const uint back_steps = taps - 1u - j;
            float u = 0.0f;
            if (back_steps <= d) {
                int node = int(t);
                for (uint s = 0u; s < back_steps && node >= 0; ++s) node = parent[node];
                if (node >= 0) {
                    const ulong br_n = ulong(uint(node)) * stride_bcx;
                    u = bcx[br_n + ulong(c)] * bcx[br_n + 2ul * ulong(H) + ulong(c)];
                }
            } else {
                const uint back = back_steps - d - 1u;
                u = (back >= pos0)
                    ? 0.0f
                    : ring[l_off + ulong((pos0 - 1u - back) % cap) * ulong(H) + ulong(c)];
            }
            acc = fma(lfm_bf16_to_f32(w[w_base + ulong(j)]), u, acc);
        }
    }
    out[ulong(t) * ulong(H) + ulong(c)] = bcx[br_t + ulong(H) + ulong(c)] * acc;
}

// ============================================================================
// 24. lfm_conv_tree_commit
// Buffers: 0=ring(float), 1=gated(float), 2=path(uint), 11=LfmParams
// Params: u0=kept, u1=H, u2=cap, u3=pos0, u4=ringLayerOff(elem)
// Grid: (ceil(H / 256), kept, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_conv_tree_commit(
    device float *ring [[buffer(0)]],
    const device float *gated [[buffer(1)]],
    const device uint *path [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint kept = p.u[0];
    const uint H = p.u[1];
    const uint cap = p.u[2];
    const uint i = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (i >= kept || c >= H || cap == 0u) return;
    if (kept > cap && i < kept - cap) return;
    const uint slot = (p.u[3] + i) % cap;
    ring[ulong(p.u[4]) + ulong(slot) * ulong(H) + ulong(c)] = gated[ulong(path[i]) * ulong(H) + ulong(c)];
}

// ============================================================================
// 25. lfm_rope_rot (rotate-half (j, j + rot/2), metal::precise::cos/sin)
// Buffers: 0=x(float), 1=freqs(float), 11=LfmParams
// Params: u0=M, u1=nHeads, u2=dim, u3=rot, u4=pos0, u5=freqOff(elem)
// Grid: (ceil(M * nHeads * (rot / 2) / 64), 1, 1), tg: (64, 1, 1)
// ============================================================================
kernel void lfm_rope_rot(
    device float *x [[buffer(0)]],
    const device float *freqs [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint half_rot = p.u[3] >> 1u;
    const uint nH = p.u[1];
    if (half_rot == 0u || nH == 0u) return;
    const uint per_row = nH * half_rot;
    if (gid >= p.u[0] * per_row) return;
    const uint r = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_rot;
    const uint j = rem % half_rot;
    const float theta = float(p.u[4] + r) * freqs[ulong(p.u[5]) + ulong(j)];
    const float cv = metal::precise::cos(theta);
    const float sv = metal::precise::sin(theta);
    device float *hp = x + (ulong(r) * ulong(nH) + ulong(h)) * ulong(p.u[2]);
    const float a = hp[j];
    const float b = hp[j + half_rot];
    hp[j] = a * cv - b * sv;
    hp[j + half_rot] = a * sv + b * cv;
}

// ============================================================================
// 26. lfm_rope_batch (rotate-half using per-slot pos[b])
// Buffers: 0=x(float), 1=freqs(float), 2=pos(uint [B]), 11=LfmParams
// Params: u0=B, u1=nHeads, u2=dim, u3=rot, u4=freqOff(elem)
// Grid: (ceil(B * nHeads * (rot / 2) / 64), 1, 1), tg: (64, 1, 1)
// ============================================================================
kernel void lfm_rope_batch(
    device float *x [[buffer(0)]],
    const device float *freqs [[buffer(1)]],
    const device uint *pos [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint half_rot = p.u[3] >> 1u;
    const uint nH = p.u[1];
    if (half_rot == 0u || nH == 0u) return;
    const uint per_row = nH * half_rot;
    if (gid >= p.u[0] * per_row) return;
    const uint s = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_rot;
    const uint j = rem % half_rot;
    const float theta = float(pos[s]) * freqs[ulong(p.u[4]) + ulong(j)];
    const float cv = metal::precise::cos(theta);
    const float sv = metal::precise::sin(theta);
    device float *hp = x + (ulong(s) * ulong(nH) + ulong(h)) * ulong(p.u[2]);
    const float a = hp[j];
    const float b = hp[j + half_rot];
    hp[j] = a * cv - b * sv;
    hp[j + half_rot] = a * sv + b * cv;
}

// ============================================================================
// 27. lfm_rope_tree (rotate-half using pos0 + depth[r])
// Buffers: 0=x(float), 1=freqs(float), 2=depth(uint), 11=LfmParams
// Params: u0=M, u1=nHeads, u2=dim, u3=rot, u4=pos0, u5=freqOff(elem)
// Grid: (ceil(M * nHeads * (rot / 2) / 64), 1, 1), tg: (64, 1, 1)
// ============================================================================
kernel void lfm_rope_tree(
    device float *x [[buffer(0)]],
    const device float *freqs [[buffer(1)]],
    const device uint *depth [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint half_rot = p.u[3] >> 1u;
    const uint nH = p.u[1];
    if (half_rot == 0u || nH == 0u) return;
    const uint per_row = nH * half_rot;
    if (gid >= p.u[0] * per_row) return;
    const uint r = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_rot;
    const uint j = rem % half_rot;
    const float theta = float(p.u[4] + depth[r]) * freqs[ulong(p.u[5]) + ulong(j)];
    const float cv = metal::precise::cos(theta);
    const float sv = metal::precise::sin(theta);
    device float *hp = x + (ulong(r) * ulong(nH) + ulong(h)) * ulong(p.u[2]);
    const float a = hp[j];
    const float b = hp[j + half_rot];
    hp[j] = a * cv - b * sv;
    hp[j + half_rot] = a * sv + b * cv;
}

// ============================================================================
// 28. lfm_kv_store
// Buffers: 0=k(float), 1=v(float), 2=kCache(float), 3=vCache(float), 11=LfmParams
// Params: u0=M, u1=kvDim, u2=cap, u3=pos0, u4=layerOff(elem)
// Grid: (ceil(kvDim / 256), M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_kv_store(
    const device float *k [[buffer(0)]],
    const device float *v [[buffer(1)]],
    device float *kCache [[buffer(2)]],
    device float *vCache [[buffer(3)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint M = p.u[0];
    const uint kvDim = p.u[1];
    const uint cap = p.u[2];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= M || c >= kvDim || cap == 0u) return;
    const ulong src_idx = ulong(r) * ulong(kvDim) + ulong(c);
    const ulong dst_idx = ulong(p.u[4]) + ulong((p.u[3] + r) % cap) * ulong(kvDim) + ulong(c);
    kCache[dst_idx] = k[src_idx];
    vCache[dst_idx] = v[src_idx];
}

// ============================================================================
// 29. lfm_kv_store_batch
// Buffers: 0=k(float), 1=v(float), 2=kCache(float), 3=vCache(float), 4=pos(uint [B]),
//          5=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=kvDim, u2=cap, u3=slotStride(elem), u4=layerOff(elem), u5=posSub
// Grid: (ceil(kvDim / 256), B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_kv_store_batch(
    const device float *k [[buffer(0)]],
    const device float *v [[buffer(1)]],
    device float *kCache [[buffer(2)]],
    device float *vCache [[buffer(3)]],
    const device uint *pos [[buffer(4)]],
    const device uint *slotIds [[buffer(5)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint B_cnt = p.u[0];
    const uint kvDim = p.u[1];
    const uint cap = p.u[2];
    const uint posSub = p.u[5];
    const uint b = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (b >= B_cnt || c >= kvDim || cap == 0u) return;
    const uint slot = slotIds[b];
    const uint rel_pos = (pos[b] >= posSub) ? (pos[b] - posSub) : 0u;
    const ulong src_idx = ulong(b) * ulong(kvDim) + ulong(c);
    const ulong dst_idx = ulong(slot) * ulong(p.u[3]) + ulong(p.u[4]) +
                          ulong(rel_pos % cap) * ulong(kvDim) + ulong(c);
    kCache[dst_idx] = k[src_idx];
    vCache[dst_idx] = v[src_idx];
}

// ============================================================================
// 30. lfm_attn_decode_gated (8 SGs / 256 threads per Q head; fused sigmoid gate)
// Buffers: 0=q, 1=kCache, 2=vCache, 3=gate, 4=out, 11=LfmParams
// Params: u0=nH, u1=nKv, u2=dim, u3=win(0=full), u4=cap, u5=pos, u6=layerOff, u7=as_bits(scale)
// Grid: (nH, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_decode_gated(
    const device float *q [[buffer(0)]],
    const device float *kCache [[buffer(1)]],
    const device float *vCache [[buffer(2)]],
    const device float *gate [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint nH = p.u[0];
    const uint nKv = p.u[1];
    const uint dim = p.u[2];
    const uint win = p.u[3];
    const uint cap = p.u[4];
    const uint pos = p.u[5];
    const ulong l_off = ulong(p.u[6]);
    const float scale = as_type<float>(p.u[7]);
    if (h >= nH || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u || cap == 0u) return;

    const uint kvh = h / (nH / nKv);
    const uint start = (win > 0u && pos + 1u > win) ? (pos + 1u - win) : 0u;
    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const device float *qp = q + ulong(h) * ulong(dim);
    device float *op = out + ulong(h) * ulong(dim);

    if (dim == 128u && ((ulong(qp) & 15ul) == 0ul) && ((ulong(op) & 15ul) == 0ul) &&
        ((ulong(kCache + l_off) & 15ul) == 0ul) && ((ulong(vCache + l_off) & 15ul) == 0ul)) {
        const float4 q4 = scale * reinterpret_cast<const device float4 *>(qp)[lane];
        float4 o4 = float4(0.0f);
        float m = -INFINITY, l = 0.0f;
        const device float4 *K4 = reinterpret_cast<const device float4 *>(kCache + l_off);
        const device float4 *V4 = reinterpret_cast<const device float4 *>(vCache + l_off);
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        for (uint t = start + simd; t <= pos; t += 8u) {
            const ulong b4 = ulong(t % cap) * kvDim4 + kvh4 + ulong(lane);
            const float score = simd_sum(dot(q4, K4[b4]));
            lfm_online_update_f4(score, V4[b4], m, l, o4);
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M_val = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M_val)) {
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) {
                    const float f = metal::precise::exp(maxes[s] - M_val);
                    total += sums[s] * f;
                    acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                }
            }
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const float sig = lfm_sigmoid(gate[h]);
        reinterpret_cast<device float4 *>(op)[lane] = acc4 * (inv_t * sig);
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    float qr[8], orv[8];
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
        orv[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = start + simd; t <= pos; t += 8u) {
        const ulong base = l_off + ulong(t % cap) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kCache[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v;
            l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vCache[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vCache[base + ulong(d)];
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) outs[simd][d] = orv[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M_val = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M_val)) {
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) {
                const float f = metal::precise::exp(maxes[s] - M_val);
                total += sums[s] * f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) acc[e] += outs[s][d] * f;
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    const float sig = lfm_sigmoid(gate[h]);
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) op[d] = acc[e] * (inv_t * sig);
    }
}

// ============================================================================
// 31. lfm_attn_prefill_gated (causal / sliding prefill, fused sigmoid gate)
// Buffers: 0=q, 1=kCache, 2=vCache, 3=gate, 4=out, 11=LfmParams
// Params: u0=M, u1=nH, u2=nKv, u3=dim, u4=win, u5=cap, u6=pos0, u7=layerOff, u8=as_bits(scale)
// Grid: (nH, M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_prefill_gated(
    const device float *q [[buffer(0)]],
    const device float *kCache [[buffer(1)]],
    const device float *vCache [[buffer(2)]],
    const device float *gate [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint M = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint dim = p.u[3];
    const uint win = p.u[4];
    const uint cap = p.u[5];
    const uint pos0 = p.u[6];
    const ulong l_off = ulong(p.u[7]);
    const float scale = as_type<float>(p.u[8]);
    const uint h = tgid.x;
    const uint r = tgid.y;
    if (r >= M || h >= nH || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u || cap == 0u) return;

    const uint kvh = h / (nH / nKv);
    const uint qpos = pos0 + r;
    const uint start = (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong q_off = (ulong(r) * ulong(nH) + ulong(h)) * ulong(dim);
    const device float *qp = q + q_off;
    device float *op = out + q_off;
    const float sig = lfm_sigmoid(gate[ulong(r) * ulong(nH) + ulong(h)]);

    if (dim == 128u && ((ulong(qp) & 15ul) == 0ul) && ((ulong(op) & 15ul) == 0ul) &&
        ((ulong(kCache + l_off) & 15ul) == 0ul) && ((ulong(vCache + l_off) & 15ul) == 0ul)) {
        const float4 q4 = scale * reinterpret_cast<const device float4 *>(qp)[lane];
        float4 o4 = float4(0.0f);
        float m = -INFINITY, l = 0.0f;
        const device float4 *K4 = reinterpret_cast<const device float4 *>(kCache + l_off);
        const device float4 *V4 = reinterpret_cast<const device float4 *>(vCache + l_off);
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        for (uint t = start + simd; t <= qpos; t += 8u) {
            const ulong b4 = ulong(t % cap) * kvDim4 + kvh4 + ulong(lane);
            const float score = simd_sum(dot(q4, K4[b4]));
            lfm_online_update_f4(score, V4[b4], m, l, o4);
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M_val = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M_val)) {
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) {
                    const float f = metal::precise::exp(maxes[s] - M_val);
                    total += sums[s] * f;
                    acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                }
            }
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
        reinterpret_cast<device float4 *>(op)[lane] = acc4 * (inv_t * sig);
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    float qr[8], orv[8];
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
        orv[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = start + simd; t <= qpos; t += 8u) {
        const ulong base = l_off + ulong(t % cap) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kCache[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v;
            l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vCache[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vCache[base + ulong(d)];
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) outs[simd][d] = orv[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M_val = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M_val)) {
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) {
                const float f = metal::precise::exp(maxes[s] - M_val);
                total += sums[s] * f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) acc[e] += outs[s][d] * f;
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) op[d] = acc[e] * (inv_t * sig);
    }
}

// ============================================================================
// 32. lfm_attn_batch_gated (GQA4 loads KV once per 4 Q heads; fused gate)
// Buffers: 0=q, 1=kCache, 2=vCache, 3=gate, 4=pos(uint [B]), 5=out, 6=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=nH, u2=nKv, u3=dim, u4=win, u5=cap, u6=slotStride, u7=layerOff, u8=as_bits(scale)
// Grid: (nKv, B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_batch_gated(
    const device float *q [[buffer(0)]],
    const device float *kCache [[buffer(1)]],
    const device float *vCache [[buffer(2)]],
    const device float *gate [[buffer(3)]],
    const device uint *pos [[buffer(4)]],
    device float *out [[buffer(5)]],
    const device uint *slotIds [[buffer(6)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint B_cnt = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint dim = p.u[3];
    const uint win = p.u[4];
    const uint cap = p.u[5];
    const ulong slot_stride = ulong(p.u[6]);
    const ulong l_off = ulong(p.u[7]);
    const float scale = as_type<float>(p.u[8]);
    const uint kvh = tgid.x;
    const uint b = tgid.y;
    if (b >= B_cnt || kvh >= nKv || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u || cap == 0u) return;

    const uint slot = slotIds[b];
    const uint hpkv = nH / nKv;
    const uint h_base = kvh * hpkv;
    const uint qpos = pos[b];
    const uint start = (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong kv_base = ulong(slot) * slot_stride + l_off;
    const ulong q_row = ulong(b) * ulong(nH) * ulong(dim);

    // GQA4 + dim=128 fast path: load each K/V vector once and update all 4 Q heads.
    if (hpkv == 4u && dim == 128u &&
        ((ulong(q + q_row) & 15ul) == 0ul) &&
        ((ulong(out + q_row) & 15ul) == 0ul) &&
        ((ulong(kCache + kv_base) & 15ul) == 0ul) &&
        ((ulong(vCache + kv_base) & 15ul) == 0ul)) {
        float4 q4[4], o4[4];
        float m[4], l[4];
        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            const device float4 *qp4 = reinterpret_cast<const device float4 *>(q + q_row + ulong(h_base + qh) * 128ul);
            q4[qh] = scale * qp4[lane];
            o4[qh] = float4(0.0f);
            m[qh] = -INFINITY;
            l[qh] = 0.0f;
        }
        const device float4 *K4 = reinterpret_cast<const device float4 *>(kCache + kv_base);
        const device float4 *V4 = reinterpret_cast<const device float4 *>(vCache + kv_base);
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        for (uint t = start + simd; t <= qpos; t += 8u) {
            const ulong b4 = ulong(t % cap) * kvDim4 + kvh4 + ulong(lane);
            const float4 kv = K4[b4];
            const float4 vv = V4[b4];
            #pragma unroll
            for (uint qh = 0u; qh < 4u; ++qh) {
                const float sc = simd_sum(dot(q4[qh], kv));
                lfm_online_update_f4(sc, vv, m[qh], l[qh], o4[qh]);
            }
        }
        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            if (lane == 0u) { maxes[simd] = m[qh]; sums[simd] = l[qh]; }
            reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4[qh];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float M_val = -INFINITY;
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
                }
                float total = 0.0f;
                float4 acc4 = float4(0.0f);
                if (isfinite(M_val)) {
                    for (uint s = 0u; s < 8u; ++s) {
                        if (sums[s] > 0.0f) {
                            const float f = metal::precise::exp(maxes[s] - M_val);
                            total += sums[s] * f;
                            acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                        }
                    }
                }
                const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
                const uint h = h_base + qh;
                const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
                device float4 *op4 = reinterpret_cast<device float4 *>(out + q_row + ulong(h) * 128ul);
                op4[lane] = acc4 * (inv_t * sig);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // General path for arbitrary heads_per_kv and dim <= 256.
    const uint E = (dim + 31u) >> 5u;
    for (uint qh = 0u; qh < hpkv; ++qh) {
        const uint h = h_base + qh;
        const device float *qp = q + q_row + ulong(h) * ulong(dim);
        device float *op = out + q_row + ulong(h) * ulong(dim);
        float qr[8], orv[8];
        for (uint e = 0u; e < 8u; ++e) {
            const uint d = lane + 32u * e;
            qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
            orv[e] = 0.0f;
        }
        float m = -INFINITY, l = 0.0f;
        for (uint t = start + simd; t <= qpos; t += 8u) {
            const ulong base = kv_base + ulong(t % cap) * kvDim + kvh_off;
            float dot_v = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) dot_v = fma(qr[e], kCache[base + ulong(d)], dot_v);
            }
            dot_v = simd_sum(dot_v);
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v;
                l = l * f + 1.0f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] = orv[e] * f + vCache[base + ulong(d)];
                }
            } else if (isfinite(dot_v) && isfinite(m)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] += es * vCache[base + ulong(d)];
                }
            }
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) outs[simd][d] = orv[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float M_val = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
            }
            float total = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (isfinite(M_val)) {
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) {
                        const float f = metal::precise::exp(maxes[s] - M_val);
                        total += sums[s] * f;
                        for (uint e = 0u; e < E; ++e) {
                            const uint d = lane + 32u * e;
                            if (d < dim) acc[e] += outs[s][d] * f;
                        }
                    }
                }
            }
            const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
            const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) op[d] = acc[e] * (inv_t * sig);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 33. lfm_attn_cascade_m3_gated (shared prefix KV + per-slot tail KV)
// Buffers: 0=q, 1=pfxK, 2=pfxV, 3=tailK, 4=tailV, 5=gate, 6=pos(uint [B]), 7=out,
//          8=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=nH, u2=nKv, u3=dim, u4=win, u5=pfxLen, u6=pfxCap, u7=tailCap,
//         u8=slotStride, u9=layerOff, u10=as_bits(scale), u11=pfxLayerOff
// Grid: (nKv, B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_cascade_m3_gated(
    const device float *q [[buffer(0)]],
    const device float *pfxK [[buffer(1)]],
    const device float *pfxV [[buffer(2)]],
    const device float *tailK [[buffer(3)]],
    const device float *tailV [[buffer(4)]],
    const device float *gate [[buffer(5)]],
    const device uint *pos [[buffer(6)]],
    device float *out [[buffer(7)]],
    const device uint *slotIds [[buffer(8)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint B_cnt = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint dim = p.u[3];
    const uint win = p.u[4];
    const uint pfxLen = p.u[5];
    const uint pfxCap = p.u[6];
    const uint tailCap = p.u[7];
    const ulong slot_stride = ulong(p.u[8]);
    const ulong l_off = ulong(p.u[9]);
    const float scale = as_type<float>(p.u[10]);
    const ulong pfx_l_off = ulong(p.u[11]);
    const uint kvh = tgid.x;
    const uint b = tgid.y;
    if (b >= B_cnt || kvh >= nKv || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u) return;

    const uint slot = slotIds[b];
    const uint hpkv = nH / nKv;
    const uint h_base = kvh * hpkv;
    const uint qpos = pos[b];
    const uint start = (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
    const uint t_end = qpos + 1u;
    const uint p_end = min(t_end, pfxLen);
    const uint t_start = max(start, pfxLen);
    if ((start < p_end && pfxCap == 0u) || (t_start < t_end && tailCap == 0u)) return;

    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong tail_base = ulong(slot) * slot_stride + l_off;
    const ulong q_row = ulong(b) * ulong(nH) * ulong(dim);

    if (hpkv == 4u && dim == 128u &&
        ((ulong(q + q_row) & 15ul) == 0ul) &&
        ((ulong(out + q_row) & 15ul) == 0ul) &&
        ((ulong(pfxK + pfx_l_off) & 15ul) == 0ul) &&
        ((ulong(pfxV + pfx_l_off) & 15ul) == 0ul) &&
        ((ulong(tailK + tail_base) & 15ul) == 0ul) &&
        ((ulong(tailV + tail_base) & 15ul) == 0ul)) {
        float4 q4[4], o4[4];
        float m[4], l[4];
        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            const device float4 *qp4 = reinterpret_cast<const device float4 *>(q + q_row + ulong(h_base + qh) * 128ul);
            q4[qh] = scale * qp4[lane];
            o4[qh] = float4(0.0f);
            m[qh] = -INFINITY;
            l[qh] = 0.0f;
        }
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        const device float4 *PK4 = reinterpret_cast<const device float4 *>(pfxK + pfx_l_off);
        const device float4 *PV4 = reinterpret_cast<const device float4 *>(pfxV + pfx_l_off);
        const device float4 *TK4 = reinterpret_cast<const device float4 *>(tailK + tail_base);
        const device float4 *TV4 = reinterpret_cast<const device float4 *>(tailV + tail_base);

        for (uint t = start + simd; t < p_end; t += 8u) {
            const ulong b4 = ulong(t % pfxCap) * kvDim4 + kvh4 + ulong(lane);
            const float4 kv = PK4[b4];
            const float4 vv = PV4[b4];
            #pragma unroll
            for (uint qh = 0u; qh < 4u; ++qh) {
                const float sc = simd_sum(dot(q4[qh], kv));
                lfm_online_update_f4(sc, vv, m[qh], l[qh], o4[qh]);
            }
        }
        for (uint t = t_start + simd; t < t_end; t += 8u) {
            const ulong b4 = ulong((t - pfxLen) % tailCap) * kvDim4 + kvh4 + ulong(lane);
            const float4 kv = TK4[b4];
            const float4 vv = TV4[b4];
            #pragma unroll
            for (uint qh = 0u; qh < 4u; ++qh) {
                const float sc = simd_sum(dot(q4[qh], kv));
                lfm_online_update_f4(sc, vv, m[qh], l[qh], o4[qh]);
            }
        }

        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            if (lane == 0u) { maxes[simd] = m[qh]; sums[simd] = l[qh]; }
            reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4[qh];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float M_val = -INFINITY;
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
                }
                float total = 0.0f;
                float4 acc4 = float4(0.0f);
                if (isfinite(M_val)) {
                    for (uint s = 0u; s < 8u; ++s) {
                        if (sums[s] > 0.0f) {
                            const float f = metal::precise::exp(maxes[s] - M_val);
                            total += sums[s] * f;
                            acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                        }
                    }
                }
                const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
                const uint h = h_base + qh;
                const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
                device float4 *op4 = reinterpret_cast<device float4 *>(out + q_row + ulong(h) * 128ul);
                op4[lane] = acc4 * (inv_t * sig);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    for (uint qh = 0u; qh < hpkv; ++qh) {
        const uint h = h_base + qh;
        const device float *qp = q + q_row + ulong(h) * ulong(dim);
        device float *op = out + q_row + ulong(h) * ulong(dim);
        float qr[8], orv[8];
        for (uint e = 0u; e < 8u; ++e) {
            const uint d = lane + 32u * e;
            qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
            orv[e] = 0.0f;
        }
        float m = -INFINITY, l = 0.0f;
        for (uint t = start + simd; t < p_end; t += 8u) {
            const ulong base = pfx_l_off + ulong(t % pfxCap) * kvDim + kvh_off;
            float dot_v = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) dot_v = fma(qr[e], pfxK[base + ulong(d)], dot_v);
            }
            dot_v = simd_sum(dot_v);
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v; l = l * f + 1.0f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] = orv[e] * f + pfxV[base + ulong(d)];
                }
            } else if (isfinite(dot_v) && isfinite(m)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] += es * pfxV[base + ulong(d)];
                }
            }
        }
        for (uint t = t_start + simd; t < t_end; t += 8u) {
            const ulong base = tail_base + ulong((t - pfxLen) % tailCap) * kvDim + kvh_off;
            float dot_v = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) dot_v = fma(qr[e], tailK[base + ulong(d)], dot_v);
            }
            dot_v = simd_sum(dot_v);
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v; l = l * f + 1.0f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] = orv[e] * f + tailV[base + ulong(d)];
                }
            } else if (isfinite(dot_v) && isfinite(m)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] += es * tailV[base + ulong(d)];
                }
            }
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) outs[simd][d] = orv[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float M_val = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
            }
            float total = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (isfinite(M_val)) {
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) {
                        const float f = metal::precise::exp(maxes[s] - M_val);
                        total += sums[s] * f;
                        for (uint e = 0u; e < E; ++e) {
                            const uint d = lane + 32u * e;
                            if (d < dim) acc[e] += outs[s][d] * f;
                        }
                    }
                }
            }
            const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
            const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) op[d] = acc[e] * (inv_t * sig);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 34. lfm_attn_cascade_merge_gated
// Merges unnormalized prefix online-softmax state (pfxM, pfxL, pfxO) with tail KV [pfxLen..pos[b]].
// pfxML layout: [B, nH, 2] where [0]=pfxM (natural-log), [1]=pfxL (sum of exp(s - pfxM)).
// pfxO layout:  [B, nH, dim] unnormalized sum(exp(s - pfxM) * V).
// Buffers: 0=q, 1=tailK, 2=tailV, 3=pfxO, 4=pfxML(f32 [B,nH,2]), 5=gate, 6=pos(uint [B]),
//          7=out, 8=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=nH, u2=nKv, u3=dim, u4=win, u5=pfxLen, u6=tailCap, u7=slotStride, u8=layerOff, u9=as_bits(scale)
// Grid: (nKv, B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_cascade_merge_gated(
    const device float *q [[buffer(0)]],
    const device float *tailK [[buffer(1)]],
    const device float *tailV [[buffer(2)]],
    const device float *pfxO [[buffer(3)]],
    const device float *pfxML [[buffer(4)]],
    const device float *gate [[buffer(5)]],
    const device uint *pos [[buffer(6)]],
    device float *out [[buffer(7)]],
    const device uint *slotIds [[buffer(8)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint B_cnt = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint dim = p.u[3];
    const uint win = p.u[4];
    const uint pfxLen = p.u[5];
    const uint tailCap = p.u[6];
    const ulong slot_stride = ulong(p.u[7]);
    const ulong l_off = ulong(p.u[8]);
    const float scale = as_type<float>(p.u[9]);
    const uint kvh = tgid.x;
    const uint b = tgid.y;
    if (b >= B_cnt || kvh >= nKv || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u) return;

    const uint slot = slotIds[b];
    const uint hpkv = nH / nKv;
    const uint h_base = kvh * hpkv;
    const uint qpos = pos[b];
    const uint start = (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
    const uint t_start = max(start, pfxLen);
    const uint t_end = qpos + 1u;
    if (t_start < t_end && tailCap == 0u) return;

    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong tail_base = ulong(slot) * slot_stride + l_off;
    const ulong q_row = ulong(b) * ulong(nH) * ulong(dim);

    if (hpkv == 4u && dim == 128u &&
        ((ulong(q + q_row) & 15ul) == 0ul) &&
        ((ulong(pfxO + q_row) & 15ul) == 0ul) &&
        ((ulong(out + q_row) & 15ul) == 0ul) &&
        ((ulong(tailK + tail_base) & 15ul) == 0ul) &&
        ((ulong(tailV + tail_base) & 15ul) == 0ul)) {
        float4 q4[4], o4[4];
        float m[4], l[4];
        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            const device float4 *qp4 = reinterpret_cast<const device float4 *>(q + q_row + ulong(h_base + qh) * 128ul);
            q4[qh] = scale * qp4[lane];
            o4[qh] = float4(0.0f);
            m[qh] = -INFINITY;
            l[qh] = 0.0f;
        }
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        const device float4 *TK4 = reinterpret_cast<const device float4 *>(tailK + tail_base);
        const device float4 *TV4 = reinterpret_cast<const device float4 *>(tailV + tail_base);
        for (uint t = t_start + simd; t < t_end; t += 8u) {
            const ulong b4 = ulong((t - pfxLen) % tailCap) * kvDim4 + kvh4 + ulong(lane);
            const float4 kv = TK4[b4];
            const float4 vv = TV4[b4];
            #pragma unroll
            for (uint qh = 0u; qh < 4u; ++qh) {
                const float sc = simd_sum(dot(q4[qh], kv));
                lfm_online_update_f4(sc, vv, m[qh], l[qh], o4[qh]);
            }
        }
        #pragma unroll
        for (uint qh = 0u; qh < 4u; ++qh) {
            if (lane == 0u) { maxes[simd] = m[qh]; sums[simd] = l[qh]; }
            reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4[qh];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint h = h_base + qh;
                const ulong ml_idx = (ulong(b) * ulong(nH) + ulong(h)) * 2ul;
                const float pfxM = pfxML[ml_idx + 0ul];
                const float pfxL = pfxML[ml_idx + 1ul];
                const bool has_pfx = (pfxL > 0.0f) && isfinite(pfxM);
                float M_val = has_pfx ? pfxM : -INFINITY;
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
                }
                float total = 0.0f;
                float4 acc4 = float4(0.0f);
                if (isfinite(M_val)) {
                    if (has_pfx) {
                        const float fp = metal::precise::exp(pfxM - M_val);
                        total += pfxL * fp;
                        acc4 += reinterpret_cast<const device float4 *>(pfxO + q_row + ulong(h) * 128ul)[lane] * fp;
                    }
                    for (uint s = 0u; s < 8u; ++s) {
                        if (sums[s] > 0.0f) {
                            const float f = metal::precise::exp(maxes[s] - M_val);
                            total += sums[s] * f;
                            acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                        }
                    }
                }
                const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
                const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
                device float4 *op4 = reinterpret_cast<device float4 *>(out + q_row + ulong(h) * 128ul);
                op4[lane] = acc4 * (inv_t * sig);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    for (uint qh = 0u; qh < hpkv; ++qh) {
        const uint h = h_base + qh;
        const device float *qp = q + q_row + ulong(h) * ulong(dim);
        const device float *pop = pfxO + q_row + ulong(h) * ulong(dim);
        device float *op = out + q_row + ulong(h) * ulong(dim);
        float qr[8], orv[8];
        for (uint e = 0u; e < 8u; ++e) {
            const uint d = lane + 32u * e;
            qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
            orv[e] = 0.0f;
        }
        float m = -INFINITY, l = 0.0f;
        for (uint t = t_start + simd; t < t_end; t += 8u) {
            const ulong base = tail_base + ulong((t - pfxLen) % tailCap) * kvDim + kvh_off;
            float dot_v = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) dot_v = fma(qr[e], tailK[base + ulong(d)], dot_v);
            }
            dot_v = simd_sum(dot_v);
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v; l = l * f + 1.0f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] = orv[e] * f + tailV[base + ulong(d)];
                }
            } else if (isfinite(dot_v) && isfinite(m)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) orv[e] += es * tailV[base + ulong(d)];
                }
            }
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) outs[simd][d] = orv[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const ulong ml_idx = (ulong(b) * ulong(nH) + ulong(h)) * 2ul;
            const float pfxM = pfxML[ml_idx + 0ul];
            const float pfxL = pfxML[ml_idx + 1ul];
            const bool has_pfx = (pfxL > 0.0f) && isfinite(pfxM);
            float M_val = has_pfx ? pfxM : -INFINITY;
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
            }
            float total = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (isfinite(M_val)) {
                if (has_pfx) {
                    const float fp = metal::precise::exp(pfxM - M_val);
                    total += pfxL * fp;
                    for (uint e = 0u; e < E; ++e) {
                        const uint d = lane + 32u * e;
                        if (d < dim) acc[e] += pop[d] * fp;
                    }
                }
                for (uint s = 0u; s < 8u; ++s) {
                    if (sums[s] > 0.0f) {
                        const float f = metal::precise::exp(maxes[s] - M_val);
                        total += sums[s] * f;
                        for (uint e = 0u; e < E; ++e) {
                            const uint d = lane + 32u * e;
                            if (d < dim) acc[e] += outs[s][d] * f;
                        }
                    }
                }
            }
            const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
            const float sig = lfm_sigmoid(gate[ulong(b) * ulong(nH) + ulong(h)]);
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) op[d] = acc[e] * (inv_t * sig);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 35. lfm_attn_tree_verify_gated (cache [start, pos0) + tree ancMask in kCur/vCur)
// Buffers: 0=q, 1=kCache, 2=vCache, 3=gate, 4=ancMask(uint), 5=depth(uint),
//          6=out, 7=kCur, 8=vCur, 11=LfmParams
// Params: u0=M, u1=nH, u2=nKv, u3=dim, u4=win, u5=cap, u6=pos0, u7=layerOff, u8=as_bits(scale)
// Grid: (nH, M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_attn_tree_verify_gated(
    const device float *q [[buffer(0)]],
    const device float *kCache [[buffer(1)]],
    const device float *vCache [[buffer(2)]],
    const device float *gate [[buffer(3)]],
    const device uint *ancMask [[buffer(4)]],
    const device uint *depth [[buffer(5)]],
    device float *out [[buffer(6)]],
    const device float *kCur [[buffer(7)]],
    const device float *vCur [[buffer(8)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint M = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint dim = p.u[3];
    const uint win = p.u[4];
    const uint cap = p.u[5];
    const uint pos0 = p.u[6];
    const ulong l_off = ulong(p.u[7]);
    const float scale = as_type<float>(p.u[8]);
    const uint h = tgid.x;
    const uint r = tgid.y;
    if (r >= M || h >= nH || nKv == 0u || (nH % nKv) != 0u || dim == 0u || dim > 256u) return;

    const uint q_abs = pos0 + depth[r];
    const uint start = (win > 0u && q_abs + 1u > win) ? (q_abs + 1u - win) : 0u;
    if (start < pos0 && cap == 0u) return;

    const uint kvh = h / (nH / nKv);
    const uint mask = ancMask[r];
    const uint tree_m = min(M, 32u);
    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong q_off = (ulong(r) * ulong(nH) + ulong(h)) * ulong(dim);
    const device float *qp = q + q_off;
    device float *op = out + q_off;
    const float sig = lfm_sigmoid(gate[ulong(r) * ulong(nH) + ulong(h)]);

    if (dim == 128u &&
        ((ulong(qp) & 15ul) == 0ul) &&
        ((ulong(op) & 15ul) == 0ul) &&
        ((ulong(kCache + l_off) & 15ul) == 0ul) &&
        ((ulong(vCache + l_off) & 15ul) == 0ul) &&
        ((ulong(kCur) & 15ul) == 0ul) &&
        ((ulong(vCur) & 15ul) == 0ul)) {
        const float4 q4 = scale * reinterpret_cast<const device float4 *>(qp)[lane];
        float4 o4 = float4(0.0f);
        float m = -INFINITY, l = 0.0f;
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        const device float4 *KC4 = reinterpret_cast<const device float4 *>(kCache + l_off);
        const device float4 *VC4 = reinterpret_cast<const device float4 *>(vCache + l_off);
        const device float4 *KN4 = reinterpret_cast<const device float4 *>(kCur);
        const device float4 *VN4 = reinterpret_cast<const device float4 *>(vCur);

        for (uint t = start + simd; t < pos0; t += 8u) {
            const ulong b4 = ulong(t % cap) * kvDim4 + kvh4 + ulong(lane);
            const float sc = simd_sum(dot(q4, KC4[b4]));
            lfm_online_update_f4(sc, VC4[b4], m, l, o4);
        }
        for (uint c = simd; c < tree_m; c += 8u) {
            if ((mask & (1u << c)) == 0u) continue;
            if (win > 0u && (pos0 + depth[c]) < start) continue;
            const ulong b4 = ulong(c) * kvDim4 + kvh4 + ulong(lane);
            const float sc = simd_sum(dot(q4, KN4[b4]));
            lfm_online_update_f4(sc, VN4[b4], m, l, o4);
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M_val = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M_val)) {
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) {
                    const float f = metal::precise::exp(maxes[s] - M_val);
                    total += sums[s] * f;
                    acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                }
            }
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
        reinterpret_cast<device float4 *>(op)[lane] = acc4 * (inv_t * sig);
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    float qr[8], orv[8];
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
        orv[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = start + simd; t < pos0; t += 8u) {
        const ulong base = l_off + ulong(t % cap) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kCache[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v; l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vCache[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vCache[base + ulong(d)];
            }
        }
    }
    for (uint c = simd; c < tree_m; c += 8u) {
        if ((mask & (1u << c)) == 0u) continue;
        if (win > 0u && (pos0 + depth[c]) < start) continue;
        const ulong base = ulong(c) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kCur[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v; l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vCur[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vCur[base + ulong(d)];
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) outs[simd][d] = orv[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M_val = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M_val)) {
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) {
                const float f = metal::precise::exp(maxes[s] - M_val);
                total += sums[s] * f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) acc[e] += outs[s][d] * f;
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) op[d] = acc[e] * (inv_t * sig);
    }
}

// ============================================================================
// 36. lfm_kv_tree_commit
// Buffers: 0=kCache, 1=vCache, 2=kCur, 3=vCur, 4=path(uint), 11=LfmParams
// Params: u0=kept, u1=kvDim, u2=cap, u3=pos0, u4=layerOff
// Grid: (ceil(kvDim / 256), kept, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_kv_tree_commit(
    device float *kCache [[buffer(0)]],
    device float *vCache [[buffer(1)]],
    const device float *kCur [[buffer(2)]],
    const device float *vCur [[buffer(3)]],
    const device uint *path [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint kept = p.u[0];
    const uint kvDim = p.u[1];
    const uint cap = p.u[2];
    const uint i = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (i >= kept || c >= kvDim || cap == 0u) return;
    if (kept > cap && i < kept - cap) return;
    const ulong src_idx = ulong(path[i]) * ulong(kvDim) + ulong(c);
    const ulong dst_idx = ulong(p.u[4]) + ulong((p.u[3] + i) % cap) * ulong(kvDim) + ulong(c);
    kCache[dst_idx] = kCur[src_idx];
    vCache[dst_idx] = vCur[src_idx];
}

// ============================================================================
// 37. lfm_capture_tree_commit
// Buffers: 0=capSrc(f32), 1=capDst(f32), 2=path(uint), 11=LfmParams
// Params: u0=kept, u1=H, u2=pos0, u3=capLayerStride
// Grid: (ceil(H / 256), kept, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_capture_tree_commit(
    const device float *capSrc [[buffer(0)]],
    device float *capDst [[buffer(1)]],
    const device uint *path [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint kept = p.u[0];
    const uint H = p.u[1];
    const uint i = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (i >= kept || c >= H) return;
    const ulong src_idx = ulong(path[i]) * ulong(H) + ulong(c);
    const ulong dst_idx = ulong(p.u[3]) + ulong(p.u[2] + i) * ulong(H) + ulong(c);
    capDst[dst_idx] = capSrc[src_idx];
}

// ============================================================================
// 38. lfm_argmax_part (tie-break lower index; ignores NaN)
// Buffers: 0=logits(f32 [B,V]), 1=partVal(f32 [B,S]), 2=partIdx(uint [B,S]), 11=LfmParams
// Params: u0=B, u1=V, u2=S
// Grid: (S, B, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_argmax_part(
    const device float *logits [[buffer(0)]],
    device float *partVal [[buffer(1)]],
    device uint *partIdx [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];

    const uint B_cnt = p.u[0];
    const uint V = p.u[1];
    const uint S = p.u[2];
    const uint sh = tgid.x;
    const uint b = tgid.y;
    if (b >= B_cnt || sh >= S || S == 0u) return;

    const uint chunk = (V + S - 1u) / S;
    const uint lo = sh * chunk;
    const uint hi = min(V, lo + chunk);
    const device float *row = logits + ulong(b) * ulong(V);

    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint idx = lo + tid; idx < hi; idx += 256u) {
        const float v = row[idx];
        if (!isnan(v) && (v > bv || (v == bv && idx < bi))) {
            bv = v;
            bi = idx;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        tg_v[simd] = bv;
        tg_i[simd] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = tg_v[0];
        uint mi = tg_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                mv = tg_v[w];
                mi = tg_i[w];
            }
        }
        const ulong out_idx = ulong(b) * ulong(S) + ulong(sh);
        partVal[out_idx] = mv;
        partIdx[out_idx] = mi;
    }
}

// ============================================================================
// 39. lfm_argmax_final (tie-break lower index; maps empty/all-NaN sentinel to 0)
// Buffers: 0=partVal(f32 [B,S]), 1=partIdx(uint [B,S]), 2=outTok(uint [B]), 11=LfmParams
// Params: u0=B, u1=S
// Grid: (B, 1, 1), tg: (64, 1, 1)
// ============================================================================
kernel void lfm_argmax_final(
    const device float *partVal [[buffer(0)]],
    const device uint *partIdx [[buffer(1)]],
    device uint *outTok [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_v[2];
    threadgroup uint tg_i[2];

    const uint B_cnt = p.u[0];
    const uint S = p.u[1];
    if (b >= B_cnt) return;

    const ulong row_off = ulong(b) * ulong(S);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint s = tid; s < S; s += 64u) {
        const float v = partVal[row_off + ulong(s)];
        const uint i = partIdx[row_off + ulong(s)];
        if (i != 0xffffffffu && !isnan(v) && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        tg_v[simd] = bv;
        tg_i[simd] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = tg_v[0];
        uint mi = tg_i[0];
        if (tg_v[1] > mv || (tg_v[1] == mv && tg_i[1] < mi)) {
            mv = tg_v[1];
            mi = tg_i[1];
        }
        outTok[b] = (mi == 0xffffffffu) ? 0u : mi;
    }
}

// ============================================================================
// 40. lfm_sample_topp_batch
// Exact greedy when temp <= 0 (or non-finite / top_p <= 0).
// Deterministic per-slot Philox-4x32-10 RNG using (seeds[b], steps[b], b).
// Exact inverse-CDF top-p sampling via logit-space binary search (no full sort).
// Buffers: 0=logits(f32 [B,V]), 1=temps(f32 [B]), 2=topps(f32 [B]),
//          3=seeds(uint [B]), 4=steps(uint [B]), 5=outTok(uint [B]), 11=LfmParams
// Params: u0=B, u1=V
// Grid: (B, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_sample_topp_batch(
    const device float *logits [[buffer(0)]],
    const device float *temps [[buffer(1)]],
    const device float *topps [[buffer(2)]],
    const device uint *seeds [[buffer(3)]],
    const device uint *steps [[buffer(4)]],
    device uint *outTok [[buffer(5)]],
    constant LfmParams &p [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    threadgroup uint tg_i[8];

    const uint B_cnt = p.u[0];
    const uint V = p.u[1];
    if (b >= B_cnt) return;
    if (V == 0u) {
        if (tid == 0u) outTok[b] = 0u;
        return;
    }

    const device float *row = logits + ulong(b) * ulong(V);
    const float temp = temps[b];
    const float top_p = topps[b];

    // Greedy path (lowest index tie-break).
    if (!(temp > 0.0f) || !isfinite(temp) || !(top_p > 0.0f)) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint i = tid; i < V; i += 256u) {
            const float v = row[i];
            if (!isnan(v) && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) { sm[simd] = bv; tg_i[simd] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = sm[0];
            uint mi = tg_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (sm[w] > mv || (sm[w] == mv && tg_i[w] < mi)) {
                    mv = sm[w];
                    mi = tg_i[w];
                }
            }
            outTok[b] = (mi == 0xffffffffu) ? 0u : mi;
        }
        return;
    }

    const float inv_temp = 1.0f / temp;
    float lm = -INFINITY;
    uint l_arg = 0xffffffffu;
    for (uint i = tid; i < V; i += 256u) {
        const float v = row[i];
        if (!isnan(v) && (v > lm || (v == lm && i < l_arg))) {
            lm = v;
            l_arg = i;
        }
    }
    const float mx = lfm_tg_max_256(lm, simd, lane, sm);
    if (!isfinite(mx)) {
        // All NaN or +/-infinity: fall back deterministically to lowest argmax index (or 0).
        uint cand = (lm == mx && l_arg != 0xffffffffu) ? l_arg : 0xffffffffu;
        cand = simd_min(cand);
        if (lane == 0u) tg_i[simd] = cand;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) best = min(best, tg_i[w]);
            outTok[b] = (best == 0xffffffffu) ? 0u : best;
        }
        return;
    }

    float ls = 0.0f;
    for (uint i = tid; i < V; i += 256u) {
        const float v = row[i];
        if (isfinite(v)) {
            const float s = (v - mx) * inv_temp;
            if (s >= -88.0f) ls += metal::precise::exp(s);
        }
    }
    const float se = lfm_tg_sum_256(ls, simd, lane, sm);
    if (!(se > 0.0f) || !isfinite(se)) {
        uint cand = (lm == mx && l_arg != 0xffffffffu) ? l_arg : 0xffffffffu;
        cand = simd_min(cand);
        if (lane == 0u) tg_i[simd] = cand;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) best = min(best, tg_i[w]);
            outTok[b] = (best == 0xffffffffu) ? 0u : best;
        }
        return;
    }

    float tau_s = -INFINITY;
    float norm_z = se;
    if (top_p < 1.0f && isfinite(top_p)) {
        const float target_mass = top_p * se;
        float lo_s = -88.0f;
        float hi_s = 0.0f;
        for (uint it = 0u; it < 24u; ++it) {
            const float mid_s = 0.5f * (lo_s + hi_s);
            float ms = 0.0f;
            for (uint i = tid; i < V; i += 256u) {
                const float v = row[i];
                if (isfinite(v)) {
                    const float s = (v - mx) * inv_temp;
                    if (s >= mid_s) ms += metal::precise::exp(s);
                }
            }
            const float tot = lfm_tg_sum_256(ms, simd, lane, sm);
            if (tot >= target_mass) lo_s = mid_s;
            else hi_s = mid_s;
        }
        float ks = 0.0f;
        for (uint i = tid; i < V; i += 256u) {
            const float v = row[i];
            if (isfinite(v)) {
                const float s = (v - mx) * inv_temp;
                if (s >= lo_s) ks += metal::precise::exp(s);
            }
        }
        const float kt = lfm_tg_sum_256(ks, simd, lane, sm);
        if (kt > 0.0f && isfinite(kt)) {
            tau_s = lo_s;
            norm_z = kt;
        }
    }

    const uint seed = seeds[b];
    const uint step = steps[b];
    const uint4 rnd = lfm_philox4x32_10(uint4(step, b, 0u, 0u), uint2(seed, seed ^ 0xA511E9B3u));
    const float u01 = float(rnd.x >> 8u) * (1.0f / 16777216.0f);
    const float target = u01 * norm_z;

    float run = 0.0f;
    uint last_pos = 0u;
    bool has_pos = false;
    const uint n_chunks = (V + 255u) >> 8u;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        const uint idx = ch * 256u + tid;
        float w = 0.0f;
        if (idx < V) {
            const float v = row[idx];
            if (isfinite(v)) {
                const float s = (v - mx) * inv_temp;
                if (s >= tau_s && s >= -88.0f) {
                    w = metal::precise::exp(s);
                    if (w > 0.0f) {
                        last_pos = idx;
                        has_pos = true;
                    }
                }
            }
        }
        const float c_inc = simd_prefix_inclusive_sum(w);
        const float sg_tot = simd_shuffle(c_inc, 31u);
        if (lane == 0u) sm[simd] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_off = 0.0f;
        for (uint s = 0u; s < simd; ++s) sg_off += sm[s];
        const float ch_tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        if (run + ch_tot > target) {
            uint cand = (idx < V && w > 0.0f && (run + sg_off + c_inc) > target) ? idx : 0xffffffffu;
            cand = simd_min(cand);
            if (lane == 0u) tg_i[simd] = cand;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint best = (lane < 8u) ? tg_i[lane] : 0xffffffffu;
                best = simd_min(best);
                if (lane == 0u) tg_i[0] = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_i[0] != 0xffffffffu) {
                if (tid == 0u) outTok[b] = tg_i[0];
                return;
            }
        }
        run += ch_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lp = simd_max(has_pos ? last_pos : 0u);
    if (lane == 0u) tg_i[simd] = lp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint best = 0u;
        for (uint w = 0u; w < 8u; ++w) best = max(best, tg_i[w]);
        outTok[b] = best;
    }
}

// ============================================================================
// 41. Wave F2 DFlash2: lfm_df_dyn_conv
// Matches LFM3 DFlash2 attention_conv / mlp_conv (grouped intra-block causal dynamic conv):
//   base_kernel: bf16 [2, taps, H] (e.g. [2, 2, 2048])
//   dyn:         f32  [M, 2 * taps * groups] from kernel_projection ([512, 2048], k=2, g=16)
//   out[r, c] = sum_{off=0..taps-1, lr>=off} (base[stage, off, c] + dyn[r, stage*taps*groups + off*groups + c/group_size]) * x[r-off, c]
//               + (stage == 1 ? res[r, c] : 0)
// Buffers: 0=x(f32 [M,H]), 1=dyn(f32 [M,2*taps*groups]), 2=base_kernel(ushort [2,taps,H]),
//          3=res(f32 [M,H], used when stage==1), 4=out(f32 [M,H]), 11=LfmParams
// Params: u0=M, u1=H, u2=groups, u3=group_size, u4=taps, u5=stage(0|1), u6=blk(0 => single block = M)
// Grid: (ceil(H / 256), M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_df_dyn_conv(
    const device float *x [[buffer(0)]],
    const device float *dyn [[buffer(1)]],
    const device ushort *base_kernel [[buffer(2)]],
    const device float *res [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint groups = p.u[2];
    const uint gsz = p.u[3];
    const uint taps = p.u[4];
    const uint stage = p.u[5];
    const uint blk = (p.u[6] == 0u) ? M : p.u[6];
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + lid;
    if (r >= M || c >= H || gsz == 0u || blk == 0u) return;

    const uint lr = r % blk;
    const uint g = (gsz == 16u) ? (c >> 4u) : (c / gsz);
    const ulong dyn_stride = 2ul * ulong(taps) * ulong(groups);
    const ulong dyn_row = ulong(r) * dyn_stride;
    float acc = 0.0f;
    for (uint off = 0u; off < taps; ++off) {
        if (lr >= off) {
            const float v = x[ulong(r - off) * ulong(H) + ulong(c)];
            const float bw = lfm_bf16_to_f32(base_kernel[(ulong(stage) * ulong(taps) + ulong(off)) * ulong(H) + ulong(c)]);
            const float dw = dyn[dyn_row + ulong(stage * taps + off) * ulong(groups) + ulong(g)];
            acc = fma(bw, v, acc);
            acc = fma(dw, v, acc);
        }
    }
    const ulong out_idx = ulong(r) * ulong(H) + ulong(c);
    if (stage == 1u) acc += res[out_idx];
    out[out_idx] = acc;
}

// ============================================================================
// 42. Wave F2 DFlash2: lfm_df_rope_interleaved (pairs (2j, 2j+1))
// Buffers: 0=x(f32), 1=freqs(f32), 11=LfmParams
// Params: u0=M, u1=nHeads, u2=dim, u3=pos0, u4=freqOff(elem)
// Grid: (ceil(M * nHeads * (dim / 2) / 64), 1, 1), tg: (64, 1, 1)
// ============================================================================
kernel void lfm_df_rope_interleaved(
    device float *x [[buffer(0)]],
    const device float *freqs [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint M = p.u[0];
    const uint nH = p.u[1];
    const uint dim = p.u[2];
    const uint half_d = dim >> 1u;
    if (half_d == 0u || nH == 0u) return;
    const uint per_row = nH * half_d;
    if (gid >= M * per_row) return;
    const uint r = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_d;
    const uint j = rem % half_d;
    const float theta = float(p.u[3] + r) * freqs[ulong(p.u[4]) + ulong(j)];
    const float cv = metal::precise::cos(theta);
    const float sv = metal::precise::sin(theta);
    device float *hp = x + (ulong(r) * ulong(nH) + ulong(h)) * ulong(dim);
    const float x0 = hp[2u * j];
    const float x1 = hp[2u * j + 1u];
    hp[2u * j]      = x0 * cv - x1 * sv;
    hp[2u * j + 1u] = x0 * sv + x1 * cv;
}

// ============================================================================
// 43. Wave F2 DFlash2: lfm_df_attn
// Bidirectional across block [0..blk) + full attention to context [0..ctxLen).
// kCtx/vCtx are shared across B_or_1 at layerOff (wrapped mod ctxCap).
// q/out: [B_or_1, blk, nH, dim]; kBlk/vBlk: [B_or_1, blk, nKv, dim].
// Buffers: 0=q, 1=kCtx, 2=vCtx, 3=kBlk, 4=vBlk, 5=out, 11=LfmParams
// Params: u0=B_or_1, u1=blk, u2=ctxLen, u3=ctxCap, u4=nH, u5=nKv, u6=dim,
//         u7=as_bits(scale), u8=layerOff
// Grid: (nH, B_or_1 * blk, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_df_attn(
    const device float *q [[buffer(0)]],
    const device float *kCtx [[buffer(1)]],
    const device float *vCtx [[buffer(2)]],
    const device float *kBlk [[buffer(3)]],
    const device float *vBlk [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8];
    threadgroup float sums[8];
    alignas(16) threadgroup float outs[8][256];

    const uint B_cnt = p.u[0];
    const uint blk = p.u[1];
    const uint ctxLen = p.u[2];
    const uint ctxCap = p.u[3];
    const uint nH = p.u[4];
    const uint nKv = p.u[5];
    const uint dim = p.u[6];
    const float scale = as_type<float>(p.u[7]);
    const ulong l_off = ulong(p.u[8]);
    const uint h = tgid.x;
    const uint row = tgid.y;
    const uint total_rows = B_cnt * blk;
    if (row >= total_rows || h >= nH || blk == 0u || nKv == 0u || (nH % nKv) != 0u ||
        dim == 0u || dim > 256u || (ctxLen > 0u && ctxCap == 0u)) return;

    const uint b = row / blk;
    const uint kvh = h / (nH / nKv);
    const ulong kvDim = ulong(nKv) * ulong(dim);
    const ulong kvh_off = ulong(kvh) * ulong(dim);
    const ulong blk_base = ulong(b) * ulong(blk) * kvDim;
    const ulong q_off = (ulong(row) * ulong(nH) + ulong(h)) * ulong(dim);
    const device float *qp = q + q_off;
    device float *op = out + q_off;

    if (dim == 128u &&
        ((ulong(qp) & 15ul) == 0ul) &&
        ((ulong(op) & 15ul) == 0ul) &&
        ((ulong(kCtx + l_off) & 15ul) == 0ul) &&
        ((ulong(vCtx + l_off) & 15ul) == 0ul) &&
        ((ulong(kBlk + blk_base) & 15ul) == 0ul) &&
        ((ulong(vBlk + blk_base) & 15ul) == 0ul)) {
        const float4 q4 = scale * reinterpret_cast<const device float4 *>(qp)[lane];
        float4 o4 = float4(0.0f);
        float m = -INFINITY, l = 0.0f;
        const ulong kvDim4 = kvDim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32ul;
        const device float4 *KC4 = reinterpret_cast<const device float4 *>(kCtx + l_off);
        const device float4 *VC4 = reinterpret_cast<const device float4 *>(vCtx + l_off);
        const device float4 *KB4 = reinterpret_cast<const device float4 *>(kBlk + blk_base);
        const device float4 *VB4 = reinterpret_cast<const device float4 *>(vBlk + blk_base);

        for (uint t = simd; t < ctxLen; t += 8u) {
            const ulong b4 = ulong(t % ctxCap) * kvDim4 + kvh4 + ulong(lane);
            const float sc = simd_sum(dot(q4, KC4[b4]));
            lfm_online_update_f4(sc, VC4[b4], m, l, o4);
        }
        for (uint br = simd; br < blk; br += 8u) {
            const ulong b4 = ulong(br) * kvDim4 + kvh4 + ulong(lane);
            const float sc = simd_sum(dot(q4, KB4[b4]));
            lfm_online_update_f4(sc, VB4[b4], m, l, o4);
        }
        if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
        reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M_val = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M_val)) {
            for (uint s = 0u; s < 8u; ++s) {
                if (sums[s] > 0.0f) {
                    const float f = metal::precise::exp(maxes[s] - M_val);
                    total += sums[s] * f;
                    acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                }
            }
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
        reinterpret_cast<device float4 *>(op)[lane] = acc4 * inv_t;
        return;
    }

    const uint E = (dim + 31u) >> 5u;
    float qr[8], orv[8];
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        qr[e] = (e < E && d < dim) ? (scale * qp[d]) : 0.0f;
        orv[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = simd; t < ctxLen; t += 8u) {
        const ulong base = l_off + ulong(t % ctxCap) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kCtx[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v; l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vCtx[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vCtx[base + ulong(d)];
            }
        }
    }
    for (uint br = simd; br < blk; br += 8u) {
        const ulong base = blk_base + ulong(br) * kvDim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < dim) dot_v = fma(qr[e], kBlk[base + ulong(d)], dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v; l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] = orv[e] * f + vBlk[base + ulong(d)];
            }
        } else if (isfinite(dot_v) && isfinite(m)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < dim) orv[e] += es * vBlk[base + ulong(d)];
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) outs[simd][d] = orv[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M_val = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        if (sums[s] > 0.0f) M_val = max(M_val, maxes[s]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M_val)) {
        for (uint s = 0u; s < 8u; ++s) {
            if (sums[s] > 0.0f) {
                const float f = metal::precise::exp(maxes[s] - M_val);
                total += sums[s] * f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < dim) acc[e] += outs[s][d] * f;
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < dim) op[d] = acc[e] * inv_t;
    }
}

// ============================================================================
// 44. Wave F2 DFlash2: lfm_df_bf16_gemv (M=1 fast BF16 GEMV)
// 4 SGs/TG (128 threads), 2 output rows per SG -> 8 rows/TG.
// Buffers: 0=W(ushort [N,K]), 1=x(f32), 2=y(f32), 11=LfmParams
// Params: u0=M(unused=1), u1=N, u2=K, u3=xOff(elem), u4=yOff(elem)
// Grid: (ceil(N / 8), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_df_bf16_gemv(
    const device ushort *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint col0 = tgid * 8u + simd * 2u;
    if (col0 >= N || K == 0u) return;
    const bool has1 = (col0 + 1u) < N;
    const device float *xr = x + ulong(p.u[3]);
    device float *yr = y + ulong(p.u[4]);
    const ulong wb0 = ulong(col0) * ulong(K);
    const ulong wb1 = ulong(col0 + (has1 ? 1u : 0u)) * ulong(K);

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint k4 = K >> 2u;
    for (uint i = lane; i < k4; i += 32u) {
        const ulong kk = ulong(i) << 2u;
        const float4 xv = lfm_ld_f4_safe(xr, kk);
        acc0 += dot(lfm_ld_bf16_4_safe(W, wb0 + kk), xv);
        if (has1) acc1 += dot(lfm_ld_bf16_4_safe(W, wb1 + kk), xv);
    }
    for (uint k = (k4 << 2u) + lane; k < K; k += 32u) {
        const float xv = xr[k];
        acc0 = fma(lfm_bf16_to_f32(W[wb0 + ulong(k)]), xv, acc0);
        if (has1) acc1 = fma(lfm_bf16_to_f32(W[wb1 + ulong(k)]), xv, acc1);
    }
    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (lane == 0u) {
        yr[col0] = tot0;
        if (has1) yr[col0 + 1u] = tot1;
    }
}

// ============================================================================
// 45. Wave F2 DFlash2: lfm_df_bf16_gemm (arbitrary M, N, K tiled simdgroup_float8x8)
// Tile: BM=32, BN=32, BK=32; 4 SGs (2x2 of 16x16), 128 threads/TG.
// Buffers: 0=W(ushort [N,K]), 1=x(f32), 2=y(f32), 11=LfmParams
// Params: u0=M, u1=N, u2=K, u3=xOff(elem), u4=yOff(elem)
// Grid: (ceil(N / 32), ceil(M / 32), 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_df_bf16_gemm(
    const device ushort *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[32u * 36u];
    alignas(16) threadgroup float Bs[32u * 36u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const device float *xr = x + ulong(p.u[3]);
    device float *yr = y + ulong(p.u[4]);
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (M == 0u || N == 0u || K == 0u || m0 >= M || n0 >= N) return;

    const uint sg_m = (simd >> 1u) * 16u;
    const uint sg_n = (simd & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint rr = idx >> 5u;
            const uint kk = idx & 31u;
            const uint gm = m0 + rr;
            const uint gk = k0 + kk;
            As[rr * 36u + kk] = (gm < M && gk < K) ? xr[ulong(gm) * ulong(K) + ulong(gk)] : 0.0f;
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint nr = idx >> 5u;
            const uint kk = idx & 31u;
            const uint gn = n0 + nr;
            const uint gk = k0 + kk;
            Bs[nr * 36u + kk] = (gn < N && gk < K) ? lfm_bf16_to_f32(W[ulong(gn) * ulong(K) + ulong(gk)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 32u; kf += 8u) {
            simdgroup_float8x8 af[2], bf[2];
            simdgroup_load(af[0], As + (sg_m + 0u) * 36u + kf, 36u);
            simdgroup_load(af[1], As + (sg_m + 8u) * 36u + kf, 36u);
            simdgroup_load(bf[0], Bs + (sg_n + 0u) * 36u + kf, 36u, ulong2(0ul), true);
            simdgroup_load(bf[1], Bs + (sg_n + 8u) * 36u + kf, 36u, ulong2(0ul), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni)
                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint gm = m0 + sg_m + mi * 8u + fm;
        if (gm >= M) continue;
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = n0 + sg_n + ni * 8u + fn;
            if (gn < N) yr[ulong(gm) * ulong(N) + ulong(gn)] = acc[mi][ni].thread_elements()[0];
            if (gn + 1u < N) yr[ulong(gm) * ulong(N) + ulong(gn + 1u)] = acc[mi][ni].thread_elements()[1];
        }
    }
}

// ============================================================================
// 46. Wave F2 DFlash2: lfm_df_cand_selector_scores
// Matches df_select_path_impl / df2_lattice_tree bilinear delta score:
//   out[r, v] = sum_{d=0..R-1} bf16(predCB[predTok[r], d]) * hProj[r, d] * bf16(succCB[v, d])
// Buffers: 0=hProj(f32 [M,R]), 1=predTok(uint [M]), 2=predCB(ushort [V,R]),
//          3=succCB(ushort [V,R]), 4=out(f32 [M,V]), 11=LfmParams
// Params: u0=M, u1=V, u2=R
// Grid: (ceil(V / 8), M, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_df_cand_selector_scores(
    const device float *hProj [[buffer(0)]],
    const device uint *predTok [[buffer(1)]],
    const device ushort *predCB [[buffer(2)]],
    const device ushort *succCB [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float ph_tg[1024];

    const uint M = p.u[0];
    const uint V = p.u[1];
    const uint R = p.u[2];
    const uint v_base = tgid.x * 8u;
    const uint r = tgid.y;
    if (r >= M || v_base >= V || R == 0u) return;

    const ulong pred = ulong(predTok[r]);
    const ulong h_row = ulong(r) * ulong(R);
    const ulong p_row = pred * ulong(R);
    const ulong out_row = ulong(r) * ulong(V);
    const uint v0 = v_base + simd * 2u;
    const bool has1 = (v0 + 1u) < V;

    if (R <= 1024u) {
        for (uint d = tid; d < R; d += 128u) {
            ph_tg[d] = lfm_bf16_to_f32(predCB[p_row + ulong(d)]) * hProj[h_row + ulong(d)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v0 >= V) return;
        const ulong s_row0 = ulong(v0) * ulong(R);
        const ulong s_row1 = ulong(v0 + (has1 ? 1u : 0u)) * ulong(R);
        float acc0 = 0.0f, acc1 = 0.0f;
        const uint r4 = R >> 2u;
        for (uint i = lane; i < r4; i += 32u) {
            const uint d = i << 2u;
            const float4 ph = *reinterpret_cast<const threadgroup float4 *>(ph_tg + d);
            acc0 += dot(ph, lfm_ld_bf16_4_safe(succCB, s_row0 + ulong(d)));
            if (has1) acc1 += dot(ph, lfm_ld_bf16_4_safe(succCB, s_row1 + ulong(d)));
        }
        for (uint d = (r4 << 2u) + lane; d < R; d += 32u) {
            const float ph = ph_tg[d];
            acc0 = fma(ph, lfm_bf16_to_f32(succCB[s_row0 + ulong(d)]), acc0);
            if (has1) acc1 = fma(ph, lfm_bf16_to_f32(succCB[s_row1 + ulong(d)]), acc1);
        }
        const float tot0 = simd_sum(acc0);
        const float tot1 = simd_sum(acc1);
        if (lane == 0u) {
            out[out_row + ulong(v0)] = tot0;
            if (has1) out[out_row + ulong(v0 + 1u)] = tot1;
        }
        return;
    }

    if (v0 >= V) return;
    const ulong s_row0 = ulong(v0) * ulong(R);
    const ulong s_row1 = ulong(v0 + (has1 ? 1u : 0u)) * ulong(R);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint d = lane; d < R; d += 32u) {
        const float ph = lfm_bf16_to_f32(predCB[p_row + ulong(d)]) * hProj[h_row + ulong(d)];
        acc0 = fma(ph, lfm_bf16_to_f32(succCB[s_row0 + ulong(d)]), acc0);
        if (has1) acc1 = fma(ph, lfm_bf16_to_f32(succCB[s_row1 + ulong(d)]), acc1);
    }
    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (lane == 0u) {
        out[out_row + ulong(v0)] = tot0;
        if (has1) out[out_row + ulong(v0 + 1u)] = tot1;
    }
}

// ============================================================================
// 47. Wave F2 DFlash2: lfm_df_top16_lse_part (exact top-K<=16 + FP32 LSE Stage 1)
// Buffers: 0=logits(f32 [M,V]), 1=partVals(f32 [M,shards,topK]),
//          2=partIds(uint [M,shards,topK]), 3=partLse(f32 [M,shards]), 11=LfmParams
// Params: u0=M, u1=V, u2=shards, u3=topK(1..16)
// Grid: (shards, M, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_df_top16_lse_part(
    const device float *logits [[buffer(0)]],
    device float *partVals [[buffer(1)]],
    device uint *partIds [[buffer(2)]],
    device float *partLse [[buffer(3)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[8];
    threadgroup float tg_s[8];
    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];
    threadgroup float tg_cut_v;
    threadgroup uint tg_cut_i;

    const uint M = p.u[0];
    const uint V = p.u[1];
    const uint shards = p.u[2];
    const uint top_k = p.u[3];
    const uint sh = tgid.x;
    const uint r = tgid.y;
    if (r >= M || sh >= shards || shards == 0u || top_k == 0u || top_k > 16u) return;

    const uint chunk = (V + shards - 1u) / shards;
    const uint lo = sh * chunk;
    const uint hi = min(V, lo + chunk);
    const uint n_shard = (hi > lo) ? (hi - lo) : 0u;
    const device float *row_p = logits + ulong(r) * ulong(V);
    const ulong lse_idx = ulong(r) * ulong(shards) + ulong(sh);
    const ulong out_base = lse_idx * ulong(top_k);

    if (n_shard == 0u) {
        if (tid < top_k) {
            partVals[out_base + ulong(tid)] = -INFINITY;
            partIds[out_base + ulong(tid)] = 0xffffffffu;
        }
        if (tid == 0u) partLse[lse_idx] = -INFINITY;
        return;
    }

    if (n_shard <= 2048u) {
        float lv[8];
        uint alive = 0u;
        float tm = -INFINITY;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = lo + tid + j * 256u;
            const bool ok = idx < hi;
            const float raw = ok ? row_p[idx] : -INFINITY;
            const float val = isnan(raw) ? -INFINITY : raw;
            lv[j] = val;
            if (ok) {
                alive |= (1u << j);
                tm = max(tm, val);
            }
        }
        const float sm = simd_max(tm);
        if (lane == 0u) tg_m[simd] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float rm = simd_max((lane < 8u) ? tg_m[lane] : -INFINITY);
            if (lane == 0u) tg_s[0] = rm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float shard_max = tg_s[0];
        float lsum = 0.0f;
        if (shard_max > -INFINITY && shard_max < INFINITY) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if ((alive & (1u << j)) != 0u && lv[j] > -INFINITY) {
                    lsum += metal::precise::exp(lv[j] - shard_max);
                }
            }
        }
        const float ssum = simd_sum(lsum);
        if (lane == 0u) tg_m[simd] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (shard_max == -INFINITY) {
                partLse[lse_idx] = -INFINITY;
            } else if (shard_max == INFINITY) {
                partLse[lse_idx] = INFINITY;
            } else {
                float tot = 0.0f;
                for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
                partLse[lse_idx] = (tot > 0.0f) ? (shard_max + metal::precise::log(tot)) : -INFINITY;
            }
        }

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                const uint idx = lo + tid + j * 256u;
                if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                    best_v = lv[j]; best_i = idx; best_j = j;
                }
            }
        }
        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            const uint win_id = simd_broadcast_first(bi);
            if (lane == 0u) {
                tg_cand_v[simd * top_k + k] = bv;
                tg_cand_i[simd * top_k + k] = bi;
            }
            if (best_i == win_id && best_j < 8u) {
                alive &= ~(1u << best_j);
                best_v = -INFINITY; best_i = 0xffffffffu; best_j = 0xffffffffu;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        const uint idx = lo + tid + j * 256u;
                        if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                            best_v = lv[j]; best_i = idx; best_j = j;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                        cbv = cv[j]; cbi = ci[j]; cbj = j;
                    }
                }
            }
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                const uint win_id = simd_broadcast_first(bi);
                if (lane == 0u) {
                    partVals[out_base + ulong(k)] = bv;
                    partIds[out_base + ulong(k)] = bi;
                }
                if (cbi == win_id && cbj < 4u) {
                    calive &= ~(1u << cbj);
                    cbv = -INFINITY; cbi = 0xffffffffu; cbj = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u) {
                            if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                                cbv = cv[j]; cbi = ci[j]; cbj = j;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // General fallback for arbitrarily large shards.
    float tm = -INFINITY, ts = 0.0f;
    for (uint idx = lo + tid; idx < hi; idx += 256u) {
        const float raw = row_p[idx];
        const float val = isnan(raw) ? -INFINITY : raw;
        if (val > tm) {
            ts = (tm == -INFINITY) ? 1.0f : (ts * metal::precise::exp(tm - val) + 1.0f);
            tm = val;
        } else if (val > -INFINITY && tm < INFINITY) {
            ts += metal::precise::exp(val - tm);
        }
    }
    const float sm = simd_max(tm);
    if (lane == 0u) tg_m[simd] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float rm = simd_max((lane < 8u) ? tg_m[lane] : -INFINITY);
        if (lane == 0u) tg_s[0] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float shard_max = tg_s[0];
    const float scaled = (ts > 0.0f && shard_max > -INFINITY && shard_max < INFINITY)
        ? (ts * metal::precise::exp(tm - shard_max))
        : 0.0f;
    const float ssum = simd_sum(scaled);
    if (lane == 0u) tg_m[simd] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (shard_max == -INFINITY) {
            partLse[lse_idx] = -INFINITY;
        } else if (shard_max == INFINITY) {
            partLse[lse_idx] = INFINITY;
        } else {
            float tot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
            partLse[lse_idx] = (tot > 0.0f) ? (shard_max + metal::precise::log(tot)) : -INFINITY;
        }
    }

    float cut_v = INFINITY;
    uint cut_i = 0u;
    for (uint k = 0u; k < top_k; ++k) {
        const bool has_cut = (k > 0u);
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint idx = lo + tid; idx < hi; idx += 256u) {
            const float raw = row_p[idx];
            const float val = isnan(raw) ? -INFINITY : raw;
            if (has_cut && !(val < cut_v || (val == cut_v && idx > cut_i))) continue;
            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { tg_cand_v[simd] = bv; tg_cand_i[simd] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                if (tg_cand_v[w] > mv || (tg_cand_v[w] == mv && tg_cand_i[w] < mi)) {
                    mv = tg_cand_v[w]; mi = tg_cand_i[w];
                }
            }
            partVals[out_base + ulong(k)] = mv;
            partIds[out_base + ulong(k)] = mi;
            tg_cut_v = mv;
            tg_cut_i = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut_v = tg_cut_v;
        cut_i = tg_cut_i;
    }
}

// ============================================================================
// 48. Wave F2 DFlash2: lfm_df_top16_lse_merge (exact top-K<=16 merge + tail cm)
// Buffers: 0=partVals(f32 [M,shards,topK]), 1=partIds(uint [M,shards,topK]),
//          2=partLse(f32 [M,shards]), 3=outVals(f32 [M,topK]),
//          4=outIds(uint [M,topK]), 5=outCm(f32 [M]), 11=LfmParams
// Params: u0=M, u1=shards, u2=topK(1..16)
// Grid: (M, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_df_top16_lse_merge(
    const device float *partVals [[buffer(0)]],
    const device uint *partIds [[buffer(1)]],
    const device float *partLse [[buffer(2)]],
    device float *outVals [[buffer(3)]],
    device uint *outIds [[buffer(4)]],
    device float *outCm [[buffer(5)]],
    constant LfmParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];
    threadgroup uint tg_cand_s[128];
    threadgroup float tg_top_v[16];
    threadgroup float tg_m[8];
    threadgroup float tg_s[8];
    threadgroup float tg_cut_v;
    threadgroup uint tg_cut_i;
    threadgroup uint tg_cut_s;

    const uint M = p.u[0];
    const uint shards = p.u[1];
    const uint top_k = p.u[2];
    if (r >= M || shards == 0u || top_k == 0u || top_k > 16u) return;

    const uint total = shards * top_k;
    const ulong in_base = ulong(r) * ulong(total);
    const ulong out_base = ulong(r) * ulong(top_k);
    const ulong lse_base = ulong(r) * ulong(shards);

    // Parallel LSE reduction across all 256 threads.
    float lm = -INFINITY, ls = 0.0f;
    for (uint s = tid; s < shards; s += 256u) {
        const float lv = partLse[lse_base + ulong(s)];
        if (lv > lm) {
            ls = (lm == -INFINITY) ? 1.0f : (ls * metal::precise::exp(lm - lv) + 1.0f);
            lm = lv;
        } else if (lv > -INFINITY && lm < INFINITY) {
            ls += metal::precise::exp(lv - lm);
        }
    }
    const float slm = simd_max(lm);
    if (lane == 0u) tg_m[simd] = slm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float rm = simd_max((lane < 8u) ? tg_m[lane] : -INFINITY);
        if (lane == 0u) tg_s[0] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float all_max = tg_s[0];
    const float lscaled = (ls > 0.0f && all_max > -INFINITY && all_max < INFINITY)
        ? (ls * metal::precise::exp(lm - all_max))
        : 0.0f;
    const float sls = simd_sum(lscaled);
    if (lane == 0u) tg_m[simd] = sls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (all_max == -INFINITY) {
            tg_s[1] = -INFINITY;
        } else if (all_max == INFINITY) {
            tg_s[1] = INFINITY;
        } else {
            float tot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
            tg_s[1] = (tot > 0.0f) ? (all_max + metal::precise::log(tot)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total <= 2048u) {
        float lv[8];
        uint li[8];
        uint alive = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx < total) {
                const float raw = partVals[in_base + ulong(idx)];
                lv[j] = isnan(raw) ? -INFINITY : raw;
                li[j] = partIds[in_base + ulong(idx)];
                alive |= (1u << j);
            } else {
                lv[j] = -INFINITY;
                li[j] = 0xffffffffu;
            }
        }
        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                    best_v = lv[j]; best_i = li[j]; best_j = j;
                }
            }
        }
        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            uint bs = (best_j < 8u) ? (tid + best_j * 256u) : 0xffffffffu;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                const uint os = simd_shuffle_down(bs, off);
                if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                    bv = ov; bi = oi; bs = os;
                }
            }
            const uint win_slot = simd_broadcast_first(bs);
            if (lane == 0u) {
                const uint slot = simd * top_k + k;
                tg_cand_v[slot] = bv;
                tg_cand_i[slot] = bi;
                tg_cand_s[slot] = bs;
            }
            if (best_j < 8u && (tid + best_j * 256u) == win_slot) {
                alive &= ~(1u << best_j);
                best_v = -INFINITY; best_i = 0xffffffffu; best_j = 0xffffffffu;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                            best_v = lv[j]; best_i = li[j]; best_j = j;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint cs[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    cs[j] = tg_cand_s[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                    cs[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbs = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && (ci[j] < cbi || (ci[j] == cbi && cs[j] < cbs)))) {
                        cbv = cv[j]; cbi = ci[j]; cbs = cs[j]; cbj = j;
                    }
                }
            }
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                uint bs = cbs;
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    const uint os = simd_shuffle_down(bs, off);
                    if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                        bv = ov; bi = oi; bs = os;
                    }
                }
                const uint win_slot = simd_broadcast_first(bs);
                if (lane == 0u) {
                    outVals[out_base + ulong(k)] = bv;
                    outIds[out_base + ulong(k)] = bi;
                    tg_top_v[k] = bv;
                }
                if (cbj < 4u && cbs == win_slot) {
                    calive &= ~(1u << cbj);
                    cbv = -INFINITY; cbi = 0xffffffffu; cbs = 0xffffffffu; cbj = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u) {
                            if (cv[j] > cbv || (cv[j] == cbv && (ci[j] < cbi || (ci[j] == cbi && cs[j] < cbs)))) {
                                cbv = cv[j]; cbi = ci[j]; cbs = cs[j]; cbj = j;
                            }
                        }
                    }
                }
            }
            if (lane == 0u) {
                float tv[16];
                for (uint k = 0u; k < top_k; ++k) tv[k] = tg_top_v[k];
                const float lse_top = lfm_logsumexp_arr(tv, top_k);
                outCm[r] = lfm_lse_diff(lse_top, tg_s[1]);
            }
        }
        return;
    }

    // General fallback for arbitrarily large shards * top_k.
    float cut_v = INFINITY;
    uint cut_i = 0u;
    uint cut_s = 0u;
    for (uint k = 0u; k < top_k; ++k) {
        const bool has_cut = (k > 0u);
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bs = 0xffffffffu;
        for (uint idx = tid; idx < total; idx += 256u) {
            const float raw = partVals[in_base + ulong(idx)];
            const float val = isnan(raw) ? -INFINITY : raw;
            const uint id = partIds[in_base + ulong(idx)];
            if (has_cut && !(val < cut_v || (val == cut_v && (id > cut_i || (id == cut_i && idx > cut_s))))) continue;
            if (val > bv || (val == bv && (id < bi || (id == bi && idx < bs)))) {
                bv = val; bi = id; bs = idx;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            const uint os = simd_shuffle_down(bs, off);
            if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0u) {
            tg_cand_v[simd] = bv;
            tg_cand_i[simd] = bi;
            tg_cand_s[simd] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            uint ms = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                const float wv = tg_cand_v[w];
                const uint wi = tg_cand_i[w];
                const uint ws = tg_cand_s[w];
                if (wv > mv || (wv == mv && (wi < mi || (wi == mi && ws < ms)))) {
                    mv = wv; mi = wi; ms = ws;
                }
            }
            outVals[out_base + ulong(k)] = mv;
            outIds[out_base + ulong(k)] = mi;
            tg_top_v[k] = mv;
            tg_cut_v = mv;
            tg_cut_i = mi;
            tg_cut_s = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut_v = tg_cut_v;
        cut_i = tg_cut_i;
        cut_s = tg_cut_s;
    }
    if (tid == 0u) {
        float tv[16];
        for (uint k = 0u; k < top_k; ++k) tv[k] = tg_top_v[k];
        const float lse_top = lfm_logsumexp_arr(tv, top_k);
        outCm[r] = lfm_lse_diff(lse_top, tg_s[1]);
    }
}

// ============================================================================
// 49. lfm_q4_conv_in_step_b1
// Fused M=1 Q4 conv.in_proj [3H, H] + B*X ring update + depthwise conv + *C.
// 4 SGs/TG (128 threads), 1 channel c per SG (reads x once for rows c, H+c, 2H+c).
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=x(float), 4=ring(float),
//          5=cw(ushort), 6=out(float), 11=LfmParams
// Params: u0=H, u1=gs(32|64), u2=taps, u3=cap, u4=pos, u5=ringLayerOff(elem)
// Grid: (ceil(H / 4), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_conv_in_step_b1(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *ring [[buffer(4)]],
    const device ushort *cw [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint H = p.u[0];
    const uint gs = p.u[1];
    const uint taps = p.u[2];
    const uint cap = p.u[3];
    const uint pos = p.u[4];
    const ulong l_off = ulong(p.u[5]);
    const uint c = tgid * 4u + simd;
    if (c >= H || H == 0u || gs == 0u || cap == 0u) return;

    const ulong row_wb = ulong(H) >> 1u;
    const ulong ng = ulong(H) / ulong(gs);
    const ulong wb0 = ulong(c) * row_wb;
    const ulong wb1 = ulong(H + c) * row_wb;
    const ulong wb2 = ulong(2u * H + c) * row_wb;
    const ulong sb0 = ulong(c) * ng;
    const ulong sb1 = ulong(H + c) * ng;
    const ulong sb2 = ulong(2u * H + c) * ng;
    float accB = 0.0f, accC = 0.0f, accX = 0.0f;

    const bool fast_g = (gs == 64u || gs == 32u);
    const uint g_shift = (gs == 64u) ? 6u : 5u;

    if (fast_g && H >= 1024u && ((H & 31u) == 0u)) {
        const bool w_al16 = ((ulong(W) & 15ul) == 0ul) && ((row_wb & 15ul) == 0ul);
        const bool x_al16 = ((ulong(x) & 15ul) == 0ul);
        for (uint k0 = lane * 32u; k0 < H; k0 += 1024u) {
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk)
                                        : lfm_ld_f4_safe(x, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk + 4u)
                                        : lfm_ld_f4_safe(x, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint4 wv0 = w_al16 ? *reinterpret_cast<const device uint4 *>(W + wb0 + wk)
                                     : lfm_ld_u4_safe(W, wb0 + wk);
            const float d0 = lfm_q4_dot32_u4(wv0, x04, x15, x26, x37);
            accB = fma(lfm_bf16_to_f32(S[sb0 + g]), d0, fma(lfm_bf16_to_f32(B[sb0 + g]), xsum, accB));

            const uint4 wv1 = w_al16 ? *reinterpret_cast<const device uint4 *>(W + wb1 + wk)
                                     : lfm_ld_u4_safe(W, wb1 + wk);
            const float d1 = lfm_q4_dot32_u4(wv1, x04, x15, x26, x37);
            accC = fma(lfm_bf16_to_f32(S[sb1 + g]), d1, fma(lfm_bf16_to_f32(B[sb1 + g]), xsum, accC));

            const uint4 wv2 = w_al16 ? *reinterpret_cast<const device uint4 *>(W + wb2 + wk)
                                     : lfm_ld_u4_safe(W, wb2 + wk);
            const float d2 = lfm_q4_dot32_u4(wv2, x04, x15, x26, x37);
            accX = fma(lfm_bf16_to_f32(S[sb2 + g]), d2, fma(lfm_bf16_to_f32(B[sb2 + g]), xsum, accX));
        }
    } else if (fast_g && ((H & 15u) == 0u)) {
        const bool w_al8 = ((ulong(W) & 7ul) == 0ul) && ((row_wb & 7ul) == 0ul);
        const bool x_al16 = ((ulong(x) & 15ul) == 0ul);
        for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
            float2 x04[2], x15[2], x26[2], x37[2];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint kk = k0 + i * 8u;
                const float4 a = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk)
                                        : lfm_ld_f4_safe(x, ulong(kk));
                const float4 b = x_al16 ? *reinterpret_cast<const device float4 *>(x + kk + 4u)
                                        : lfm_ld_f4_safe(x, ulong(kk + 4u));
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                x04[i] = float2(a.x, b.x);
                x15[i] = float2(a.y, b.y);
                x26[i] = float2(a.z, b.z);
                x37[i] = float2(a.w, b.w);
            }
            const ulong wk = ulong(k0 >> 1u);
            const ulong g = ulong(k0 >> g_shift);
            const uint2 wv0 = w_al8 ? *reinterpret_cast<const device uint2 *>(W + wb0 + wk)
                                    : lfm_ld_u2_safe(W, wb0 + wk);
            const float d0 = lfm_q4_dot16_u2(wv0, x04, x15, x26, x37);
            accB = fma(lfm_bf16_to_f32(S[sb0 + g]), d0, fma(lfm_bf16_to_f32(B[sb0 + g]), xsum, accB));

            const uint2 wv1 = w_al8 ? *reinterpret_cast<const device uint2 *>(W + wb1 + wk)
                                    : lfm_ld_u2_safe(W, wb1 + wk);
            const float d1 = lfm_q4_dot16_u2(wv1, x04, x15, x26, x37);
            accC = fma(lfm_bf16_to_f32(S[sb1 + g]), d1, fma(lfm_bf16_to_f32(B[sb1 + g]), xsum, accC));

            const uint2 wv2 = w_al8 ? *reinterpret_cast<const device uint2 *>(W + wb2 + wk)
                                    : lfm_ld_u2_safe(W, wb2 + wk);
            const float d2 = lfm_q4_dot16_u2(wv2, x04, x15, x26, x37);
            accX = fma(lfm_bf16_to_f32(S[sb2 + g]), d2, fma(lfm_bf16_to_f32(B[sb2 + g]), xsum, accX));
        }
    } else {
        for (uint k = lane; k < H; k += 32u) {
            const float xv = x[k];
            const ulong g = ulong(lfm_group_idx(k, gs));
            const uchar b0 = W[wb0 + ulong(k >> 1u)];
            const uint q0 = ((k & 1u) == 0u) ? (uint(b0) & 0xfu) : (uint(b0) >> 4u);
            accB = fma(fma(float(q0), lfm_bf16_to_f32(S[sb0 + g]), lfm_bf16_to_f32(B[sb0 + g])), xv, accB);
            const uchar b1 = W[wb1 + ulong(k >> 1u)];
            const uint q1 = ((k & 1u) == 0u) ? (uint(b1) & 0xfu) : (uint(b1) >> 4u);
            accC = fma(fma(float(q1), lfm_bf16_to_f32(S[sb1 + g]), lfm_bf16_to_f32(B[sb1 + g])), xv, accC);
            const uchar b2 = W[wb2 + ulong(k >> 1u)];
            const uint q2 = ((k & 1u) == 0u) ? (uint(b2) & 0xfu) : (uint(b2) >> 4u);
            accX = fma(fma(float(q2), lfm_bf16_to_f32(S[sb2 + g]), lfm_bf16_to_f32(B[sb2 + g])), xv, accX);
        }
    }

    const float b_val = simd_sum(accB);
    const float c_val = simd_sum(accC);
    const float x_val = simd_sum(accX);
    if (lane == 0u) {
        const float u = b_val * x_val;
        ring[l_off + ulong(pos % cap) * ulong(H) + ulong(c)] = u;
        float cv = 0.0f;
        const ulong w_base = ulong(c) * ulong(taps);
        for (uint k = 0u; k < taps; ++k) {
            const long q = long(pos) - long(taps) + 1l + long(k);
            const float rv = (k + 1u == taps)
                ? u
                : ((q < 0l) ? 0.0f : ring[l_off + ulong(uint(q) % cap) * ulong(H) + ulong(c)]);
            cv = fma(lfm_bf16_to_f32(cw[w_base + ulong(k)]), rv, cv);
        }
        out[c] = c_val * cv;
    }
}

// ============================================================================
// 50. lfm_attn_prep (fused q_norm + k_norm + rope_q + rope_k + kv_store)
// Handles both B=1 decode (M=1) and prefill (M>=1).
// Buffers: 0=q, 1=k, 2=v, 3=qNormW, 4=kNormW, 5=freqs, 6=kCache, 7=vCache, 11=LfmParams
// Params: u0=M, u1=nH, u2=nKv, u3=D(<=256,even), u4=as_bits(eps), u5=cap, u6=pos0, u7=layerOff
// Grid: (nH + 2*nKv, M, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_attn_prep(
    device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device ushort *qNormW [[buffer(3)]],
    const device ushort *kNormW [[buffer(4)]],
    const device float *freqs [[buffer(5)]],
    device float *kCache [[buffer(6)]],
    device float *vCache [[buffer(7)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[5];
    threadgroup float tg_buf[256];

    const uint M = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint D = p.u[3];
    const float eps = as_type<float>(p.u[4]);
    const uint cap = p.u[5];
    const uint pos0 = p.u[6];
    const ulong l_off = ulong(p.u[7]);
    const uint idx = tgid.x;
    const uint r = tgid.y;
    if (r >= M || D == 0u || D > 256u || (D & 1u) != 0u || cap == 0u) return;

    const uint pos = pos0 + r;
    const uint half_d = D >> 1u;
    const ulong kvDim = ulong(nKv) * ulong(D);
    const ulong dst_row = l_off + ulong(pos % cap) * kvDim;

    if (idx < nH) {
        device float *qp = q + (ulong(r) * ulong(nH) + ulong(idx)) * ulong(D);
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = qp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (qp[d] * inv) * lfm_bf16_to_f32(qNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(pos) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b = tg_buf[j + half_d];
            qp[j] = a * cv - b * sv;
            qp[j + half_d] = a * sv + b * cv;
        }
    } else if (idx < nH + nKv) {
        const uint kh = idx - nH;
        const device float *kp = k + (ulong(r) * ulong(nKv) + ulong(kh)) * ulong(D);
        device float *kDst = kCache + dst_row + ulong(kh) * ulong(D);
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = kp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (kp[d] * inv) * lfm_bf16_to_f32(kNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(pos) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b = tg_buf[j + half_d];
            kDst[j] = a * cv - b * sv;
            kDst[j + half_d] = a * sv + b * cv;
        }
    } else if (idx < nH + 2u * nKv) {
        const uint vh = idx - nH - nKv;
        const device float *vp = v + (ulong(r) * ulong(nKv) + ulong(vh)) * ulong(D);
        device float *vDst = vCache + dst_row + ulong(vh) * ulong(D);
        for (uint d = lid; d < D; d += 128u) {
            vDst[d] = vp[d];
        }
    }
}

// ============================================================================
// 52. lfm_attn_prep_batch (fused q_norm + k_norm + rope_batch + kv_store_batch)
// Buffers: 0=q, 1=k, 2=v, 3=qNormW, 4=kNormW, 5=freqs, 6=kCache, 7=vCache,
//          8=pos(uint [B]), 9=slotIds(uint [B]), 11=LfmParams
// Params: u0=B, u1=nH, u2=nKv, u3=D(<=256,even), u4=as_bits(eps), u5=cap,
//         u6=slotStride, u7=layerOff, u8=posSub
// Grid: (nH + 2*nKv, B, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_attn_prep_batch(
    device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device ushort *qNormW [[buffer(3)]],
    const device ushort *kNormW [[buffer(4)]],
    const device float *freqs [[buffer(5)]],
    device float *kCache [[buffer(6)]],
    device float *vCache [[buffer(7)]],
    const device uint *posBuf [[buffer(8)]],
    const device uint *slotIds [[buffer(9)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[5];
    threadgroup float tg_buf[256];

    const uint B_cnt = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint D = p.u[3];
    const float eps = as_type<float>(p.u[4]);
    const uint cap = p.u[5];
    const uint posSub = p.u[8];
    const uint idx = tgid.x;
    const uint b = tgid.y;
    if (b >= B_cnt || D == 0u || D > 256u || (D & 1u) != 0u || cap == 0u) return;

    const uint ps = posBuf[b];
    const uint slot = slotIds[b];
    const uint rel_pos = (ps >= posSub) ? (ps - posSub) : 0u;
    const uint half_d = D >> 1u;
    const ulong kvDim = ulong(nKv) * ulong(D);
    const ulong dst_row = ulong(slot) * ulong(p.u[6]) + ulong(p.u[7]) + ulong(rel_pos % cap) * kvDim;

    if (idx < nH) {
        device float *qp = q + (ulong(b) * ulong(nH) + ulong(idx)) * ulong(D);
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = qp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (qp[d] * inv) * lfm_bf16_to_f32(qNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(ps) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b_v = tg_buf[j + half_d];
            qp[j] = a * cv - b_v * sv;
            qp[j + half_d] = a * sv + b_v * cv;
        }
    } else if (idx < nH + nKv) {
        const uint kh = idx - nH;
        const device float *kp = k + (ulong(b) * ulong(nKv) + ulong(kh)) * ulong(D);
        device float *kDst = kCache + dst_row + ulong(kh) * ulong(D);
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = kp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (kp[d] * inv) * lfm_bf16_to_f32(kNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(ps) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b_v = tg_buf[j + half_d];
            kDst[j] = a * cv - b_v * sv;
            kDst[j + half_d] = a * sv + b_v * cv;
        }
    } else if (idx < nH + 2u * nKv) {
        const uint vh = idx - nH - nKv;
        const device float *vp = v + (ulong(b) * ulong(nKv) + ulong(vh)) * ulong(D);
        device float *vDst = vCache + dst_row + ulong(vh) * ulong(D);
        for (uint d = lid; d < D; d += 128u) {
            vDst[d] = vp[d];
        }
    }
}

// ============================================================================
// 53. lfm_attn_prep_tree (fused q_norm + k_norm + rope_tree + copy K/V -> kCur/vCur)
// Buffers: 0=q, 1=k, 2=v, 3=qNormW, 4=kNormW, 5=freqs, 6=kCur(at kvOff), 7=vCur(at kvOff),
//          8=depth(uint [T]), 11=LfmParams
// Params: u0=T, u1=nH, u2=nKv, u3=D(<=256,even), u4=as_bits(eps), u5=pos0
// Grid: (nH + 2*nKv, T, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_attn_prep_tree(
    device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device ushort *qNormW [[buffer(3)]],
    const device ushort *kNormW [[buffer(4)]],
    const device float *freqs [[buffer(5)]],
    device float *kCur [[buffer(6)]],
    device float *vCur [[buffer(7)]],
    const device uint *depth [[buffer(8)]],
    constant LfmParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[5];
    threadgroup float tg_buf[256];

    const uint T = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint D = p.u[3];
    const float eps = as_type<float>(p.u[4]);
    const uint pos0 = p.u[5];
    const uint idx = tgid.x;
    const uint r = tgid.y;
    if (r >= T || D == 0u || D > 256u || (D & 1u) != 0u) return;

    const uint pos = pos0 + depth[r];
    const uint half_d = D >> 1u;

    if (idx < nH) {
        device float *qp = q + (ulong(r) * ulong(nH) + ulong(idx)) * ulong(D);
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = qp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (qp[d] * inv) * lfm_bf16_to_f32(qNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(pos) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b = tg_buf[j + half_d];
            qp[j] = a * cv - b * sv;
            qp[j + half_d] = a * sv + b * cv;
        }
    } else if (idx < nH + nKv) {
        const uint kh = idx - nH;
        const ulong off = (ulong(r) * ulong(nKv) + ulong(kh)) * ulong(D);
        const device float *kp = k + off;
        device float *kDst = kCur + off;
        float ss = 0.0f;
        for (uint d = lid; d < D; d += 128u) {
            const float val = kp[d];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partial[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum((lane < 4u) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[4] = metal::precise::rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[4];
        for (uint d = lid; d < D; d += 128u) {
            tg_buf[d] = (kp[d] * inv) * lfm_bf16_to_f32(kNormW[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < half_d; j += 128u) {
            const float theta = float(pos) * freqs[j];
            const float cv = metal::precise::cos(theta);
            const float sv = metal::precise::sin(theta);
            const float a = tg_buf[j];
            const float b = tg_buf[j + half_d];
            kDst[j] = a * cv - b * sv;
            kDst[j + half_d] = a * sv + b * cv;
        }
    } else if (idx < nH + 2u * nKv) {
        const uint vh = idx - nH - nKv;
        const ulong off = (ulong(r) * ulong(nKv) + ulong(vh)) * ulong(D);
        const device float *vp = v + off;
        device float *vDst = vCur + off;
        for (uint d = lid; d < D; d += 128u) {
            vDst[d] = vp[d];
        }
    }
}

// ============================================================================
// 53. lfm_q4_glu_dspark_m16 (fused M<=16 Q4 g=32|64 silu(W1@x)*(W3@x))
// NT=1 (8 output cols/TG), S_SG=4 (128 threads/TG), loads x once for W1 & W3.
// Buffers: 0=W1, 1=S1, 2=B1, 3=W3, 4=S3, 5=B3, 6=x(float), 7=out(float), 11=LfmParams
// Params: u0=M(1..16), u1=N, u2=K, u3=gs(32|64)
// Grid: (ceil(N / 8), 1, 1), tg: (128, 1, 1)
// ============================================================================
kernel void lfm_q4_glu_dspark_m16(
    const device uchar *W1 [[buffer(0)]],
    const device ushort *S1 [[buffer(1)]],
    const device ushort *B1 [[buffer(2)]],
    const device uchar *W3 [[buffer(3)]],
    const device ushort *S3 [[buffer(4)]],
    const device ushort *B3 [[buffer(5)]],
    const device float *x [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint S_SG = 4u;
    threadgroup float pg[S_SG * 128u];
    threadgroup float pu[S_SG * 128u];

    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint gs = p.u[3];
    const uint n0 = tgid * 8u;
    if (M == 0u || N == 0u || K == 0u || gs == 0u || n0 >= N) return;

    const bool fast = (M <= 16u) && ((gs == 64u) || (gs == 32u)) && ((K % gs) == 0u);
    if (!fast) {
        const ulong row_wb = ulong(K) >> 1u;
        const ulong ng = ulong(K) / ulong(gs);
        for (uint t = simd; t < 8u; t += S_SG) {
            const uint col = n0 + t;
            if (col >= N) continue;
            const ulong wb = ulong(col) * row_wb;
            const ulong sb = ulong(col) * ng;
            for (uint r = 0u; r < M; ++r) {
                const device float *xr = x + ulong(r) * ulong(K);
                float ag = 0.0f, au = 0.0f;
                for (uint k = lane; k < K; k += 32u) {
                    const ulong g = ulong(lfm_group_idx(k, gs));
                    const uchar b1 = W1[wb + ulong(k >> 1u)];
                    const uint q1 = ((k & 1u) == 0u) ? (uint(b1) & 0xfu) : (uint(b1) >> 4u);
                    const uchar b3 = W3[wb + ulong(k >> 1u)];
                    const uint q3 = ((k & 1u) == 0u) ? (uint(b3) & 0xfu) : (uint(b3) >> 4u);
                    ag = fma(fma(float(q1), lfm_bf16_to_f32(S1[sb + g]), lfm_bf16_to_f32(B1[sb + g])), xr[k], ag);
                    au = fma(fma(float(q3), lfm_bf16_to_f32(S3[sb + g]), lfm_bf16_to_f32(B3[sb + g])), xr[k], au);
                }
                const float gv = simd_sum(ag);
                const float uv = simd_sum(au);
                if (lane == 0u) out[ulong(r) * ulong(N) + ulong(col)] = lfm_silu(gv) * uv;
            }
        }
        return;
    }

    const uint is_g64 = (gs == 64u) ? 1u : 0u;
    const uint NG = is_g64 ? (K >> 6u) : (K >> 5u);
    const uint G64 = is_g64 ? NG : ((NG + 1u) >> 1u);
    const ulong row_wb = ulong(K) >> 1u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint g_half = fn >> 2u;
    const uint rows0 = min(M, 8u);
    const bool has_r1 = (M > 8u);
    const uint rows1 = has_r1 ? (M - 8u) : 1u;
    const uint nrow = min(n0 + fm, N - 1u);

    const device float *x0 = x + ulong(min(fn, rows0 - 1u)) * ulong(K);
    const device float *x1 = x + ulong(min(fn + 1u, rows0 - 1u)) * ulong(K);
    const device float *x2 = has_r1 ? (x + ulong(8u + min(fn, rows1 - 1u)) * ulong(K)) : x0;
    const device float *x3 = has_r1 ? (x + ulong(8u + min(fn + 1u, rows1 - 1u)) * ulong(K)) : x1;
    const bool x_al16 = ((ulong(x) & 15ul) == 0ul) && ((K & 3u) == 0u);

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;

    for (uint g = simd; g < G64; g += S_SG) {
        const bool has_hi = is_g64 ? true : ((2u * g + 1u) < NG);
        const bool load_x = is_g64 ? true : (has_hi || (fm < 4u));
        const bool load_w = is_g64 ? true : (has_hi || (g_half == 0u));

        uint2 wg = uint2(0u), wu = uint2(0u);
        float gsc = 0.0f, gbi = 0.0f, usc = 0.0f, ubi = 0.0f;
        if (load_w) {
            const ulong wo = ulong(nrow) * row_wb + ulong(g) * 32ul + ulong(fn) * 4ul;
            wg = lfm_ld_u2_safe(W1, wo);
            wu = lfm_ld_u2_safe(W3, wo);
            const uint g_idx = is_g64 ? g : (2u * g + g_half);
            const ulong sbo = ulong(nrow) * ulong(NG) + ulong(g_idx);
            gsc = lfm_bf16_to_f32(S1[sbo]);
            gbi = lfm_bf16_to_f32(B1[sbo]);
            usc = lfm_bf16_to_f32(S3[sbo]);
            ubi = lfm_bf16_to_f32(B3[sbo]);
        }

        const uint xo = 64u * g + 8u * fm;
        if (is_g64) {
            simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const float4 xa0 = x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo) : lfm_ld_f4_safe(x0, xo);
            const float4 xa1 = x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo + 4u) : lfm_ld_f4_safe(x0, xo + 4u);
            const float4 xb0 = x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo) : lfm_ld_f4_safe(x1, xo);
            const float4 xb1 = x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo + 4u) : lfm_ld_f4_safe(x1, xo + 4u);
            float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
            float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);
            const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
            const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                const uint mask = 0xFu << (4u * s);
                const float pre = as_type<float>((127u - 4u * s) << 23u);
                simdgroup_float8x8 ag, au, b;
                b.thread_elements()[0] = xv0[s] * pre;
                b.thread_elements()[1] = xv1[s] * pre;
                ag.thread_elements()[0] = float(wg.x & mask);
                ag.thread_elements()[1] = float(wg.y & mask);
                au.thread_elements()[0] = float(wu.x & mask);
                au.thread_elements()[1] = float(wu.y & mask);
                simdgroup_multiply_accumulate(Pg, ag, b, Pg);
                simdgroup_multiply_accumulate(Pu, au, b, Pu);
            }
            sum0 += simd_shuffle_xor(sum0, ushort(2));
            sum0 += simd_shuffle_xor(sum0, ushort(4));
            sum0 += simd_shuffle_xor(sum0, ushort(16));
            sum1 += simd_shuffle_xor(sum1, ushort(2));
            sum1 += simd_shuffle_xor(sum1, ushort(4));
            sum1 += simd_shuffle_xor(sum1, ushort(16));
            ga0 = fma(gbi, sum0, fma(gsc, Pg.thread_elements()[0], ga0));
            ga1 = fma(gbi, sum1, fma(gsc, Pg.thread_elements()[1], ga1));
            ua0 = fma(ubi, sum0, fma(usc, Pu.thread_elements()[0], ua0));
            ua1 = fma(ubi, sum1, fma(usc, Pu.thread_elements()[1], ua1));

            if (has_r1) {
                simdgroup_float8x8 Pg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 Pu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const float4 xc0 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo) : lfm_ld_f4_safe(x2, xo);
                const float4 xc1 = x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo + 4u) : lfm_ld_f4_safe(x2, xo + 4u);
                const float4 xd0 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo) : lfm_ld_f4_safe(x3, xo);
                const float4 xd1 = x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo + 4u) : lfm_ld_f4_safe(x3, xo + 4u);
                float sum2 = (xc0.x + xc0.y) + (xc0.z + xc0.w) + (xc1.x + xc1.y) + (xc1.z + xc1.w);
                float sum3 = (xd0.x + xd0.y) + (xd0.z + xd0.w) + (xd1.x + xd1.y) + (xd1.z + xd1.w);
                const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
                const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    const uint mask = 0xFu << (4u * s);
                    const float pre = as_type<float>((127u - 4u * s) << 23u);
                    simdgroup_float8x8 ag, au, b;
                    b.thread_elements()[0] = xv2[s] * pre;
                    b.thread_elements()[1] = xv3[s] * pre;
                    ag.thread_elements()[0] = float(wg.x & mask);
                    ag.thread_elements()[1] = float(wg.y & mask);
                    au.thread_elements()[0] = float(wu.x & mask);
                    au.thread_elements()[1] = float(wu.y & mask);
                    simdgroup_multiply_accumulate(Pg1, ag, b, Pg1);
                    simdgroup_multiply_accumulate(Pu1, au, b, Pu1);
                }
                sum2 += simd_shuffle_xor(sum2, ushort(2));
                sum2 += simd_shuffle_xor(sum2, ushort(4));
                sum2 += simd_shuffle_xor(sum2, ushort(16));
                sum3 += simd_shuffle_xor(sum3, ushort(2));
                sum3 += simd_shuffle_xor(sum3, ushort(4));
                sum3 += simd_shuffle_xor(sum3, ushort(16));
                ga2 = fma(gbi, sum2, fma(gsc, Pg1.thread_elements()[0], ga2));
                ga3 = fma(gbi, sum3, fma(gsc, Pg1.thread_elements()[1], ga3));
                ua2 = fma(ubi, sum2, fma(usc, Pu1.thread_elements()[0], ua2));
                ua3 = fma(ubi, sum3, fma(usc, Pu1.thread_elements()[1], ua3));
            }
        } else {
            const float4 xa0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo) : lfm_ld_f4_safe(x0, xo)) : float4(0.0f);
            const float4 xa1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x0 + xo + 4u) : lfm_ld_f4_safe(x0, xo + 4u)) : float4(0.0f);
            const float4 xb0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo) : lfm_ld_f4_safe(x1, xo)) : float4(0.0f);
            const float4 xb1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x1 + xo + 4u) : lfm_ld_f4_safe(x1, xo + 4u)) : float4(0.0f);
            const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
            const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
            simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                const uint sh = 4u * s;
                simdgroup_float8x8 ag, au, b;
                b.thread_elements()[0] = xv0[s];
                b.thread_elements()[1] = xv1[s];
                ag.thread_elements()[0] = fma(float((wg.x >> sh) & 0xFu), gsc, gbi);
                ag.thread_elements()[1] = fma(float((wg.y >> sh) & 0xFu), gsc, gbi);
                au.thread_elements()[0] = fma(float((wu.x >> sh) & 0xFu), usc, ubi);
                au.thread_elements()[1] = fma(float((wu.y >> sh) & 0xFu), usc, ubi);
                simdgroup_multiply_accumulate(Pg, ag, b, Pg);
                simdgroup_multiply_accumulate(Pu, au, b, Pu);
            }
            ga0 += Pg.thread_elements()[0];
            ga1 += Pg.thread_elements()[1];
            ua0 += Pu.thread_elements()[0];
            ua1 += Pu.thread_elements()[1];

            if (has_r1) {
                const float4 xc0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo) : lfm_ld_f4_safe(x2, xo)) : float4(0.0f);
                const float4 xc1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x2 + xo + 4u) : lfm_ld_f4_safe(x2, xo + 4u)) : float4(0.0f);
                const float4 xd0 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo) : lfm_ld_f4_safe(x3, xo)) : float4(0.0f);
                const float4 xd1 = load_x ? (x_al16 ? *reinterpret_cast<const device float4 *>(x3 + xo + 4u) : lfm_ld_f4_safe(x3, xo + 4u)) : float4(0.0f);
                const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
                const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
                simdgroup_float8x8 Pg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 Pu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    const uint sh = 4u * s;
                    simdgroup_float8x8 ag, au, b;
                    b.thread_elements()[0] = xv2[s];
                    b.thread_elements()[1] = xv3[s];
                    ag.thread_elements()[0] = fma(float((wg.x >> sh) & 0xFu), gsc, gbi);
                    ag.thread_elements()[1] = fma(float((wg.y >> sh) & 0xFu), gsc, gbi);
                    au.thread_elements()[0] = fma(float((wu.x >> sh) & 0xFu), usc, ubi);
                    au.thread_elements()[1] = fma(float((wu.y >> sh) & 0xFu), usc, ubi);
                    simdgroup_multiply_accumulate(Pg1, ag, b, Pg1);
                    simdgroup_multiply_accumulate(Pu1, au, b, Pu1);
                }
                ga2 += Pg1.thread_elements()[0];
                ga3 += Pg1.thread_elements()[1];
                ua2 += Pu1.thread_elements()[0];
                ua3 += Pu1.thread_elements()[1];
            }
        }
    }

    const uint base = simd * 128u + fm * 8u + fn;
    pg[base + 0u] = ga0; pg[base + 1u] = ga1;
    pu[base + 0u] = ua0; pu[base + 1u] = ua1;
    if (has_r1) {
        pg[base + 64u + 0u] = ga2; pg[base + 64u + 1u] = ga3;
        pu[base + 64u + 0u] = ua2; pu[base + 64u + 1u] = ua3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    for (uint e = tid; e < 64u; e += S_SG * 32u) {
        const uint row_i = e & 7u;
        const uint col = n0 + (e >> 3u);
        if (row_i < rows0 && col < N) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S_SG; ++q) { gv += pg[q * 128u + e]; uv += pu[q * 128u + e]; }
            out[ulong(row_i) * ulong(N) + ulong(col)] = lfm_silu(gv) * uv;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < M && col < N) {
                float gv = 0.0f, uv = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S_SG; ++q) { gv += pg[q * 128u + 64u + e]; uv += pu[q * 128u + 64u + e]; }
                out[ulong(row_j) * ulong(N) + ulong(col)] = lfm_silu(gv) * uv;
            }
        }
    }
}

// ============================================================================
// 56. lfm_embed_q4_rmsnorm_b1 (fused M=1 Q4 embed + layer0 operator RMSNorm)
// Buffers: 0=W(uchar), 1=S(ushort), 2=B(ushort), 3=tokIds(uint), 4=normW(ushort),
//          5=xOut(float), 6=nOut(float), 11=LfmParams
// Params: u0=H, u1=gs(32|64), u2=as_bits(eps)
// Grid: (1, 1, 1), tg: (256, 1, 1)
// ============================================================================
kernel void lfm_embed_q4_rmsnorm_b1(
    const device uchar *W [[buffer(0)]],
    const device ushort *S [[buffer(1)]],
    const device ushort *B [[buffer(2)]],
    const device uint *tokIds [[buffer(3)]],
    const device ushort *normW [[buffer(4)]],
    device float *xOut [[buffer(5)]],
    device float *nOut [[buffer(6)]],
    constant LfmParams &p [[buffer(11)]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[9];
    const uint H = p.u[0];
    const uint gs = p.u[1];
    if (H == 0u || gs == 0u) return;
    const float eps = as_type<float>(p.u[2]);
    const uint tok = tokIds[0];
    const ulong wb = ulong(tok) * (ulong(H) >> 1u);
    const ulong sb = ulong(tok) * (ulong(H) / ulong(gs));

    float ss = 0.0f;
    for (uint c = lid; c < H; c += 256u) {
        const uchar byte = W[wb + ulong(c >> 1u)];
        const uint q = ((c & 1u) == 0u) ? (uint(byte) & 0xfu) : (uint(byte) >> 4u);
        const ulong g = ulong(lfm_group_idx(c, gs));
        const float v = fma(float(q), lfm_bf16_to_f32(S[sb + g]), lfm_bf16_to_f32(B[sb + g]));
        xOut[c] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum((lane < 8u) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[8];
    for (uint c = lid; c < H; c += 256u) {
        nOut[c] = (xOut[c] * inv) * lfm_bf16_to_f32(normW[c]);
    }
}
