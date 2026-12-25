// Pure MSL 3.2 kernel suite for LFM3-VL / d1-2B vision encoder (nano-lfm3-vision).
// FireLang Metal 4 buffer ABI: LfmVisParams at [[buffer(11)]]; data buffers at [[buffer(0)]]..[[buffer(10)]].
// BF16 weights and biases are decoded manually via ushort shift.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct LfmVisParams {
    uint u[64];
};

// ---- Scalar / BF16 / Activation / Grid Helpers ------------------------------

inline float lfmv_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float lfmv_ld_bf16(const device uchar *p, ulong elem_idx) {
    ulong byte_off = elem_idx * 2ul;
    ulong addr = ulong(p) + byte_off;
    if ((addr & 1ul) == 0ul) {
        ushort h = *reinterpret_cast<const device ushort *>(p + byte_off);
        return lfmv_bf16_to_f32(h);
    }
    const device uchar *q = p + byte_off;
    ushort h = ushort(uint(q[0]) | (uint(q[1]) << 8u));
    return lfmv_bf16_to_f32(h);
}

inline float4 lfmv_ld_bf16x4(const device uchar *p, ulong elem_idx) {
    ulong byte_off = elem_idx * 2ul;
    ulong addr = ulong(p) + byte_off;
    if ((addr & 7ul) == 0ul) {
        uint2 v = *reinterpret_cast<const device uint2 *>(p + byte_off);
        return float4(
            lfmv_bf16_to_f32(ushort(v.x & 0xffffu)),
            lfmv_bf16_to_f32(ushort(v.x >> 16u)),
            lfmv_bf16_to_f32(ushort(v.y & 0xffffu)),
            lfmv_bf16_to_f32(ushort(v.y >> 16u)));
    }
    return float4(
        lfmv_ld_bf16(p, elem_idx + 0ul),
        lfmv_ld_bf16(p, elem_idx + 1ul),
        lfmv_ld_bf16(p, elem_idx + 2ul),
        lfmv_ld_bf16(p, elem_idx + 3ul));
}

inline float lfmv_erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = metal::abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * metal::precise::exp(-ax * ax));
}

inline float lfmv_gelu(float x) {
    return 0.5f * x * (1.0f + lfmv_erf_approx(x * 0.70710678118654752440f));
}

inline float lfmv_silu(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    float sig = (x < 0.0f) ? y : (1.0f - y);
    return x * sig;
}

inline float lfmv_bicubic_w(float x_in) {
    float x = metal::fabs(x_in);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

inline void lfmv_merge_to_grid(uint r, uint merge, uint blocks_w, thread uint &py, thread uint &px) {
    uint m2 = merge * merge;
    uint sx = r % merge;
    uint sy = (r / merge) % merge;
    uint bx = (r / m2) % blocks_w;
    uint by = r / (m2 * blocks_w);
    py = by * merge + sy;
    px = bx * merge + sx;
}

inline uint lfmv_grid_to_merge(uint py, uint px, uint merge, uint blocks_w) {
    uint by = py / merge;
    uint sy = py % merge;
    uint bx = px / merge;
    uint sx = px % merge;
    return ((by * blocks_w + bx) * merge + sy) * merge + sx;
}

// Stores one RGB pixel (0..255) normalized via (x/255 - 0.5)/0.5 = x*(2/255) - 1
// into merge-block [gh/m, gw/m, m, m, C=3, T=2, pH, pW] float32 layout (frame duplicated).
inline void lfmv_store_patch_f32(device float *dst,
                                 uint dx,
                                 uint dy,
                                 uint patch,
                                 uint merge,
                                 uint llm_w,
                                 float3 rgb) {
    uint gx = dx / patch;
    uint px = dx % patch;
    uint gy = dy / patch;
    uint py = dy % patch;
    uint bx = gx / merge;
    uint sx = gx % merge;
    uint by = gy / merge;
    uint sy = gy % merge;
    ulong row_idx = ((ulong(by) * ulong(llm_w) + ulong(bx)) * ulong(merge) + ulong(sy)) * ulong(merge) + ulong(sx);
    ulong plane = ulong(patch) * ulong(patch);
    ulong c_stride = 2ul * plane;
    ulong spatial = ulong(py) * ulong(patch) + ulong(px);
    ulong base = row_idx * (6ul * plane) + spatial;
    const float scale = 2.0f / 255.0f;
    float r = rgb.x * scale - 1.0f;
    float g = rgb.y * scale - 1.0f;
    float b = rgb.z * scale - 1.0f;
    dst[base + 0ul * c_stride]         = r;
    dst[base + 0ul * c_stride + plane] = r;
    dst[base + 1ul * c_stride]         = g;
    dst[base + 1ul * c_stride + plane] = g;
    dst[base + 2ul * c_stride]         = b;
    dst[base + 2ul * c_stride + plane] = b;
}

// ---- 1. Exact-size RGB/RGBA u8 -> merge-block [C=3, T=2, pH, pW] f32 --------
// p.u: [0]=w, [1]=h, [2]=ch(3|4), [3]=patch, [4]=merge, [5]=llm_grid_w, [6]=src_byte_off
kernel void lfmv_patchify_u8(const device uchar *src [[buffer(0)]],
                             device float *dst [[buffer(1)]],
                             constant LfmVisParams &p [[buffer(11)]],
                             uint gid [[thread_position_in_grid]]) {
    uint w = p.u[0];
    uint h = p.u[1];
    if (ulong(gid) >= ulong(w) * ulong(h)) return;
    uint ch = p.u[2];
    uint dx = gid % w;
    uint dy = gid / w;
    ulong s = ulong(p.u[6]) + (ulong(dy) * ulong(w) + ulong(dx)) * ulong(ch);
    float3 rgb = float3(float(src[s + 0ul]), float(src[s + 1ul]), float(src[s + 2ul]));
    lfmv_store_patch_f32(dst, dx, dy, p.u[3], p.u[4], p.u[5], rgb);
}

// ---- 2. Antialiased Keys cubic (a=-0.5) horizontal pass [sh, sw, ch] -> [sh, dw]
// p.u: [0]=sw, [1]=sh, [2]=ch(3|4), [3]=dw, [4]=src_byte_off
kernel void lfmv_bicubic_h(const device uchar *src [[buffer(0)]],
                           device float4 *tmp [[buffer(1)]],
                           constant LfmVisParams &p [[buffer(11)]],
                           uint gid [[thread_position_in_grid]]) {
    uint sw = p.u[0];
    uint sh = p.u[1];
    uint ch = p.u[2];
    uint dw = p.u[3];
    if (ulong(gid) >= ulong(dw) * ulong(sh)) return;
    uint dx = gid % dw;
    uint y = gid / dw;

    float scale = float(sw) / float(dw);
    float filter_scale = max(1.0f, scale);
    float support = 2.0f * filter_scale;
    float inv_fs = 1.0f / filter_scale;
    float center = (float(dx) + 0.5f) * scale - 0.5f;
    int lo = max(0, int(floor(center - support)));
    int hi = min(int(sw) - 1, int(ceil(center + support)));

    const device uchar *src_row = src + ulong(p.u[4]) + ulong(y) * ulong(sw) * ulong(ch);
    float3 acc = float3(0.0f);
    float w_sum = 0.0f;
    for (int s = lo; s <= hi; s++) {
        float wt = lfmv_bicubic_w((float(s) - center) * inv_fs);
        ulong off = ulong(uint(s)) * ulong(ch);
        acc += float3(float(src_row[off + 0ul]), float(src_row[off + 1ul]), float(src_row[off + 2ul])) * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    tmp[ulong(y) * ulong(dw) + ulong(dx)] = float4(clamp(acc * inv_w, 0.0f, 255.0f), 0.0f);
}

// ---- 3. Vertical antialiased bicubic + round + normalize + merge-block patchify
// p.u: [0]=dw, [1]=sh, [2]=dh, [3]=patch, [4]=merge, [5]=llm_grid_w
kernel void lfmv_bicubic_resize(const device float4 *tmp [[buffer(0)]],
                                device float *dst [[buffer(1)]],
                                constant LfmVisParams &p [[buffer(11)]],
                                uint gid [[thread_position_in_grid]]) {
    uint dw = p.u[0];
    uint sh = p.u[1];
    uint dh = p.u[2];
    if (ulong(gid) >= ulong(dw) * ulong(dh)) return;
    uint dx = gid % dw;
    uint dy = gid / dw;

    float scale = float(sh) / float(dh);
    float filter_scale = max(1.0f, scale);
    float support = 2.0f * filter_scale;
    float inv_fs = 1.0f / filter_scale;
    float center = (float(dy) + 0.5f) * scale - 0.5f;
    int lo = max(0, int(floor(center - support)));
    int hi = min(int(sh) - 1, int(ceil(center + support)));

    float3 acc = float3(0.0f);
    float w_sum = 0.0f;
    for (int s = lo; s <= hi; s++) {
        float wt = lfmv_bicubic_w((float(s) - center) * inv_fs);
        acc += tmp[ulong(uint(s)) * ulong(dw) + ulong(dx)].xyz * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    float3 val = metal::round(clamp(acc * inv_w, 0.0f, 255.0f));
    lfmv_store_patch_f32(dst, dx, dy, p.u[3], p.u[4], p.u[5], val);
}

// ---- 4. Tiled 64x128 simdgroup_float8x8 BF16-weight GEMM --------------------
// Y[S, N] = X[S, K] @ W_bf16[N, K]^T + optional bias_bf16[N]
// p.u: [0]=S, [1]=N, [2]=K, [3]=has_bias(0|1), [4]=add_to_y(0|1)
// Grid: (ceilDiv(N, 128), ceilDiv(S, 64), 1), threadgroup: (256, 1, 1).
kernel void lfmv_bf16_gemm(const device float *x [[buffer(0)]],
                           const device uchar *w [[buffer(1)]],
                           const device uchar *bias [[buffer(2)]],
                           device float *y [[buffer(3)]],
                           constant LfmVisParams &p [[buffer(11)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[64][20];
    alignas(16) threadgroup float Bs[128][20];

    uint S = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint col_base = tgid.x * 128u;
    uint row_base = tgid.y * 64u;
    if (S == 0u || N == 0u || K == 0u || row_base >= S || col_base >= N) return;

    uint sg_r = (simd >> 2u) * 32u;
    uint sg_c = (simd & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint ar = lid >> 2u;         // 0..63
    uint ak = (lid & 3u) << 2u;  // 0, 4, 8, 12
    uint gr = row_base + ar;
    bool r_ok = (gr < S);
    bool full_k4 = ((K & 3u) == 0u) && ((ulong(x) & 15ul) == 0ul);
    const device float *x_row = x + ulong(gr) * ulong(K);
    bool n_ok[2] = { (col_base + ar) < N, (col_base + 64u + ar) < N };
    ulong w_row_base[2] = {
        ulong(col_base + ar) * ulong(K),
        ulong(col_base + 64u + ar) * ulong(K)
    };

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint gk = k0 + ak;
        if (full_k4) {
            if (r_ok && gk + 3u < K) {
                *reinterpret_cast<threadgroup float4 *>(&As[ar][ak]) =
                    *reinterpret_cast<const device float4 *>(x_row + gk);
            } else {
                *reinterpret_cast<threadgroup float4 *>(&As[ar][ak]) = float4(0.0f);
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                if (n_ok[s] && gk + 3u < K) {
                    *reinterpret_cast<threadgroup float4 *>(&Bs[br][ak]) =
                        lfmv_ld_bf16x4(w, w_row_base[s] + ulong(gk));
                } else {
                    *reinterpret_cast<threadgroup float4 *>(&Bs[br][ak]) = float4(0.0f);
                }
            }
        } else {
            #pragma unroll
            for (uint t = 0u; t < 4u; t++) {
                As[ar][ak + t] = (r_ok && gk + t < K) ? x_row[gk + t] : 0.0f;
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                #pragma unroll
                for (uint t = 0u; t < 4u; t++) {
                    Bs[br][ak + t] = (n_ok[s] && gk + t < K)
                        ? lfmv_ld_bf16(w, w_row_base[s] + ulong(gk + t))
                        : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a[4];
            simdgroup_float8x8 b[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                simdgroup_load(a[i], &As[sg_r + i * 8u][kk], 20);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                simdgroup_load(b[j], &Bs[sg_c + j * 8u][kk], 20, ulong2(0), true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2u;
    uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    bool has_bias = (p.u[3] != 0u);
    bool add_to_y = (p.u[4] != 0u);

    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        uint gc0 = col_base + sg_c + j * 8u + sn;
        uint gc1 = gc0 + 1u;
        float b0 = (has_bias && gc0 < N) ? lfmv_ld_bf16(bias, ulong(gc0)) : 0.0f;
        float b1 = (has_bias && gc1 < N) ? lfmv_ld_bf16(bias, ulong(gc1)) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            uint row_r = row_base + sg_r + i * 8u + sm;
            if (row_r >= S) continue;
            ulong y_base = ulong(row_r) * ulong(N);
            if (gc0 < N) {
                float v0 = acc[i][j].thread_elements()[0] + b0;
                y[y_base + ulong(gc0)] = add_to_y ? (y[y_base + ulong(gc0)] + v0) : v0;
            }
            if (gc1 < N) {
                float v1 = acc[i][j].thread_elements()[1] + b1;
                y[y_base + ulong(gc1)] = add_to_y ? (y[y_base + ulong(gc1)] + v1) : v1;
            }
        }
    }
}

// ---- 5. RMSNorm (no +1) with BF16 weight ------------------------------------
// p.u: [0]=S, [1]=D, [2]=eps_bits
// Grid: (S, 1, 1), threadgroup: (256, 1, 1).
kernel void lfmv_rmsnorm(const device float *x [[buffer(0)]],
                         const device uchar *w [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant LfmVisParams &p [[buffer(11)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0];
    uint D = p.u[1];
    if (tgid >= S || D == 0u) return;
    float eps = as_type<float>(p.u[2]);
    const device float *xr = x + ulong(tgid) * ulong(D);
    device float *yr = y + ulong(tgid) * ulong(D);

    threadgroup float partial[8];
    threadgroup float inv_s;

    if (D == 1024u && ((ulong(xr) & 15ul) == 0ul) && ((ulong(yr) & 15ul) == 0ul)) {
        uint c = lid * 4u;
        float4 xv = *reinterpret_cast<const device float4 *>(xr + c);
        float s = simd_sum(dot(xv, xv));
        if (lane == 0u) partial[simd] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = (lane < 8u) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) inv_s = metal::precise::rsqrt(v * (1.0f / 1024.0f) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 gv = lfmv_ld_bf16x4(w, ulong(c));
        *reinterpret_cast<device float4 *>(yr + c) = xv * inv_s * gv;
        return;
    }

    float ss = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        float v = xr[c];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;
    for (uint c = lid; c < D; c += 256u) {
        yr[c] = xr[c] * inv * lfmv_ld_bf16(w, ulong(c));
    }
}

// ---- 6. Per-head RMSNorm (Q/K layernorm, D=64 fast path) --------------------
// p.u: [0]=S, [1]=H, [2]=hd, [3]=eps_bits
// Grid: (ceilDiv(S*H, 4), 1, 1), threadgroup: (128, 1, 1) (1 simdgroup per (r, h)).
kernel void lfmv_rmsnorm_head(const device float *x [[buffer(0)]],
                              const device uchar *w [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant LfmVisParams &p [[buffer(11)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0];
    uint H = p.u[1];
    uint hd = p.u[2];
    uint task = tgid * 4u + simd;
    if (hd == 0u || ulong(task) >= ulong(S) * ulong(H)) return;
    float eps = as_type<float>(p.u[3]);
    ulong off = ulong(task) * ulong(hd);
    const device float *xh = x + off;
    device float *yh = y + off;

    if (hd == 64u) {
        uint d0 = lane;
        uint d1 = lane + 32u;
        float x0 = xh[d0];
        float x1 = xh[d1];
        float ss = simd_sum(x0 * x0 + x1 * x1);
        float inv = metal::precise::rsqrt(ss * (1.0f / 64.0f) + eps);
        yh[d0] = x0 * inv * lfmv_ld_bf16(w, ulong(d0));
        yh[d1] = x1 * inv * lfmv_ld_bf16(w, ulong(d1));
        return;
    }

    float ss = 0.0f;
    for (uint d = lane; d < hd; d += 32u) {
        float v = xh[d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = metal::precise::rsqrt(ss / float(hd) + eps);
    for (uint d = lane; d < hd; d += 32u) {
        yh[d] = xh[d] * inv * lfmv_ld_bf16(w, ulong(d));
    }
}

// ---- 7. Gated 3x3 zero-padded depthwise spatial conv (merge <-> raster) -----
// Input bcx: [S, 3*D] in merge-block order (B = 0..D, C = D..2D, x = 2D..3D).
// Weight w: BF16 [D, 3, 3, 1] (or [D, 1, 3, 3]), flat [D, 9].
// Output out: [S, D] in merge-block order: C * conv3x3(reorder(B * x)).
// p.u: [0]=S, [1]=D, [2]=gh, [3]=gw, [4]=merge
kernel void lfmv_spatial_conv3x3(const device float *bcx [[buffer(0)]],
                                 const device uchar *w [[buffer(1)]],
                                 device float *out [[buffer(2)]],
                                 constant LfmVisParams &p [[buffer(11)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint S = p.u[0];
    uint D = p.u[1];
    if (D == 0u || ulong(gid) >= ulong(S) * ulong(D)) return;
    uint r = gid / D;
    uint c = gid % D;

    uint gh = p.u[2];
    uint gw = p.u[3];
    uint merge = p.u[4];
    uint blocks_w = gw / merge;
    uint py = 0u;
    uint px = 0u;
    lfmv_merge_to_grid(r, merge, blocks_w, py, px);

    ulong w_base = ulong(c) * 9ul;
    ulong row_stride = 3ul * ulong(D);
    float acc = 0.0f;
    #pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        int ny = int(py) + kh - 1;
        if (ny < 0 || ny >= int(gh)) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            int nx = int(px) + kw - 1;
            if (nx < 0 || nx >= int(gw)) continue;
            uint nr = lfmv_grid_to_merge(uint(ny), uint(nx), merge, blocks_w);
            const device float *np = bcx + ulong(nr) * row_stride;
            float bx = np[c] * np[2ul * ulong(D) + ulong(c)];
            float wt = lfmv_ld_bf16(w, w_base + ulong(kh * 3 + kw));
            acc += bx * wt;
        }
    }
    float cv = bcx[ulong(r) * row_stride + ulong(D) + ulong(c)];
    out[ulong(r) * ulong(D) + ulong(c)] = cv * acc;
}

// ---- 8. In-place 2D Axial RoPE over merge-block [S, H, hd] ------------------
// rope_tbl layout: [gh + gw, hd/4, 2] floats (0..gh-1 = py, gh..gh+gw-1 = px).
// p.u: [0]=S, [1]=H, [2]=hd, [3]=gh, [4]=gw, [5]=merge
// Grid: (ceilDiv(S * H * (hd/2), 256), 1, 1), threadgroup: (256, 1, 1).
kernel void lfmv_rope_axial_2d(device float *qk [[buffer(0)]],
                               const device float *rope_tbl [[buffer(1)]],
                               constant LfmVisParams &p [[buffer(11)]],
                               uint gid [[thread_position_in_grid]]) {
    uint S = p.u[0];
    uint H = p.u[1];
    uint hd = p.u[2];
    uint half_hd = hd >> 1u;
    uint axis_pairs = hd >> 2u;
    if (half_hd == 0u || axis_pairs == 0u || ulong(gid) >= ulong(S) * ulong(H) * ulong(half_hd)) return;

    uint d = gid % half_hd;
    uint task = gid / half_hd;
    uint h = task % H;
    uint r = task / H;

    uint gh = p.u[3];
    uint gw = p.u[4];
    uint merge = p.u[5];
    uint blocks_w = gw / merge;
    uint py = 0u;
    uint px = 0u;
    lfmv_merge_to_grid(r, merge, blocks_w, py, px);

    bool is_w = (d >= axis_pairs);
    uint k_idx = is_w ? (d - axis_pairs) : d;
    uint tbl_row = is_w ? (gh + px) : py;
    ulong tbl_off = (ulong(tbl_row) * ulong(axis_pairs) + ulong(k_idx)) * 2ul;
    float cs = rope_tbl[tbl_off];
    float sn = rope_tbl[tbl_off + 1ul];

    ulong base = (ulong(r) * ulong(H) + ulong(h)) * ulong(hd);
    float n0 = qk[base + ulong(d)];
    float n1 = qk[base + ulong(d + half_hd)];
    qk[base + ulong(d)]           = n0 * cs - n1 * sn;
    qk[base + ulong(d + half_hd)] = n1 * cs + n0 * sn;
}

// ---- 9. Bidirectional GQA FlashAttention (BQ=32, BK=32, D=64, FP32) ---------
// Q [S, H*64], K/V [S, KVH*64] -> out [S, H*64].
// p.u: [0]=S, [1]=H, [2]=KVH, [3]=hd(64), [4]=scale_bits
// Grid: (ceilDiv(S, 32), H, 1), threadgroup: (128, 1, 1) (4 simdgroups, 8 Q rows/sg).
kernel void lfmv_attn_bidir(const device float *q [[buffer(0)]],
                            const device float *k [[buffer(1)]],
                            const device float *v [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant LfmVisParams &p [[buffer(11)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint lid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0];
    uint H = p.u[1];
    uint KVH = p.u[2];
    uint hd = p.u[3];
    uint qb = tgid.x;
    uint h = tgid.y;
    if (S == 0u || H == 0u || KVH == 0u || (H % KVH) != 0u || hd != 64u || h >= H) return;

    uint kv_h = h / (H / KVH);
    uint q_stride = H * 64u;
    uint kv_stride = KVH * 64u;
    uint q_base = qb * 32u;

    uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint fn = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;
    uint gr = q_base + simd * 8u + fm;
    bool row_ok = (gr < S);

    simdgroup_float8x8 Q_frag[8];
    simdgroup_float8x8 O_frag[8];
    if (row_ok) {
        const device float *qp = q + ulong(gr) * ulong(q_stride) + ulong(h) * 64ul + ulong(fn);
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            float2 qv = *reinterpret_cast<const device float2 *>(qp + db * 8u);
            Q_frag[db].thread_elements()[0] = qv.x;
            Q_frag[db].thread_elements()[1] = qv.y;
        }
    } else {
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            Q_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma unroll
    for (uint db = 0u; db < 8u; db++) {
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // 32x68 floats = 8704 B each (17408 B total, 16-byte aligned rows).
    alignas(16) threadgroup float Ks[32][68];
    alignas(16) threadgroup float Vs[32][68];

    const device float *k_h_ptr = k + ulong(kv_h) * 64ul;
    const device float *v_h_ptr = v + ulong(kv_h) * 64ul;

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float scale_log2e = as_type<float>(p.u[4]) * 1.44269504088896340736f;

    for (uint k_base = 0u; k_base < S; k_base += 32u) {
        // 32 * 64 / 4 = 512 float4 loads across 128 threads (4 iterations/thread).
        #pragma unroll
        for (uint step = 0u; step < 4u; step++) {
            uint idx = lid + step * 128u;
            uint lr = idx >> 4u;         // 0..31
            uint col = (idx & 15u) << 2u; // 0, 4, ..., 60
            uint gk = k_base + lr;
            if (gk < S) {
                ulong off = ulong(gk) * ulong(kv_stride) + ulong(col);
                *reinterpret_cast<threadgroup float4 *>(&Ks[lr][col]) =
                    *reinterpret_cast<const device float4 *>(k_h_ptr + off);
                *reinterpret_cast<threadgroup float4 *>(&Vs[lr][col]) =
                    *reinterpret_cast<const device float4 *>(v_h_ptr + off);
            } else {
                *reinterpret_cast<threadgroup float4 *>(&Ks[lr][col]) = float4(0.0f);
                *reinterpret_cast<threadgroup float4 *>(&Vs[lr][col]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            S_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint db = 0u; db < 8u; db++) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, &Ks[kb * 8u][db * 8u], 68, ulong2(0), true);
                simdgroup_multiply_accumulate(S_frag[kb], Q_frag[db], k_frag, S_frag[kb]);
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float s = (row_ok && k_idx < S) ? (S_frag[kb].thread_elements()[e] * scale_log2e) : -INFINITY;
                S_frag[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
        float new_max = max(row_max, tile_max);
        float factor = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);

        float tile_sum = 0.0f;
        simdgroup_float8x8 P_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float s = S_frag[kb].thread_elements()[e];
                float pv = (row_ok && k_idx < S && isfinite(s)) ? metal::exp2(s - new_max) : 0.0f;
                P_frag[kb].thread_elements()[e] = pv;
                tile_sum += pv;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            O_frag[db].thread_elements()[0] *= factor;
            O_frag[db].thread_elements()[1] *= factor;
            #pragma unroll
            for (uint kb = 0u; kb < 4u; kb++) {
                simdgroup_float8x8 v_frag;
                simdgroup_load(v_frag, &Vs[kb * 8u][db * 8u], 68);
                simdgroup_multiply_accumulate(O_frag[db], P_frag[kb], v_frag, O_frag[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
        device float *op = out + ulong(gr) * ulong(q_stride) + ulong(h) * 64ul + ulong(fn);
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            *reinterpret_cast<device float2 *>(op + db * 8u) = float2(
                O_frag[db].thread_elements()[0] * inv_sum,
                O_frag[db].thread_elements()[1] * inv_sum);
        }
    }
}

// ---- 9b. General bidirectional GQA attention fallback (hd <= 128) -------------
// p.u: [0]=S, [1]=H, [2]=KVH, [3]=hd, [4]=scale_bits
// Grid: (ceilDiv(S*H, 4), 1, 1), threadgroup: (128, 1, 1).
kernel void lfmv_attn_bidir_ref(const device float *q [[buffer(0)]],
                                const device float *k [[buffer(1)]],
                                const device float *v [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                constant LfmVisParams &p [[buffer(11)]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0];
    uint H = p.u[1];
    uint KVH = p.u[2];
    uint hd = p.u[3];
    uint task = tgid * 4u + simd;
    if (S == 0u || H == 0u || KVH == 0u || (H % KVH) != 0u || hd == 0u || hd > 128u ||
        ulong(task) >= ulong(S) * ulong(H)) return;
    uint r = task / H;
    uint h = task % H;
    uint kv_h = h / (H / KVH);
    ulong q_stride = ulong(H) * ulong(hd);
    ulong kv_stride = ulong(KVH) * ulong(hd);
    float scale = as_type<float>(p.u[4]);

    const device float *qr = q + ulong(r) * q_stride + ulong(h) * ulong(hd);
    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint iters = (hd + 31u) / 32u;
    for (uint u = 0u; u < iters && u < 4u; u++) {
        uint d = lane + u * 32u;
        if (d < hd) q_reg[u] = qr[d];
    }

    float m = -INFINITY;
    float l_sum = 0.0f;
    for (uint j = 0u; j < S; j++) {
        const device float *kj = k + ulong(j) * kv_stride + ulong(kv_h) * ulong(hd);
        float dp = 0.0f;
        for (uint u = 0u; u < iters && u < 4u; u++) {
            uint d = lane + u * 32u;
            if (d < hd) dp += q_reg[u] * kj[d];
        }
        dp = simd_sum(dp) * scale;
        if (!isfinite(dp)) continue;

        float m_new = max(m, dp);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - m_new);
        float wt = metal::precise::exp(dp - m_new);
        l_sum = l_sum * alpha + wt;
        m = m_new;

        const device float *vj = v + ulong(j) * kv_stride + ulong(kv_h) * ulong(hd);
        for (uint u = 0u; u < iters && u < 4u; u++) {
            uint d = lane + u * 32u;
            if (d < hd) o_reg[u] = o_reg[u] * alpha + wt * vj[d];
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *orow = out + ulong(r) * q_stride + ulong(h) * ulong(hd);
    for (uint u = 0u; u < iters && u < 4u; u++) {
        uint d = lane + u * 32u;
        if (d < hd) orow[d] = o_reg[u] * inv_l;
    }
}

// ---- 10. SwiGLU multiply in-place: gate[i] = silu(gate[i]) * up[i] ----------
// p.u: [0]=count
kernel void lfmv_swiglu_mul(device float *gate [[buffer(0)]],
                            const device float *up [[buffer(1)]],
                            constant LfmVisParams &p [[buffer(11)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= p.u[0]) return;
    gate[gid] = lfmv_silu(gate[gid]) * up[gid];
}

// ---- 11. Residual add in-place: dst[i] += src[i] ----------------------------
// p.u: [0]=count
kernel void lfmv_add_inplace(device float *dst [[buffer(0)]],
                             const device float *src [[buffer(1)]],
                             constant LfmVisParams &p [[buffer(11)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.u[0]) return;
    dst[gid] += src[gid];
}

// ---- 12. Projector LayerNorm + contiguous 2x2 merge ([S, D] -> [S/4, 4*D]) --
// Input rows are already in merge-block order [gh/m, gw/m, m, m, D], so affine
// LayerNorm per row writes contiguous [n_tok, m*m*D].
// p.u: [0]=S, [1]=D, [2]=eps_bits
// Grid: (S, 1, 1), threadgroup: (256, 1, 1).
kernel void lfmv_layernorm_merge2x2(const device float *x [[buffer(0)]],
                                    const device uchar *w [[buffer(1)]],
                                    const device uchar *b [[buffer(2)]],
                                    device float *y [[buffer(3)]],
                                    constant LfmVisParams &p [[buffer(11)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_index_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.u[0];
    uint D = p.u[1];
    if (tgid >= S || D == 0u) return;
    float eps = as_type<float>(p.u[2]);
    const device float *xr = x + ulong(tgid) * ulong(D);
    device float *yr = y + ulong(tgid) * ulong(D);

    threadgroup float partial[8];
    threadgroup float mean_s;
    threadgroup float inv_s;

    if (D == 1024u && ((ulong(xr) & 15ul) == 0ul) && ((ulong(yr) & 15ul) == 0ul)) {
        uint c = lid * 4u;
        float4 xv = *reinterpret_cast<const device float4 *>(xr + c);
        float s = simd_sum(xv.x + xv.y + xv.z + xv.w);
        if (lane == 0u) partial[simd] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = (lane < 8u) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) mean_s = v * (1.0f / 1024.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 dv = xv - float4(mean_s);
        float vs = simd_sum(dot(dv, dv));
        if (lane == 0u) partial[simd] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = (lane < 8u) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) inv_s = metal::precise::rsqrt(v * (1.0f / 1024.0f) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 gv = lfmv_ld_bf16x4(w, ulong(c));
        float4 bv = lfmv_ld_bf16x4(b, ulong(c));
        *reinterpret_cast<device float4 *>(yr + c) = dv * inv_s * gv + bv;
        return;
    }

    float sum = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        sum += xr[c];
    }
    sum = simd_sum(sum);
    if (lane == 0u) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) mean_s = v / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = mean_s;

    float vs = 0.0f;
    for (uint c = lid; c < D; c += 256u) {
        float d = xr[c] - mean;
        vs += d * d;
    }
    vs = simd_sum(vs);
    if (lane == 0u) partial[simd] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;

    for (uint c = lid; c < D; c += 256u) {
        yr[c] = (xr[c] - mean) * inv * lfmv_ld_bf16(w, ulong(c)) + lfmv_ld_bf16(b, ulong(c));
    }
}

// ---- 13. Exact GELU in-place ------------------------------------------------
// p.u: [0]=count
kernel void lfmv_gelu_inplace(device float *x [[buffer(0)]],
                              constant LfmVisParams &p [[buffer(11)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.u[0]) return;
    x[gid] = lfmv_gelu(x[gid]);
}
