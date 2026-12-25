// Native Metal kernels for LFM3-VL / d1-2B Vision (`lfm3_vl_vision`):
// - Merge-block bicubic resize (a=-0.5) + T=2 frame-duplicated CTHW patchify
// - 14-layer hybrid conv/full_attention pre-norm ViT (RMSNorm, SwiGLU)
// - Fused gated 3x3 zero-padded depthwise spatial conv with merge<->raster reorder
// - Per-head Q/K RMSNorm + 2D axial RoPE + head-major transpose
// - Bidirectional GQA FlashAttention (D=64) + general reference kernel
// - LayerNorm + 2x2 spatial-merge exact-GELU MLP projector
//
// Uses shared MK parameter block and mk_load / mk_bf16 helpers from kernels.metal.
// Pure MSL 3.2 (no Metal 4 tensor, cooperative, or bf16 extensions).

inline float l3v_erf_approx(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = metal::abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * metal::precise::exp(-ax * ax));
}

inline float l3v_gelu(float x) {
    return 0.5f * x * (1.0f + l3v_erf_approx(x * 0.70710678118654752440f));
}

inline float l3v_silu(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    float sig = (x < 0.0f) ? y : (1.0f - y);
    return x * sig;
}

inline void l3v_merge_to_grid(uint r, uint merge, uint blocks_w, thread uint &py, thread uint &px) {
    uint m2 = merge * merge;
    uint sx = r % merge;
    uint sy = (r / merge) % merge;
    uint bx = (r / m2) % blocks_w;
    uint by = r / (m2 * blocks_w);
    py = by * merge + sy;
    px = bx * merge + sx;
}

inline uint l3v_grid_to_merge(uint py, uint px, uint merge, uint blocks_w) {
    uint by = py / merge;
    uint sy = py % merge;
    uint bx = px / merge;
    uint sx = px % merge;
    return ((by * blocks_w + bx) * merge + sy) * merge + sx;
}

// ---- Pack F32/F16/BF16 weight matrix into 16-byte-aligned F16 ----------------
// p.w = src byte offset, p.y = dst half offset, p.rows = element count, p.dtype = src dtype.
kernel void mk_lfm3vis_to_f16(device const uchar *src [[buffer(0)]],
                              device half *dst [[buffer(1)]],
                              constant MK &p [[buffer(8)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    dst[ulong(p.y) + ulong(gid)] = half(mk_load(src, p.w, p.dtype, gid));
}

// ---- RMSNorm (no +1) supporting half/float input & half/float output ---------
// (p.flags & 64u) != 0 -> x_raw is half (p.x, p.xs in half elements), else float.
// p.kind == 1u -> y_raw is half (p.y, p.ys in half elements), else float.
// Grid: p.rows * 256 threads, threadgroup = 256 (8 simdgroups).
kernel void mk_lfm3vis_rmsnorm(device const uchar *x_raw [[buffer(0)]],
                               device const uchar *w_buf [[buffer(1)]],
                               device uchar *y_raw [[buffer(2)]],
                               constant MK &p [[buffer(8)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows || p.n == 0u) return;
    uint N = p.n;
    bool in_half = (p.flags & 64u) != 0u;
    bool out_half = (p.kind == 1u);
    bool has_w = (p.flags & MK_HAS_WEIGHT) != 0u;
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    device const half *x_h = (device const half *)x_raw + p.x + ulong(tgid) * p.xs;
    device const float *x_f = (device const float *)x_raw + p.x + ulong(tgid) * p.xs;
    device half *y_h = (device half *)y_raw + p.y + ulong(tgid) * p.ys;
    device float *y_f = (device float *)y_raw + p.y + ulong(tgid) * p.ys;

    threadgroup float partial[8];
    threadgroup float inv_s;

    if (N == 1024u && (p.x % 4u == 0u) && (p.xs % 4u == 0u) && (p.y % 4u == 0u) && (p.ys % 4u == 0u)) {
        uint c = lid * 4u;
        float4 xv = in_half ? float4(*(device const half4 *)(x_h + c)) : *(device const float4 *)(x_f + c);
        float s = simd_sum(dot(xv, xv));
        if (lane == 0u) partial[simd] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = (lane < 8u) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) inv_s = metal::precise::rsqrt(v * (1.0f / 1024.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 out = xv * inv_s;
        if (has_w) {
            float4 gv = float4(mk_load(w_buf, p.w, p.dtype, c + 0u),
                               mk_load(w_buf, p.w, p.dtype, c + 1u),
                               mk_load(w_buf, p.w, p.dtype, c + 2u),
                               mk_load(w_buf, p.w, p.dtype, c + 3u));
            out *= gv;
        }
        if (round_out) {
            out = float4(mk_bf16(out.x), mk_bf16(out.y), mk_bf16(out.z), mk_bf16(out.w));
        }
        if (out_half) {
            *(device half4 *)(y_h + c) = half4(out);
        } else {
            *(device float4 *)(y_f + c) = out;
        }
        return;
    }

    float ss = 0.0f;
    for (uint c = lid; c < N; c += 256u) {
        float v = in_half ? float(x_h[c]) : x_f[c];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;
    for (uint c = lid; c < N; c += 256u) {
        float v = (in_half ? float(x_h[c]) : x_f[c]) * inv;
        if (has_w) v *= mk_load(w_buf, p.w, p.dtype, c);
        if (round_out) v = mk_bf16(v);
        if (out_half) y_h[c] = half(v);
        else y_f[c] = v;
    }
}

// ---- LayerNorm (mean-centered + affine) for projector input ------------------
// (p.flags & 64u) != 0 -> x_raw is half, else float.
// p.kind == 1u -> y_raw is half, else float.
// Grid: p.rows * 256 threads, threadgroup = 256 (8 simdgroups).
kernel void mk_lfm3vis_layernorm(device const uchar *x_raw [[buffer(0)]],
                                 device const uchar *w_buf [[buffer(1)]],
                                 device const uchar *b_buf [[buffer(2)]],
                                 device uchar *y_raw [[buffer(3)]],
                                 constant MK &p [[buffer(8)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows || p.n == 0u) return;
    uint N = p.n;
    bool in_half = (p.flags & 64u) != 0u;
    bool out_half = (p.kind == 1u);
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    device const half *x_h = (device const half *)x_raw + p.x + ulong(tgid) * p.xs;
    device const float *x_f = (device const float *)x_raw + p.x + ulong(tgid) * p.xs;
    device half *y_h = (device half *)y_raw + p.y + ulong(tgid) * p.ys;
    device float *y_f = (device float *)y_raw + p.y + ulong(tgid) * p.ys;

    threadgroup float partial[8];
    threadgroup float mean_s;
    threadgroup float inv_s;

    if (N == 1024u && (p.x % 4u == 0u) && (p.xs % 4u == 0u) && (p.y % 4u == 0u) && (p.ys % 4u == 0u)) {
        uint c = lid * 4u;
        float4 xv = in_half ? float4(*(device const half4 *)(x_h + c)) : *(device const float4 *)(x_f + c);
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
            if (lane == 0u) inv_s = metal::precise::rsqrt(v * (1.0f / 1024.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 gv = float4(mk_load(w_buf, p.w, p.dtype, c + 0u),
                           mk_load(w_buf, p.w, p.dtype, c + 1u),
                           mk_load(w_buf, p.w, p.dtype, c + 2u),
                           mk_load(w_buf, p.w, p.dtype, c + 3u));
        float4 bv = float4(mk_load(b_buf, p.b, p.bdtype, c + 0u),
                           mk_load(b_buf, p.b, p.bdtype, c + 1u),
                           mk_load(b_buf, p.b, p.bdtype, c + 2u),
                           mk_load(b_buf, p.b, p.bdtype, c + 3u));
        float4 out = dv * inv_s * gv + bv;
        if (round_out) {
            out = float4(mk_bf16(out.x), mk_bf16(out.y), mk_bf16(out.z), mk_bf16(out.w));
        }
        if (out_half) {
            *(device half4 *)(y_h + c) = half4(out);
        } else {
            *(device float4 *)(y_f + c) = out;
        }
        return;
    }

    float sum = 0.0f;
    for (uint c = lid; c < N; c += 256u) {
        sum += in_half ? float(x_h[c]) : x_f[c];
    }
    sum = simd_sum(sum);
    if (lane == 0u) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) mean_s = v / float(N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = mean_s;

    float vs = 0.0f;
    for (uint c = lid; c < N; c += 256u) {
        float d = (in_half ? float(x_h[c]) : x_f[c]) - mean;
        vs += d * d;
    }
    vs = simd_sum(vs);
    if (lane == 0u) partial[simd] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = (lane < 8u) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;

    for (uint c = lid; c < N; c += 256u) {
        float d = (in_half ? float(x_h[c]) : x_f[c]) - mean;
        float out = d * inv * mk_load(w_buf, p.w, p.dtype, c) + mk_load(b_buf, p.b, p.bdtype, c);
        if (round_out) out = mk_bf16(out);
        if (out_half) y_h[c] = half(out);
        else y_f[c] = out;
    }
}

// ---- Coalesced 64x128 FP16-input FP32-accum simdgroup_matrix linear ----------
// w_buf is 16-byte-aligned half [M, N] at half element offset p.w.
// (p.flags & 64u) != 0 -> x_raw is float (otherwise half at half offset p.x).
// p.kind == 0 -> writes half into y_raw at half offset p.y.
// p.kind == 1 -> writes float into y_raw at float offset p.y.
// p.flags & MK_HAS_WEIGHT -> add bias b_buf[p.b, p.bdtype].
// p.act_a == 4 -> exact GELU; p.act_a == 7 -> residual add (when out_f32).
// Grid: ceil(M/128) * ceil(rows/64) * 256 threads, threadgroup = 256.
kernel void mk_lfm3vis_linear_f16_64x128(device const uchar *x_raw [[buffer(0)]],
                                         device const half *w_buf [[buffer(1)]],
                                         device const uchar *b_buf [[buffer(2)]],
                                         device uchar *y_raw [[buffer(3)]],
                                         constant MK &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint lid [[thread_position_in_threadgroup]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[64][40];
    alignas(16) threadgroup half Bs[128][40];

    uint M = p.m;
    uint N = p.n;
    uint R = p.rows;
    if (M == 0u || R == 0u || N == 0u) return;
    uint tiles_m = (M + 127u) / 128u;
    uint tiles_r = (R + 63u) / 64u;
    uint group_r = 8u;
    uint tiles_per_band = group_r * tiles_m;
    uint band = tgid / tiles_per_band;
    uint first_tr = band * group_r;
    if (first_tr >= tiles_r) return;
    uint band_r = min(group_r, tiles_r - first_tr);
    uint rem = tgid % tiles_per_band;
    uint tm = rem / band_r;
    uint tr = first_tr + (rem % band_r);
    uint row_base = tr * 64u;
    uint col_base = tm * 128u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 2) * 32u;
    uint sg_c = (simd & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool x_is_f32 = (p.flags & 64u) != 0u;
    bool full_k_n8 = (N % 8u == 0u) && (p.xs % 8u == 0u) && (p.x % 8u == 0u) && (p.w % 8u == 0u);
    uint ar = lid >> 2;         // 0..63
    uint ak = (lid & 3u) << 3;  // 0, 8, 16, 24
    uint gr = row_base + ar;
    bool r_ok = (gr < R);

    device const half *x_row_h = (device const half *)x_raw + p.x + ulong(gr) * p.xs;
    device const float *x_row_f = (device const float *)x_raw + p.x + ulong(gr) * p.xs;
    bool m_ok[2] = { (col_base + ar) < M, (col_base + 64u + ar) < M };
    device const half *w_rows[2] = {
        w_buf + p.w + ulong(col_base + ar) * N,
        w_buf + p.w + ulong(col_base + 64u + ar) * N
    };

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint gk = k0 + ak;
        if (full_k_n8) {
            if (r_ok && gk + 7u < N) {
                if (!x_is_f32) {
                    *(threadgroup uint4 *)(&As[ar][ak]) = *(device const uint4 *)(x_row_h + gk);
                } else {
                    device const float *xp = x_row_f + gk;
                    float4 f0 = *(device const float4 *)(xp);
                    float4 f1 = *(device const float4 *)(xp + 4u);
                    *(threadgroup half4 *)(&As[ar][ak + 0u]) = half4(f0);
                    *(threadgroup half4 *)(&As[ar][ak + 4u]) = half4(f1);
                }
            } else {
                *(threadgroup uint4 *)(&As[ar][ak]) = uint4(0u);
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                if (m_ok[s] && gk + 7u < N) {
                    *(threadgroup uint4 *)(&Bs[br][ak]) = *(device const uint4 *)(w_rows[s] + gk);
                } else {
                    *(threadgroup uint4 *)(&Bs[br][ak]) = uint4(0u);
                }
            }
        } else {
            for (uint t = 0u; t < 8u; t++) {
                As[ar][ak + t] = (r_ok && gk + t < N)
                    ? (x_is_f32 ? half(x_row_f[gk + t]) : x_row_h[gk + t])
                    : half(0.0h);
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                for (uint t = 0u; t < 8u; t++) {
                    Bs[br][ak + t] = (m_ok[s] && gk + t < N) ? w_rows[s][gk + t] : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], &As[sg_r + i * 8u][kk], 40);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], &Bs[sg_c + j * 8u][kk], 40, ulong2(0), true);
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

    uint qid = lane >> 2;
    uint sm = (qid & 4u) + ((lane >> 1) & 3u);
    uint sn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    bool has_bias = (p.flags & MK_HAS_WEIGHT) != 0u;
    bool apply_gelu = (p.act_a == 4u);
    bool apply_res_add = (p.act_a == 7u);
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    bool out_f32 = (p.kind == 1u);
    bool y_half2_ok = ((p.y % 2u) == 0u) && ((p.ys % 2u) == 0u);

    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        uint gc0 = col_base + sg_c + j * 8u + sn;
        uint gc1 = gc0 + 1u;
        float b0 = (has_bias && gc0 < M) ? mk_load(b_buf, p.b, p.bdtype, gc0) : 0.0f;
        float b1 = (has_bias && gc1 < M) ? mk_load(b_buf, p.b, p.bdtype, gc1) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            uint row_r = row_base + sg_r + i * 8u + sm;
            if (row_r >= R) continue;
            float v0 = acc[i][j].thread_elements()[0] + b0;
            float v1 = acc[i][j].thread_elements()[1] + b1;
            if (apply_gelu) {
                v0 = l3v_gelu(v0);
                v1 = l3v_gelu(v1);
            }
            ulong base_y = p.y + ulong(row_r) * p.ys;
            if (!out_f32) {
                device half *y_h = (device half *)y_raw;
                if (y_half2_ok && gc1 < M) {
                    *(device half2 *)(y_h + base_y + gc0) = half2(half(v0), half(v1));
                } else {
                    if (gc0 < M) y_h[base_y + gc0] = half(v0);
                    if (gc1 < M) y_h[base_y + gc1] = half(v1);
                }
            } else {
                device float *y_f = (device float *)y_raw;
                if (gc0 < M) {
                    if (apply_res_add) v0 = y_f[base_y + gc0] + v0;
                    if (round_out) v0 = mk_bf16(v0);
                    y_f[base_y + gc0] = v0;
                }
                if (gc1 < M) {
                    if (apply_res_add) v1 = y_f[base_y + gc1] + v1;
                    if (round_out) v1 = mk_bf16(v1);
                    y_f[base_y + gc1] = v1;
                }
            }
        }
    }
}

// ---- Fused gated 3x3 zero-padded depthwise spatial conv ----------------------
// Input: BCx [S, 3*D] half in merge-block order (B = 0..D, C = D..2D, x = 2D..3D).
// Weights: spatial_conv.weight [D, 3, 3, 1] or [D, 1, 3, 3] (identical flat [D, 9]).
// Output: out [S, D] half in merge-block order: C * conv3x3(reorder(B * x)).
// p.x = bcx half offset, p.y = out half offset, p.w = weight byte offset, p.dtype = w dtype,
// p.rows = S, p.n = D, p.heads = gh, p.kv_heads = gw, p.dim = spatial_merge_size.
// Grid: S * D threads.
kernel void mk_lfm3vis_gated_dwconv3x3(device const half *bcx [[buffer(0)]],
                                       device const uchar *w_buf [[buffer(1)]],
                                       device half *out [[buffer(2)]],
                                       constant MK &p [[buffer(8)]],
                                       uint gid [[thread_position_in_grid]]) {
    uint D = p.n;
    uint S = p.rows;
    uint r = gid / D;
    uint c = gid % D;
    if (r >= S) return;

    uint gh = p.heads;
    uint gw = p.kv_heads;
    uint merge = p.dim;
    uint blocks_w = gw / merge;
    uint py, px;
    l3v_merge_to_grid(r, merge, blocks_w, py, px);

    ulong w_base = ulong(c) * 9ul;
    ulong row_stride = 3ul * D;
    float acc = 0.0f;
    #pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        int ny = int(py) + kh - 1;
        if (ny < 0 || ny >= int(gh)) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            int nx = int(px) + kw - 1;
            if (nx < 0 || nx >= int(gw)) continue;
            uint nr = l3v_grid_to_merge(uint(ny), uint(nx), merge, blocks_w);
            device const half *np = bcx + p.x + ulong(nr) * row_stride;
            float bx = float(np[c]) * float(np[2ul * D + c]);
            float wt = mk_load(w_buf, p.w, p.dtype, w_base + ulong(kh * 3 + kw));
            acc += bx * wt;
        }
    }
    float cv = float(bcx[p.x + ulong(r) * row_stride + D + c]);
    out[p.y + ulong(r) * D + c] = half(cv * acc);
}

// ---- Per-head RMSNorm + 2D axial RoPE + transpose [S, H, hd] -> [H, S, hd] ---
// rope_tbl layout: [gh + gw, hd/4, 2] floats (0..gh-1 = py, gh..gh+gw-1 = px).
// p.x = src half offset, p.xs = src row stride (H * hd), p.y = dst half offset,
// p.w = norm weight byte offset, p.dtype = norm weight dtype,
// p.rows = S, p.heads = H, p.dim = hd, p.window = gh, p.capacity = gw, p.taps = merge, p.eps = eps.
// Grid: S * H * 32 threads, threadgroup = 128 (or any multiple of 32).
kernel void mk_lfm3vis_rmsnorm_rope_hm(device const half *src [[buffer(0)]],
                                       device const uchar *w_buf [[buffer(1)]],
                                       device const float *rope_tbl [[buffer(2)]],
                                       device half *dst [[buffer(3)]],
                                       constant MK &p [[buffer(8)]],
                                       uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint task = gid >> 5;
    uint S = p.rows;
    uint H = p.heads;
    if (ulong(task) >= ulong(S) * ulong(H)) return;
    uint r = task / H;
    uint h = task % H;
    uint hd = p.dim;
    uint half_hd = hd >> 1;
    uint axis_pairs = hd >> 2;

    uint gh = p.window;
    uint gw = p.capacity;
    uint merge = p.taps;
    uint blocks_w = gw / merge;
    uint py, px;
    l3v_merge_to_grid(r, merge, blocks_w, py, px);

    device const half *in_ptr = src + p.x + ulong(r) * p.xs + ulong(h) * hd;
    device half *out_ptr = dst + p.y + ulong(h) * (ulong(S) * hd) + ulong(r) * hd;

    if (hd == 64u) {
        uint d = lane;
        uint d2 = lane + 32u;
        float x0 = float(in_ptr[d]);
        float x1 = float(in_ptr[d2]);
        float ss = simd_sum(x0 * x0 + x1 * x1);
        float inv = metal::precise::rsqrt(ss * (1.0f / 64.0f) + p.eps);
        float n0 = x0 * inv * mk_load(w_buf, p.w, p.dtype, d);
        float n1 = x1 * inv * mk_load(w_buf, p.w, p.dtype, d2);

        bool is_w = (d >= 16u);
        uint k_idx = is_w ? (d - 16u) : d;
        uint tbl_row = is_w ? (gh + px) : py;
        uint tbl_off = (tbl_row * 16u + k_idx) * 2u;
        float cs = rope_tbl[tbl_off];
        float sn = rope_tbl[tbl_off + 1u];

        out_ptr[d]  = half(n0 * cs - n1 * sn);
        out_ptr[d2] = half(n1 * cs + n0 * sn);
        return;
    }

    float ss = 0.0f;
    for (uint d = lane; d < hd; d += 32u) {
        float v = float(in_ptr[d]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = metal::precise::rsqrt(ss / float(hd) + p.eps);
    for (uint d = lane; d < half_hd; d += 32u) {
        uint d2 = d + half_hd;
        float n0 = float(in_ptr[d]) * inv * mk_load(w_buf, p.w, p.dtype, d);
        float n1 = float(in_ptr[d2]) * inv * mk_load(w_buf, p.w, p.dtype, d2);
        bool is_w = (d >= axis_pairs);
        uint k_idx = is_w ? (d - axis_pairs) : d;
        uint tbl_row = is_w ? (gh + px) : py;
        uint tbl_off = (tbl_row * axis_pairs + k_idx) * 2u;
        float cs = rope_tbl[tbl_off];
        float sn = rope_tbl[tbl_off + 1u];
        out_ptr[d]  = half(n0 * cs - n1 * sn);
        out_ptr[d2] = half(n1 * cs + n0 * sn);
    }
}

// ---- Transpose [S, H, hd] -> [H, S, hd] (half) -------------------------------
// Grid: S * H * hd threads.
kernel void mk_lfm3vis_transpose_hm_h(device const half *src [[buffer(0)]],
                                      device half *dst [[buffer(1)]],
                                      constant MK &p [[buffer(8)]],
                                      uint gid [[thread_position_in_grid]]) {
    uint S = p.rows;
    uint H = p.heads;
    uint hd = p.dim;
    ulong total = ulong(S) * ulong(H) * ulong(hd);
    if (ulong(gid) >= total) return;
    uint d = gid % hd;
    uint tmp = gid / hd;
    uint h = tmp % H;
    uint r = tmp / H;
    dst[p.y + ulong(h) * (ulong(S) * hd) + ulong(r) * hd + d] =
        src[p.x + ulong(r) * p.xs + ulong(h) * hd + d];
}

// ---- Scalar reference bidirectional GQA attention (half I/O, FP32 accum) -----
// Q [H, S, hd], K/V [KVH, S, hd] -> out [S, H * hd].
// Grid: S * H * 32 threads.
kernel void mk_lfm3vis_attention_gqa_ref_h(device const half *q_hm [[buffer(0)]],
                                           device const half *k_hm [[buffer(1)]],
                                           device const half *v_hm [[buffer(2)]],
                                           device half *out_buf [[buffer(3)]],
                                           constant MK &p [[buffer(8)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    uint task = gid >> 5;
    uint S = p.rows;
    uint H = p.heads;
    uint KVH = p.kv_heads;
    uint hd = p.dim;
    if (S == 0u || H == 0u || KVH == 0u || (H % KVH) != 0u || hd == 0u || hd > 128u ||
        ulong(task) >= ulong(S) * ulong(H)) return;
    uint r = task / H;
    uint h = task % H;
    uint kv_h = h / (H / KVH);
    ulong h_stride = ulong(S) * hd;

    device const half *qr = q_hm + p.x + ulong(h) * h_stride + ulong(r) * hd;
    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint iters = (hd + 31u) / 32u;
    for (uint u = 0u; u < iters && u < 4u; u++) {
        uint d = lane + u * 32u;
        if (d < hd) q_reg[u] = float(qr[d]);
    }

    float m = -INFINITY;
    float l_sum = 0.0f;
    for (uint j = 0u; j < S; j++) {
        device const half *kj = k_hm + p.y + ulong(kv_h) * h_stride + ulong(j) * hd;
        float dot = 0.0f;
        for (uint u = 0u; u < iters && u < 4u; u++) {
            uint d = lane + u * 32u;
            if (d < hd) dot += q_reg[u] * float(kj[d]);
        }
        dot = simd_sum(dot) * p.scale;
        if (!isfinite(dot)) continue;

        float m_new = max(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - m_new);
        float w = metal::precise::exp(dot - m_new);
        l_sum = l_sum * alpha + w;
        m = m_new;

        device const half *vj = v_hm + p.z + ulong(kv_h) * h_stride + ulong(j) * hd;
        for (uint u = 0u; u < iters && u < 4u; u++) {
            uint d = lane + u * 32u;
            if (d < hd) o_reg[u] = o_reg[u] * alpha + w * float(vj[d]);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half *orow = out_buf + p.pos + ulong(r) * p.window + ulong(h) * hd;
    for (uint u = 0u; u < iters && u < 4u; u++) {
        uint d = lane + u * 32u;
        if (d < hd) orow[d] = half(o_reg[u] * inv_l);
    }
}

// ---- Register-softmax BQ=32 BK=32 FP16/FP32 GQA FlashAttention (D = 64) -------
// Head-major half inputs Q [H, S, 64], K/V [KVH, S, 64]; half output [S, H * 64].
// 128 threads = 4 simdgroups (8 Q rows/sg, Q cached in registers, FP32 score & O accum).
// Grid: ceil(S/32) * H * 128 threads, threadgroup = 128.
kernel void mk_lfm3vis_attention_gqa_flash64_h(device const half *q_hm [[buffer(0)]],
                                               device const half *k_hm [[buffer(1)]],
                                               device const half *v_hm [[buffer(2)]],
                                               device half *att_out [[buffer(3)]],
                                               constant MK &p [[buffer(8)]],
                                               uint tgid [[threadgroup_position_in_grid]],
                                               uint lid [[thread_position_in_threadgroup]],
                                               uint simd [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.rows;
    if (S == 0u || p.dim != 64u || p.heads == 0u || p.kv_heads == 0u || (p.heads % p.kv_heads) != 0u) return;
    if ((p.y & 7u) != 0u || (p.z & 7u) != 0u || (p.x & 1u) != 0u || (p.pos & 1u) != 0u || (p.window & 1u) != 0u) return;
    uint q_blocks = (S + 31u) / 32u;
    uint qb = tgid % q_blocks;
    uint h = tgid / q_blocks;
    if (h >= p.heads) return;

    uint kv_h = h / (p.heads / p.kv_heads);
    uint q_base = qb * 32u;
    ulong q_h_off = ulong(h) * (ulong(S) * 64u);
    ulong kv_h_off = ulong(kv_h) * (ulong(S) * 64u);
    device const half *k_base_ptr = k_hm + p.y + kv_h_off;
    device const half *v_base_ptr = v_hm + p.z + kv_h_off;

    uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    uint fn = ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u;
    uint gr = q_base + simd * 8u + fm;
    bool row_ok = (gr < S);

    simdgroup_half8x8 Q_frag[8];
    simdgroup_float8x8 O_frag[8];
    if (row_ok) {
        device const half *qp = q_hm + p.x + q_h_off + ulong(gr) * 64u + fn;
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            half2 qv = *(device const half2 *)(qp + db * 8u);
            Q_frag[db].thread_elements()[0] = qv.x;
            Q_frag[db].thread_elements()[1] = qv.y;
        }
    } else {
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            Q_frag[db].thread_elements()[0] = half(0.0h);
            Q_frag[db].thread_elements()[1] = half(0.0h);
        }
    }
    #pragma unroll
    for (uint db = 0u; db < 8u; db++) {
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint v0 = lid;
    uint v1 = lid + 128u;
    uint lr0 = v0 >> 3;
    uint ld0 = (v0 & 7u) << 3;
    uint lr1 = v1 >> 3;
    uint ld1 = (v1 & 7u) << 3;

    // Stride 72 halfs = 144 bytes (16-byte aligned, avoids bank conflicts).
    alignas(16) threadgroup half Ks[32][72];
    alignas(16) threadgroup half Vs[32][72];

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    const float scale_log2e = p.scale * 1.44269504088896340736f;

    for (uint k_base = 0u; k_base < S; k_base += 32u) {
        uint gk0 = k_base + lr0;
        if (gk0 < S) {
            ulong off0 = ulong(gk0) * 64u + ld0;
            *(threadgroup uint4 *)(&Ks[lr0][ld0]) = *(device const uint4 *)(k_base_ptr + off0);
            *(threadgroup uint4 *)(&Vs[lr0][ld0]) = *(device const uint4 *)(v_base_ptr + off0);
        } else {
            *(threadgroup uint4 *)(&Ks[lr0][ld0]) = uint4(0u);
            *(threadgroup uint4 *)(&Vs[lr0][ld0]) = uint4(0u);
        }
        uint gk1 = k_base + lr1;
        if (gk1 < S) {
            ulong off1 = ulong(gk1) * 64u + ld1;
            *(threadgroup uint4 *)(&Ks[lr1][ld1]) = *(device const uint4 *)(k_base_ptr + off1);
            *(threadgroup uint4 *)(&Vs[lr1][ld1]) = *(device const uint4 *)(v_base_ptr + off1);
        } else {
            *(threadgroup uint4 *)(&Ks[lr1][ld1]) = uint4(0u);
            *(threadgroup uint4 *)(&Vs[lr1][ld1]) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            S_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint db = 0u; db < 8u; db++) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &Ks[kb * 8u][db * 8u], 72, ulong2(0), true);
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
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = (row_max == -INFINITY) ? 0.0f : metal::fast::exp2(row_max - new_max);

        float tile_sum = 0.0f;
        simdgroup_half8x8 P_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float pv = (row_ok && k_idx < S) ? metal::fast::exp2(S_frag[kb].thread_elements()[e] - new_max) : 0.0f;
                P_frag[kb].thread_elements()[e] = half(pv);
                tile_sum += pv;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            O_frag[db].thread_elements()[0] *= factor;
            O_frag[db].thread_elements()[1] *= factor;
            #pragma unroll
            for (uint kb = 0u; kb < 4u; kb++) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &Vs[kb * 8u][db * 8u], 72);
                simdgroup_multiply_accumulate(O_frag[db], P_frag[kb], v_frag, O_frag[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
        device half *op = att_out + p.pos + ulong(gr) * p.window + ulong(h) * 64u;
        #pragma unroll
        for (uint db = 0u; db < 8u; db++) {
            *(device half2 *)(op + db * 8u + fn) = half2(
                half(O_frag[db].thread_elements()[0] * inv_sum),
                half(O_frag[db].thread_elements()[1] * inv_sum));
        }
    }
}

// ---- Elementwise SwiGLU in-place: gate[i] = silu(gate[i]) * up[i] ------------
// p.x = gate half offset, p.y = up half offset, p.rows = element count.
kernel void mk_lfm3vis_swiglu_h(device half *buf [[buffer(0)]],
                                constant MK &p [[buffer(8)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    float g = float(buf[ulong(p.x) + ulong(gid)]);
    float u = float(buf[ulong(p.y) + ulong(gid)]);
    buf[ulong(p.x) + ulong(gid)] = half(l3v_silu(g) * u);
}

// ---- GPU Antialiased Bicubic Resize (a=-0.5) & T=2 Merge-Block Patchify ------

inline float l3v_bicubic_w(float x_in) {
    float x = metal::fabs(x_in);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Stores one normalized RGB pixel into merge-block order [gh/m, gw/m, m, m, C=3, T=2, pH, pW].
inline void l3v_store_patch_pixel(device half *dst,
                                  ulong dst_off,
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
    ulong row_idx = ((ulong(by) * llm_w + bx) * merge + sy) * merge + sx;
    ulong plane = ulong(patch) * patch;
    ulong c_stride = 2ul * plane;
    ulong spatial = ulong(py) * patch + px;
    ulong base = dst_off + row_idx * (6ul * plane) + spatial;
    const float scale = 2.0f / 255.0f;
    half r = half(rgb.x * scale - 1.0f);
    half g = half(rgb.y * scale - 1.0f);
    half b = half(rgb.z * scale - 1.0f);
    dst[base + 0ul * c_stride]         = r;
    dst[base + 0ul * c_stride + plane] = r;
    dst[base + 1ul * c_stride]         = g;
    dst[base + 1ul * c_stride + plane] = g;
    dst[base + 2ul * c_stride]         = b;
    dst[base + 2ul * c_stride + plane] = b;
}

// Exact-size RGB/RGBA u8 -> spatial-merge-block [C=3, T=2, pH, pW] half patches.
kernel void mk_lfm3vis_patchify_u8_h(device const uchar *src [[buffer(0)]],
                                     device half *dst [[buffer(1)]],
                                     constant MK &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]]) {
    uint w = p.n;
    uint h = p.m;
    if (gid >= ulong(w) * h) return;
    uint dx = gid % w;
    uint dy = gid / w;
    ulong s = (ulong(dy) * w + dx) * p.dim;
    float3 rgb = float3(float(src[s + 0ul]), float(src[s + 1ul]), float(src[s + 2ul]));
    l3v_store_patch_pixel(dst, ulong(p.y), dx, dy, p.x, p.window, p.heads, rgb);
}

// Horizontal Keys cubic (a = -0.5) from u8 RGB/RGBA [sh, sw, ch] -> float4 [sh, dw].
kernel void mk_lfm3vis_bicubic_h(device const uchar *src [[buffer(0)]],
                                 device float4 *tmp [[buffer(1)]],
                                 constant MK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint sw = p.n;
    uint sh = p.m;
    uint ch = p.dim;
    uint dw = p.xs;
    if (gid >= ulong(dw) * sh) return;
    uint dx = gid % dw;
    uint y = gid / dw;

    float scale = float(sw) / float(dw);
    float filter_scale = max(1.0f, scale);
    float support = 2.0f * filter_scale;
    float inv_fs = 1.0f / filter_scale;
    float center = (float(dx) + 0.5f) * scale - 0.5f;
    int lo = max(0, int(floor(center - support)));
    int hi = min(int(sw) - 1, int(ceil(center + support)));

    device const uchar *src_row = src + ulong(y) * sw * ch;
    float3 acc = float3(0.0f);
    float w_sum = 0.0f;
    for (int s = lo; s <= hi; s++) {
        float wt = l3v_bicubic_w((float(s) - center) * inv_fs);
        ulong off = ulong(uint(s)) * ch;
        acc += float3(float(src_row[off + 0ul]), float(src_row[off + 1ul]), float(src_row[off + 2ul])) * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    tmp[ulong(y) * dw + dx] = float4(clamp(acc * inv_w, 0.0f, 255.0f), 0.0f);
}

// Vertical Keys cubic + clamp + round + patchify directly to [C=3, T=2, pH, pW] half patches.
kernel void mk_lfm3vis_bicubic_v_patchify_h(device const float4 *tmp [[buffer(0)]],
                                            device half *dst [[buffer(1)]],
                                            constant MK &p [[buffer(8)]],
                                            uint gid [[thread_position_in_grid]]) {
    uint dw = p.n;
    uint sh = p.m;
    uint dh = p.rows;
    if (gid >= ulong(dw) * dh) return;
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
        float wt = l3v_bicubic_w((float(s) - center) * inv_fs);
        acc += tmp[ulong(uint(s)) * dw + dx].xyz * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    float3 val = metal::round(clamp(acc * inv_w, 0.0f, 255.0f));
    l3v_store_patch_pixel(dst, ulong(p.y), dx, dy, p.x, p.window, p.heads, val);
}
