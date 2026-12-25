// Hybrid CLS-v2 O(1) Constant-Memory KV-Cache Metal Kernels (MSL 3.2, Apple Silicon).
// Appended after kernels.metal in both lfm_source and source (uses mk_load / mk_code).
// Zero Metal 4 dependencies; scalar [[thread_index_in_threadgroup]] throughout.
//
// Kernels:
//   1. mk_cls_stage1_telemetry  - 2-pass exact (nll_bits, entropy_bits, p1..p4) per row
//   2. mk_cls_lora_a_i8         - Forward INT8 LoRA A: H [M, R] = scale_a * (X @ A^T)
//   3. mk_cls_lora_b_add_i8     - Forward INT8 LoRA B: Y [M, N] += scale_eff * (H @ B^T)
//   4. mk_cls_lora_a_f32        - Forward FP32 LoRA A: H [M, R] = scale * (X @ A^T)
//   5. mk_cls_lora_b_add_f32    - Forward FP32 LoRA B: Y [M, N] += scale * (H @ B^T)
//   6. mk_cls_ce_dlogits        - In-place masked CE backward: (softmax - one_hot) * inv_n
//   7. mk_cls_lmhead_dx         - Exact dX_norm [M, D] = dLogits [M, V] @ W [V, D] (f32/f16/bf16/Q4/Q8)
//   8. mk_cls_rmsnorm_bwd       - Exact RMSNorm backward with optional add_one / unweighted
//   9. mk_cls_lora_bwd_db       - LoRA backward dB [N, R] += scale * (dY^T @ U)
//  10. mk_cls_lora_bwd_du       - LoRA backward G  [M, R] = dY @ B
//  11. mk_cls_lora_bwd_da       - LoRA backward dA [R, K] += scale * (G^T @ X)
//  12. mk_cls_adamw_step        - Exact FP32 decoupled AdamW with bias correction

// Host mirror: ClsParams in src/mega/gpu.zig (exact 128 bytes).
struct MKCls {
    ulong w_off;
    ulong s_off;
    ulong b_off;
    ulong a_off;
    uint m;
    uint n;
    uint k;
    uint r;
    uint x_off;
    uint x_stride;
    uint y_off;
    uint y_stride;
    uint dtype;
    uint bits;
    uint group;
    uint sdtype;
    uint bdtype;
    uint flags;
    uint step;
    uint pad0;
    float scale;
    float eps;
    float lr;
    float beta1;
    float beta2;
    float weight_decay;
    float inv_n;
    float pad_f0;
};
static_assert(sizeof(MKCls) == 128, "MKCls must match ClsParams in src/mega/gpu.zig");

constant float MK_CLS_LOG2E = 1.4426950408889634f;

inline float4 cls_top4_insert(float4 t, float v) {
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

inline float4 cls_top4_merge(float4 a, float4 b) {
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

inline float4 cls_simd_top4_reduce(float4 t) {
    #pragma unroll
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        float4 other = float4(
            simd_shuffle_down(t.x, delta),
            simd_shuffle_down(t.y, delta),
            simd_shuffle_down(t.z, delta),
            simd_shuffle_down(t.w, delta)
        );
        t = cls_top4_merge(t, other);
    }
    return t;
}

inline float cls_powi(float base, uint exp_n) {
    float res = 1.0f;
    float b = base;
    uint e = exp_n;
    while (e > 0u) {
        if (e & 1u) res *= b;
        b *= b;
        e >>= 1u;
    }
    return res;
}

// ---- 1. Stage-1 Telemetry Kernel --------------------------------------------
// 1 threadgroup (256 threads = 8 simdgroups) per row in 0..M-1.
// Only 2 linear reads of logits[row], zero V-sort, 24 bytes output/token:
//   out_stats[row] = (nll_bits, entropy_bits, p1, p2, p3, p4)
kernel void mk_cls_stage1_telemetry(
    device const float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *out_stats [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    uint V = p.n;
    threadgroup float4 tg_top4[8];
    threadgroup float tg_se[8];
    threadgroup float tg_sve[8];
    if (row >= p.m || V == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : V;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : 6u;
    device const float *row_logits = logits + p.x_off + ulong(row) * x_stride;

    // Pass 1: exact row max + top-4 logit values via simd + threadgroup merge.
    float4 top4 = float4(-INFINITY);
    for (uint j = lid; j < V; j += 256u) {
        float v = row_logits[j];
        top4 = cls_top4_insert(top4, v);
    }
    top4 = cls_simd_top4_reduce(top4);

    if (lane == 0u) tg_top4[simd] = top4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float4 sg = (lane < 8u) ? tg_top4[lane] : float4(-INFINITY);
        #pragma unroll
        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            float4 other = float4(
                simd_shuffle_down(sg.x, delta),
                simd_shuffle_down(sg.y, delta),
                simd_shuffle_down(sg.z, delta),
                simd_shuffle_down(sg.w, delta)
            );
            sg = cls_top4_merge(sg, other);
        }
        if (lane == 0u) tg_top4[0] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 global_top4 = tg_top4[0];
    float max_val = global_top4.x;
    if (!isfinite(max_val)) {
        if (lid == 0u) {
            device float *out = out_stats + p.y_off + ulong(row) * y_stride;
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
        float inv_se = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        float log_se = (sum_exp > 0.0f) ? metal::precise::log(sum_exp) : 0.0f;
        float h_bits = (sum_exp > 0.0f) ? max(0.0f, (log_se - sum_v_exp * inv_se) * MK_CLS_LOG2E) : 0.0f;

        uint target = targets[p.pad0 + row];
        float nll_bits = 0.0f;
        if (target < V && sum_exp > 0.0f) {
            float tl = row_logits[target];
            if (isfinite(tl)) {
                nll_bits = max(0.0f, (max_val + log_se - tl) * MK_CLS_LOG2E);
            }
        }

        float p1 = (isfinite(global_top4.x) && sum_exp > 0.0f) ? (metal::precise::exp(global_top4.x - max_val) * inv_se) : 0.0f;
        float p2 = (isfinite(global_top4.y) && sum_exp > 0.0f) ? (metal::precise::exp(global_top4.y - max_val) * inv_se) : 0.0f;
        float p3 = (isfinite(global_top4.z) && sum_exp > 0.0f) ? (metal::precise::exp(global_top4.z - max_val) * inv_se) : 0.0f;
        float p4 = (isfinite(global_top4.w) && sum_exp > 0.0f) ? (metal::precise::exp(global_top4.w - max_val) * inv_se) : 0.0f;

        device float *out = out_stats + p.y_off + ulong(row) * y_stride;
        out[0] = nll_bits;
        out[1] = h_bits;
        out[2] = p1;
        out[3] = p2;
        out[4] = p3;
        out[5] = p4;
    }
}

// ---- 2. Forward INT8 Packed LoRA Hooks --------------------------------------
// mk_cls_lora_a_i8: H [M, R] = p.scale * (X [M, K] @ A [R, K]^T)
// Grid: m_tiles * R * 32 threads (m_tiles = M==1 ? 1 : ceil(M/4)), group multiple of 32.
kernel void mk_cls_lora_a_i8(
    device const float *x_buf [[buffer(0)]],
    device const char *a_buf [[buffer(1)]],
    device float *h_buf [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.k == 0u || p.r == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : p.k;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : p.r;
    uint simd_id = gid >> 5u;
    uint lane = gid & 31u;
    uint k4 = p.k >> 2u;

    if (p.m == 1u) {
        uint rr = simd_id;
        if (rr >= p.r) return;
        device const float *xp = x_buf + p.x_off;
        device const char *ap = a_buf + p.a_off + ulong(rr) * p.k;
        float acc = 0.0f;
        for (uint j4 = lane; j4 < k4; j4 += 32u) {
            uint j = j4 << 2u;
            char4 av = char4(*reinterpret_cast<device const packed_char4 *>(ap + j));
            acc = fma(xp[j + 0u], float(av.x), acc);
            acc = fma(xp[j + 1u], float(av.y), acc);
            acc = fma(xp[j + 2u], float(av.z), acc);
            acc = fma(xp[j + 3u], float(av.w), acc);
        }
        uint tail = (k4 << 2u) + lane;
        if (tail < p.k) {
            acc = fma(xp[tail], float(ap[tail]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) h_buf[p.y_off + rr] = acc * p.scale;
        return;
    }

    uint m_tiles = (p.m + 3u) >> 2u;
    uint mt = simd_id / p.r;
    uint rr = simd_id % p.r;
    if (mt >= m_tiles) return;

    uint row0 = mt << 2u;
    uint tm = min(4u, p.m - row0);
    device const char *ap = a_buf + p.a_off + ulong(rr) * p.k;
    device const float *xp0 = x_buf + p.x_off + ulong(row0 + 0u) * x_stride;
    device const float *xp1 = (tm > 1u) ? (x_buf + p.x_off + ulong(row0 + 1u) * x_stride) : xp0;
    device const float *xp2 = (tm > 2u) ? (x_buf + p.x_off + ulong(row0 + 2u) * x_stride) : xp0;
    device const float *xp3 = (tm > 3u) ? (x_buf + p.x_off + ulong(row0 + 3u) * x_stride) : xp0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint j4 = lane; j4 < k4; j4 += 32u) {
        uint j = j4 << 2u;
        char4 av = char4(*reinterpret_cast<device const packed_char4 *>(ap + j));
        float a0 = float(av.x), a1 = float(av.y), a2 = float(av.z), a3 = float(av.w);
        acc0 = fma(xp0[j + 0u], a0, fma(xp0[j + 1u], a1, fma(xp0[j + 2u], a2, fma(xp0[j + 3u], a3, acc0))));
        if (tm > 1u) acc1 = fma(xp1[j + 0u], a0, fma(xp1[j + 1u], a1, fma(xp1[j + 2u], a2, fma(xp1[j + 3u], a3, acc1))));
        if (tm > 2u) acc2 = fma(xp2[j + 0u], a0, fma(xp2[j + 1u], a1, fma(xp2[j + 2u], a2, fma(xp2[j + 3u], a3, acc2))));
        if (tm > 3u) acc3 = fma(xp3[j + 0u], a0, fma(xp3[j + 1u], a1, fma(xp3[j + 2u], a2, fma(xp3[j + 3u], a3, acc3))));
    }
    uint tail = (k4 << 2u) + lane;
    if (tail < p.k) {
        float af = float(ap[tail]);
        acc0 = fma(xp0[tail], af, acc0);
        if (tm > 1u) acc1 = fma(xp1[tail], af, acc1);
        if (tm > 2u) acc2 = fma(xp2[tail], af, acc2);
        if (tm > 3u) acc3 = fma(xp3[tail], af, acc3);
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) h_buf[p.y_off + ulong(row0 + 0u) * y_stride + rr] = acc0 * p.scale;
    if (tm > 1u) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 1u) * y_stride + rr] = acc1 * p.scale;
    }
    if (tm > 2u) {
        acc2 = simd_sum(acc2);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 2u) * y_stride + rr] = acc2 * p.scale;
    }
    if (tm > 3u) {
        acc3 = simd_sum(acc3);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 3u) * y_stride + rr] = acc3 * p.scale;
    }
}

// mk_cls_lora_b_add_i8: Y [M, N] += p.scale * (H [M, R] @ B [N, R]^T)
// Grid: m_tiles * ceil(N/256) * 256 threads (m_tiles = M==1 ? 1 : ceil(M/4)), group = 256.
kernel void mk_cls_lora_b_add_i8(
    device const float *h_buf [[buffer(0)]],
    device const char *b_buf [[buffer(1)]],
    device float *y_buf [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_h[4][64];
    if (p.m == 0u || p.n == 0u || p.r == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : p.r;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : p.n;
    uint n_tiles = (p.n + 255u) >> 8u;

    if (p.m == 1u) {
        if (tgid >= n_tiles) return;
        uint col = (tgid << 8u) + lid;
        float acc = 0.0f;
        device const char *bp = (col < p.n) ? (b_buf + p.a_off + ulong(col) * p.r) : (b_buf + p.a_off);
        for (uint r0 = 0u; r0 < p.r; r0 += 64u) {
            uint rc = min(64u, p.r - r0);
            if (lid < rc) sh_h[0][lid] = h_buf[p.x_off + r0 + lid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col < p.n) {
                for (uint rr = 0u; rr < rc; ++rr) {
                    acc = fma(sh_h[0][rr], float(bp[r0 + rr]), acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (col < p.n) {
            y_buf[p.y_off + col] += acc * p.scale;
        }
        return;
    }

    uint m_tiles = (p.m + 3u) >> 2u;
    uint mt = tgid / n_tiles;
    uint nt = tgid % n_tiles;
    if (mt >= m_tiles) return;

    uint row0 = mt << 2u;
    uint tm = min(4u, p.m - row0);
    uint col = (nt << 8u) + lid;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const char *bp = (col < p.n) ? (b_buf + p.a_off + ulong(col) * p.r) : (b_buf + p.a_off);

    for (uint r0 = 0u; r0 < p.r; r0 += 64u) {
        uint rc = min(64u, p.r - r0);
        if (lid < rc) {
            sh_h[0][lid] = h_buf[p.x_off + ulong(row0 + 0u) * x_stride + r0 + lid];
            if (tm > 1u) sh_h[1][lid] = h_buf[p.x_off + ulong(row0 + 1u) * x_stride + r0 + lid];
            if (tm > 2u) sh_h[2][lid] = h_buf[p.x_off + ulong(row0 + 2u) * x_stride + r0 + lid];
            if (tm > 3u) sh_h[3][lid] = h_buf[p.x_off + ulong(row0 + 3u) * x_stride + r0 + lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < p.n) {
            for (uint rr = 0u; rr < rc; ++rr) {
                float bv = float(bp[r0 + rr]);
                acc0 = fma(sh_h[0][rr], bv, acc0);
                if (tm > 1u) acc1 = fma(sh_h[1][rr], bv, acc1);
                if (tm > 2u) acc2 = fma(sh_h[2][rr], bv, acc2);
                if (tm > 3u) acc3 = fma(sh_h[3][rr], bv, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col < p.n) {
        y_buf[p.y_off + ulong(row0 + 0u) * y_stride + col] += acc0 * p.scale;
        if (tm > 1u) y_buf[p.y_off + ulong(row0 + 1u) * y_stride + col] += acc1 * p.scale;
        if (tm > 2u) y_buf[p.y_off + ulong(row0 + 2u) * y_stride + col] += acc2 * p.scale;
        if (tm > 3u) y_buf[p.y_off + ulong(row0 + 3u) * y_stride + col] += acc3 * p.scale;
    }
}

// ---- 3. Forward FP32 LoRA Kernels (Online-TTT forward & verification) -------
// mk_cls_lora_a_f32: H [M, R] = p.scale * (X [M, K] @ A [R, K]^T)
// A is FP32 at byte offset p.a_off in a_bytes.
kernel void mk_cls_lora_a_f32(
    device const float *x_buf [[buffer(0)]],
    device const uchar *a_bytes [[buffer(1)]],
    device float *h_buf [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.k == 0u || p.r == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : p.k;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : p.r;
    uint simd_id = gid >> 5u;
    uint lane = gid & 31u;
    uint k4 = p.k >> 2u;
    device const float *a_base = reinterpret_cast<device const float *>(a_bytes + p.a_off);

    if (p.m == 1u) {
        uint rr = simd_id;
        if (rr >= p.r) return;
        device const float *xp = x_buf + p.x_off;
        device const float *ap = a_base + ulong(rr) * p.k;
        float acc = 0.0f;
        for (uint j4 = lane; j4 < k4; j4 += 32u) {
            uint j = j4 << 2u;
            acc = fma(xp[j + 0u], ap[j + 0u], acc);
            acc = fma(xp[j + 1u], ap[j + 1u], acc);
            acc = fma(xp[j + 2u], ap[j + 2u], acc);
            acc = fma(xp[j + 3u], ap[j + 3u], acc);
        }
        uint tail = (k4 << 2u) + lane;
        if (tail < p.k) acc = fma(xp[tail], ap[tail], acc);
        acc = simd_sum(acc);
        if (lane == 0u) h_buf[p.y_off + rr] = acc * p.scale;
        return;
    }

    uint m_tiles = (p.m + 3u) >> 2u;
    uint mt = simd_id / p.r;
    uint rr = simd_id % p.r;
    if (mt >= m_tiles) return;

    uint row0 = mt << 2u;
    uint tm = min(4u, p.m - row0);
    device const float *ap = a_base + ulong(rr) * p.k;
    device const float *xp0 = x_buf + p.x_off + ulong(row0 + 0u) * x_stride;
    device const float *xp1 = (tm > 1u) ? (x_buf + p.x_off + ulong(row0 + 1u) * x_stride) : xp0;
    device const float *xp2 = (tm > 2u) ? (x_buf + p.x_off + ulong(row0 + 2u) * x_stride) : xp0;
    device const float *xp3 = (tm > 3u) ? (x_buf + p.x_off + ulong(row0 + 3u) * x_stride) : xp0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint j4 = lane; j4 < k4; j4 += 32u) {
        uint j = j4 << 2u;
        float a0 = ap[j + 0u], a1 = ap[j + 1u], a2 = ap[j + 2u], a3 = ap[j + 3u];
        acc0 = fma(xp0[j + 0u], a0, fma(xp0[j + 1u], a1, fma(xp0[j + 2u], a2, fma(xp0[j + 3u], a3, acc0))));
        if (tm > 1u) acc1 = fma(xp1[j + 0u], a0, fma(xp1[j + 1u], a1, fma(xp1[j + 2u], a2, fma(xp1[j + 3u], a3, acc1))));
        if (tm > 2u) acc2 = fma(xp2[j + 0u], a0, fma(xp2[j + 1u], a1, fma(xp2[j + 2u], a2, fma(xp2[j + 3u], a3, acc2))));
        if (tm > 3u) acc3 = fma(xp3[j + 0u], a0, fma(xp3[j + 1u], a1, fma(xp3[j + 2u], a2, fma(xp3[j + 3u], a3, acc3))));
    }
    uint tail = (k4 << 2u) + lane;
    if (tail < p.k) {
        float af = ap[tail];
        acc0 = fma(xp0[tail], af, acc0);
        if (tm > 1u) acc1 = fma(xp1[tail], af, acc1);
        if (tm > 2u) acc2 = fma(xp2[tail], af, acc2);
        if (tm > 3u) acc3 = fma(xp3[tail], af, acc3);
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) h_buf[p.y_off + ulong(row0 + 0u) * y_stride + rr] = acc0 * p.scale;
    if (tm > 1u) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 1u) * y_stride + rr] = acc1 * p.scale;
    }
    if (tm > 2u) {
        acc2 = simd_sum(acc2);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 2u) * y_stride + rr] = acc2 * p.scale;
    }
    if (tm > 3u) {
        acc3 = simd_sum(acc3);
        if (lane == 0u) h_buf[p.y_off + ulong(row0 + 3u) * y_stride + rr] = acc3 * p.scale;
    }
}

// mk_cls_lora_b_add_f32: Y [M, N] += p.scale * (H [M, R] @ B [N, R]^T)
// B is FP32 at byte offset p.a_off in b_bytes.
kernel void mk_cls_lora_b_add_f32(
    device const float *h_buf [[buffer(0)]],
    device const uchar *b_bytes [[buffer(1)]],
    device float *y_buf [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_h[4][64];
    if (p.m == 0u || p.n == 0u || p.r == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : p.r;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : p.n;
    uint n_tiles = (p.n + 255u) >> 8u;
    device const float *b_base = reinterpret_cast<device const float *>(b_bytes + p.a_off);

    if (p.m == 1u) {
        if (tgid >= n_tiles) return;
        uint col = (tgid << 8u) + lid;
        float acc = 0.0f;
        device const float *bp = (col < p.n) ? (b_base + ulong(col) * p.r) : b_base;
        for (uint r0 = 0u; r0 < p.r; r0 += 64u) {
            uint rc = min(64u, p.r - r0);
            if (lid < rc) sh_h[0][lid] = h_buf[p.x_off + r0 + lid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col < p.n) {
                for (uint rr = 0u; rr < rc; ++rr) {
                    acc = fma(sh_h[0][rr], bp[r0 + rr], acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (col < p.n) {
            y_buf[p.y_off + col] += acc * p.scale;
        }
        return;
    }

    uint m_tiles = (p.m + 3u) >> 2u;
    uint mt = tgid / n_tiles;
    uint nt = tgid % n_tiles;
    if (mt >= m_tiles) return;

    uint row0 = mt << 2u;
    uint tm = min(4u, p.m - row0);
    uint col = (nt << 8u) + lid;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const float *bp = (col < p.n) ? (b_base + ulong(col) * p.r) : b_base;

    for (uint r0 = 0u; r0 < p.r; r0 += 64u) {
        uint rc = min(64u, p.r - r0);
        if (lid < rc) {
            sh_h[0][lid] = h_buf[p.x_off + ulong(row0 + 0u) * x_stride + r0 + lid];
            if (tm > 1u) sh_h[1][lid] = h_buf[p.x_off + ulong(row0 + 1u) * x_stride + r0 + lid];
            if (tm > 2u) sh_h[2][lid] = h_buf[p.x_off + ulong(row0 + 2u) * x_stride + r0 + lid];
            if (tm > 3u) sh_h[3][lid] = h_buf[p.x_off + ulong(row0 + 3u) * x_stride + r0 + lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < p.n) {
            for (uint rr = 0u; rr < rc; ++rr) {
                float bv = bp[r0 + rr];
                acc0 = fma(sh_h[0][rr], bv, acc0);
                if (tm > 1u) acc1 = fma(sh_h[1][rr], bv, acc1);
                if (tm > 2u) acc2 = fma(sh_h[2][rr], bv, acc2);
                if (tm > 3u) acc3 = fma(sh_h[3][rr], bv, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col < p.n) {
        y_buf[p.y_off + ulong(row0 + 0u) * y_stride + col] += acc0 * p.scale;
        if (tm > 1u) y_buf[p.y_off + ulong(row0 + 1u) * y_stride + col] += acc1 * p.scale;
        if (tm > 2u) y_buf[p.y_off + ulong(row0 + 2u) * y_stride + col] += acc2 * p.scale;
        if (tm > 3u) y_buf[p.y_off + ulong(row0 + 3u) * y_stride + col] += acc3 * p.scale;
    }
}

// ---- 4. Cross-Entropy Backward (In-Place dLogits) ---------------------------
// 1 threadgroup (256 threads) per row in 0..M-1.
// Active rows: dlogits[row, v] = (softmax(logits[row])[v] - 1[v == target]) * p.inv_n
// Inactive rows (is_active[row] == 0 or target >= V): zeroed.
kernel void mk_cls_ce_dlogits(
    device float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device const uint *is_active [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_buf[8];
    threadgroup uint tg_nan[8];
    uint row = tgid;
    uint V = p.n;
    if (row >= p.m || V == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : V;
    device float *row_ptr = logits + p.x_off + ulong(row) * x_stride;

    uint target = targets[p.pad0 + row];
    uint active = is_active[p.pad0 + row];
    if (active == 0u || target >= V) {
        for (uint j = lid; j < V; j += 256u) {
            row_ptr[j] = 0.0f;
        }
        return;
    }

    // Pass 1: row max + explicit NaN scan (Metal max/simd_max ignore NaN).
    float local_max = -INFINITY;
    uint local_nan = 0u;
    for (uint j = lid; j < V; j += 256u) {
        float v = row_ptr[j];
        if (isnan(v) || ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u)) {
            local_nan = 1u;
        }
        local_max = max(local_max, v);
    }
    local_max = simd_max(local_max);
    local_nan = simd_max(local_nan);

    if (lane == 0u) {
        tg_buf[simd] = local_max;
        tg_nan[simd] = local_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float v = (lane < 8u) ? tg_buf[lane] : -INFINITY;
        uint nv = (lane < 8u) ? tg_nan[lane] : 0u;
        v = simd_max(v);
        nv = simd_max(nv);
        if (lane == 0u) {
            tg_buf[0] = v;
            tg_nan[0] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = tg_buf[0];
    if (tg_nan[0] != 0u || !isfinite(max_val)) {
        for (uint j = lid; j < V; j += 256u) {
            row_ptr[j] = 0.0f;
        }
        return;
    }

    // Pass 2: sum_exp.
    float local_se = 0.0f;
    for (uint j = lid; j < V; j += 256u) {
        local_se += metal::precise::exp(row_ptr[j] - max_val);
    }
    local_se = simd_sum(local_se);
    if (lane == 0u) tg_buf[simd] = local_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float v = (lane < 8u) ? tg_buf[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) tg_buf[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_exp = tg_buf[0];
    if (!isfinite(sum_exp) || !(sum_exp > 0.0f)) {
        for (uint j = lid; j < V; j += 256u) {
            row_ptr[j] = 0.0f;
        }
        return;
    }
    float inv_se = 1.0f / sum_exp;

    // Pass 3: in-place dlogits = (prob - one_hot) * inv_n.
    for (uint j = lid; j < V; j += 256u) {
        float prob = metal::precise::exp(row_ptr[j] - max_val) * inv_se;
        float grad = (j == target) ? (prob - 1.0f) : prob;
        row_ptr[j] = grad * p.inv_n;
    }
}

// ---- 5. LM-Head Backward: dX_norm [M, D] = dLogits [M, V] @ W [V, D] --------
// Supports dense f32 (0), f16 (1), bf16 (2) AND MLX affine Q4/Q8 (group 32/64/128).
// 1 threadgroup (256 threads = 4 V-workers x 64 D-columns) per (row_tile, d_tile).
// Grid: m_tiles * ceil(D/64) * 256 threads (m_tiles = M==1 ? 1 : ceil(M/8)), group = 256.
kernel void mk_cls_lmhead_dx(
    device const uchar *w [[buffer(0)]],
    device const uchar *s [[buffer(1)]],
    device const uchar *b [[buffer(2)]],
    device const float *dlogits [[buffer(3)]],
    device float *dx_out [[buffer(4)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_acc[4][64];
    uint M = p.m;
    uint D = p.n;
    uint V = p.k;
    if (M == 0u || D == 0u || V == 0u) return;

    uint TM = (M == 1u) ? 1u : 8u;
    uint m_tiles = (M + TM - 1u) / TM;
    uint d_tiles = (D + 63u) >> 6u;
    uint mt = tgid / d_tiles;
    uint dt = tgid % d_tiles;
    if (mt >= m_tiles) return;

    uint row0 = mt * TM;
    uint tm = min(TM, M - row0);
    uint vid = lid >> 6u;     // 0..3: V-stripe worker
    uint dc = lid & 63u;      // 0..63: contiguous D column within tile
    uint d = (dt << 6u) + dc;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : V;
    uint y_stride = (p.y_stride != 0u) ? p.y_stride : D;

    device const float *dl_base = dlogits + p.x_off + ulong(row0) * x_stride;
    ulong xs = ulong(x_stride);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if (d < D) {
        if (p.bits == 0u) {
            for (uint v = vid; v < V; v += 4u) {
                float g0 = dl_base[v];
                float g1 = (tm > 1u) ? dl_base[xs + v] : 0.0f;
                float g2 = (tm > 2u) ? dl_base[2ul * xs + v] : 0.0f;
                float g3 = (tm > 3u) ? dl_base[3ul * xs + v] : 0.0f;
                float g4 = (tm > 4u) ? dl_base[4ul * xs + v] : 0.0f;
                float g5 = (tm > 5u) ? dl_base[5ul * xs + v] : 0.0f;
                float g6 = (tm > 6u) ? dl_base[6ul * xs + v] : 0.0f;
                float g7 = (tm > 7u) ? dl_base[7ul * xs + v] : 0.0f;
                if (g0 == 0.0f && g1 == 0.0f && g2 == 0.0f && g3 == 0.0f &&
                    g4 == 0.0f && g5 == 0.0f && g6 == 0.0f && g7 == 0.0f) continue;
                ulong idx = ulong(v) * D + d;
                float wv = mk_load(w, p.w_off, p.dtype, idx);
                acc0 = fma(g0, wv, acc0);
                if (tm > 1u) acc1 = fma(g1, wv, acc1);
                if (tm > 2u) acc2 = fma(g2, wv, acc2);
                if (tm > 3u) acc3 = fma(g3, wv, acc3);
                if (tm > 4u) acc4 = fma(g4, wv, acc4);
                if (tm > 5u) acc5 = fma(g5, wv, acc5);
                if (tm > 6u) acc6 = fma(g6, wv, acc6);
                if (tm > 7u) acc7 = fma(g7, wv, acc7);
            }
        } else if (p.bits == 4u) {
            uint grp_sz = (p.group != 0u) ? p.group : 64u;
            for (uint v = vid; v < V; v += 4u) {
                float g0 = dl_base[v];
                float g1 = (tm > 1u) ? dl_base[xs + v] : 0.0f;
                float g2 = (tm > 2u) ? dl_base[2ul * xs + v] : 0.0f;
                float g3 = (tm > 3u) ? dl_base[3ul * xs + v] : 0.0f;
                float g4 = (tm > 4u) ? dl_base[4ul * xs + v] : 0.0f;
                float g5 = (tm > 5u) ? dl_base[5ul * xs + v] : 0.0f;
                float g6 = (tm > 6u) ? dl_base[6ul * xs + v] : 0.0f;
                float g7 = (tm > 7u) ? dl_base[7ul * xs + v] : 0.0f;
                if (g0 == 0.0f && g1 == 0.0f && g2 == 0.0f && g3 == 0.0f &&
                    g4 == 0.0f && g5 == 0.0f && g6 == 0.0f && g7 == 0.0f) continue;
                ulong idx = ulong(v) * D + d;
                ulong grp = idx / grp_sz;
                uint shift = uint(idx & 1ul) << 2u;
                float code = float((uint(w[p.w_off + (idx >> 1u)]) >> shift) & 0xFu);
                float sc = mk_load(s, p.s_off, p.sdtype, grp);
                float bi = mk_load(b, p.b_off, p.bdtype, grp);
                float wv = fma(code, sc, bi);
                acc0 = fma(g0, wv, acc0);
                if (tm > 1u) acc1 = fma(g1, wv, acc1);
                if (tm > 2u) acc2 = fma(g2, wv, acc2);
                if (tm > 3u) acc3 = fma(g3, wv, acc3);
                if (tm > 4u) acc4 = fma(g4, wv, acc4);
                if (tm > 5u) acc5 = fma(g5, wv, acc5);
                if (tm > 6u) acc6 = fma(g6, wv, acc6);
                if (tm > 7u) acc7 = fma(g7, wv, acc7);
            }
        } else if (p.bits == 8u) {
            uint grp_sz = (p.group != 0u) ? p.group : 64u;
            for (uint v = vid; v < V; v += 4u) {
                float g0 = dl_base[v];
                float g1 = (tm > 1u) ? dl_base[xs + v] : 0.0f;
                float g2 = (tm > 2u) ? dl_base[2ul * xs + v] : 0.0f;
                float g3 = (tm > 3u) ? dl_base[3ul * xs + v] : 0.0f;
                float g4 = (tm > 4u) ? dl_base[4ul * xs + v] : 0.0f;
                float g5 = (tm > 5u) ? dl_base[5ul * xs + v] : 0.0f;
                float g6 = (tm > 6u) ? dl_base[6ul * xs + v] : 0.0f;
                float g7 = (tm > 7u) ? dl_base[7ul * xs + v] : 0.0f;
                if (g0 == 0.0f && g1 == 0.0f && g2 == 0.0f && g3 == 0.0f &&
                    g4 == 0.0f && g5 == 0.0f && g6 == 0.0f && g7 == 0.0f) continue;
                ulong idx = ulong(v) * D + d;
                ulong grp = idx / grp_sz;
                float code = float(w[p.w_off + idx]);
                float sc = mk_load(s, p.s_off, p.sdtype, grp);
                float bi = mk_load(b, p.b_off, p.bdtype, grp);
                float wv = fma(code, sc, bi);
                acc0 = fma(g0, wv, acc0);
                if (tm > 1u) acc1 = fma(g1, wv, acc1);
                if (tm > 2u) acc2 = fma(g2, wv, acc2);
                if (tm > 3u) acc3 = fma(g3, wv, acc3);
                if (tm > 4u) acc4 = fma(g4, wv, acc4);
                if (tm > 5u) acc5 = fma(g5, wv, acc5);
                if (tm > 6u) acc6 = fma(g6, wv, acc6);
                if (tm > 7u) acc7 = fma(g7, wv, acc7);
            }
        } else {
            uint grp_sz = (p.group != 0u) ? p.group : 64u;
            for (uint v = vid; v < V; v += 4u) {
                float g0 = dl_base[v];
                float g1 = (tm > 1u) ? dl_base[xs + v] : 0.0f;
                float g2 = (tm > 2u) ? dl_base[2ul * xs + v] : 0.0f;
                float g3 = (tm > 3u) ? dl_base[3ul * xs + v] : 0.0f;
                float g4 = (tm > 4u) ? dl_base[4ul * xs + v] : 0.0f;
                float g5 = (tm > 5u) ? dl_base[5ul * xs + v] : 0.0f;
                float g6 = (tm > 6u) ? dl_base[6ul * xs + v] : 0.0f;
                float g7 = (tm > 7u) ? dl_base[7ul * xs + v] : 0.0f;
                if (g0 == 0.0f && g1 == 0.0f && g2 == 0.0f && g3 == 0.0f &&
                    g4 == 0.0f && g5 == 0.0f && g6 == 0.0f && g7 == 0.0f) continue;
                ulong idx = ulong(v) * D + d;
                ulong grp = idx / grp_sz;
                float code = mk_code(w, p.w_off, p.bits, idx);
                float sc = mk_load(s, p.s_off, p.sdtype, grp);
                float bi = mk_load(b, p.b_off, p.bdtype, grp);
                float wv = fma(code, sc, bi);
                acc0 = fma(g0, wv, acc0);
                if (tm > 1u) acc1 = fma(g1, wv, acc1);
                if (tm > 2u) acc2 = fma(g2, wv, acc2);
                if (tm > 3u) acc3 = fma(g3, wv, acc3);
                if (tm > 4u) acc4 = fma(g4, wv, acc4);
                if (tm > 5u) acc5 = fma(g5, wv, acc5);
                if (tm > 6u) acc6 = fma(g6, wv, acc6);
                if (tm > 7u) acc7 = fma(g7, wv, acc7);
            }
        }
    }

    float accs[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
    for (uint t = 0u; t < tm; ++t) {
        sh_acc[vid][dc] = accs[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vid == 0u && d < D) {
            float sum = (sh_acc[0][dc] + sh_acc[1][dc]) + (sh_acc[2][dc] + sh_acc[3][dc]);
            dx_out[p.y_off + ulong(row0 + t) * y_stride + d] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 6. Exact RMSNorm Backward ----------------------------------------------
// Forward: y = (x / rms(x)) * (w + add_one)
// Flags: bit 0 (1) = add_one, bit 1 (2) = unweighted (w_eff = 1.0f).
// 1 threadgroup (256 threads) per row in 0..M-1. Safe both out-of-place and in-place.
kernel void mk_cls_rmsnorm_bwd(
    device const float *x_buf [[buffer(0)]],
    device const float *dy_buf [[buffer(1)]],
    device const uchar *w_buf [[buffer(2)]],
    device float *dx_buf [[buffer(3)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_x2[8];
    threadgroup float tg_gx[8];
    uint row = tgid;
    uint D = p.n;
    if (row >= p.m || D == 0u) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : D;
    uint dy_stride = (p.y_stride != 0u) ? p.y_stride : D;
    uint dx_stride = (p.k != 0u) ? p.k : D;
    bool add_one = (p.flags & 1u) != 0u;
    bool unweighted = (p.flags & 2u) != 0u;

    device const float *x = x_buf + p.x_off + ulong(row) * x_stride;
    device const float *dy = dy_buf + p.y_off + ulong(row) * dy_stride;
    device float *dx = dx_buf + p.pad0 + ulong(row) * dx_stride;

    // Pass 1: accumulate sum(x^2) and sum(g * x) where g = dy * w_eff.
    float local_x2 = 0.0f;
    float local_gx = 0.0f;
    for (uint j = lid; j < D; j += 256u) {
        float xv = x[j];
        float w_eff = unweighted ? 1.0f : (mk_load(w_buf, p.w_off, p.dtype, j) + (add_one ? 1.0f : 0.0f));
        float g = dy[j] * w_eff;
        local_x2 = fma(xv, xv, local_x2);
        local_gx = fma(g, xv, local_gx);
    }
    local_x2 = simd_sum(local_x2);
    local_gx = simd_sum(local_gx);

    if (lane == 0u) {
        tg_x2[simd] = local_x2;
        tg_gx[simd] = local_gx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float sx2 = (lane < 8u) ? tg_x2[lane] : 0.0f;
        float sgx = (lane < 8u) ? tg_gx[lane] : 0.0f;
        sx2 = simd_sum(sx2);
        sgx = simd_sum(sgx);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            float inv_rms = metal::precise::rsqrt(sx2 * inv_d + p.eps);
            tg_x2[0] = inv_rms;
            tg_gx[0] = (sgx * inv_d) * (inv_rms * inv_rms);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_x2[0];
    float coeff = tg_gx[0];

    // Pass 2: exact dx[j] = inv_rms * (g - x[j] * coeff).
    for (uint j = lid; j < D; j += 256u) {
        float xv = x[j];
        float w_eff = unweighted ? 1.0f : (mk_load(w_buf, p.w_off, p.dtype, j) + (add_one ? 1.0f : 0.0f));
        float g = dy[j] * w_eff;
        dx[j] = inv_rms * (g - xv * coeff);
    }
}

// ---- 7. LoRA Backward Kernels -----------------------------------------------
// Given U [M, R] = X @ A^T (via mk_cls_lora_a_f32 with scale=1):
//   mk_cls_lora_bwd_db: dB [N, R] += scale * (dY^T @ U)     (overwrite if flags & 1)
//   mk_cls_lora_bwd_du: G  [M, R]  = dY @ B
//   mk_cls_lora_bwd_da: dA [R, K] += scale * (G^T @ X)      (overwrite if flags & 1)

// Grid: ceil(R/8) * ceil(N/32) * 256 threads, group = 256.
kernel void mk_cls_lora_bwd_db(
    device const float *dy_buf [[buffer(0)]],
    device const float *u_buf [[buffer(1)]],
    device uchar *db_bytes [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    uint M = p.m;
    uint N = p.n;
    uint R = p.r;
    if (M == 0u || N == 0u || R == 0u) return;

    uint n_tiles = (N + 31u) >> 5u;
    uint r_tiles = (R + 7u) >> 3u;
    uint rt = tgid / n_tiles;
    uint nt = tgid % n_tiles;
    if (rt >= r_tiles) return;

    uint n = (nt << 5u) + (lid & 31u);
    uint rr = (rt << 3u) + (lid >> 5u);
    if (n >= N || rr >= R) return;

    uint dy_stride = (p.x_stride != 0u) ? p.x_stride : N;
    uint u_stride = (p.y_stride != 0u) ? p.y_stride : R;

    float acc = 0.0f;
    for (uint t = 0u; t < M; ++t) {
        float dy_v = dy_buf[p.x_off + ulong(t) * dy_stride + n];
        float u_v = u_buf[p.y_off + ulong(t) * u_stride + rr];
        acc = fma(dy_v, u_v, acc);
    }

    device float *db = reinterpret_cast<device float *>(db_bytes + p.a_off);
    ulong out_idx = ulong(n) * R + rr;
    float scaled = acc * p.scale;
    if (p.flags & 1u) {
        db[out_idx] = scaled;
    } else {
        db[out_idx] += scaled;
    }
}

// Grid: m_tiles * R * 32 threads (m_tiles = M==1 ? 1 : ceil(M/4)), group multiple of 32.
kernel void mk_cls_lora_bwd_du(
    device const float *dy_buf [[buffer(0)]],
    device const uchar *b_bytes [[buffer(1)]],
    device float *du_out [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint M = p.m;
    uint N = p.n;
    uint R = p.r;
    if (M == 0u || N == 0u || R == 0u) return;

    uint dy_stride = (p.x_stride != 0u) ? p.x_stride : N;
    uint du_stride = (p.y_stride != 0u) ? p.y_stride : R;
    uint simd_id = gid >> 5u;
    uint lane = gid & 31u;
    device const float *b_base = reinterpret_cast<device const float *>(b_bytes + p.a_off);

    if (M == 1u) {
        uint rr = simd_id;
        if (rr >= R) return;
        device const float *dy = dy_buf + p.x_off;
        float acc = 0.0f;
        for (uint n = lane; n < N; n += 32u) {
            acc = fma(dy[n], b_base[ulong(n) * R + rr], acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) du_out[p.y_off + rr] = acc;
        return;
    }

    uint m_tiles = (M + 3u) >> 2u;
    uint mt = simd_id / R;
    uint rr = simd_id % R;
    if (mt >= m_tiles) return;

    uint row0 = mt << 2u;
    uint tm = min(4u, M - row0);
    device const float *dy0 = dy_buf + p.x_off + ulong(row0 + 0u) * dy_stride;
    device const float *dy1 = (tm > 1u) ? (dy_buf + p.x_off + ulong(row0 + 1u) * dy_stride) : dy0;
    device const float *dy2 = (tm > 2u) ? (dy_buf + p.x_off + ulong(row0 + 2u) * dy_stride) : dy0;
    device const float *dy3 = (tm > 3u) ? (dy_buf + p.x_off + ulong(row0 + 3u) * dy_stride) : dy0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint n = lane; n < N; n += 32u) {
        float bv = b_base[ulong(n) * R + rr];
        acc0 = fma(dy0[n], bv, acc0);
        if (tm > 1u) acc1 = fma(dy1[n], bv, acc1);
        if (tm > 2u) acc2 = fma(dy2[n], bv, acc2);
        if (tm > 3u) acc3 = fma(dy3[n], bv, acc3);
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) du_out[p.y_off + ulong(row0 + 0u) * du_stride + rr] = acc0;
    if (tm > 1u) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) du_out[p.y_off + ulong(row0 + 1u) * du_stride + rr] = acc1;
    }
    if (tm > 2u) {
        acc2 = simd_sum(acc2);
        if (lane == 0u) du_out[p.y_off + ulong(row0 + 2u) * du_stride + rr] = acc2;
    }
    if (tm > 3u) {
        acc3 = simd_sum(acc3);
        if (lane == 0u) du_out[p.y_off + ulong(row0 + 3u) * du_stride + rr] = acc3;
    }
}

// Grid: ceil(R/8) * ceil(K/32) * 256 threads, group = 256.
kernel void mk_cls_lora_bwd_da(
    device const float *x_buf [[buffer(0)]],
    device const float *du_buf [[buffer(1)]],
    device uchar *da_bytes [[buffer(2)]],
    constant MKCls &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    uint M = p.m;
    uint K = p.k;
    uint R = p.r;
    if (M == 0u || K == 0u || R == 0u) return;

    uint k_tiles = (K + 31u) >> 5u;
    uint r_tiles = (R + 7u) >> 3u;
    uint rt = tgid / k_tiles;
    uint kt = tgid % k_tiles;
    if (rt >= r_tiles) return;

    uint col = (kt << 5u) + (lid & 31u);
    uint rr = (rt << 3u) + (lid >> 5u);
    if (col >= K || rr >= R) return;

    uint x_stride = (p.x_stride != 0u) ? p.x_stride : K;
    uint du_stride = (p.y_stride != 0u) ? p.y_stride : R;

    float acc = 0.0f;
    for (uint t = 0u; t < M; ++t) {
        float du_v = du_buf[p.y_off + ulong(t) * du_stride + rr];
        float x_v = x_buf[p.x_off + ulong(t) * x_stride + col];
        acc = fma(du_v, x_v, acc);
    }

    device float *da = reinterpret_cast<device float *>(da_bytes + p.a_off);
    ulong out_idx = ulong(rr) * K + col;
    float scaled = acc * p.scale;
    if (p.flags & 1u) {
        da[out_idx] = scaled;
    } else {
        da[out_idx] += scaled;
    }
}

// ---- 8. Exact FP32 Decoupled AdamW Optimizer Step ---------------------------
// Grid: p.n threads, group = min(p.n, 256).
// Byte offsets: param at p.w_off, grad at p.s_off, m at p.b_off, v at p.a_off.
kernel void mk_cls_adamw_step(
    device uchar *param_bytes [[buffer(0)]],
    device const uchar *grad_bytes [[buffer(1)]],
    device uchar *m_bytes [[buffer(2)]],
    device uchar *v_bytes [[buffer(3)]],
    constant MKCls &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;

    device float *param = reinterpret_cast<device float *>(param_bytes + p.w_off);
    device const float *grad = reinterpret_cast<device const float *>(grad_bytes + p.s_off);
    device float *m_state = reinterpret_cast<device float *>(m_bytes + p.b_off);
    device float *v_state = reinterpret_cast<device float *>(v_bytes + p.a_off);

    float g_scale = (p.scale > 0.0f) ? p.scale : 1.0f;
    float g = grad[gid] * g_scale;
    if (!isfinite(g)) return;

    float b1 = (p.beta1 > 0.0f) ? p.beta1 : 0.9f;
    float b2 = (p.beta2 > 0.0f) ? p.beta2 : 0.999f;
    float eps = (p.eps > 0.0f) ? p.eps : 1e-8f;
    uint step = max(1u, p.step);

    float bc1 = max(1e-12f, 1.0f - cls_powi(b1, step));
    float bc2 = max(1e-12f, 1.0f - cls_powi(b2, step));

    float theta = param[gid] * (1.0f - p.lr * p.weight_decay);
    float mv = b1 * m_state[gid] + (1.0f - b1) * g;
    float vv = b2 * v_state[gid] + (1.0f - b2) * g * g;
    m_state[gid] = mv;
    v_state[gid] = vv;

    float m_hat = mv / bc1;
    float v_hat = vv / bc2;
    param[gid] = theta - p.lr * (m_hat / (metal::precise::sqrt(v_hat) + eps));
}
