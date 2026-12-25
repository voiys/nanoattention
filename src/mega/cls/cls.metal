// CLS O(1) Constant-Memory KV-Cache Metal Kernel (MSL 3.2, Apple Silicon).
// Appended after kernels.metal in both lfm_source and source (uses mk_load / mk_code).
// Zero Metal 4 dependencies; scalar [[thread_index_in_threadgroup]] throughout.
//
// Kernel:
//   mk_cls_stage1_telemetry - 2-pass exact (nll_bits, entropy_bits, p1..p4) per row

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

// ---- Stage-1 Telemetry Kernel -----------------------------------------------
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
