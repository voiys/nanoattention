// System One (d1) single-pass kernels: exact Sees.rows masked full attention,
// sparse tied-embedding code-slot logits, and scaled pointer-head dot products.
// Concatenated after kernels.metal in gpu.source; reuses MK, mk_load, mk_code.
// Pure MSL 3.2.

#include <metal_simdgroup_matrix>

constant uint MK_D1_ATT_SIMDS = 8u;
constant uint MK_D1_FLASH_BQ = 32u;
constant uint MK_D1_FLASH_BK = 32u;
constant uint MK_D1_FLASH_D = 128u;
constant uint MK_D1_FLASH_LD = 136u; // 128 + 8 halfs = 272 bytes (16B aligned, bank-conflict free)

// ---- exact Sees.rows masked full attention ----------------------------------
// One threadgroup of MK_D1_ATT_SIMDS (8) SIMD groups (256 threads) per (q_row, h).
// Ignores p.window (full attention only); supports any dim <= 256, arbitrary T,
// and heads % kv_heads == 0. Uses ulong indexing for long contexts.
//
// Mask with s = p.pad_r (state_len), T = p.rows:
//   - state mode ((p.flags & 1u) == 0u): (k_row <= q_row) || (q_row < s && k_row < s)
//     Equivalently, contiguous k_row < ((q_row < s) ? s : (q_row + 1u)).
//   - set mode   ((p.flags & 1u) != 0u): (q_row < s) || (k_row < s) || (q_ids[q_row] == q_ids[k_row])
//
// Buffers:
//   0: arena (q and o)
//   1: K cache [capacity, kv_heads, dim]
//   2: V cache [capacity, kv_heads, dim]
//   3: q_ids [T] int32 (only read when (p.flags & 1u) != 0u; dummy otherwise)
//   8: MK params
kernel void mk_d1_full_attn_masked(device float *arena [[buffer(0)]],
                                   device const float *K [[buffer(1)]],
                                   device const float *V [[buffer(2)]],
                                   device const int *q_ids [[buffer(3)]],
                                   constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_D1_ATT_SIMDS];
    threadgroup float sums[MK_D1_ATT_SIMDS];
    threadgroup float outs[MK_D1_ATT_SIMDS][256];

    if (p.rows == 0u || p.row0 != 0u || p.heads == 0u || p.kv_heads == 0u ||
        (p.heads % p.kv_heads) != 0u || p.capacity == 0u || p.dim == 0u || p.dim > 256u) {
        return;
    }
    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    if (r >= p.rows) return;

    const uint q_row = r;
    const uint s_len = min(p.pad_r, p.rows);
    const bool is_set = (p.flags & 1u) != 0u;
    const bool is_state_q = q_row < s_len;
    const int qg = is_set ? q_ids[q_row] : -1;
    const uint k_end_state = is_state_q ? s_len : (q_row + 1u);
    const uint k_prefix_end = is_set ? (is_state_q ? p.rows : s_len) : k_end_state;
    const uint kvh = h / (p.heads / p.kv_heads);
    const ulong kv_stride = ulong(p.kv_heads) * ulong(p.dim);
    const ulong kv_head_off = ulong(kvh) * ulong(p.dim);

    if (p.dim == 128u) {
        device const float *qp = arena + ulong(p.x) + ulong(q_row) * ulong(p.xs) + ulong(h) * 128ul;
        float4 q4;
        if (((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
            q4 = reinterpret_cast<device const float4 *>(qp)[lane] * p.scale;
        } else {
            const uint d0 = lane * 4u;
            q4 = float4(qp[d0], qp[d0 + 1u], qp[d0 + 2u], qp[d0 + 3u]) * p.scale;
        }
        float4 o4 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        for (uint k_row = simd; k_row < k_prefix_end; k_row += MK_D1_ATT_SIMDS) {
            const ulong base = ulong(k_row % p.capacity) * kv_stride + kv_head_off;
            const float4 k4 = reinterpret_cast<device const float4 *>(K + base)[lane];
            const float4 v4 = reinterpret_cast<device const float4 *>(V + base)[lane];
            const float dot_val = simd_sum(dot(q4, k4));
            if (dot_val == -INFINITY) continue;
            const float nm = (l == 0.0f) ? dot_val : max(m, dot_val);
            const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
            const float es = metal::precise::exp(dot_val - nm);
            m = nm;
            l = l * f + es;
            o4 = o4 * f + es * v4;
        }

        if (is_set && !is_state_q) {
            for (uint k_row = s_len + simd; k_row < p.rows; k_row += MK_D1_ATT_SIMDS) {
                if (q_ids[k_row] != qg) continue;
                const ulong base = ulong(k_row % p.capacity) * kv_stride + kv_head_off;
                const float4 k4 = reinterpret_cast<device const float4 *>(K + base)[lane];
                const float4 v4 = reinterpret_cast<device const float4 *>(V + base)[lane];
                const float dot_val = simd_sum(dot(q4, k4));
                if (dot_val == -INFINITY) continue;
                const float nm = (l == 0.0f) ? dot_val : max(m, dot_val);
                const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
                const float es = metal::precise::exp(dot_val - nm);
                m = nm;
                l = l * f + es;
                o4 = o4 * f + es * v4;
            }
        }

        if (lane == 0u) {
            maxes[simd] = m;
            sums[simd] = l;
        }
        const uint d0 = lane * 4u;
        outs[simd][d0 + 0u] = o4.x;
        outs[simd][d0 + 1u] = o4.y;
        outs[simd][d0 + 2u] = o4.z;
        outs[simd][d0 + 3u] = o4.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M = -INFINITY;
        for (uint st = 0u; st < MK_D1_ATT_SIMDS; ++st) {
            if (sums[st] > 0.0f) M = max(M, maxes[st]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M)) {
            for (uint st = 0u; st < MK_D1_ATT_SIMDS; ++st) {
                if (sums[st] <= 0.0f) continue;
                const float f = metal::precise::exp(maxes[st] - M);
                total += sums[st] * f;
                acc4 += float4(outs[st][d0 + 0u], outs[st][d0 + 1u], outs[st][d0 + 2u], outs[st][d0 + 3u]) * f;
            }
        }
        const float inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
        acc4 *= inv_total;
        device float *out = arena + ulong(p.y) + ulong(q_row) * ulong(p.ys) + ulong(h) * 128ul;
        if (((p.y & 3u) == 0u) && ((p.ys & 3u) == 0u)) {
            reinterpret_cast<device float4 *>(out)[lane] = acc4;
        } else {
            out[d0 + 0u] = acc4.x;
            out[d0 + 1u] = acc4.y;
            out[d0 + 2u] = acc4.z;
            out[d0 + 3u] = acc4.w;
        }
        return;
    }

    const uint E = (p.dim + 31u) / 32u;
    float q[8];
    float o[8];
    device const float *qp = arena + ulong(p.x) + ulong(q_row) * ulong(p.xs) + ulong(h) * ulong(p.dim);
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    for (uint k_row = simd; k_row < k_prefix_end; k_row += MK_D1_ATT_SIMDS) {
        const ulong base = ulong(k_row % p.capacity) * kv_stride + kv_head_off;
        float dot_val = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) dot_val += q[e] * K[base + d];
        }
        dot_val = simd_sum(dot_val);
        if (dot_val == -INFINITY) continue;
        const float nm = (l == 0.0f) ? dot_val : max(m, dot_val);
        const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dot_val - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) o[e] = o[e] * f + es * V[base + d];
        }
    }

    if (is_set && !is_state_q) {
        for (uint k_row = s_len + simd; k_row < p.rows; k_row += MK_D1_ATT_SIMDS) {
            if (q_ids[k_row] != qg) continue;
            const ulong base = ulong(k_row % p.capacity) * kv_stride + kv_head_off;
            float dot_val = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) dot_val += q[e] * K[base + d];
            }
            dot_val = simd_sum(dot_val);
            if (dot_val == -INFINITY) continue;
            const float nm = (l == 0.0f) ? dot_val : max(m, dot_val);
            const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
            const float es = metal::precise::exp(dot_val - nm);
            m = nm;
            l = l * f + es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) o[e] = o[e] * f + es * V[base + d];
            }
        }
    }

    if (lane == 0u) {
        maxes[simd] = m;
        sums[simd] = l;
    }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M = -INFINITY;
    for (uint st = 0u; st < MK_D1_ATT_SIMDS; ++st) {
        if (sums[st] > 0.0f) M = max(M, maxes[st]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M)) {
        for (uint st = 0u; st < MK_D1_ATT_SIMDS; ++st) {
            if (sums[st] <= 0.0f) continue;
            const float f = metal::precise::exp(maxes[st] - M);
            total += sums[st] * f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) acc[e] += outs[st][d] * f;
            }
        }
    }
    const float inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
    device float *out = arena + ulong(p.y) + ulong(q_row) * ulong(p.ys) + ulong(h) * ulong(p.dim);
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) out[d] = acc[e] * inv_total;
    }
}

// ---- flash-tiled exact Sees.rows masked full attention (BQ=32, BK=32, D=128)
// One threadgroup of 4 SIMD groups (128 threads, 8 Q rows/sg) per (q_tile, h).
// Uses simdgroup_half8x8 MMA with FP32 score/output accumulators and FP32 online
// softmax (metal::precise::exp) with zero-NaN guard (row_sum == 0 -> out = 0).
// Heaviest tiles launch first in both modes (causal tail first in state mode,
// state prefix first in set mode) with all GQA heads of a q_tile co-scheduled.
//
// Exact mask with s = p.pad_r (state_len), T = p.rows:
//   - state mode ((p.flags & 1u) == 0u): (k_row <= q_row) || (q_row < s && k_row < s)
//     Stops at k_end = min(T, q0 < s ? max(s, q1) : q1); full tiles with
//     k1 <= s or (k0 + 31) <= q0 run unmasked.
//   - set mode   ((p.flags & 1u) != 0u): (q_row < s) || (k_row < s) || (q_ids[q_row] == q_ids[k_row])
//     Full state-key prefix and pure state-query tiles run unmasked without q_ids
//     reads. For question/question tiles (q0 >= s && k0 >= s), simd 0 scans the
//     128B q_ids tile to skip disjoint tiles (no K/V load, no MMA) and fast-path
//     uniform-match full tiles.
//
// Threadgroup memory: 2 * 32 * 136 * 2B (Ks, Vs) + 2 * 32 * 4B (q_ids) + 4B = 17,668 B.
// Strictly requires dim == 128, capacity > 0, heads % kv_heads == 0.
// Launch: grid = ((rows + 31) / 32) * heads * 128, threadgroup = 128.
//
// Buffers (identical to mk_d1_full_attn_masked):
//   0: arena (q and o)
//   1: K cache [capacity, kv_heads, 128]
//   2: V cache [capacity, kv_heads, 128]
//   3: q_ids [T] int32 (only read when (p.flags & 1u) != 0u; dummy otherwise)
//   8: MK params
template <bool FULL_K>
inline void d1_flash128_load_kv(device const float *K,
                                device const float *V,
                                uint k0,
                                uint T,
                                uint capacity,
                                ulong kv_stride,
                                ulong kv_head_off,
                                uint simd,
                                uint lane,
                                threadgroup half *Ks,
                                threadgroup half *Vs) {
    const uint col = lane * 4u;
    if (k0 + MK_D1_FLASH_BK <= capacity) {
        #pragma unroll
        for (uint rr = 0u; rr < MK_D1_FLASH_BK; rr += 4u) {
            const uint lr = rr + simd;
            const uint k_row = k0 + lr;
            half4 kv = half4(0.0h);
            half4 vv = half4(0.0h);
            if (FULL_K || k_row < T) {
                const ulong base = ulong(k_row) * kv_stride + kv_head_off + ulong(col);
                kv = half4(*reinterpret_cast<device const float4 *>(K + base));
                vv = half4(*reinterpret_cast<device const float4 *>(V + base));
            }
            *reinterpret_cast<threadgroup half4 *>(Ks + lr * MK_D1_FLASH_LD + col) = kv;
            *reinterpret_cast<threadgroup half4 *>(Vs + lr * MK_D1_FLASH_LD + col) = vv;
        }
    } else {
        #pragma unroll
        for (uint rr = 0u; rr < MK_D1_FLASH_BK; rr += 4u) {
            const uint lr = rr + simd;
            const uint k_row = k0 + lr;
            half4 kv = half4(0.0h);
            half4 vv = half4(0.0h);
            if (FULL_K || k_row < T) {
                const ulong base = ulong(k_row % capacity) * kv_stride + kv_head_off + ulong(col);
                kv = half4(*reinterpret_cast<device const float4 *>(K + base));
                vv = half4(*reinterpret_cast<device const float4 *>(V + base));
            }
            *reinterpret_cast<threadgroup half4 *>(Ks + lr * MK_D1_FLASH_LD + col) = kv;
            *reinterpret_cast<threadgroup half4 *>(Vs + lr * MK_D1_FLASH_LD + col) = vv;
        }
    }
}

template <bool UNMASKED>
inline void d1_flash128_step(thread const simdgroup_half8x8 (&Q_frag)[16],
                             thread simdgroup_float8x8 (&O_frag)[16],
                             thread float &row_max,
                             thread float &row_sum,
                             threadgroup const half *Ks,
                             threadgroup const half *Vs,
                             threadgroup const int *s_qids_k,
                             uint k0,
                             uint T,
                             uint s_len,
                             bool is_set,
                             bool is_state_q,
                             bool row_ok,
                             uint gr,
                             int my_qid,
                             uint fn,
                             float scale) {
    simdgroup_float8x8 S_frag[4];
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        S_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            simdgroup_half8x8 k_frag;
            simdgroup_load(k_frag, Ks + kb * 8u * MK_D1_FLASH_LD + db * 8u, MK_D1_FLASH_LD, ulong2(0), true);
            simdgroup_multiply_accumulate(S_frag[kb], Q_frag[db], k_frag, S_frag[kb]);
        }
    }

    float tile_max = -INFINITY;
    uint vis_mask = 0u;
    if (UNMASKED) {
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const float s = S_frag[kb].thread_elements()[e] * scale;
                S_frag[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
    } else {
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const uint kl = kb * 8u + fn + e;
                const uint k_row = k0 + kl;
                const bool vis = row_ok && (k_row < T) &&
                                 (is_set ? (is_state_q || (k_row < s_len) || (my_qid == s_qids_k[kl]))
                                         : ((k_row <= gr) || (is_state_q && (k_row < s_len))));
                if (vis) {
                    vis_mask |= (1u << (kb * 2u + e));
                    const float s = S_frag[kb].thread_elements()[e] * scale;
                    S_frag[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        }
    }

    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1u));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8u));

    float factor;
    float new_max;
    float tile_sum = 0.0f;
    simdgroup_half8x8 P_frag[4];
    if (UNMASKED) {
        new_max = (row_sum > 0.0f) ? max(row_max, tile_max) : tile_max;
        factor = (row_sum > 0.0f) ? metal::precise::exp(row_max - new_max) : 0.0f;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const float pv = metal::precise::exp(S_frag[kb].thread_elements()[e] - new_max);
                P_frag[kb].thread_elements()[e] = half(pv);
                tile_sum += pv;
            }
        }
    } else {
        const bool has_tile = isfinite(tile_max);
        new_max = has_tile ? ((row_sum > 0.0f) ? max(row_max, tile_max) : tile_max) : row_max;
        factor = (has_tile && row_sum > 0.0f) ? metal::precise::exp(row_max - new_max)
                                              : (has_tile ? 0.0f : 1.0f);
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const float pv = ((vis_mask & (1u << (kb * 2u + e))) != 0u)
                                     ? metal::precise::exp(S_frag[kb].thread_elements()[e] - new_max)
                                     : 0.0f;
                P_frag[kb].thread_elements()[e] = half(pv);
                tile_sum += pv;
            }
        }
    }

    tile_sum += simd_shuffle_xor(tile_sum, 1u);
    tile_sum += simd_shuffle_xor(tile_sum, 8u);
    row_sum = row_sum * factor + tile_sum;
    row_max = new_max;

    #pragma unroll
    for (uint db = 0u; db < 16u; ++db) {
        O_frag[db].thread_elements()[0] *= factor;
        O_frag[db].thread_elements()[1] *= factor;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_half8x8 v_frag;
            simdgroup_load(v_frag, Vs + kb * 8u * MK_D1_FLASH_LD + db * 8u, MK_D1_FLASH_LD);
            simdgroup_multiply_accumulate(O_frag[db], P_frag[kb], v_frag, O_frag[db]);
        }
    }
}

kernel void mk_d1_full_attn_flash128(device float *arena [[buffer(0)]],
                                     device const float *K [[buffer(1)]],
                                     device const float *V [[buffer(2)]],
                                     device const int *q_ids [[buffer(3)]],
                                     constant MK &p [[buffer(8)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half Ks[MK_D1_FLASH_BK * MK_D1_FLASH_LD];
    alignas(16) threadgroup half Vs[MK_D1_FLASH_BK * MK_D1_FLASH_LD];
    threadgroup int s_qids_q[MK_D1_FLASH_BQ];
    threadgroup int s_qids_k[MK_D1_FLASH_BK];
    threadgroup uint tg_action;

    const uint T = p.rows;
    if (T == 0u || p.row0 != 0u || p.dim != MK_D1_FLASH_D || p.heads == 0u || p.kv_heads == 0u ||
        (p.heads % p.kv_heads) != 0u || p.capacity == 0u) {
        return;
    }
    const uint q_tiles = (T + MK_D1_FLASH_BQ - 1u) / MK_D1_FLASH_BQ;
    const uint total_tg = q_tiles * p.heads;
    if (tgid >= total_tg) return;

    const uint s_len = p.pad_r;
    const bool is_set = (p.flags & 1u) != 0u;
    const uint q_tile = is_set ? (tgid / p.heads) : ((q_tiles - 1u) - (tgid / p.heads));
    const uint h = tgid % p.heads;
    const uint kvh = h / (p.heads / p.kv_heads);
    const ulong kv_stride = ulong(p.kv_heads) * 128ul;
    const ulong kv_head_off = ulong(kvh) * 128ul;

    const uint q_r0 = q_tile * MK_D1_FLASH_BQ;
    const uint q_r1 = min(q_r0 + MK_D1_FLASH_BQ, T);
    const uint q0 = p.row0 + q_r0;
    const uint q1 = p.row0 + q_r1;

    const uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint r = q_r0 + simd * 8u + fm;
    const bool row_ok = (r < T);
    const bool simd_has_rows = (q_r0 + simd * 8u) < T;
    const uint gr = p.row0 + r;
    const bool is_state_q = (gr < s_len);
    const int my_qid = (is_set && row_ok) ? q_ids[gr] : -1;

    simdgroup_half8x8 Q_frag[16];
    if (row_ok) {
        device const float *qp = arena + ulong(p.x) + ulong(gr) * ulong(p.xs) + ulong(h) * 128ul;
        if (((p.x & 1u) == 0u) && ((p.xs & 1u) == 0u)) {
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                const float2 qv = *reinterpret_cast<device const float2 *>(qp + db * 8u + fn);
                Q_frag[db].thread_elements()[0] = half(qv.x);
                Q_frag[db].thread_elements()[1] = half(qv.y);
            }
        } else {
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                const uint c = db * 8u + fn;
                Q_frag[db].thread_elements()[0] = half(qp[c]);
                Q_frag[db].thread_elements()[1] = half(qp[c + 1u]);
            }
        }
    } else {
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            Q_frag[db].thread_elements()[0] = 0.0h;
            Q_frag[db].thread_elements()[1] = 0.0h;
        }
    }

    simdgroup_float8x8 O_frag[16];
    #pragma unroll
    for (uint db = 0u; db < 16u; ++db) {
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    if (!is_set) {
        const uint k_end = min(T, (q0 < s_len) ? max(s_len, q1) : q1);
        const uint q_full_causal = (q0 >= 31u) ? ((q0 + 1u) & ~31u) : 0u;
        const uint unmasked_end = min(min(k_end, T & ~31u), max(s_len & ~31u, q_full_causal));

        for (uint k0 = 0u; k0 < unmasked_end; k0 += MK_D1_FLASH_BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            d1_flash128_load_kv<true>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                d1_flash128_step<true>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                       k0, T, s_len, false, false, row_ok, gr, my_qid, fn, p.scale);
            }
        }
        for (uint k0 = unmasked_end; k0 < k_end; k0 += MK_D1_FLASH_BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k0 + MK_D1_FLASH_BK <= T) {
                d1_flash128_load_kv<true>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            } else {
                d1_flash128_load_kv<false>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                d1_flash128_step<false>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                        k0, T, s_len, false, is_state_q, row_ok, gr, my_qid, fn, p.scale);
            }
        }
    } else if (q1 <= s_len) {
        const uint full_end = T & ~31u;
        for (uint k0 = 0u; k0 < full_end; k0 += MK_D1_FLASH_BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            d1_flash128_load_kv<true>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                d1_flash128_step<true>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                       k0, T, s_len, true, true, row_ok, gr, my_qid, fn, p.scale);
            }
        }
        if (full_end < T) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            d1_flash128_load_kv<false>(K, V, full_end, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                d1_flash128_step<false>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                        full_end, T, s_len, true, true, row_ok, gr, my_qid, fn, p.scale);
            }
        }
    } else {
        const uint nq = q_r1 - q_r0;
        bool q_all_same = false;
        int q_uniform_id = 0;
        if (simd == 0u) {
            const bool qv = (lane < nq);
            const int qid_l = qv ? q_ids[q0 + lane] : 0;
            s_qids_q[lane] = qid_l;
            q_uniform_id = simd_broadcast_first(qid_l);
            q_all_same = simd_all(!qv || (qid_l == q_uniform_id));
        }

        const uint state_full_end = min(s_len & ~31u, T & ~31u);
        for (uint k0 = 0u; k0 < state_full_end; k0 += MK_D1_FLASH_BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            d1_flash128_load_kv<true>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                d1_flash128_step<true>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                       k0, T, s_len, true, is_state_q, row_ok, gr, my_qid, fn, p.scale);
            }
        }
        for (uint k0 = state_full_end; k0 < T; k0 += MK_D1_FLASH_BK) {
            const bool full_k = (k0 + MK_D1_FLASH_BK <= T);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const bool kv = (k0 + lane) < T;
                const int kid = kv ? q_ids[k0 + lane] : 0;
                s_qids_k[lane] = kid;
                uint action = 2u;
                if (q0 >= s_len && k0 >= s_len) {
                    if (q_all_same) {
                        const bool match = kv && (kid == q_uniform_id);
                        if (!simd_any(match)) {
                            action = 0u;
                        } else if (full_k && simd_all(match)) {
                            action = 1u;
                        }
                    } else {
                        bool match = false;
                        if (kv) {
                            for (uint qi = 0u; qi < nq; ++qi) {
                                if (s_qids_q[qi] == kid) {
                                    match = true;
                                    break;
                                }
                            }
                        }
                        if (!simd_any(match)) action = 0u;
                    }
                }
                if (lane == 0u) tg_action = action;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint action = tg_action;
            if (action == 0u) continue;
            if (full_k) {
                d1_flash128_load_kv<true>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            } else {
                d1_flash128_load_kv<false>(K, V, k0, T, p.capacity, kv_stride, kv_head_off, simd, lane, Ks, Vs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_has_rows) {
                if (action == 1u) {
                    d1_flash128_step<true>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                           k0, T, s_len, true, is_state_q, row_ok, gr, my_qid, fn, p.scale);
                } else {
                    d1_flash128_step<false>(Q_frag, O_frag, row_max, row_sum, Ks, Vs, s_qids_k,
                                            k0, T, s_len, true, is_state_q, row_ok, gr, my_qid, fn, p.scale);
                }
            }
        }
    }

    if (row_ok) {
        const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
        device float *op = arena + ulong(p.y) + ulong(gr) * ulong(p.ys) + ulong(h) * 128ul;
        if (((p.y & 1u) == 0u) && ((p.ys & 1u) == 0u)) {
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                const float o0 = (row_sum > 0.0f) ? (O_frag[db].thread_elements()[0] * inv_sum) : 0.0f;
                const float o1 = (row_sum > 0.0f) ? (O_frag[db].thread_elements()[1] * inv_sum) : 0.0f;
                *reinterpret_cast<device float2 *>(op + db * 8u + fn) = float2(o0, o1);
            }
        } else {
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                const uint c = db * 8u + fn;
                op[c] = (row_sum > 0.0f) ? (O_frag[db].thread_elements()[0] * inv_sum) : 0.0f;
                op[c + 1u] = (row_sum > 0.0f) ? (O_frag[db].thread_elements()[1] * inv_sum) : 0.0f;
            }
        }
    }
}

// ---- sparse tied-embedding code-slot logits ---------------------------------
// One SIMD group (32 threads) per option pair in meta.
// Computes dot(norm_h[slot_pos, 0..H], embed_row[opt_id, 0..H]) in FP32.
// Supports dense f32/f16/bf16 (bits == 0) and affine-quantized (bits == 4, 8, or general).
//
// Buffers:
//   0: wb (embed weight bytes)
//   1: sb (scales bytes, ignored when bits == 0)
//   2: bb (biases bytes, ignored when bits == 0)
//   3: arena (norm_h at p.x, stride p.xs)
//   4: meta [2 * total_opts] uint32 pairs: (slot_pos, opt_id)
//   5: out [total_opts] float32
//   8: MK params (n = H, m = total_opts)
kernel void mk_d1_code_slot_logits(device const uchar *wb [[buffer(0)]],
                                   device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]],
                                   device const float *arena [[buffer(3)]],
                                   device const uint *meta [[buffer(4)]],
                                   device float *out [[buffer(5)]],
                                   constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tg [[threads_per_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint opt_idx = tgid * (tg / 32u) + simd;
    if (opt_idx >= p.m) return;
    if (p.bits != 0u && p.group == 0u) return;

    const uint slot_pos = meta[ulong(opt_idx) * 2ul + 0ul];
    const uint opt_id = meta[ulong(opt_idx) * 2ul + 1ul];
    device const float *x = arena + ulong(p.x) + ulong(slot_pos) * ulong(p.xs);
    const ulong row_base = ulong(opt_id) * ulong(p.n);

    float acc = 0.0f;
    if (p.bits == 0u) {
        const bool x_aligned4 = ((p.n & 3u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
        if (x_aligned4 && p.dtype == 0u && (p.w & 15u) == 0u) {
            device const float4 *w4 = reinterpret_cast<device const float4 *>(wb + p.w + row_base * 4ul);
            device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
            const uint n4 = p.n >> 2u;
            for (uint j = lane; j < n4; j += 32u) {
                acc += dot(w4[j], x4[j]);
            }
        } else if (x_aligned4 && p.dtype == 1u && (p.w & 7u) == 0u) {
            device const half4 *w4 = reinterpret_cast<device const half4 *>(wb + p.w + row_base * 2ul);
            device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
            const uint n4 = p.n >> 2u;
            for (uint j = lane; j < n4; j += 32u) {
                acc += dot(float4(w4[j]), x4[j]);
            }
        } else if (x_aligned4 && p.dtype == 2u && (p.w & 7u) == 0u) {
            device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(wb + p.w + row_base * 2ul);
            device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
            const uint n4 = p.n >> 2u;
            for (uint j = lane; j < n4; j += 32u) {
                acc += dot(as_type<float4>(uint4(w4[j]) << 16u), x4[j]);
            }
        } else {
            for (uint col = lane; col < p.n; col += 32u) {
                acc += mk_load(wb, p.w, p.dtype, row_base + col) * x[col];
            }
        }
    } else if (p.bits == 4u && (p.n & 1u) == 0u && (p.group & 1u) == 0u && (p.n % p.group) == 0u) {
        const ulong row_off = p.w + ulong(opt_id) * ulong(p.n >> 1u);
        const uint half_n = p.n >> 1u;
        const ulong row_grp = ulong(opt_id) * ulong(p.n / p.group);
        for (uint bidx = lane; bidx < half_n; bidx += 32u) {
            const uint c0 = bidx << 1u;
            const ulong g = row_grp + ulong(c0 / p.group);
            const float sc = mk_load(sb, p.s, p.sdtype, g);
            const float bi = mk_load(bb, p.b, p.bdtype, g);
            const uchar packed = wb[row_off + bidx];
            const float w0 = float(packed & 0x0fu) * sc + bi;
            const float w1 = float(packed >> 4u) * sc + bi;
            acc += w0 * x[c0] + w1 * x[c0 + 1u];
        }
    } else if (p.bits == 8u) {
        for (uint col = lane; col < p.n; col += 32u) {
            const ulong idx = row_base + col;
            const ulong g = idx / ulong(p.group);
            const float code = float(wb[p.w + idx]);
            const float wv = code * mk_load(sb, p.s, p.sdtype, g) + mk_load(bb, p.b, p.bdtype, g);
            acc += wv * x[col];
        }
    } else {
        for (uint col = lane; col < p.n; col += 32u) {
            const ulong idx = row_base + col;
            const ulong g = idx / ulong(p.group);
            const float wv = mk_code(wb, p.w, p.bits, idx) * mk_load(sb, p.s, p.sdtype, g) +
                             mk_load(bb, p.b, p.bdtype, g);
            acc += wv * x[col];
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) out[opt_idx] = acc;
}

// ---- scaled pointer-head logits ---------------------------------------------
// One SIMD group (32 threads) per (p_idx, t) pair.
// out[p_idx * ptr_state_len + t] = dot(norm_h[query_pos[p_idx], 0..H], norm_h[t, 0..H]) * p.scale
// where p.scale = 1.0f / sqrt(float(H)).
//
// Buffers:
//   0: arena (norm_h at p.x, stride p.xs)
//   1: query_pos [p.m] uint32
//   2: out [p.m * p.pad_r] float32
//   8: MK params (n = H, m = ptr_query_pos.len, pad_r = ptr_state_len, scale = 1/sqrt(H))
kernel void mk_d1_pointer_logits(device const float *arena [[buffer(0)]],
                                 device const uint *query_pos [[buffer(1)]],
                                 device float *out [[buffer(2)]],
                                 constant MK &p [[buffer(8)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tg [[threads_per_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const ulong pair_idx = ulong(tgid) * ulong(tg / 32u) + ulong(simd);
    const ulong total_pairs = ulong(p.m) * ulong(p.pad_r);
    if (pair_idx >= total_pairs) return;

    const uint p_idx = uint(pair_idx / ulong(p.pad_r));
    const uint t = uint(pair_idx % ulong(p.pad_r));
    const uint q_row = query_pos[p_idx];

    device const float *qh = arena + ulong(p.x) + ulong(q_row) * ulong(p.xs);
    device const float *kh = arena + ulong(p.x) + ulong(t) * ulong(p.xs);

    float acc = 0.0f;
    if (((p.n & 3u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
        device const float4 *q4 = reinterpret_cast<device const float4 *>(qh);
        device const float4 *k4 = reinterpret_cast<device const float4 *>(kh);
        const uint n4 = p.n >> 2u;
        for (uint j = lane; j < n4; j += 32u) {
            acc += dot(q4[j], k4[j]);
        }
    } else {
        for (uint d = lane; d < p.n; d += 32u) {
            acc += qh[d] * kh[d];
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) out[pair_idx] = acc * p.scale;
}

// ---- scaled pointer-head logits (split prefix norm_h) -----------------------
// One SIMD group (32 threads) per (p_idx, t) pair.
// out[p_idx * ptr_state_len + t] = dot(arena[query_pos[p_idx], 0..H], state_norm_h[t, 0..H]) * p.scale
// where p.scale = 1.0f / sqrt(float(H)).
//
// Buffers:
//   0: arena (query norm_h at p.x, stride p.xs)
//   1: state_norm_h (key norm_h at p.y, stride p.ys)
//   2: query_pos [p.m] uint32
//   3: out [p.m * p.pad_r] float32
//   8: MK params (n = H, m = ptr_query_pos.len, pad_r = ptr_state_len, scale = 1/sqrt(H))
kernel void mk_d1_pointer_logits_split(device const float *arena [[buffer(0)]],
                                       device const float *state_norm_h [[buffer(1)]],
                                       device const uint *query_pos [[buffer(2)]],
                                       device float *out [[buffer(3)]],
                                       constant MK &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint tg [[threads_per_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const ulong pair_idx = ulong(tgid) * ulong(tg / 32u) + ulong(simd);
    const ulong total_pairs = ulong(p.m) * ulong(p.pad_r);
    if (pair_idx >= total_pairs) return;

    const uint p_idx = uint(pair_idx / ulong(p.pad_r));
    const uint t = uint(pair_idx % ulong(p.pad_r));
    const uint q_row = query_pos[p_idx];

    device const float *qh = arena + ulong(p.x) + ulong(q_row) * ulong(p.xs);
    device const float *kh = state_norm_h + ulong(p.y) + ulong(t) * ulong(p.ys);

    float acc = 0.0f;
    if (((p.n & 3u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) &&
        ((p.y & 3u) == 0u) && ((p.ys & 3u) == 0u)) {
        device const float4 *q4 = reinterpret_cast<device const float4 *>(qh);
        device const float4 *k4 = reinterpret_cast<device const float4 *>(kh);
        const uint n4 = p.n >> 2u;
        for (uint j = lane; j < n4; j += 32u) {
            acc += dot(q4[j], k4[j]);
        }
    } else {
        for (uint d = lane; d < p.n; d += 32u) {
            acc += qh[d] * kh[d];
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) out[pair_idx] = acc * p.scale;
}
