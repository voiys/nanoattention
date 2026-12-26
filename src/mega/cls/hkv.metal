// HorizonKV-style NVMe L4 Virtual Attention Metal Kernels (MSL 3.2, Apple Silicon).
// Appended after cls/cls.metal in both lfm_source and source.
// Zero Metal 4 dependencies; scalar [[thread_index_in_threadgroup]] throughout.
//
// Kernels:
//   mk_hkv_pack_blocks  - quantizes evicted 16-token ring blocks to int8 BlockRec + exact floor/ceil BoxRec
//   mk_hkv_pool_q       - builds exact or chunk-pooled Q vectors [q_groups, heads, dim] for box scoring
//   mk_hkv_box_bound    - computes exact UB(q, b) = s_b * (q+ · bmax + q- · bmin) across all blocks
//   mk_hkv_box_topk     - exact deterministic top-K block extraction per (q_group, head)
//   mk_hkv_attention_i8 - fused 8-simdgroup online-softmax over L0 sinks (f32) + L4 paged int8 + L1 hot ring (f32)

// Host mirror: HkvParams in src/mega/gpu.zig (exact 128 bytes).
struct MKHkv {
    uint rows;
    uint row0;
    uint pos;
    uint cold_end;
    uint sink_len;
    uint ring_cap;
    uint heads;
    uint kv_heads;
    uint dim;
    uint q_off;
    uint q_stride;
    uint o_off;
    uint o_stride;
    uint n_blocks;
    uint box_offset;
    uint box_count;
    uint top_k;
    uint q_groups;
    uint paged_max;
    uint evict_start;
    uint evict_blocks;
    uint blk_bytes;
    uint box_bytes;
    uint flags;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
    uint pad4;
    uint pad5;
    uint pad6;
};
static_assert(sizeof(MKHkv) == 128, "MKHkv must match HkvParams in src/mega/gpu.zig");

constant uint MK_HKV_BLOCK_SIZE = 16u;
constant uint MK_HKV_ATT_SIMDS = 8u;

inline bool hkv_is_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

inline half hkv_safe_scale_f16(float amax) {
    if (!(amax > 0.0f) || !hkv_is_finite(amax)) return half(0.0f);
    // Clamp into [2 * half_subnormal_min, half_max] so float(h) never underflows or overflows to +INF.
    float raw = clamp(amax / 127.0f, 1.1920929e-7f, 65504.0f);
    half h = half(raw);
    if (float(h) * 127.0f < amax) {
        ushort bits = as_type<ushort>(h);
        if (bits < 0x7bffu) {
            h = as_type<half>(ushort(bits + 1u));
        }
    }
    return h;
}

// ---- 1. Pack evicted 16-token blocks to int8 BlockRec + exact floor/ceil BoxRec ----
// Grid: (kv_heads * evict_blocks) * 128 threads (4 simdgroups per (kv_head, block)).
// Output layout:
//   out_blk: [g * evict_blocks + b] * blk_bytes
//            (16*D int8 K | 16*D int8 V | 16 half ks | 16 half vs)
//   out_box: [g * evict_blocks + b] * box_bytes
//            (D int8 bmin | D int8 bmax | half bscale | ushort pad)
kernel void mk_hkv_pack_blocks(
    device const float *K_ring [[buffer(0)]],
    device const float *V_ring [[buffer(1)]],
    device uchar *out_blk [[buffer(2)]],
    device uchar *out_box [[buffer(3)]],
    constant MKHkv &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)lid;
    uint total_units = p.kv_heads * p.evict_blocks;
    if (tgid >= total_units || p.dim == 0u || p.dim > 256u) return;

    uint g = tgid / p.evict_blocks;
    uint b = tgid % p.evict_blocks;
    uint D = p.dim;
    uint E = (D + 31u) / 32u;
    uint row_width = p.kv_heads * D;

    ulong out_slot = ulong(p.pad0) + ulong(tgid);
    device uchar *blk_base = out_blk + out_slot * ulong(p.blk_bytes);
    device char *blk_k = (device char *)blk_base;
    device char *blk_v = (device char *)(blk_base + ulong(MK_HKV_BLOCK_SIZE) * D);
    device half *blk_ks = (device half *)(blk_base + ulong(MK_HKV_BLOCK_SIZE) * D * 2u);
    device half *blk_vs = blk_ks + MK_HKV_BLOCK_SIZE;

    threadgroup float tg_min[4][256];
    threadgroup float tg_max[4][256];

    float lmin[8];
    float lmax[8];
    for (uint e = 0u; e < 8u; ++e) {
        lmin[e] = INFINITY;
        lmax[e] = -INFINITY;
    }

    // 4 simdgroups x 4 passes = 16 tokens in the block.
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint bt = simd + 4u * pass;
        uint abs_pos = p.evict_start + b * MK_HKV_BLOCK_SIZE + bt;
        uint slot = abs_pos % p.ring_cap;
        ulong src_off = ulong(slot) * row_width + ulong(g) * D;

        float kv[8];
        float vv[8];
        float amax_k = 0.0f;
        float amax_v = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) {
                float kf = K_ring[src_off + d];
                float vf = V_ring[src_off + d];
                if (!hkv_is_finite(kf)) kf = 0.0f;
                if (!hkv_is_finite(vf)) vf = 0.0f;
                kv[e] = kf;
                vv[e] = vf;
                amax_k = max(amax_k, fabs(kf));
                amax_v = max(amax_v, fabs(vf));
            } else {
                kv[e] = 0.0f;
                vv[e] = 0.0f;
            }
        }
        amax_k = simd_max(amax_k);
        amax_v = simd_max(amax_v);

        half ks_h = hkv_safe_scale_f16(amax_k);
        half vs_h = hkv_safe_scale_f16(amax_v);
        float ksf = float(ks_h);
        float vsf = float(vs_h);
        float inv_k = (ksf > 0.0f) ? (1.0f / ksf) : 0.0f;
        float inv_v = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;

        if (lane == 0u) {
            blk_ks[bt] = ks_h;
            blk_vs[bt] = vs_h;
        }
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) {
                char ki = char(clamp(rint(kv[e] * inv_k), -127.0f, 127.0f));
                char vi = char(clamp(rint(vv[e] * inv_v), -127.0f, 127.0f));
                blk_k[bt * D + d] = ki;
                blk_v[bt * D + d] = vi;
                // Track min/max over exact dequantized int8 keys so UB(q, b) is exact for L4 attention.
                float k_deq = float(ki) * float(ks_h);
                lmin[e] = min(lmin[e], k_deq);
                lmax[e] = max(lmax[e], k_deq);
            }
        }
    }

    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) {
            tg_min[simd][d] = lmin[e];
            tg_max[simd][d] = lmax[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd != 0u) return;

    float cmin[8];
    float cmax[8];
    float b_amax = 0.0f;
    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) {
            float mn = min(min(tg_min[0][d], tg_min[1][d]), min(tg_min[2][d], tg_min[3][d]));
            float mx = max(max(tg_max[0][d], tg_max[1][d]), max(tg_max[2][d], tg_max[3][d]));
            cmin[e] = mn;
            cmax[e] = mx;
            b_amax = max(b_amax, max(fabs(mn), fabs(mx)));
        } else {
            cmin[e] = 0.0f;
            cmax[e] = 0.0f;
        }
    }
    b_amax = simd_max(b_amax);

    half bscale_h = hkv_safe_scale_f16(b_amax);
    float bsf = float(bscale_h);
    float inv_bs = (bsf > 0.0f) ? (1.0f / bsf) : 0.0f;

    device uchar *box_base = out_box + out_slot * ulong(p.box_bytes);
    device char *bmin_out = (device char *)box_base;
    device char *bmax_out = (device char *)(box_base + D);
    device half *bscale_out = (device half *)(box_base + 2u * D);
    device ushort *bpad_out = (device ushort *)(box_base + 2u * D + 2u);

    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) {
            int qlo_i = int(clamp(floor(cmin[e] * inv_bs), -127.0f, 127.0f));
            if (float(qlo_i) * bsf > cmin[e] && qlo_i > -127) qlo_i -= 1;
            int qhi_i = int(clamp(ceil(cmax[e] * inv_bs), -127.0f, 127.0f));
            if (float(qhi_i) * bsf < cmax[e] && qhi_i < 127) qhi_i += 1;
            bmin_out[d] = char(qlo_i);
            bmax_out[d] = char(qhi_i);
        }
    }
    if (lane == 0u) {
        *bscale_out = bscale_h;
        *bpad_out = 0u;
    }
}

// ---- 2. Build exact, temporal-pooled, or hybrid query vectors [q_groups, heads, dim] ----
// Grid: (q_groups * heads * dim) threads.
// flags == 0: exact last `q_groups` rows of [row0 .. row0 + rows).
// flags == 1: pool [row0 .. row0 + rows) into `q_groups` equal temporal means (prefill chunks).
// flags == 2: hybrid query mode: first `q_groups/2` groups pool prefix `[0 .. rows - q_groups/2)`,
//             last `q_groups/2` groups keep exact tail `[rows - q_groups/2 .. rows)` (zero dropped early tokens!).
kernel void mk_hkv_pool_q(
    device const float *arena [[buffer(0)]],
    device float *q_pool [[buffer(1)]],
    constant MKHkv &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.q_groups * p.heads * p.dim;
    if (gid >= total || p.q_groups == 0u || p.rows == 0u) return;

    uint d = gid % p.dim;
    uint rem = gid / p.dim;
    uint h = rem % p.heads;
    uint qg = rem / p.heads;

    uint mode = p.flags & 3u;
    if (mode == 0u || (mode == 2u && p.rows <= p.q_groups)) {
        uint start_r = (p.rows > p.q_groups) ? (p.rows - p.q_groups) : 0u;
        uint r = min(start_r + qg, p.rows - 1u);
        uint row = p.row0 + r;
        float v = arena[p.q_off + ulong(row) * p.q_stride + ulong(h) * p.dim + d];
        q_pool[gid] = v * p.scale;
    } else if (mode == 2u) {
        uint tail_g = max(1u, p.q_groups / 2u);
        uint pool_g = p.q_groups - tail_g;
        uint prefix_rows = p.rows - tail_g;
        if (qg >= pool_g) {
            uint r = prefix_rows + (qg - pool_g);
            uint row = p.row0 + min(r, p.rows - 1u);
            float v = arena[p.q_off + ulong(row) * p.q_stride + ulong(h) * p.dim + d];
            q_pool[gid] = v * p.scale;
        } else {
            uint r0 = (qg * prefix_rows) / max(1u, pool_g);
            uint r1 = ((qg + 1u) * prefix_rows) / max(1u, pool_g);
            if (r1 <= r0) r1 = min(r0 + 1u, prefix_rows);
            float acc = 0.0f;
            for (uint r = r0; r < r1; ++r) {
                uint row = p.row0 + r;
                acc += arena[p.q_off + ulong(row) * p.q_stride + ulong(h) * p.dim + d];
            }
            q_pool[gid] = (acc / float(r1 - r0)) * p.scale;
        }
    } else {
        uint r0 = (qg * p.rows) / p.q_groups;
        uint r1 = ((qg + 1u) * p.rows) / p.q_groups;
        if (r1 <= r0) r1 = min(r0 + 1u, p.rows);
        float acc = 0.0f;
        for (uint r = r0; r < r1; ++r) {
            uint row = p.row0 + r;
            acc += arena[p.q_off + ulong(row) * p.q_stride + ulong(h) * p.dim + d];
        }
        q_pool[gid] = (acc / float(r1 - r0)) * p.scale;
    }
}

// ---- 3. Exact Min-Max Box Upper Bound UB(q, b) across all KV heads & blocks ----
// Grid: ((kv_heads * box_count + 7) / 8) * 256 threads (1 simdgroup per (g, b)).
// box_buf layout: [g * box_stride + b] where box_stride = p.n_blocks (resident) or p.box_count (streamed).
// Pass p.pad0 = box_stride (in blocks per kv_head).
// scores output: [(qg * heads + h) * box_count + b] float.
kernel void mk_hkv_box_bound(
    device const float *q_pool [[buffer(0)]],
    device const uchar *box_buf [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant MKHkv &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint unit = tgid * 8u + simd;
    uint total_units = p.kv_heads * p.box_count;
    if (unit >= total_units || p.dim == 0u || p.dim > 256u) return;

    uint g = unit / p.box_count;
    uint b = unit % p.box_count;
    uint D = p.dim;
    uint E = (D + 31u) / 32u;
    uint n_rep = p.heads / p.kv_heads;
    uint box_stride = (p.pad0 != 0u) ? p.pad0 : p.box_count;
    uint src_off = ((p.flags & 2u) != 0u) ? 0u : p.box_offset;

    ulong box_idx = ulong(g) * ulong(box_stride) + ulong(src_off + b);
    device const uchar *box_base = box_buf + box_idx * ulong(p.box_bytes);
    device const char *bmin_p = (device const char *)box_base;
    device const char *bmax_p = (device const char *)(box_base + D);
    float bscale = float(*(device const half *)(box_base + 2u * D));

    float bmin[8];
    float bmax[8];
    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) {
            bmin[e] = float(bmin_p[d]);
            bmax[e] = float(bmax_p[d]);
        } else {
            bmin[e] = 0.0f;
            bmax[e] = 0.0f;
        }
    }

    for (uint qg = 0u; qg < p.q_groups; ++qg) {
        for (uint rep = 0u; rep < n_rep; ++rep) {
            uint h = g * n_rep + rep;
            device const float *qp = q_pool + (ulong(qg) * p.heads + h) * D;
            float acc = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                uint d = lane + 32u * e;
                if (e < E && d < D) {
                    float qv = qp[d];
                    acc += (qv >= 0.0f) ? (qv * bmax[e]) : (qv * bmin[e]);
                }
            }
            float ub = simd_sum(acc) * bscale;
            if (lane == 0u) {
                scores[(ulong(qg) * p.heads + h) * p.box_count + b] = ub;
            }
        }
    }
}

// ---- 4. Exact deterministic Top-K block extraction per (q_group, head) ----
// Grid: (q_groups * heads) * 256 threads (1 threadgroup per query row/head).
// Mutates scratch `scores` in-place to mask out selected indices across K passes.
kernel void mk_hkv_box_topk(
    device float *scores [[buffer(0)]],
    device uint *cand_ids [[buffer(1)]],
    device float *cand_vals [[buffer(2)]],
    constant MKHkv &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_rows = p.q_groups * p.heads;
    if (tgid >= n_rows || p.box_count == 0u || p.top_k == 0u) return;

    device float *row_sc = scores + ulong(tgid) * p.box_count;
    device uint *out_id = cand_ids + ulong(tgid) * p.top_k;
    device float *out_val = cand_vals + ulong(tgid) * p.top_k;

    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];

    uint k_lim = min(p.top_k, p.box_count);
    for (uint k = 0u; k < k_lim; ++k) {
        float best_v = -FLT_MAX;
        uint best_i = 0xffffffffu;
        for (uint j = lid; j < p.box_count; j += 256u) {
            float v = row_sc[j];
            if (!hkv_is_finite(v)) continue;
            if (v > best_v || (v == best_v && j < best_i)) {
                best_v = v;
                best_i = j;
            }
        }
        // SIMD reduction preserving lowest index on ties.
        #pragma unroll
        for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
            float ov = simd_shuffle_down(best_v, delta);
            uint oi = simd_shuffle_down(best_i, delta);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            tg_val[simd] = best_v;
            tg_idx[simd] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float gv = -FLT_MAX;
            uint gi = 0xffffffffu;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                float sv = tg_val[s];
                uint si = tg_idx[s];
                if (sv > gv || (sv == gv && si < gi)) {
                    gv = sv;
                    gi = si;
                }
            }
            if (gi < p.box_count) {
                row_sc[gi] = -INFINITY;
                if (hkv_is_finite(gv)) {
                    out_id[k] = p.box_offset + gi;
                    out_val[k] = gv;
                } else {
                    out_id[k] = 0xffffffffu;
                    out_val[k] = -INFINITY;
                }
            } else {
                out_id[k] = 0xffffffffu;
                out_val[k] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        for (uint k = k_lim; k < p.top_k; ++k) {
            out_id[k] = 0xffffffffu;
            out_val[k] = -INFINITY;
        }
    }
}

// ---- 5. Fused 8-simdgroup online-softmax attention over L0 + L4 (int8) + L1 ----
// Grid: (rows * heads) * 256 threads.
// Strictly disjoint intervals:
//   L0: [0, sink_len)                     from sink_k / sink_v (f32)
//   L4: paged_cnt[kvh] * 16 cold tokens   from l4_stage (int8 BlockRec, all pos < cold_end)
//   L1: [cold_end, pos + row]             from K_ring / V_ring (f32, slot = t % ring_cap)
kernel void mk_hkv_attention_i8(
    device float *arena [[buffer(0)]],
    device const float *K_ring [[buffer(1)]],
    device const float *V_ring [[buffer(2)]],
    device const float *sink_k [[buffer(3)]],
    device const float *sink_v [[buffer(4)]],
    device const uchar *l4_stage [[buffer(5)]],
    device const uint *l4_counts [[buffer(6)]],
    constant MKHkv &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float maxes[MK_HKV_ATT_SIMDS];
    threadgroup float sums[MK_HKV_ATT_SIMDS];
    threadgroup float outs[MK_HKV_ATT_SIMDS][256];

    uint r = tgid / p.heads;
    uint h = tgid % p.heads;
    if (r >= p.rows || p.dim == 0u || p.dim > 256u) return;

    uint row = p.row0 + r;
    uint abs_pos = p.pos + row;
    uint kvh = h / (p.heads / p.kv_heads);
    uint D = p.dim;
    uint E = (D + 31u) / 32u;
    uint row_width = p.kv_heads * D;

    float q[8], o[8];
    device const float *qp = arena + p.q_off + ulong(row) * p.q_stride + ulong(h) * D;
    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        q[e] = (e < E && d < D) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    // Tier 1: L0 Sinks [0, sink_len) (only active when cold_end > 0, i.e. n_blocks > 0)
    uint n_sk = (p.cold_end > 0u) ? min(p.sink_len, abs_pos + 1u) : 0u;
    for (uint t = simd; t < n_sk; t += MK_HKV_ATT_SIMDS) {
        ulong base = ulong(t) * row_width + ulong(kvh) * D;
        float dot = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) dot += q[e] * sink_k[base + d];
        }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = (l > 0.0f) ? metal::precise::exp(m - nm) : 0.0f;
        float es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) o[e] = o[e] * f + es * sink_v[base + d];
        }
    }

    // Tier 2: L4 Paged Cold int8 Blocks (all tokens strictly in [sink_len, cold_end) <= abs_pos)
    uint n_paged = (p.cold_end > 0u) ? min(l4_counts[kvh], p.paged_max) : 0u;
    ulong kv_stage_base = ulong(kvh) * ulong(p.paged_max) * ulong(p.blk_bytes);
    for (uint bi = simd; bi < n_paged; bi += MK_HKV_ATT_SIMDS) {
        device const uchar *blk_base = l4_stage + kv_stage_base + ulong(bi) * ulong(p.blk_bytes);
        device const char *blk_k = (device const char *)blk_base;
        device const char *blk_v = (device const char *)(blk_base + ulong(MK_HKV_BLOCK_SIZE) * D);
        device const half *blk_ks = (device const half *)(blk_base + ulong(MK_HKV_BLOCK_SIZE) * D * 2u);
        device const half *blk_vs = blk_ks + MK_HKV_BLOCK_SIZE;

        for (uint bt = 0u; bt < MK_HKV_BLOCK_SIZE; ++bt) {
            float ks = float(blk_ks[bt]);
            float dot = 0.0f;
            ulong toff = ulong(bt) * D;
            for (uint e = 0u; e < 8u; ++e) {
                uint d = lane + 32u * e;
                if (e < E && d < D) dot += q[e] * float(blk_k[toff + d]);
            }
            dot = simd_sum(dot) * ks;
            float vs = float(blk_vs[bt]);
            float nm = max(m, dot);
            float f = (l > 0.0f) ? metal::precise::exp(m - nm) : 0.0f;
            float es = metal::precise::exp(dot - nm);
            float wv = es * vs;
            m = nm;
            l = l * f + es;
            for (uint e = 0u; e < 8u; ++e) {
                uint d = lane + 32u * e;
                if (e < E && d < D) o[e] = o[e] * f + wv * float(blk_v[toff + d]);
            }
        }
    }

    // Tier 3: L1 Hot GPU Ring [l1_start, abs_pos] (exact f32, modulo ring_cap)
    uint l1_start = p.cold_end;
    for (uint t = l1_start + simd; t <= abs_pos; t += MK_HKV_ATT_SIMDS) {
        ulong base = ulong(t % p.ring_cap) * row_width + ulong(kvh) * D;
        float dot = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) dot += q[e] * K_ring[base + d];
        }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = (l > 0.0f) ? metal::precise::exp(m - nm) : 0.0f;
        float es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) o[e] = o[e] * f + es * V_ring[base + d];
        }
    }

    // Merge 8 simdgroups across the threadgroup.
    if (lane == 0u) {
        maxes[simd] = m;
        sums[simd] = l;
    }
    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M = -INFINITY;
    for (uint s = 0u; s < MK_HKV_ATT_SIMDS; ++s) {
        if (sums[s] > 0.0f && maxes[s] > M) M = maxes[s];
    }
    float total = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0u; s < MK_HKV_ATT_SIMDS; ++s) {
        float f = (sums[s] > 0.0f) ? metal::precise::exp(maxes[s] - M) : 0.0f;
        total += sums[s] * f;
        for (uint e = 0u; e < 8u; ++e) {
            uint d = lane + 32u * e;
            if (e < E && d < D) acc[e] += outs[s][d] * f;
        }
    }
    float inv_tot = (total > 0.0f) ? (1.0f / total) : 0.0f;
    device float *out = arena + p.o_off + ulong(row) * p.o_stride + ulong(h) * D;
    for (uint e = 0u; e < 8u; ++e) {
        uint d = lane + 32u * e;
        if (e < E && d < D) out[d] = acc[e] * inv_tot;
    }
}
