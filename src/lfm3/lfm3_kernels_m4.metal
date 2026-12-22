// MSL 4.0 Metal 4 MPP (NAX) kernel suite for LFM3-1.7B, LFM3-VL-2B, and DFlash2 on Apple10 / M5 Ultra.
//
// Buffer ABI (FireLang):
//   - Data buffers strictly [[buffer(0)]]..[[buffer(10)]].
//   - struct LfmParams { uint u[64]; }; ALWAYS bound at [[buffer(11)]].
//
// Launch summary (1D grids of threadgroups; metal dispatchThreadgroups):
//   1. lfm_m4_q4_g64_nax_16x64_sk4 : grid = ceil(M/16)*ceil(N/64)*SK,  tg = 128, TG = 16,384 B
//   2. lfm_m4_q4_g64_nax_32x64     : grid = ceil(M/32)*ceil(N/64),     tg = 128, TG = 16,384 B
//   3. lfm_m4_q4_g64_nax_64x64     : grid = ceil(M/64)*ceil(N/64),     tg = 128, TG = 16,384 B
//   4. lfm_m4_q4_g64_nax_128x64_8sg: grid = ceil(M/128)*ceil(N/64),    tg = 256, TG = 16,384 B
//   5. lfm_m4_q4_g32_nax_16x64_sk4 : grid = ceil(M/16)*ceil(N/64)*SK,  tg = 128, TG = 16,384 B
//   6. lfm_m4_q4_g32_nax_32x64     : grid = ceil(M/32)*ceil(N/64),     tg = 128, TG = 16,384 B
//   7. lfm_m4_q4_g32_nax_64x64     : grid = ceil(M/64)*ceil(N/64),     tg = 128, TG = 16,384 B
//   8. lfm_m4_q4_g32_nax_128x64_8sg: grid = ceil(M/128)*ceil(N/64),    tg = 256, TG = 16,384 B
//   9. lfm_m4_q8_g32_nax_16x64_sk4 : grid = ceil(M/16)*ceil(N/64)*SK,  tg = 128, TG = 16,384 B
//  10. lfm_m4_q8_g32_nax_64x64     : grid = ceil(M/64)*ceil(N/64),     tg = 128, TG = 16,384 B
//  11. lfm_m4_sk_reduce            : grid = ceil(M*N/256),             tg = 256, TG =      0 B
//  12. lfm_m4_bf16_nax_16x64_sk4   : grid = ceil(M/16)*ceil(N/64)*SK,  tg = 128, TG =      0 B
//  13. lfm_m4_bf16_nax_64x64       : grid = ceil(M/64)*ceil(N/64),     tg = 128, TG =      0 B
//  14. lfm_m4_attn_cascade_pfx_gqa4: grid = ceil(B/16)*nKv*(nH/(nKv*4))*SK, tg = 128, TG = 24,576 B
//  15. lfm_m4_attn_cascade_pfx_reduce: grid = B*nH,                    tg =  32, TG =      0 B
//
// Notes:
//   - All Q4/Q8/BF16 GEMMs require (K & 63) == 0 and guard M, N tails safely.
//   - Split-K kernels partition K in 64-element tile units and explicitly zero empty shards.
//   - Cascade prefix attention uses natural-log base e (metal::precise::exp) and outputs
//     unnormalized partial/merged numerators (partO / pfxO) paired with (m, l) in (partML / pfxML).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct LfmParams {
    uint u[64];
};

// ============================================================================
// Shared helpers
// ============================================================================

inline float lfm_m4_bf16_bits_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float lfm_m4_ld_bf16_u(const device uchar *p, ulong off) {
    const ushort b = ushort(p[off]) | (ushort(p[off + 1ul]) << 8u);
    return lfm_m4_bf16_bits_to_f32(b);
}

inline float lfm_m4_ld_bf16_al2(const device uchar *p, ulong off) {
    return lfm_m4_bf16_bits_to_f32(*reinterpret_cast<const device ushort *>(p + off));
}

inline uint lfm_m4_ld_u32(const device uchar *wb, ulong off) {
    return uint(wb[off]) | (uint(wb[off + 1ul]) << 8u) |
           (uint(wb[off + 2ul]) << 16u) | (uint(wb[off + 3ul]) << 24u);
}

inline void lfm_m4_swizzle(uint tgid, uint m_tiles, uint n_tiles, thread uint &tm, thread uint &tn) {
    constexpr uint GROUP_M = 8u;
    if (m_tiles < 4u) {
        tn = tgid % n_tiles;
        tm = tgid / n_tiles;
        return;
    }
    const uint panel_tiles = GROUP_M * n_tiles;
    const uint panel = tgid / panel_tiles;
    const uint first_m = panel * GROUP_M;
    const uint group_m = min(GROUP_M, m_tiles - first_m);
    const uint in_panel = tgid - panel * panel_tiles;
    tm = first_m + (in_panel % group_m);
    tn = in_panel / group_m;
}

inline void lfm_m4_unpack_q4_8(uint vw, float sw, float bw, thread bfloat4 &lo, thread bfloat4 &hi) {
    const float4 q0 = float4(
        float(vw & 0xfu), float((vw >> 4u) & 0xfu),
        float((vw >> 8u) & 0xfu), float((vw >> 12u) & 0xfu));
    const float4 q1 = float4(
        float((vw >> 16u) & 0xfu), float((vw >> 20u) & 0xfu),
        float((vw >> 24u) & 0xfu), float((vw >> 28u) & 0xfu));
    lo = bfloat4(fma(q0, sw, bw));
    hi = bfloat4(fma(q1, sw, bw));
}

inline bfloat4 lfm_m4_unpack_q8_4(uint vw, float sw, float bw) {
    const float4 q = float4(
        float(vw & 0xffu), float((vw >> 8u) & 0xffu),
        float((vw >> 16u) & 0xffu), float(vw >> 24u));
    return bfloat4(fma(q, sw, bw));
}

template <bool W_AL8>
inline void lfm_m4_unpack_q4_row32(
    const device uchar *wptr,
    ulong kt_byte_off,
    float sw,
    float bw,
    threadgroup bfloat4 *wdst) {
    uint4 packed;
    if (W_AL8) {
        const uint2 p0 = *reinterpret_cast<const device uint2 *>(wptr + kt_byte_off);
        const uint2 p1 = *reinterpret_cast<const device uint2 *>(wptr + kt_byte_off + 8ul);
        packed = uint4(p0, p1);
    } else {
        packed = uint4(
            lfm_m4_ld_u32(wptr, kt_byte_off + 0ul),
            lfm_m4_ld_u32(wptr, kt_byte_off + 4ul),
            lfm_m4_ld_u32(wptr, kt_byte_off + 8ul),
            lfm_m4_ld_u32(wptr, kt_byte_off + 12ul));
    }
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        bfloat4 lo, hi;
        lfm_m4_unpack_q4_8(packed[w], sw, bw, lo, hi);
        wdst[w * 2u + 0u] = lo;
        wdst[w * 2u + 1u] = hi;
    }
}

template <bool W_AL8>
inline void lfm_m4_unpack_q4_row16(
    const device uchar *wptr,
    ulong kt_byte_off,
    float sw,
    float bw,
    threadgroup bfloat4 *wdst) {
    const uint2 pk = W_AL8
        ? *reinterpret_cast<const device uint2 *>(wptr + kt_byte_off)
        : uint2(
            lfm_m4_ld_u32(wptr, kt_byte_off + 0ul),
            lfm_m4_ld_u32(wptr, kt_byte_off + 4ul));
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
        bfloat4 lo, hi;
        lfm_m4_unpack_q4_8(pk[w], sw, bw, lo, hi);
        wdst[w * 2u + 0u] = lo;
        wdst[w * 2u + 1u] = hi;
    }
}

template <bool W_AL8>
inline void lfm_m4_unpack_q8_row32(
    const device uchar *wptr,
    ulong kt_byte_off,
    float sw,
    float bw,
    threadgroup bfloat4 *wdst) {
    if (W_AL8) {
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 4u; ++p) {
            const uint2 pk = *reinterpret_cast<const device uint2 *>(wptr + kt_byte_off + ulong(p) * 8ul);
            wdst[p * 2u + 0u] = lfm_m4_unpack_q8_4(pk.x, sw, bw);
            wdst[p * 2u + 1u] = lfm_m4_unpack_q8_4(pk.y, sw, bw);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            const uint vw = lfm_m4_ld_u32(wptr, kt_byte_off + ulong(w) * 4ul);
            wdst[w] = lfm_m4_unpack_q8_4(vw, sw, bw);
        }
    }
}

// ============================================================================
// 1 & 2. Double-buffered TG-shared Q4 NAX (g=64 for LFM3-1.7B, g=32 for VL-2B)
//   Non-SK: buf0=X_bf16[M,K], buf1=W, buf2=S(bf16), buf3=B(bf16), buf4=dst(f32 [M,N])
//           u0=M, u1=N, u2=K
//   SK:     buf0=X_bf16[M,K], buf1=W, buf2=S(bf16), buf3=B(bf16), buf4=partials(f32 [SK,M,N])
//           u0=M, u1=N, u2=K, u3=SK (typ 4; any SK >= 1 supported)
//   TG memory: Ws0[64*64] + Ws1[64*64] bfloat = 16,384 B (16 KiB)
// ============================================================================

template <uint BM, uint NSG, bool G32, bool W_AL8, bool SPLIT_K>
inline void lfm_m4_q4_nax_tg_impl(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant LfmParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint SK = SPLIT_K ? p.u[3] : 1u;
    if (M == 0u || N == 0u || K == 0u || SK == 0u || (K & 63u) != 0u) return;
    if (((ulong)X & 1ul) != 0ul) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6u;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = SPLIT_K ? (tgid / mn_tiles) : 0u;
    const uint tile_id = SPLIT_K ? (tgid - sk * mn_tiles) : tgid;

    uint tm = 0u, tn = 0u;
    lfm_m4_swizzle(tile_id, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint n_kt = K >> 6u;
    const uint kt_per = SPLIT_K ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = SPLIT_K ? (sk * kt_per) : 0u;
    const uint kt1 = SPLIT_K ? min(kt0 + kt_per, n_kt) : n_kt;
    const ulong sk_base = SPLIT_K ? (ulong(sk) * ulong(M) * ulong(N)) : 0ul;

    if (kt0 >= kt1) {
        const uint rows_t = min(BM, M - m0);
        const uint cols_t = min(64u, N - n0);
        for (uint i = lid; i < rows_t * cols_t; i += NSG * 32u) {
            const uint lr = i / cols_t;
            const uint lc = i - lr * cols_t;
            dst[sk_base + ulong(m0 + lr) * ulong(N) + ulong(n0 + lc)] = 0.0f;
        }
        return;
    }

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint groups = G32 ? (K >> 5u) : n_kt;
    const ulong rb = ulong(K >> 1u);
    const uint wr = (NSG == 8u) ? (lid >> 2u) : (lid >> 1u);
    const uint wc = (NSG == 8u) ? (lid & 3u) : (lid & 1u);
    const uint gn = min(n0 + wr, N - 1u);
    const device uchar *wptr = W + ulong(gn) * rb + ulong(wc * ((NSG == 8u) ? 8u : 16u));
    const ulong sb_base = ulong(gn) * ulong(groups) * 2ul;
    const uint dst_off = wr * 64u + wc * ((NSG == 8u) ? 16u : 32u);
    const uint g_sub = G32 ? ((NSG == 8u) ? (wc >> 1u) : wc) : 0u;

    auto ld_grp = [&](uint kt, threadgroup bfloat *wnxt) {
        const uint g_idx = G32 ? ((kt << 1u) + g_sub) : kt;
        const ulong goff = ulong(g_idx) * 2ul;
        const float sw = W_AL8 ? lfm_m4_ld_bf16_al2(S, sb_base + goff) : lfm_m4_ld_bf16_u(S, sb_base + goff);
        const float bw = W_AL8 ? lfm_m4_ld_bf16_al2(B, sb_base + goff) : lfm_m4_ld_bf16_u(B, sb_base + goff);
        const ulong wb = ulong(kt) * 32ul;
        threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(wnxt + dst_off);
        if constexpr (NSG == 8u) {
            lfm_m4_unpack_q4_row16<W_AL8>(wptr, wb, sw, bw, wd);
        } else {
            lfm_m4_unpack_q4_row32<W_AL8>(wptr, wb, sw, bw, wd);
        }
    };

    ld_grp(kt0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kt_count = kt1 - kt0;
    for (uint i = 0u; i < kt_count; ++i) {
        const uint kt = kt0 + i;
        if (i + 1u < kt_count) {
            ld_grp(kt + 1u, (((i + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        }
        auto sX = tX.slice(int(kt << 6u), 0);
        if ((i & 1u) == 0u) op.run(sX, tWs0, acc);
        else                op.run(sX, tWs1, acc);
        if (i + 1u < kt_count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            dst[sk_base + ulong(row) * ulong(N) + ulong(col)] = acc[i];
        }
    }
}

template <uint BM, uint NSG, bool G32, bool SPLIT_K>
inline void lfm_m4_q4_nax_tg_dispatch(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant LfmParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const bool w_al8 =
        (((ulong)W & 7ul) == 0ul) && (((ulong)S & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    if (w_al8) lfm_m4_q4_nax_tg_impl<BM, NSG, G32, true, SPLIT_K>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
    else       lfm_m4_q4_nax_tg_impl<BM, NSG, G32, false, SPLIT_K>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// ---- 1. Q4 g=64 NAX (LFM3-1.7B) ----

// grid = ceil(M/16) * ceil(N/64) * SK, tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K, u3=SK
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g64_nax_16x64_sk4(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *partials [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<16u, 4u, false, true>(X, W, S, B, partials, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/32) * ceil(N/64), tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g64_nax_32x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<32u, 4u, false, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/64) * ceil(N/64), tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g64_nax_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<64u, 4u, false, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/128) * ceil(N/64), tg = 256, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(256)]] void lfm_m4_q4_g64_nax_128x64_8sg(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<128u, 8u, false, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// ---- 2. Q4 g=32 NAX (LFM3-VL-2B) ----

// grid = ceil(M/16) * ceil(N/64) * SK, tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K, u3=SK
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g32_nax_16x64_sk4(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *partials [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<16u, 4u, true, true>(X, W, S, B, partials, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/32) * ceil(N/64), tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g32_nax_32x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<32u, 4u, true, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/64) * ceil(N/64), tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q4_g32_nax_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<64u, 4u, true, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/128) * ceil(N/64), tg = 256, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(256)]] void lfm_m4_q4_g32_nax_128x64_8sg(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q4_nax_tg_dispatch<128u, 8u, true, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// ============================================================================
// 3. Double-buffered TG-shared Q8 g=32 NAX (VL-2B tied embed_tokens / lm_head)
//   Non-SK: buf0=X_bf16[M,K], buf1=W(uchar [N,K]), buf2=S(bf16), buf3=B(bf16), buf4=dst(f32 [M,N])
//           u0=M, u1=N, u2=K
//   SK:     buf0=X_bf16[M,K], buf1=W(uchar [N,K]), buf2=S(bf16), buf3=B(bf16), buf4=partials(f32 [SK,M,N])
//           u0=M, u1=N, u2=K, u3=SK (any SK >= 1 supported)
//   TG memory: Ws0[64*64] + Ws1[64*64] bfloat = 16,384 B (16 KiB), 4 SGs (tg = 128)
// ============================================================================

template <uint BM, bool W_AL8, bool SPLIT_K>
inline void lfm_m4_q8_g32_nax_tg_impl(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant LfmParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint SK = SPLIT_K ? p.u[3] : 1u;
    if (M == 0u || N == 0u || K == 0u || SK == 0u || (K & 63u) != 0u) return;
    if (((ulong)X & 1ul) != 0ul) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6u;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = SPLIT_K ? (tgid / mn_tiles) : 0u;
    const uint tile_id = SPLIT_K ? (tgid - sk * mn_tiles) : tgid;

    uint tm = 0u, tn = 0u;
    lfm_m4_swizzle(tile_id, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint n_kt = K >> 6u;
    const uint kt_per = SPLIT_K ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = SPLIT_K ? (sk * kt_per) : 0u;
    const uint kt1 = SPLIT_K ? min(kt0 + kt_per, n_kt) : n_kt;
    const ulong sk_base = SPLIT_K ? (ulong(sk) * ulong(M) * ulong(N)) : 0ul;

    if (kt0 >= kt1) {
        const uint rows_t = min(BM, M - m0);
        const uint cols_t = min(64u, N - n0);
        for (uint i = lid; i < rows_t * cols_t; i += 128u) {
            const uint lr = i / cols_t;
            const uint lc = i - lr * cols_t;
            dst[sk_base + ulong(m0 + lr) * ulong(N) + ulong(n0 + lc)] = 0.0f;
        }
        return;
    }

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint groups = K >> 5u;
    const ulong rb = ulong(K);
    const uint wr = lid >> 1u;
    const uint wc = lid & 1u;
    const uint gn = min(n0 + wr, N - 1u);
    const device uchar *wptr = W + ulong(gn) * rb + ulong(wc * 32u);
    const ulong sb_base = ulong(gn) * ulong(groups) * 2ul;
    const uint dst_off = wr * 64u + wc * 32u;

    auto ld_grp = [&](uint kt, threadgroup bfloat *wnxt) {
        const uint g_idx = (kt << 1u) + wc;
        const ulong goff = ulong(g_idx) * 2ul;
        const float sw = W_AL8 ? lfm_m4_ld_bf16_al2(S, sb_base + goff) : lfm_m4_ld_bf16_u(S, sb_base + goff);
        const float bw = W_AL8 ? lfm_m4_ld_bf16_al2(B, sb_base + goff) : lfm_m4_ld_bf16_u(B, sb_base + goff);
        const ulong wb = ulong(kt) * 64ul;
        threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(wnxt + dst_off);
        lfm_m4_unpack_q8_row32<W_AL8>(wptr, wb, sw, bw, wd);
    };

    ld_grp(kt0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kt_count = kt1 - kt0;
    for (uint i = 0u; i < kt_count; ++i) {
        const uint kt = kt0 + i;
        if (i + 1u < kt_count) {
            ld_grp(kt + 1u, (((i + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        }
        auto sX = tX.slice(int(kt << 6u), 0);
        if ((i & 1u) == 0u) op.run(sX, tWs0, acc);
        else                op.run(sX, tWs1, acc);
        if (i + 1u < kt_count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            dst[sk_base + ulong(row) * ulong(N) + ulong(col)] = acc[i];
        }
    }
}

template <uint BM, bool SPLIT_K>
inline void lfm_m4_q8_g32_nax_tg_dispatch(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant LfmParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const bool w_al8 =
        (((ulong)W & 7ul) == 0ul) && (((ulong)S & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    if (w_al8) lfm_m4_q8_g32_nax_tg_impl<BM, true, SPLIT_K>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
    else       lfm_m4_q8_g32_nax_tg_impl<BM, false, SPLIT_K>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/16) * ceil(N/64) * SK, tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K, u3=SK
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q8_g32_nax_16x64_sk4(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *partials [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q8_g32_nax_tg_dispatch<16u, true>(X, W, S, B, partials, p, tgid, lid, Ws0, Ws1);
}

// grid = ceil(M/64) * ceil(N/64), tg = 128, TG = 16,384 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_q8_g32_nax_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    lfm_m4_q8_g32_nax_tg_dispatch<64u, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// ============================================================================
// 4. Split-K reduction
//   buf0=partials(f32 [SK, M, N]), buf1=dst(f32 [M, N])
//   u0=M, u1=N, u2=SK
//   grid = ceil(M * N / 256), tg = 256, TG = 0 B
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void lfm_m4_sk_reduce(
    const device float *partials [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant LfmParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint SK = p.u[2];
    if (M == 0u || N == 0u || SK == 0u) return;

    const ulong plane = ulong(M) * ulong(N);
    const ulong idx = ulong(gid);
    if (idx >= plane) return;

    float sum = 0.0f;
    for (uint sk = 0u; sk < SK; ++sk) {
        sum += partials[ulong(sk) * plane + idx];
    }
    dst[idx] = sum;
}

// ============================================================================
// 5. BF16 NAX (DFlash2 drafter fc + 5 layers; zero TG staging)
//   Non-SK: buf0=X_bf16[M,K], buf1=W_bf16[N,K], buf2=dst(f32 [M,N])
//           u0=M, u1=N, u2=K
//   SK:     buf0=X_bf16[M,K], buf1=W_bf16[N,K], buf2=partials(f32 [SK,M,N])
//           u0=M, u1=N, u2=K, u3=SK (any SK >= 1 supported)
//   TG memory: 0 B, 4 SGs (tg = 128)
// ============================================================================

template <uint BM, bool SPLIT_K>
inline void lfm_m4_bf16_nax_impl(
    const device bfloat *X,
    const device bfloat *W,
    device float *dst,
    constant LfmParams &p,
    uint tgid,
    uint lid) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint SK = SPLIT_K ? p.u[3] : 1u;
    if (M == 0u || N == 0u || K == 0u || SK == 0u || (K & 63u) != 0u) return;
    if ((((ulong)X & 1ul) != 0ul) || (((ulong)W & 1ul) != 0ul)) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6u;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = SPLIT_K ? (tgid / mn_tiles) : 0u;
    const uint tile_id = SPLIT_K ? (tgid - sk * mn_tiles) : tgid;

    uint tm = 0u, tn = 0u;
    lfm_m4_swizzle(tile_id, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint n_kt = K >> 6u;
    const uint kt_per = SPLIT_K ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = SPLIT_K ? (sk * kt_per) : 0u;
    const uint kt1 = SPLIT_K ? min(kt0 + kt_per, n_kt) : n_kt;
    const ulong sk_base = SPLIT_K ? (ulong(sk) * ulong(M) * ulong(N)) : 0ul;

    if (kt0 >= kt1) {
        const uint rows_t = min(BM, M - m0);
        const uint cols_t = min(64u, N - n0);
        for (uint i = lid; i < rows_t * cols_t; i += 128u) {
            const uint lr = i / cols_t;
            const uint lc = i - lr * cols_t;
            dst[sk_base + ulong(m0 + lr) * ulong(N) + ulong(n0 + lc)] = 0.0f;
        }
        return;
    }

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + ulong(m0) * ulong(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W + ulong(n0) * ulong(K), dextents<int32_t, 2>(int(K), int(N - n0)));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tx0 = tX.slice(0, 0);
    auto tw0 = tW.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint kt = kt0; kt < kt1; ++kt) {
        const int k_off = int(kt << 6u);
        auto sX = tX.slice(k_off, 0);
        auto sW = tW.slice(k_off, 0);
        op.run(sX, sW, acc);
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            dst[sk_base + ulong(row) * ulong(N) + ulong(col)] = acc[i];
        }
    }
}

// grid = ceil(M/16) * ceil(N/64) * SK, tg = 128, TG = 0 B
// u0=M, u1=N, u2=K, u3=SK
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_bf16_nax_16x64_sk4(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device float *partials [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    lfm_m4_bf16_nax_impl<16u, true>(X, W, partials, p, tgid, lid);
}

// grid = ceil(M/64) * ceil(N/64), tg = 128, TG = 0 B
// u0=M, u1=N, u2=K
[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_bf16_nax_64x64(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    lfm_m4_bf16_nax_impl<64u, false>(X, W, dst, p, tgid, lid);
}

// ============================================================================
// 6. NAX Cascade Shared-Prefix Attention (GQA-4, D=128)
//   4 SGs/TG: each SG owns 1 Q head in a 4-head GQA group sharing 1 KV head,
//   processing up to 16 batch rows per TG (64 Q rows total reusing each K/V tile).
//   Online softmax uses metal::precise::exp (natural-log domain, base e).
//   buf0=q(f32 [B,nH,128]), buf1=pfxK(f32), buf2=pfxV(f32),
//   buf3=partO(f32 [B,nH,SK,128]), buf4=partML(f32 [B,nH,SK,2])
//   u0=B, u1=nH(16), u2=nKv(4), u3=pfxLen, u4=pfxCap, u5=as_bits(scale),
//   u6=SK, u7=pfxLayerOff(elem)
//   grid = ceil(B/16) * nKv * (nH / (nKv * 4)) * SK, tg = 128
//   TG memory: Qs[4*16*128] (16,384 B) + KVs[32*128] (8,192 B) = 24,576 B
// ============================================================================

inline void lfm_m4_load_f32_to_bf16_kv_32x128(
    const device float *kv_base,
    uint c0,
    uint pfxLen,
    uint pfxCap,
    uint kvDim,
    uint kvh,
    bool kv_al16,
    uint lid,
    threadgroup bfloat *KVs) {
    const ulong kv_head = ulong(kvh) * 128ul;
    const ulong kv_stride = ulong(kvDim);
    for (uint i = lid; i < 32u * 32u; i += 128u) {
        const uint j = i >> 5u;
        const uint c4 = i & 31u;
        const uint key = c0 + j;
        bfloat4 v = bfloat4(bfloat(0.0f));
        if (key < pfxLen) {
            const uint slot = (key < pfxCap) ? key : (key % pfxCap);
            const device float *kp = kv_base + ulong(slot) * kv_stride + kv_head + ulong(c4 * 4u);
            if (kv_al16) {
                v = bfloat4(*reinterpret_cast<const device float4 *>(kp));
            } else {
                v = bfloat4(float4(kp[0], kp[1], kp[2], kp[3]));
            }
        }
        *reinterpret_cast<threadgroup bfloat4 *>(KVs + j * 128u + c4 * 4u) = v;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void lfm_m4_attn_cascade_pfx_gqa4(
    const device float *q_buf [[buffer(0)]],
    const device float *pfxK [[buffer(1)]],
    const device float *pfxV [[buffer(2)]],
    device float *partO [[buffer(3)]],
    device float2 *partML [[buffer(4)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint B = p.u[0];
    const uint nH = p.u[1];
    const uint nKv = p.u[2];
    const uint pfxLen = p.u[3];
    const uint pfxCap = p.u[4];
    const float scale = as_type<float>(p.u[5]);
    const uint SK = p.u[6];
    const ulong pfxLayerOff = ulong(p.u[7]);

    if (B == 0u || nH == 0u || nKv == 0u || (nH % (nKv * 4u)) != 0u || SK == 0u) return;
    if (pfxLen > 0u && pfxCap == 0u) return;

    const uint gqa = nH / nKv;
    const uint qg_per_kv = gqa >> 2u;
    const uint b_blks = (B + 15u) >> 4u;
    const uint per_bblk = nKv * qg_per_kv * SK;
    if (tgid >= b_blks * per_bblk) return;

    const uint b_blk = tgid / per_bblk;
    const uint rem0 = tgid - b_blk * per_bblk;
    const uint sp = rem0 % SK;
    const uint tmp = rem0 / SK;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint b0 = b_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (b0 >= B || kvh >= nKv || qg >= qg_per_kv || sp >= SK) return;

    const uint n_blks = (pfxLen + 31u) >> 5u;
    const uint per_sp = (n_blks + SK - 1u) / SK;
    const uint kb_start = sp * per_sp;
    const uint kb_end = min(n_blks, kb_start + per_sp);

    if (kb_start >= kb_end) {
        const uint r_cnt = min(16u, B - b0);
        const uint d0 = lane * 4u;
        for (uint r = 0u; r < r_cnt; ++r) {
            const ulong off = (ulong(b0 + r) * ulong(nH) + ulong(h)) * ulong(SK) + ulong(sp);
            if (lane == 0u) partML[off] = float2(-INFINITY, 0.0f);
            device float *op = partO + off * 128ul + ulong(d0);
            op[0] = 0.0f;
            op[1] = 0.0f;
            op[2] = 0.0f;
            op[3] = 0.0f;
        }
        return;
    }

    alignas(16) threadgroup bfloat Qs[4u * 16u * 128u];
    alignas(16) threadgroup bfloat KVs[32u * 128u];

    const bool q_al16 = ((ulong)q_buf & 15ul) == 0ul;
    const ulong q_row_stride = ulong(nH) * 128ul;
    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u;
        const uint rem = i & 511u;
        const uint r = rem >> 5u;
        const uint c4 = rem & 31u;
        const uint b = b0 + r;
        bfloat4 qv = bfloat4(bfloat(0.0f));
        if (b < B) {
            const uint qh = kvh * gqa + qg * 4u + qsg;
            const device float *qp = q_buf + ulong(b) * q_row_stride + ulong(qh) * 128ul + ulong(c4 * 4u);
            if (q_al16) {
                qv = bfloat4(*reinterpret_cast<const device float4 *>(qp));
            } else {
                qv = bfloat4(float4(qp[0], qp[1], qp[2], qp[3]));
            }
        }
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        KVs, dextents<int32_t, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;
    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    auto ct_p = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_p)>, decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) ct_o[i] = 0.0f;
    }

    const uint kvDim = nKv * 128u;
    const device float *k_base = pfxK + pfxLayerOff;
    const device float *v_base = pfxV + pfxLayerOff;
    const bool k_al16 = ((ulong)k_base & 15ul) == 0ul;
    const bool v_al16 = ((ulong)v_base & 15ul) == 0ul;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = kb * 32u;

        lfm_m4_load_f32_to_bf16_kv_32x128(k_base, c0, pfxLen, pfxCap, kvDim, kvh, k_al16, lid, KVs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, ct_s);

        const bool all_vis = (c0 + 31u < pfxLen);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b_sub = 0u; b_sub < 2u; ++b_sub) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b_sub * 16u + fn + j;
                const bool vis = all_vis || (col < pfxLen);
                const float v0 = vis ? (ct_s[b_sub * 8u + j] * scale) : -INFINITY;
                const float v1 = vis ? (ct_s[b_sub * 8u + 4u + j] * scale) : -INFINITY;
                sv[b_sub * 8u + j] = v0;
                sv[b_sub * 8u + 4u + j] = v1;
                s0_max = max(s0_max, v0);
                s1_max = max(s1_max, v1);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));

        const bool has0 = isfinite(s0_max);
        const bool has1 = isfinite(s1_max);
        const float f0 = (has0 && isfinite(m0)) ? metal::precise::exp(m0 - s0_max) : (has0 ? 0.0f : 1.0f);
        const float f1 = (has1 && isfinite(m1)) ? metal::precise::exp(m1 - s1_max) : (has1 ? 0.0f : 1.0f);
        if (has0) m0 = s0_max;
        if (has1) m1 = s1_max;

        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b_sub = 0u; b_sub < 2u; ++b_sub) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b_sub * 8u + j];
                const float v1 = sv[b_sub * 8u + 4u + j];
                const float p0 = (has0 && isfinite(v0)) ? metal::precise::exp(v0 - m0) : 0.0f;
                const float p1 = (has1 && isfinite(v1)) ? metal::precise::exp(v1 - m1) : 0.0f;
                sum0 += p0;
                sum1 += p1;
                ct_p[b_sub * 8u + j] = bfloat(p0);
                ct_p[b_sub * 8u + 4u + j] = bfloat(p1);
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
                ct_o[nb * 8u + j] = (f0 == 0.0f) ? 0.0f : (ct_o[nb * 8u + j] * f0);
                ct_o[nb * 8u + 4u + j] = (f1 == 0.0f) ? 0.0f : (ct_o[nb * 8u + 4u + j] * f1);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        lfm_m4_load_f32_to_bf16_kv_32x128(v_base, c0, pfxLen, pfxCap, kvDim, kvh, v_al16, lid, KVs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(ct_p, tKV, ct_o);
        if (kb + 1u < kb_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint r0 = b0 + fm;
    const uint r1 = r0 + 8u;
    if (r0 < B) {
        const ulong off = (ulong(r0) * ulong(nH) + ulong(h)) * ulong(SK) + ulong(sp);
        if (fn == 0u) partML[off] = float2(m0, l0);
        device float *optr = partO + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
            }
        }
    }
    if (r1 < B) {
        const ulong off = (ulong(r1) * ulong(nH) + ulong(h)) * ulong(SK) + ulong(sp);
        if (fn == 0u) partML[off] = float2(m1, l1);
        device float *optr = partO + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
            }
        }
    }
}

// Exact LSE merge over s=0..SK-1 with -INFINITY / l==0 guard (natural-log domain, base e).
// Outputs unnormalized pfxO[b,h,d] = sum_s exp(m_s - gm) * partO[b,h,s,d] and pfxML[b,h] = (gm, gl).
// buf0=partO(f32 [B,nH,SK,128]), buf1=partML(f32 [B,nH,SK,2]),
// buf2=pfxO(f32 [B,nH,128]), buf3=pfxML(f32 [B,nH,2])
// u0=B, u1=nH, u2=SK
// grid = B * nH, tg = 32, TG = 0 B
[[kernel, max_total_threads_per_threadgroup(32)]] void lfm_m4_attn_cascade_pfx_reduce(
    const device float *partO [[buffer(0)]],
    const device float2 *partML [[buffer(1)]],
    device float *pfxO [[buffer(2)]],
    device float2 *pfxML [[buffer(3)]],
    constant LfmParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint B = p.u[0];
    const uint nH = p.u[1];
    const uint SK = p.u[2];
    if (B == 0u || nH == 0u || SK == 0u) return;

    const ulong total_bh = ulong(B) * ulong(nH);
    const ulong bh = ulong(tgid);
    if (bh >= total_bh) return;

    const ulong base_sk = bh * ulong(SK);
    float gm = -INFINITY;
    for (uint s = 0u; s < SK; ++s) {
        const float2 ml = partML[base_sk + ulong(s)];
        if (ml.y > 0.0f && isfinite(ml.x)) {
            gm = max(gm, ml.x);
        }
    }

    const uint d0 = lane * 4u;
    const ulong ooff = bh * 128ul + ulong(d0);
    const bool o_al16 = ((ulong)pfxO & 15ul) == 0ul;
    const bool p_al16 = ((ulong)partO & 15ul) == 0ul;

    if (!isfinite(gm)) {
        if (o_al16) {
            *reinterpret_cast<device float4 *>(pfxO + ooff) = float4(0.0f);
        } else {
            device float *outp = pfxO + ooff;
            outp[0] = 0.0f; outp[1] = 0.0f; outp[2] = 0.0f; outp[3] = 0.0f;
        }
        if (lane == 0u) pfxML[bh] = float2(-INFINITY, 0.0f);
        return;
    }

    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < SK; ++s) {
        const ulong off = base_sk + ulong(s);
        const float2 ml = partML[off];
        if (ml.y > 0.0f && isfinite(ml.x)) {
            const float w = metal::precise::exp(ml.x - gm);
            gl += w * ml.y;
            const device float *op = partO + off * 128ul + ulong(d0);
            const float4 ov = p_al16
                ? *reinterpret_cast<const device float4 *>(op)
                : float4(op[0], op[1], op[2], op[3]);
            acc += w * ov;
        }
    }

    const bool valid = (gl > 0.0f);
    const float4 outv = valid ? acc : float4(0.0f);
    if (o_al16) {
        *reinterpret_cast<device float4 *>(pfxO + ooff) = outv;
    } else {
        device float *outp = pfxO + ooff;
        outp[0] = outv.x; outp[1] = outv.y; outp[2] = outv.z; outp[3] = outv.w;
    }
    if (lane == 0u) {
        pfxML[bh] = valid ? float2(gm, gl) : float2(-INFINITY, 0.0f);
    }
}
