#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct IdParams {
    ulong a_off;
    ulong b_off;
    ulong c_off;
    ulong d_off;
    uint m;
    uint n;
    uint k;
    uint heads;
    uint kv_heads;
    uint dim;
    uint seq_len;
    uint flags;
    uint extra0;
    uint extra1;
    uint extra2;
    uint extra3;
    uint extra4;
    uint extra5;
    uint extra6;
    uint extra7;
    float eps;
    float theta;
    float scale;
    float alpha;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

// Shared GEMM flags.
constant uint ID_GEMM_HAS_BIAS   = 1u;
constant uint ID_GEMM_ADD_DST    = 2u;
constant uint ID_GEMM_OUT_BF16   = 4u;
constant uint ID_GEMM_X_BF16     = 8u;
constant uint ID_GEMM_W_F32      = 16u;
constant uint ID_GEMM_BIAS_BF16  = 32u;
constant uint ID_GEMM_SWIGLU_DST = 64u;
constant uint ID_GEMM_HAS_SCALE  = 128u;

// Shared Attention flags.
constant uint ID_ATTN_CAUSAL    = 1u;
constant uint ID_ATTN_USE_SEG   = 2u;
constant uint ID_ATTN_USE_MASK  = 4u;
constant uint ID_ATTN_QKV_BF16  = 8u;
constant uint ID_ATTN_OUT_BF16  = 16u;

static inline ulong id_u64_pair(uint lo, uint hi) {
    return (ulong(hi) << 32) | ulong(lo);
}

static inline device const float* id_cptr_f32(device const uchar* base, ulong byte_off) {
    return (device const float*)(base + byte_off);
}

static inline device float* id_ptr_f32(device uchar* base, ulong byte_off) {
    return (device float*)(base + byte_off);
}

static inline device const ushort* id_cptr_u16(device const uchar* base, ulong byte_off) {
    return (device const ushort*)(base + byte_off);
}

static inline device ushort* id_ptr_u16(device uchar* base, ulong byte_off) {
    return (device ushort*)(base + byte_off);
}

static inline device const uchar* id_cptr_u8(device const uchar* base, ulong byte_off) {
    return base + byte_off;
}

static inline device uchar* id_ptr_u8(device uchar* base, ulong byte_off) {
    return base + byte_off;
}

static inline device const int* id_cptr_i32(device const uchar* base, ulong byte_off) {
    return (device const int*)(base + byte_off);
}

static inline device int* id_ptr_i32(device uchar* base, ulong byte_off) {
    return (device int*)(base + byte_off);
}

static inline device const uint* id_cptr_u32(device const uchar* base, ulong byte_off) {
    return (device const uint*)(base + byte_off);
}

static inline device uint* id_ptr_u32(device uchar* base, ulong byte_off) {
    return (device uint*)(base + byte_off);
}

static inline float id_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// Round-to-nearest-even matching PyTorch BF16 conversion.
static inline ushort id_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

// Exact float8_e4m3fn decode (bias 7, max 448.0, 0x7F/0xFF -> NaN, preserves -0.0f).
static inline float id_e4m3_to_f32(uchar b) {
    uint sign = (uint(b) >> 7) & 1u;
    uint exp = (uint(b) >> 3) & 0xFu;
    uint mant = uint(b) & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return as_type<float>(0x7FC00000u | (sign << 31));
    }
    if (exp == 0u) {
        // Subnormal: mant * 2^-9.
        float mag = float(mant) * as_type<float>(0x3B000000u);
        return as_type<float>(as_type<uint>(mag) | (sign << 31));
    }
    // Normal: (1 + mant/8) * 2^(exp - 7); fp32 bias 127 - 7 = 120.
    return as_type<float>((sign << 31) | ((exp + 120u) << 23) | (mant << 20));
}

static inline float id_silu(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return x;
    return x / (1.0f + metal::precise::exp(-x));
}

static inline float id_tanh_safe(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return metal::precise::tanh(x);
}

static inline float id_load_val(device const uchar* base, ulong byte_off, ulong elem_idx, bool is_bf16) {
    if (is_bf16) {
        return id_bf16_to_f32(id_cptr_u16(base, byte_off)[elem_idx]);
    }
    return id_cptr_f32(base, byte_off)[elem_idx];
}

static inline void id_store_val(device uchar* base, ulong byte_off, ulong elem_idx, float val, bool is_bf16) {
    if (is_bf16) {
        id_ptr_u16(base, byte_off)[elem_idx] = id_f32_to_bf16(val);
    } else {
        id_ptr_f32(base, byte_off)[elem_idx] = val;
    }
}

static inline float id_tg_sum_256(float v, uint tid, threadgroup float* smem) {
    float s = simd_sum(v);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(x);
        if (lane == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float id_tg_sum_128(float v, uint tid, threadgroup float* smem) {
    float s = simd_sum(v);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 4u) ? smem[lane] : 0.0f;
        float total = simd_sum(x);
        if (lane == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ============================================================================
// A. GEMMs (MSL 3.2 simdgroup_float8x8, BM=32, BN=32, BK=16, 4 SGs = 128 thr)
// ============================================================================

// 1. BF16/F32 GEMM: dst = x @ w^T (+ bias) (+ dst)
//    0=x, 1=w, 2=bias, 3=dst, 8=IdParams
//    a_off=x_off, b_off=w_off, c_off=bias_off, d_off=dst_off
//    m=M, n=N, k=K, extra0=x_stride (0=>K), extra1=w_stride (0=>K), extra2=dst_stride (0=>N)
//    Grid: ((N + 31)/32) * ((M + 31)/32) TGs, 128 threads/TG
kernel void id_gemm_bf16_m3(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* bias_buf [[buffer(2)]],
    device uchar* dst_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u) return;
    uint n_blks = (p.n + 31u) / 32u;
    uint row_blk = tgid / n_blks;
    uint col_blk = tgid % n_blks;
    uint row0 = row_blk * 32u;
    uint col0 = col_blk * 32u;
    if (row0 >= p.m || col0 >= p.n) return;

    ulong x_stride = p.extra0 ? ulong(p.extra0) : ulong(p.k);
    ulong w_stride = p.extra1 ? ulong(p.extra1) : ulong(p.k);
    ulong dst_stride = p.extra2 ? ulong(p.extra2) : ulong(p.n);

    bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    bool w_bf16 = (p.flags & ID_GEMM_W_F32) == 0u;
    bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    threadgroup float As[32u * 16u];
    threadgroup float Bs[16u * 32u];
    threadgroup float Cs[4u * 64u];

    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    uint sg_r = sg_id >> 1;
    uint sg_c = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            uint r_loc = idx >> 4;
            uint k_loc = idx & 15u;
            uint gr = row0 + r_loc;
            uint gk = k0 + k_loc;
            float xv = 0.0f;
            if (gr < p.m && gk < p.k) {
                xv = id_load_val(x_buf, p.a_off, ulong(gr) * x_stride + ulong(gk), x_bf16);
            }
            As[r_loc * 16u + k_loc] = xv;

            uint c_loc = r_loc;
            uint gc = col0 + c_loc;
            float wv = 0.0f;
            if (gc < p.n && gk < p.k) {
                wv = id_load_val(w_buf, p.b_off, ulong(gc) * w_stride + ulong(gk), w_bf16);
            }
            Bs[k_loc * 32u + c_loc] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_r * 16u) * 16u + kk, 16ul);
            simdgroup_load(a1, As + (sg_r * 16u + 8u) * 16u + kk, 16ul);
            simdgroup_load(b0, Bs + kk * 32u + sg_c * 16u, 32ul);
            simdgroup_load(b1, Bs + kk * 32u + sg_c * 16u + 8u, 32ul);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_c = Cs + sg_id * 64u;
    for (uint rt = 0u; rt < 2u; ++rt) {
        for (uint ct = 0u; ct < 2u; ++ct) {
            simdgroup_store(acc[rt][ct], my_c, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gr = row0 + sg_r * 16u + rt * 8u + lr;
                uint gc = col0 + sg_c * 16u + ct * 8u + lc;
                if (gr < p.m && gc < p.n) {
                    float v = my_c[e];
                    if (has_bias) {
                        v += id_load_val(bias_buf, p.c_off, ulong(gc), bias_bf16);
                    }
                    ulong dst_idx = ulong(gr) * dst_stride + ulong(gc);
                    if (add_dst) {
                        v += id_load_val(dst_buf, p.d_off, dst_idx, out_bf16);
                    } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
                        v = id_silu(id_load_val(dst_buf, p.d_off, dst_idx, out_bf16)) * v;
                    }
                    id_store_val(dst_buf, p.d_off, dst_idx, v, out_bf16);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 2b. Fast M=1 GEMV (BF16/F32, optional per-row f32 scale) — 4 output rows/TG, zero TG mem, zero barriers.
//     0=x, 1=w, 2=bias, 3=dst, 4=w_scale (f32, optional via ID_GEMM_HAS_SCALE), 8=IdParams
//     extra3/extra4 = w_scale byte offset (lo, hi). Grid: ((N + 3) / 4) TGs, 128 threads/TG.
kernel void id_gemv_bf16_m1(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* bias_buf [[buffer(2)]],
    device uchar* dst_buf [[buffer(3)]],
    device const uchar* scale_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint col = tgid * 4u + sg;
    if (col >= p.n) return;

    ulong w_stride = p.extra1 ? ulong(p.extra1) : ulong(p.k);
    ulong scale_off = id_u64_pair(p.extra3, p.extra4);
    bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    bool has_scale = (p.flags & ID_GEMM_HAS_SCALE) != 0u;
    bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    bool w_bf16 = (p.flags & ID_GEMM_W_F32) == 0u;
    bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    ulong w_row = ulong(col) * w_stride;
    float acc = 0.0f;
    if (x_bf16 && w_bf16 && (p.k & 3u) == 0u && (((ulong(x_buf + p.a_off) | ulong(w_buf + p.b_off + w_row * 2ul)) & 7ul) == 0ul)) {
        device const ushort4* x4 = (device const ushort4*)(x_buf + p.a_off);
        device const ushort4* w4 = (device const ushort4*)(w_buf + p.b_off + w_row * 2ul);
        uint k4 = p.k >> 2;
        for (uint j = lane; j < k4; j += 32u) {
            ushort4 xv = x4[j];
            ushort4 wv = w4[j];
            acc = fma(id_bf16_to_f32(xv.x), id_bf16_to_f32(wv.x), acc);
            acc = fma(id_bf16_to_f32(xv.y), id_bf16_to_f32(wv.y), acc);
            acc = fma(id_bf16_to_f32(xv.z), id_bf16_to_f32(wv.z), acc);
            acc = fma(id_bf16_to_f32(xv.w), id_bf16_to_f32(wv.w), acc);
        }
    } else {
        for (uint j = lane; j < p.k; j += 32u) {
            float xv = id_load_val(x_buf, p.a_off, ulong(j), x_bf16);
            float wv = id_load_val(w_buf, p.b_off, w_row + ulong(j), w_bf16);
            acc = fma(xv, wv, acc);
        }
    }
    float v = simd_sum(acc);
    if (lane == 0u) {
        if (has_scale) v *= id_cptr_f32(scale_buf, scale_off)[col];
        if (has_bias) v += id_load_val(bias_buf, p.c_off, ulong(col), bias_bf16);
        if (add_dst) v += id_load_val(dst_buf, p.d_off, ulong(col), out_bf16);
        else if (swiglu_dst) v = id_silu(id_load_val(dst_buf, p.d_off, ulong(col), out_bf16)) * v;
        id_store_val(dst_buf, p.d_off, ulong(col), v, out_bf16);
    }
}

// 2c. Fast M=1 GEMV (FP8 e4m3fn + per-row f32 scale) — 4 output rows/TG, zero TG mem, zero barriers.
//     Same bindings/params as id_gemm_fp8_m3. Grid: ((N + 3) / 4) TGs, 128 threads/TG.
kernel void id_gemv_fp8_m1(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device const uchar* bias_buf [[buffer(3)]],
    device uchar* dst_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint col = tgid * 4u + sg;
    if (col >= p.n) return;

    ulong w_stride = p.extra1 ? ulong(p.extra1) : ulong(p.k);
    ulong bias_off = id_u64_pair(p.extra3, p.extra4);
    bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    device const uchar* w_fp8 = id_cptr_u8(w_buf, p.b_off);
    device const float* w_scale = id_cptr_f32(scale_buf, p.c_off);
    ulong w_row = ulong(col) * w_stride;

    float acc = 0.0f;
    if (x_bf16 && (p.k & 3u) == 0u && (((ulong(x_buf + p.a_off) | ulong(w_fp8 + w_row)) & 7ul) == 0ul)) {
        device const ushort4* x4 = (device const ushort4*)(x_buf + p.a_off);
        device const uchar4* w4 = (device const uchar4*)(w_fp8 + w_row);
        uint k4 = p.k >> 2;
        for (uint j = lane; j < k4; j += 32u) {
            ushort4 xv = x4[j];
            uchar4 wv = w4[j];
            acc = fma(id_bf16_to_f32(xv.x), id_e4m3_to_f32(wv.x), acc);
            acc = fma(id_bf16_to_f32(xv.y), id_e4m3_to_f32(wv.y), acc);
            acc = fma(id_bf16_to_f32(xv.z), id_e4m3_to_f32(wv.z), acc);
            acc = fma(id_bf16_to_f32(xv.w), id_e4m3_to_f32(wv.w), acc);
        }
    } else {
        for (uint j = lane; j < p.k; j += 32u) {
            float xv = id_load_val(x_buf, p.a_off, ulong(j), x_bf16);
            float wv = id_e4m3_to_f32(w_fp8[w_row + ulong(j)]);
            acc = fma(xv, wv, acc);
        }
    }
    float v = simd_sum(acc) * w_scale[ulong(col)];
    if (lane == 0u) {
        if (has_bias) v += id_load_val(bias_buf, bias_off, ulong(col), bias_bf16);
        if (add_dst) v += id_load_val(dst_buf, p.d_off, ulong(col), out_bf16);
        else if (swiglu_dst) v = id_silu(id_load_val(dst_buf, p.d_off, ulong(col), out_bf16)) * v;
        id_store_val(dst_buf, p.d_off, ulong(col), v, out_bf16);
    }
}

// 2. FP8 (e4m3fn) per-row scaled GEMM: dst = (x @ w_fp8^T) * w_scale (+ bias) (+ dst)
//    0=x, 1=w_fp8 (uchar), 2=w_scale (float), 3=bias, 4=dst, 8=IdParams
//    a_off=x_off, b_off=w_fp8_off, c_off=scale_off, d_off=dst_off
//    m=M, n=N, k=K, extra0=x_stride, extra1=w_stride, extra2=dst_stride,
//    extra3=bias_off_lo, extra4=bias_off_hi
//    Grid: ((N + 31)/32) * ((M + 31)/32) TGs, 128 threads/TG
kernel void id_gemm_fp8_m3(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device const uchar* bias_buf [[buffer(3)]],
    device uchar* dst_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u) return;
    uint n_blks = (p.n + 31u) / 32u;
    uint row_blk = tgid / n_blks;
    uint col_blk = tgid % n_blks;
    uint row0 = row_blk * 32u;
    uint col0 = col_blk * 32u;
    if (row0 >= p.m || col0 >= p.n) return;

    ulong x_stride = p.extra0 ? ulong(p.extra0) : ulong(p.k);
    ulong w_stride = p.extra1 ? ulong(p.extra1) : ulong(p.k);
    ulong dst_stride = p.extra2 ? ulong(p.extra2) : ulong(p.n);
    ulong bias_off = id_u64_pair(p.extra3, p.extra4);

    bool has_bias = (p.flags & ID_GEMM_HAS_BIAS) != 0u;
    bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    bool x_bf16 = (p.flags & ID_GEMM_X_BF16) != 0u;
    bool bias_bf16 = (p.flags & ID_GEMM_BIAS_BF16) != 0u;

    device const uchar* w_fp8 = id_cptr_u8(w_buf, p.b_off);
    device const float* w_scale = id_cptr_f32(scale_buf, p.c_off);

    threadgroup float As[32u * 16u];
    threadgroup float Bs[16u * 32u];
    threadgroup float Cs[4u * 64u];

    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    uint sg_r = sg_id >> 1;
    uint sg_c = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            uint r_loc = idx >> 4;
            uint k_loc = idx & 15u;
            uint gr = row0 + r_loc;
            uint gk = k0 + k_loc;
            float xv = 0.0f;
            if (gr < p.m && gk < p.k) {
                xv = id_load_val(x_buf, p.a_off, ulong(gr) * x_stride + ulong(gk), x_bf16);
            }
            As[r_loc * 16u + k_loc] = xv;

            uint c_loc = r_loc;
            uint gc = col0 + c_loc;
            float wv = 0.0f;
            if (gc < p.n && gk < p.k) {
                wv = id_e4m3_to_f32(w_fp8[ulong(gc) * w_stride + ulong(gk)]);
            }
            Bs[k_loc * 32u + c_loc] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_r * 16u) * 16u + kk, 16ul);
            simdgroup_load(a1, As + (sg_r * 16u + 8u) * 16u + kk, 16ul);
            simdgroup_load(b0, Bs + kk * 32u + sg_c * 16u, 32ul);
            simdgroup_load(b1, Bs + kk * 32u + sg_c * 16u + 8u, 32ul);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_c = Cs + sg_id * 64u;
    for (uint rt = 0u; rt < 2u; ++rt) {
        for (uint ct = 0u; ct < 2u; ++ct) {
            simdgroup_store(acc[rt][ct], my_c, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gr = row0 + sg_r * 16u + rt * 8u + lr;
                uint gc = col0 + sg_c * 16u + ct * 8u + lc;
                if (gr < p.m && gc < p.n) {
                    float v = my_c[e] * w_scale[ulong(gc)];
                    if (has_bias) {
                        v += id_load_val(bias_buf, bias_off, ulong(gc), bias_bf16);
                    }
                    ulong dst_idx = ulong(gr) * dst_stride + ulong(gc);
                    if (add_dst) {
                        v += id_load_val(dst_buf, p.d_off, dst_idx, out_bf16);
                    } else if ((p.flags & ID_GEMM_SWIGLU_DST) != 0u) {
                        v = id_silu(id_load_val(dst_buf, p.d_off, dst_idx, out_bf16)) * v;
                    }
                    id_store_val(dst_buf, p.d_off, dst_idx, v, out_bf16);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// B. Cast / Elementwise / Norms / Embeddings / Packing
// ============================================================================

// 3. Cast F32 -> BF16
//    0=src (f32), 1=dst (bf16), 8=IdParams
//    a_off=src_off, b_off=dst_off, m=count
//    Grid: ((count + 255)/256) * 256, tg 256
kernel void id_cast_f32_to_bf16(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    float v = id_cptr_f32(src_buf, p.a_off)[ulong(gid)];
    id_ptr_u16(dst_buf, p.b_off)[ulong(gid)] = id_f32_to_bf16(v);
}

// 4. Cast BF16 -> F32
//    0=src (bf16), 1=dst (f32), 8=IdParams
//    a_off=src_off, b_off=dst_off, m=count
//    Grid: ((count + 255)/256) * 256, tg 256
kernel void id_cast_bf16_to_f32(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    ushort h = id_cptr_u16(src_buf, p.a_off)[ulong(gid)];
    id_ptr_f32(dst_buf, p.b_off)[ulong(gid)] = id_bf16_to_f32(h);
}

// 5. Zero buffer (uint32 words)
//    0=dst, 8=IdParams
//    a_off=byte_off, m=num_u32_words
//    Grid: ((m + 255)/256) * 256, tg 256
kernel void id_zero_buf(
    device uchar* dst_buf [[buffer(0)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    id_ptr_u32(dst_buf, p.a_off)[ulong(gid)] = 0u;
}

// 6. RMSNorm
//    0=x, 1=w, 2=out, 8=IdParams
//    a_off=x_off, b_off=w_off, c_off=out_off
//    m=rows, n=dim, eps=eps, extra0=x_stride (0=>dim), extra1=out_stride (0=>dim)
//    flags: bit 0 x_bf16, bit 1 w_bf16, bit 2 out_bf16
//    Grid: rows TGs, 256 threads/TG
kernel void id_rmsnorm(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device uchar* out_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool w_bf16 = (p.flags & 2u) != 0u;
    bool out_bf16 = (p.flags & 4u) != 0u;

    ulong x_stride = p.extra0 ? ulong(p.extra0) : ulong(p.n);
    ulong out_stride = p.extra1 ? ulong(p.extra1) : ulong(p.n);
    ulong x_row = ulong(row) * x_stride;
    ulong out_row = ulong(row) * out_stride;

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
        sum_sq = fma(v, v, sum_sq);
    }
    float total = id_tg_sum_256(sum_sq, tid, smem);
    float inv = 1.0f / metal::precise::sqrt(total / float(p.n) + p.eps);

    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
        float w = id_load_val(w_buf, p.b_off, ulong(c), w_bf16);
        id_store_val(out_buf, p.c_off, out_row + ulong(c), (v * inv) * w, out_bf16);
    }
}

// 7. RMSNorm with AdaLN scale: out[r,c] = rmsnorm(x[r], w, eps)[c] * (1 + mod[c])
//    0=x, 1=w, 2=mod_buf, 3=out, 8=IdParams
//    a_off=x_off, b_off=w_off, c_off=mod_off, d_off=out_off
//    m=rows, n=dim, eps=eps, extra0=x_stride (0=>dim), extra1=out_stride (0=>dim)
//    flags: bit 0 x_bf16, bit 1 w_bf16, bit 2 mod_bf16, bit 3 out_bf16
//    Grid: rows TGs, 256 threads/TG
kernel void id_rmsnorm_scale(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* mod_buf [[buffer(2)]],
    device uchar* out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool w_bf16 = (p.flags & 2u) != 0u;
    bool mod_bf16 = (p.flags & 4u) != 0u;
    bool out_bf16 = (p.flags & 8u) != 0u;

    ulong x_stride = p.extra0 ? ulong(p.extra0) : ulong(p.n);
    ulong out_stride = p.extra1 ? ulong(p.extra1) : ulong(p.n);
    ulong x_row = ulong(row) * x_stride;
    ulong out_row = ulong(row) * out_stride;

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
        sum_sq = fma(v, v, sum_sq);
    }
    float total = id_tg_sum_256(sum_sq, tid, smem);
    float inv = 1.0f / metal::precise::sqrt(total / float(p.n) + p.eps);

    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
        float w = id_load_val(w_buf, p.b_off, ulong(c), w_bf16);
        float m = id_load_val(mod_buf, p.c_off, ulong(c), mod_bf16);
        id_store_val(out_buf, p.d_off, out_row + ulong(c), (v * inv) * w * (1.0f + m), out_bf16);
    }
}

// 8. RMSNorm + tanh gate + residual add: res[r,c] += tanh(mod[c]) * rmsnorm(branch[r], w, eps)[c]
//    0=residual (inout), 1=branch, 2=w, 3=mod_buf, 8=IdParams
//    a_off=res_off, b_off=branch_off, c_off=w_off, d_off=mod_off
//    m=rows, n=dim, eps=eps, extra0=res_stride (0=>dim), extra1=branch_stride (0=>dim)
//    flags: bit 0 res_bf16, bit 1 branch_bf16, bit 2 w_bf16, bit 3 mod_bf16
//    Grid: rows TGs, 256 threads/TG
kernel void id_rmsnorm_gate_add(
    device uchar* res_buf [[buffer(0)]],
    device const uchar* branch_buf [[buffer(1)]],
    device const uchar* w_buf [[buffer(2)]],
    device const uchar* mod_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    bool res_bf16 = (p.flags & 1u) != 0u;
    bool branch_bf16 = (p.flags & 2u) != 0u;
    bool w_bf16 = (p.flags & 4u) != 0u;
    bool mod_bf16 = (p.flags & 8u) != 0u;

    ulong res_stride = p.extra0 ? ulong(p.extra0) : ulong(p.n);
    ulong branch_stride = p.extra1 ? ulong(p.extra1) : ulong(p.n);
    ulong res_row = ulong(row) * res_stride;
    ulong branch_row = ulong(row) * branch_stride;

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(branch_buf, p.b_off, branch_row + ulong(c), branch_bf16);
        sum_sq = fma(v, v, sum_sq);
    }
    float total = id_tg_sum_256(sum_sq, tid, smem);
    float inv = 1.0f / metal::precise::sqrt(total / float(p.n) + p.eps);

    for (uint c = tid; c < p.n; c += 256u) {
        float b = id_load_val(branch_buf, p.b_off, branch_row + ulong(c), branch_bf16);
        float w = id_load_val(w_buf, p.c_off, ulong(c), w_bf16);
        float g = id_tanh_safe(id_load_val(mod_buf, p.d_off, ulong(c), mod_bf16));
        float r = id_load_val(res_buf, p.a_off, res_row + ulong(c), res_bf16);
        id_store_val(res_buf, p.a_off, res_row + ulong(c), r + g * ((b * inv) * w), res_bf16);
    }
}

// 8b. Fused post-branch RMSNorm+gate+residual add AND next-branch RMSNorm+scale.
//     Computes:
//       res[r, c] = h_new = res[r, c] + tanh(gate_mod[c]) * rmsnorm(branch[r], w_post, eps)[c]
//       out[r, c] = rmsnorm(round_res(h_new), w_pre, eps)[c] * (1 + scale_mod[c])
//     0=res (inout), 1=branch, 2=w_post, 3=w_pre, 4=gate_mod, 5=scale_mod, 6=out, 8=IdParams
//     a_off=res_off, b_off=branch_off, c_off=gate_mod_off, d_off=scale_mod_off
//     extra0/1=w_post_off, extra2/3=w_pre_off, extra4/5=out_off
//     m=rows, n=dim, eps=eps
//     flags: bit 0 act_bf16 (res/branch/gate_mod/scale_mod/out), bit 1 w_post_bf16, bit 2 w_pre_bf16
//     Grid: rows TGs, 256 threads/TG
kernel void id_rmsnorm_gate_add_scale(
    device uchar* res_buf [[buffer(0)]],
    device const uchar* branch_buf [[buffer(1)]],
    device const uchar* w_post_buf [[buffer(2)]],
    device const uchar* w_pre_buf [[buffer(3)]],
    device const uchar* gate_mod_buf [[buffer(4)]],
    device const uchar* scale_mod_buf [[buffer(5)]],
    device uchar* out_buf [[buffer(6)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    bool act_bf16 = (p.flags & 1u) != 0u;
    bool w_post_bf16 = (p.flags & 2u) != 0u;
    bool w_pre_bf16 = (p.flags & 4u) != 0u;

    ulong w_post_off = id_u64_pair(p.extra0, p.extra1);
    ulong w_pre_off = id_u64_pair(p.extra2, p.extra3);
    ulong out_off = id_u64_pair(p.extra4, p.extra5);
    ulong row_base = ulong(row) * ulong(p.n);

    if (p.n <= 4608u) {
        float b_reg[18];
        float h_reg[18];
        float sum_b = 0.0f;
        uint k = 0u;
        for (uint c = tid; c < p.n; c += 256u, ++k) {
            float bv = id_load_val(branch_buf, p.b_off, row_base + ulong(c), act_bf16);
            b_reg[k] = bv;
            sum_b = fma(bv, bv, sum_b);
        }
        float inv_b = 1.0f / metal::precise::sqrt(id_tg_sum_256(sum_b, tid, smem) / float(p.n) + p.eps);

        float sum_h = 0.0f;
        k = 0u;
        for (uint c = tid; c < p.n; c += 256u, ++k) {
            float wp = id_load_val(w_post_buf, w_post_off, ulong(c), w_post_bf16);
            float gm = id_tanh_safe(id_load_val(gate_mod_buf, p.c_off, ulong(c), act_bf16));
            float rv = id_load_val(res_buf, p.a_off, row_base + ulong(c), act_bf16);
            float hn = rv + gm * ((b_reg[k] * inv_b) * wp);
            if (act_bf16) {
                ushort hq = id_f32_to_bf16(hn);
                id_ptr_u16(res_buf, p.a_off)[row_base + ulong(c)] = hq;
                hn = id_bf16_to_f32(hq);
            } else {
                id_ptr_f32(res_buf, p.a_off)[row_base + ulong(c)] = hn;
            }
            h_reg[k] = hn;
            sum_h = fma(hn, hn, sum_h);
        }
        float inv_h = 1.0f / metal::precise::sqrt(id_tg_sum_256(sum_h, tid, smem) / float(p.n) + p.eps);

        k = 0u;
        for (uint c = tid; c < p.n; c += 256u, ++k) {
            float wr = id_load_val(w_pre_buf, w_pre_off, ulong(c), w_pre_bf16);
            float sm = id_load_val(scale_mod_buf, p.d_off, ulong(c), act_bf16);
            id_store_val(out_buf, out_off, row_base + ulong(c), (h_reg[k] * inv_h) * wr * (1.0f + sm), act_bf16);
        }
        return;
    }

    // Generic fallback for dim > 4608.
    float sum_b = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float bv = id_load_val(branch_buf, p.b_off, row_base + ulong(c), act_bf16);
        sum_b = fma(bv, bv, sum_b);
    }
    float inv_b = 1.0f / metal::precise::sqrt(id_tg_sum_256(sum_b, tid, smem) / float(p.n) + p.eps);

    float sum_h = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float bv = id_load_val(branch_buf, p.b_off, row_base + ulong(c), act_bf16);
        float wp = id_load_val(w_post_buf, w_post_off, ulong(c), w_post_bf16);
        float gm = id_tanh_safe(id_load_val(gate_mod_buf, p.c_off, ulong(c), act_bf16));
        float rv = id_load_val(res_buf, p.a_off, row_base + ulong(c), act_bf16);
        float hn = rv + gm * ((bv * inv_b) * wp);
        if (act_bf16) {
            ushort hq = id_f32_to_bf16(hn);
            id_ptr_u16(res_buf, p.a_off)[row_base + ulong(c)] = hq;
            hn = id_bf16_to_f32(hq);
        } else {
            id_ptr_f32(res_buf, p.a_off)[row_base + ulong(c)] = hn;
        }
        sum_h = fma(hn, hn, sum_h);
    }
    float inv_h = 1.0f / metal::precise::sqrt(id_tg_sum_256(sum_h, tid, smem) / float(p.n) + p.eps);

    for (uint c = tid; c < p.n; c += 256u) {
        float hn = id_load_val(res_buf, p.a_off, row_base + ulong(c), act_bf16);
        float wr = id_load_val(w_pre_buf, w_pre_off, ulong(c), w_pre_bf16);
        float sm = id_load_val(scale_mod_buf, p.d_off, ulong(c), act_bf16);
        id_store_val(out_buf, out_off, row_base + ulong(c), (hn * inv_h) * wr * (1.0f + sm), act_bf16);
    }
}

// 9. Affine-free LayerNorm * (1 + mod[c])
//    0=x, 1=mod_buf, 2=out, 8=IdParams
//    a_off=x_off, b_off=mod_off, c_off=out_off
//    m=rows, n=dim, eps=eps, extra0=x_stride (0=>dim), extra1=out_stride (0=>dim)
//    flags: bit 0 x_bf16, bit 1 mod_bf16, bit 2 out_bf16
//    Grid: rows TGs, 256 threads/TG
kernel void id_layernorm_scale(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* mod_buf [[buffer(1)]],
    device uchar* out_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool mod_bf16 = (p.flags & 2u) != 0u;
    bool out_bf16 = (p.flags & 4u) != 0u;

    ulong x_stride = p.extra0 ? ulong(p.extra0) : ulong(p.n);
    ulong out_stride = p.extra1 ? ulong(p.extra1) : ulong(p.n);
    ulong x_row = ulong(row) * x_stride;
    ulong out_row = ulong(row) * out_stride;

    float sum = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        sum += id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
    }
    float mean = id_tg_sum_256(sum, tid, smem) / float(p.n);

    float var_sum = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        float d = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16) - mean;
        var_sum = fma(d, d, var_sum);
    }
    float inv = 1.0f / metal::precise::sqrt(id_tg_sum_256(var_sum, tid, smem) / float(p.n) + p.eps);

    for (uint c = tid; c < p.n; c += 256u) {
        float v = id_load_val(x_buf, p.a_off, x_row + ulong(c), x_bf16);
        float m = id_load_val(mod_buf, p.b_off, ulong(c), mod_bf16);
        id_store_val(out_buf, p.c_off, out_row + ulong(c), ((v - mean) * inv) * (1.0f + m), out_bf16);
    }
}

// 10. SiLU in-place
//     0=x (inout), 8=IdParams
//     a_off=x_off, m=count, flags: bit 0 x_bf16
//     Grid: ((count + 255)/256) * 256, tg 256
kernel void id_silu_inplace(
    device uchar* x_buf [[buffer(0)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    bool x_bf16 = (p.flags & 1u) != 0u;
    float v = id_load_val(x_buf, p.a_off, ulong(gid), x_bf16);
    id_store_val(x_buf, p.a_off, ulong(gid), id_silu(v), x_bf16);
}

// 11. SwiGLU: out = silu(gate) * up
//     0=gate, 1=up, 2=out, 8=IdParams
//     a_off=gate_off, b_off=up_off, c_off=out_off, m=count
//     flags: bit 0 gate_bf16, bit 1 up_bf16, bit 2 out_bf16
//     Grid: ((count + 255)/256) * 256, tg 256
kernel void id_swiglu(
    device const uchar* gate_buf [[buffer(0)]],
    device const uchar* up_buf [[buffer(1)]],
    device uchar* out_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    bool gate_bf16 = (p.flags & 1u) != 0u;
    bool up_bf16 = (p.flags & 2u) != 0u;
    bool out_bf16 = (p.flags & 4u) != 0u;
    float g = id_load_val(gate_buf, p.a_off, ulong(gid), gate_bf16);
    float u = id_load_val(up_buf, p.b_off, ulong(gid), up_bf16);
    id_store_val(out_buf, p.c_off, ulong(gid), id_silu(g) * u, out_bf16);
}

// 12. Sinusoidal timestep embedding (F32)
//     0=out (f32), 8=IdParams
//     a_off=out_off, m=dim, scale=t_val, alpha=range_min (0.0), theta=range_max (1.0)
//     Grid: ((max(dim/2, 1) + 127)/128) * 128, tg 128
kernel void id_sinusoidal_t(
    device uchar* out_buf [[buffer(0)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u) return;
    uint half_dim = p.m >> 1;
    device float* out = id_ptr_f32(out_buf, p.a_off);
    if ((p.m & 1u) != 0u && gid == 0u) {
        out[ulong(p.m - 1u)] = 0.0f;
    }
    if (gid >= half_dim) return;

    float span = (p.theta > p.alpha) ? (p.theta - p.alpha) : 1.0f;
    float scaled = 10000.0f * (p.scale - p.alpha) / span;
    float freq = (half_dim > 1u)
        ? metal::precise::exp(-float(gid) * metal::precise::log(10000.0f) / float(half_dim - 1u))
        : 1.0f;
    float arg = scaled * freq;
    out[ulong(gid)] = metal::precise::sin(arg);
    out[ulong(half_dim + gid)] = metal::precise::cos(arg);
}

// 13. Pack DiT inputs with indicator routing + modality embeddings
//     0=h, 1=x_proj, 2=llm_proj, 3=ref_proj, 4=indicator (i32), 5=img_emb, 6=ref_emb, 8=IdParams
//     a_off=h_off, b_off=x_proj_off, c_off=llm_proj_off, d_off=ref_proj_off
//     extra0/1=ind_off, extra2/3=img_emb_off, extra4/5=ref_emb_off
//     m=seq_len, n=hidden_size, flags: bit 0 h_bf16, bit 1 proj_bf16, bit 2 emb_bf16, bit 3 has_refs
//     Grid: ((m * n + 255)/256) * 256, tg 256
kernel void id_pack_dit_inputs(
    device uchar* h_buf [[buffer(0)]],
    device const uchar* x_proj_buf [[buffer(1)]],
    device const uchar* llm_proj_buf [[buffer(2)]],
    device const uchar* ref_proj_buf [[buffer(3)]],
    device const uchar* ind_buf [[buffer(4)]],
    device const uchar* img_emb_buf [[buffer(5)]],
    device const uchar* ref_emb_buf [[buffer(6)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.m) * ulong(p.n);
    if (p.n == 0u || ulong(gid) >= total) return;

    bool h_bf16 = (p.flags & 1u) != 0u;
    bool proj_bf16 = (p.flags & 2u) != 0u;
    bool emb_bf16 = (p.flags & 4u) != 0u;
    bool has_refs = (p.flags & 8u) != 0u;

    ulong ind_off = id_u64_pair(p.extra0, p.extra1);
    ulong img_emb_off = id_u64_pair(p.extra2, p.extra3);
    ulong ref_emb_off = id_u64_pair(p.extra4, p.extra5);

    uint r = uint(ulong(gid) / ulong(p.n));
    uint c = uint(ulong(gid) % ulong(p.n));
    int ind = id_cptr_i32(ind_buf, ind_off)[ulong(r)];

    float val = 0.0f;
    if (ind == 2) val += id_load_val(x_proj_buf, p.b_off, ulong(gid), proj_bf16);
    if (ind == 3) val += id_load_val(llm_proj_buf, p.c_off, ulong(gid), proj_bf16);
    if (ind == 5 && has_refs) val += id_load_val(ref_proj_buf, p.d_off, ulong(gid), proj_bf16);

    ulong img_idx = ulong(ind == 2 ? 1u : 0u) * ulong(p.n) + ulong(c);
    ulong ref_idx = ulong(ind == 5 ? 1u : 0u) * ulong(p.n) + ulong(c);
    val += id_load_val(img_emb_buf, img_emb_off, img_idx, emb_bf16);
    val += id_load_val(ref_emb_buf, ref_emb_off, ref_idx, emb_bf16);

    id_store_val(h_buf, p.a_off, ulong(gid), val, h_bf16);
}

// 14. Zero rows where indicator[r] != int(extra0)
//     0=x (inout), 1=indicator (i32), 8=IdParams
//     a_off=x_off, b_off=ind_off, m=rows, n=dim, extra0=keep_indicator, flags: bit 0 x_bf16
//     Grid: m TGs, 256 threads/TG (no 32-bit total-element grid overflow)
kernel void id_mask_rows(
    device uchar* x_buf [[buffer(0)]],
    device const uchar* ind_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.m || p.n == 0u) return;
    int ind = id_cptr_i32(ind_buf, p.b_off)[ulong(row)];
    if (ind == int(p.extra0)) return;
    bool x_bf16 = (p.flags & 1u) != 0u;
    ulong row_base = ulong(row) * ulong(p.n);
    for (uint c = tid; c < p.n; c += 256u) {
        id_store_val(x_buf, p.a_off, row_base + ulong(c), 0.0f, x_bf16);
    }
}

// 15. Token embedding lookup
//     0=tokens (u32), 1=table, 2=out, 8=IdParams
//     a_off=tokens_off, b_off=table_off, c_off=out_off
//     m=seq_len, n=hidden_size, extra0=vocab_size, flags: bit 0 table_bf16, bit 1 out_bf16
//     Grid: ((m * n + 255)/256) * 256, tg 256
kernel void id_embed_lookup(
    device const uchar* tok_buf [[buffer(0)]],
    device const uchar* tbl_buf [[buffer(1)]],
    device uchar* out_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.m) * ulong(p.n);
    if (p.n == 0u || ulong(gid) >= total) return;
    bool tbl_bf16 = (p.flags & 1u) != 0u;
    bool out_bf16 = (p.flags & 2u) != 0u;

    uint r = uint(ulong(gid) / ulong(p.n));
    uint c = uint(ulong(gid) % ulong(p.n));
    uint tid = id_cptr_u32(tok_buf, p.a_off)[ulong(r)];
    float v = 0.0f;
    if (tid < p.extra0) {
        v = id_load_val(tbl_buf, p.b_off, ulong(tid) * ulong(p.n) + ulong(c), tbl_bf16);
    }
    id_store_val(out_buf, p.c_off, ulong(gid), v, out_bf16);
}

// 16. Interleaved hidden-state tap capture
//     dst[(r * n + c) * extra0 + extra1] = src[r * n + c]
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off, m=seq_len, n=hidden_size, extra0=num_taps, extra1=tap_idx
//     flags: bit 0 src_bf16, bit 1 dst_bf16
//     Grid: ((m * n + 255)/256) * 256, tg 256
kernel void id_capture_tap_interleaved(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.extra0 == 0u || p.extra1 >= p.extra0 || p.n == 0u) return;
    ulong total = ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool dst_bf16 = (p.flags & 2u) != 0u;
    float v = id_load_val(src_buf, p.a_off, ulong(gid), src_bf16);
    ulong dst_idx = ulong(gid) * ulong(p.extra0) + ulong(p.extra1);
    id_store_val(dst_buf, p.b_off, dst_idx, v, dst_bf16);
}

// 17. Residual add: dst += src
//     0=dst (inout), 1=src, 8=IdParams
//     a_off=dst_off, b_off=src_off, m=count, flags: bit 0 dst_bf16, bit 1 src_bf16
//     Grid: ((count + 255)/256) * 256, tg 256
kernel void id_residual_add(
    device uchar* dst_buf [[buffer(0)]],
    device const uchar* src_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    bool dst_bf16 = (p.flags & 1u) != 0u;
    bool src_bf16 = (p.flags & 2u) != 0u;
    float d = id_load_val(dst_buf, p.a_off, ulong(gid), dst_bf16);
    float s = id_load_val(src_buf, p.b_off, ulong(gid), src_bf16);
    id_store_val(dst_buf, p.a_off, ulong(gid), d + s, dst_bf16);
}

// 18. Euler step: z[i] += v[i] * scale
//     0=z (inout f32), 1=v (f32/bf16), 8=IdParams
//     a_off=z_off, b_off=v_off, m=count, scale=delta, flags: bit 0 v_bf16
//     Grid: ((count + 255)/256) * 256, tg 256
kernel void id_euler_step(
    device uchar* z_buf [[buffer(0)]],
    device const uchar* v_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    bool v_bf16 = (p.flags & 1u) != 0u;
    device float* z = id_ptr_f32(z_buf, p.a_off);
    float v = id_load_val(v_buf, p.b_off, ulong(gid), v_bf16);
    z[ulong(gid)] += v * p.scale;
}

// ============================================================================
// C. QK-RMSNorm + RoPE / Interleaved 3D MRoPE
// ============================================================================

// 19. In-place QK-RMSNorm + NeoX RoPE / Interleaved 3D MRoPE
//     0=qk (inout), 1=norm_q, 2=norm_k, 3=pos_ids (i32[L, 3]), 4=inv_freq (f32[dim/2], optional), 8=IdParams
//     a_off=qk_off, b_off=norm_q_off, c_off=norm_k_off, d_off=pos_ids_off
//     m=seq_len, heads=num_q_heads, kv_heads=num_kv_heads, dim=head_dim (<=256, even),
//     eps=eps, theta=rope_theta
//     extra0=row_stride_elems (0 => (heads + 2*kv_heads)*dim)
//     extra1=mode (0=Q only, 1=K only, 2=both Q+K in fused qkv, 3=1D RoPE both Q+K in fused qkv)
//     extra2=mrope_sec_t, extra3=mrope_sec_h, extra4=mrope_sec_w
//     extra5/extra6=inv_freq_off (bytes)
//     flags: bit 0 qk_bf16, bit 1 norm_bf16, bit 2 use_pos_ids_for_1d, bit 3 use_inv_freq_buf
//     Grid: m * total_heads TGs, 128 threads/TG
kernel void id_qk_norm_mrope(
    device uchar* qk_buf [[buffer(0)]],
    device const uchar* norm_q_buf [[buffer(1)]],
    device const uchar* norm_k_buf [[buffer(2)]],
    device const uchar* pos_buf [[buffer(3)]],
    device const uchar* inv_freq_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.dim == 0u || p.dim > 256u || (p.dim & 1u) != 0u) return;

    uint total_heads;
    if (p.extra1 == 0u) {
        total_heads = p.heads;
    } else if (p.extra1 == 1u) {
        total_heads = p.kv_heads;
    } else {
        total_heads = p.heads + p.kv_heads;
    }
    if (total_heads == 0u) return;

    uint r = tgid / total_heads;
    uint h = tgid % total_heads;
    if (r >= p.m) return;

    bool qk_bf16 = (p.flags & 1u) != 0u;
    bool norm_bf16 = (p.flags & 2u) != 0u;
    bool use_pos_ids_1d = (p.flags & 4u) != 0u;
    bool use_inv_freq_buf = (p.flags & 8u) != 0u;

    bool is_k = (p.extra1 == 1u) || (p.extra1 >= 2u && h >= p.heads);
    ulong row_stride = p.extra0 ? ulong(p.extra0) : ulong(p.heads + 2u * p.kv_heads) * ulong(p.dim);
    ulong base_elem = ulong(r) * row_stride + ulong(h) * ulong(p.dim);

    device const uchar* norm_buf = is_k ? norm_k_buf : norm_q_buf;
    ulong norm_off = is_k ? p.c_off : p.b_off;

    threadgroup float tmp[256];
    threadgroup float smem[4];

    float sum_sq = 0.0f;
    for (uint j = tid; j < p.dim; j += 128u) {
        float v = id_load_val(qk_buf, p.a_off, base_elem + ulong(j), qk_bf16);
        sum_sq = fma(v, v, sum_sq);
    }
    float total = id_tg_sum_128(sum_sq, tid, smem);
    float inv = 1.0f / metal::precise::sqrt(total / float(p.dim) + p.eps);

    for (uint j = tid; j < p.dim; j += 128u) {
        float v = id_load_val(qk_buf, p.a_off, base_elem + ulong(j), qk_bf16);
        float w = id_load_val(norm_buf, norm_off, ulong(j), norm_bf16);
        tmp[j] = (v * inv) * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_dim = p.dim >> 1;
    device const int* pos_ids = id_cptr_i32(pos_buf, p.d_off);
    device const float* inv_freqs = use_inv_freq_buf
        ? id_cptr_f32(inv_freq_buf, id_u64_pair(p.extra5, p.extra6))
        : nullptr;

    for (uint j = tid; j < half_dim; j += 128u) {
        float inv_freq = use_inv_freq_buf
            ? inv_freqs[ulong(j)]
            : ((j == 0u) ? 1.0f : (1.0f / metal::precise::pow(p.theta, float(2u * j) / float(p.dim))));
        float pos;
        if (p.extra1 == 3u) {
            pos = use_pos_ids_1d ? float(pos_ids[ulong(r) * 3ul]) : float(r);
        } else {
            uint axis = 0u;
            if ((j % 3u) == 1u && j < p.extra3 * 3u) {
                axis = 1u;
            } else if ((j % 3u) == 2u && j < p.extra4 * 3u) {
                axis = 2u;
            }
            pos = float(pos_ids[ulong(r) * 3ul + ulong(axis)]);
        }
        float angle = pos * inv_freq;
        float c = metal::precise::cos(angle);
        float s = metal::precise::sin(angle);
        float x1 = tmp[j];
        float x2 = tmp[j + half_dim];
        id_store_val(qk_buf, p.a_off, base_elem + ulong(j), x1 * c - x2 * s, qk_bf16);
        id_store_val(qk_buf, p.a_off, base_elem + ulong(j + half_dim), x2 * c + x1 * s, qk_bf16);
    }
}

// ============================================================================
// D. Tiled Online-Softmax FlashAttention (MSL 3.2, dim <= 512)
// ============================================================================

// 20. FlashAttention (GQA, causal, segment_ids, mask, dim <= 512)
//     0=q, 1=k, 2=v, 3=seg_or_mask (int), 4=out, 8=IdParams
//     a_off=q_off, b_off=k_off, c_off=v_off, d_off=out_off
//     extra0=q_row_stride (0=>heads*dim), extra1=k_row_stride (0=>kv_heads*dim),
//     extra2=v_row_stride (0=>kv_heads*dim), extra3=out_row_stride (0=>heads*dim),
//     extra4=mask_off_lo, extra5=mask_off_hi
//     m=q_len, n=kv_len, heads, kv_heads, dim, scale, flags
//     Grid: m * heads TGs, 128 threads/TG (4 simdgroups)
kernel void id_flash_attn_m3(
    device const uchar* q_buf [[buffer(0)]],
    device const uchar* k_buf [[buffer(1)]],
    device const uchar* v_buf [[buffer(2)]],
    device const uchar* mask_buf [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.heads == 0u || p.kv_heads == 0u || p.dim == 0u || p.dim > 512u) return;

    uint q_row = tgid / p.heads;
    uint q_head = tgid % p.heads;
    if (q_row >= p.m) return;

    bool causal = (p.flags & ID_ATTN_CAUSAL) != 0u;
    bool use_seg = (p.flags & ID_ATTN_USE_SEG) != 0u;
    bool use_mask = !use_seg && ((p.flags & ID_ATTN_USE_MASK) != 0u);
    bool qkv_bf16 = (p.flags & ID_ATTN_QKV_BF16) != 0u;
    bool out_bf16 = (p.flags & ID_ATTN_OUT_BF16) != 0u;

    ulong q_stride = p.extra0 ? ulong(p.extra0) : ulong(p.heads) * ulong(p.dim);
    ulong k_stride = p.extra1 ? ulong(p.extra1) : ulong(p.kv_heads) * ulong(p.dim);
    ulong v_stride = p.extra2 ? ulong(p.extra2) : ulong(p.kv_heads) * ulong(p.dim);
    ulong out_stride = p.extra3 ? ulong(p.extra3) : ulong(p.heads) * ulong(p.dim);
    ulong out_base = ulong(q_row) * out_stride + ulong(q_head) * ulong(p.dim);

    if (p.n == 0u) {
        for (uint d = tid; d < p.dim; d += 128u) {
            id_store_val(out_buf, p.d_off, out_base + ulong(d), 0.0f, out_bf16);
        }
        return;
    }

    uint gqa_ratio = max(1u, p.heads / p.kv_heads);
    uint kv_head = min(p.kv_heads - 1u, q_head / gqa_ratio);

    ulong q_base = ulong(q_row) * q_stride + ulong(q_head) * ulong(p.dim);
    ulong k_head_off = ulong(kv_head) * ulong(p.dim);
    ulong v_head_off = ulong(kv_head) * ulong(p.dim);

    ulong mask_off = id_u64_pair(p.extra4, p.extra5);
    device const int* mask_ptr = id_cptr_i32(mask_buf, mask_off);
    int q_seg = (use_seg && q_row < p.n) ? mask_ptr[ulong(q_row)] : 0;

    uint max_k = p.n;
    if (causal) {
        uint q_pos = (p.n > p.m) ? (p.n - p.m + q_row) : q_row;
        max_k = min(p.n, q_pos + 1u);
    }

    uint sg_id = tid >> 5;
    uint lane = tid & 31u;

    float q_reg[16];
    float acc_reg[16];
    for (uint i = 0u; i < 16u; ++i) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.dim) ? id_load_val(q_buf, p.a_off, q_base + ulong(d), qkv_bf16) : 0.0f;
        acc_reg[i] = 0.0f;
    }

    float m_sg = -3.402823466e+38f;
    float l_sg = 0.0f;

    for (uint k_idx = sg_id; k_idx < max_k; k_idx += 4u) {
        if (use_seg && mask_ptr[ulong(k_idx)] != q_seg) continue;
        if (use_mask && mask_ptr[ulong(k_idx)] == 0) continue;

        ulong k_base = ulong(k_idx) * k_stride + k_head_off;
        float dot = 0.0f;
        for (uint i = 0u; i < 16u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.dim) {
                float kv = id_load_val(k_buf, p.b_off, k_base + ulong(d), qkv_bf16);
                dot = fma(q_reg[i], kv, dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_sg, score);
        float alpha = (l_sg == 0.0f) ? 0.0f : metal::precise::exp(m_sg - m_new);
        float p_val = metal::precise::exp(score - m_new);
        l_sg = l_sg * alpha + p_val;
        m_sg = m_new;

        ulong v_base = ulong(k_idx) * v_stride + v_head_off;
        for (uint i = 0u; i < 16u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.dim) {
                float vv = id_load_val(v_buf, p.c_off, v_base + ulong(d), qkv_bf16);
                acc_reg[i] = acc_reg[i] * alpha + p_val * vv;
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4u * 512u];

    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint i = 0u; i < 16u; ++i) {
        uint d = lane + i * 32u;
        if (d < p.dim) {
            sg_acc[sg_id * 512u + d] = acc_reg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = -3.402823466e+38f;
    for (uint s = 0u; s < 4u; ++s) {
        if (sg_l[s] > 0.0f) {
            m_tot = max(m_tot, sg_m[s]);
        }
    }
    float l_tot = 0.0f;
    float w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (sg_l[s] > 0.0f) {
            w_s[s] = metal::precise::exp(sg_m[s] - m_tot);
            l_tot += sg_l[s] * w_s[s];
        } else {
            w_s[s] = 0.0f;
        }
    }

    for (uint d = tid; d < p.dim; d += 128u) {
        float acc = 0.0f;
        if (l_tot > 0.0f) {
            for (uint s = 0u; s < 4u; ++s) {
                acc = fma(sg_acc[s * 512u + d], w_s[s], acc);
            }
            acc /= l_tot;
        }
        id_store_val(out_buf, p.d_off, out_base + ulong(d), acc, out_bf16);
    }
}

// ============================================================================
// E. Flux2 KL VAE Kernels (NCHW [C, H, W])
// ============================================================================

// 21. GroupNorm (+ optional SiLU) on NCHW [C, H, W]
//     0=x, 1=gamma, 2=beta, 3=out, 8=IdParams
//     a_off=x_off, b_off=gamma_off, c_off=beta_off, d_off=out_off
//     m=H*W (spatial), n=C, extra0=num_groups (32), eps=eps (1e-6)
//     flags: bit 0 x_bf16, bit 1 wb_bf16, bit 2 out_bf16, bit 3 apply_silu
//     Grid: num_groups TGs, 256 threads/TG
kernel void id_groupnorm_silu(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* gamma_buf [[buffer(1)]],
    device const uchar* beta_buf [[buffer(2)]],
    device uchar* out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u || p.extra0 == 0u || g >= p.extra0) return;
    uint g_ch = p.n / p.extra0;
    if (g_ch == 0u) return;

    threadgroup float smem[8];

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool wb_bf16 = (p.flags & 2u) != 0u;
    bool out_bf16 = (p.flags & 4u) != 0u;
    bool apply_silu = (p.flags & 8u) != 0u;

    uint c0 = g * g_ch;
    ulong spatial = ulong(p.m);
    ulong base_elem = ulong(c0) * spatial;
    ulong count = ulong(g_ch) * spatial;

    float sum = 0.0f;
    for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
        sum += id_load_val(x_buf, p.a_off, base_elem + idx, x_bf16);
    }
    float mean = id_tg_sum_256(sum, tid, smem) / float(count);

    float var_sum = 0.0f;
    for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
        float d = id_load_val(x_buf, p.a_off, base_elem + idx, x_bf16) - mean;
        var_sum = fma(d, d, var_sum);
    }
    float inv = 1.0f / metal::precise::sqrt(id_tg_sum_256(var_sum, tid, smem) / float(count) + p.eps);

    for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
        uint lc = uint(idx / spatial);
        uint c = c0 + lc;
        float x = id_load_val(x_buf, p.a_off, base_elem + idx, x_bf16);
        float gamma = id_load_val(gamma_buf, p.b_off, ulong(c), wb_bf16);
        float beta = id_load_val(beta_buf, p.c_off, ulong(c), wb_bf16);
        float v = (x - mean) * inv * gamma + beta;
        if (apply_silu) v = id_silu(v);
        id_store_val(out_buf, p.d_off, base_elem + idx, v, out_bf16);
    }
}

// 22. Strip-tiled im2col 3x3 for NCHW -> [out_pix_count, C*9]
//     0=src (NCHW), 1=col, 8=IdParams
//     a_off=src_off, b_off=col_off
//     m=C, n=H, k=W, extra0=stride (1 or 2),
//     extra1=pad_mode (0=sym pad 1, 1=asym pad L=0 R=1 T=0 B=1),
//     extra2=out_h, extra3=out_w, extra4=out_pix_start, extra5=out_pix_count
//     flags: bit 0 src_bf16, bit 1 col_bf16
//     Grid: ((out_pix_count * C * 9 + 255)/256) * 256, tg 256
kernel void id_im2col_3x3(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* col_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u || p.extra2 == 0u || p.extra3 == 0u || p.extra5 == 0u) return;
    ulong col_k = ulong(p.m) * 9ul;
    ulong total = ulong(p.extra5) * col_k;
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool col_bf16 = (p.flags & 2u) != 0u;

    ulong local_pix = ulong(gid) / col_k;
    uint kk = uint(ulong(gid) % col_k);
    uint global_pix = p.extra4 + uint(local_pix);
    uint oy = global_pix / p.extra3;
    uint ox = global_pix % p.extra3;

    uint ic = kk / 9u;
    uint rem = kk % 9u;
    uint ky = rem / 3u;
    uint kx = rem % 3u;

    int pad_t = (p.extra1 == 1u) ? 0 : 1;
    int pad_l = (p.extra1 == 1u) ? 0 : 1;
    int iy = int(oy * p.extra0 + ky) - pad_t;
    int ix = int(ox * p.extra0 + kx) - pad_l;

    float v = 0.0f;
    if (oy < p.extra2 && iy >= 0 && iy < int(p.n) && ix >= 0 && ix < int(p.k)) {
        ulong src_idx = (ulong(ic) * ulong(p.n) + ulong(iy)) * ulong(p.k) + ulong(ix);
        v = id_load_val(src_buf, p.a_off, src_idx, src_bf16);
    }
    id_store_val(col_buf, p.b_off, ulong(gid), v, col_bf16);
}

// 23. Scatter [out_pix_count, C] strip into NCHW [C, H*W] (+ optional add_dst)
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off
//     m=C, n=H*W, extra0=out_pix_start, extra1=out_pix_count
//     flags: bit 0 src_bf16, bit 1 dst_bf16, bit 2 add_dst
//     Grid: ((out_pix_count * C + 255)/256) * 256, tg 256
kernel void id_col_to_nchw(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.extra1 == 0u) return;
    ulong total = ulong(p.extra1) * ulong(p.m);
    if (ulong(gid) >= total) return;

    uint local_pix = uint(ulong(gid) / ulong(p.m));
    uint c = uint(ulong(gid) % ulong(p.m));
    uint out_pix = p.extra0 + local_pix;
    if (out_pix >= p.n) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool dst_bf16 = (p.flags & 2u) != 0u;
    bool add_dst = (p.flags & 4u) != 0u;

    ulong dst_idx = ulong(c) * ulong(p.n) + ulong(out_pix);
    float v = id_load_val(src_buf, p.a_off, ulong(gid), src_bf16);
    if (add_dst) {
        v += id_load_val(dst_buf, p.b_off, dst_idx, dst_bf16);
    }
    id_store_val(dst_buf, p.b_off, dst_idx, v, dst_bf16);
}

// 24. NCHW [C, H*W] -> NHWC [H*W, C]
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off, m=C, n=H*W, flags: bit 0 src_bf16, bit 1 dst_bf16
//     Grid: ((C * H*W + 255)/256) * 256, tg 256
kernel void id_nchw_to_nhwc(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u) return;
    ulong total = ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool dst_bf16 = (p.flags & 2u) != 0u;

    uint s = uint(ulong(gid) / ulong(p.m));
    uint c = uint(ulong(gid) % ulong(p.m));
    float v = id_load_val(src_buf, p.a_off, ulong(c) * ulong(p.n) + ulong(s), src_bf16);
    id_store_val(dst_buf, p.b_off, ulong(gid), v, dst_bf16);
}

// 25. Nearest-neighbor 2x upsample on NCHW [C, H, W] -> [C, 2H, 2W]
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off, m=C, n=H, k=W, flags: bit 0 src_bf16, bit 1 dst_bf16
//     Grid: ((C * 2H * 2W + 255)/256) * 256, tg 256
kernel void id_upsample2x_nearest(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    uint oh = p.n * 2u;
    uint ow = p.k * 2u;
    ulong total = ulong(p.m) * ulong(oh) * ulong(ow);
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool dst_bf16 = (p.flags & 2u) != 0u;

    ulong u = ulong(gid);
    uint x = uint(u % ulong(ow));
    u /= ulong(ow);
    uint y = uint(u % ulong(oh));
    uint c = uint(u / ulong(oh));

    ulong src_idx = (ulong(c) * ulong(p.n) + ulong(y >> 1)) * ulong(p.k) + ulong(x >> 1);
    float v = id_load_val(src_buf, p.a_off, src_idx, src_bf16);
    id_store_val(dst_buf, p.b_off, ulong(gid), v, dst_bf16);
}

// 26. Unpatch + denormalize DiT latents: [gh*gw, ps*ps*ae_c] -> [ae_c, gh*ps, gw*ps]
//     0=z_in (f32), 1=shift (f32), 2=scale (f32), 3=z_out (f32/bf16), 8=IdParams
//     a_off=z_in_off, b_off=shift_off, c_off=scale_off, d_off=z_out_off
//     m=grid_h, n=grid_w, k=ae_c (32), extra0=patch_size (0=>2), flags: bit 0 out_bf16
//     Grid: ((grid_h * grid_w * ps * ps * k + 255)/256) * 256, tg 256
kernel void id_unpatch_denorm(
    device const uchar* z_in_buf [[buffer(0)]],
    device const uchar* shift_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device uchar* z_out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    uint ps = p.extra0 ? p.extra0 : 2u;
    uint d_dim = ps * ps * p.k;
    ulong total = ulong(p.m) * ulong(p.n) * ulong(d_dim);
    if (ulong(gid) >= total) return;

    bool out_bf16 = (p.flags & 1u) != 0u;

    uint d = uint(ulong(gid) % ulong(d_dim));
    uint tok = uint(ulong(gid) / ulong(d_dim));
    uint gx = tok % p.n;
    uint gy = tok / p.n;

    uint c = d % p.k;
    uint p_idx = d / p.k;
    uint pc = p_idx % ps;
    uint pr = p_idx / ps;

    uint oh = p.m * ps;
    uint ow = p.n * ps;
    uint oy = gy * ps + pr;
    uint ox = gx * ps + pc;

    float v = id_cptr_f32(z_in_buf, p.a_off)[ulong(gid)]
            * id_cptr_f32(scale_buf, p.c_off)[ulong(d)]
            + id_cptr_f32(shift_buf, p.b_off)[ulong(d)];
    ulong out_idx = (ulong(c) * ulong(oh) + ulong(oy)) * ulong(ow) + ulong(ox);
    id_store_val(z_out_buf, p.d_off, out_idx, v, out_bf16);
}

// 27. Normalize VAE mean moments + 4x4 patch pack for reference image
//     0=moments ([2*ae_c, lh, lw]), 1=shift (128 f32), 2=scale (128 f32), 3=ref_out ([gh*gw, 16*ae_c] f32)
//     a_off=moments_off, b_off=shift_off, c_off=scale_off, d_off=ref_out_off
//     m=lh, n=lw, k=ae_c (32), flags: bit 0 moments_bf16
//     Grid: ((ae_c * lh * lw + 255)/256) * 256, tg 256
kernel void id_norm_patch4(
    device const uchar* moments_buf [[buffer(0)]],
    device const uchar* shift_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device uchar* ref_out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u || (p.m & 3u) != 0u || (p.n & 3u) != 0u) return;
    ulong total = ulong(p.k) * ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;

    bool moments_bf16 = (p.flags & 1u) != 0u;

    ulong u = ulong(gid);
    uint x = uint(u % ulong(p.n));
    u /= ulong(p.n);
    uint y = uint(u % ulong(p.m));
    uint c = uint(u / ulong(p.m));

    uint s_idx = ((y & 1u) * 2u + (x & 1u)) * p.k + c;
    float val = id_load_val(moments_buf, p.a_off, ulong(gid), moments_bf16);
    float normed = (val - id_cptr_f32(shift_buf, p.b_off)[ulong(s_idx)])
                 / id_cptr_f32(scale_buf, p.c_off)[ulong(s_idx)];

    uint gw = p.n >> 2;
    uint gy = y >> 2;
    uint pr = y & 3u;
    uint gx = x >> 2;
    uint pc = x & 3u;
    uint out_row = gy * gw + gx;
    uint out_col = (pr * 4u + pc) * p.k + c;

    id_ptr_f32(ref_out_buf, p.d_off)[ulong(out_row) * ulong(16u * p.k) + ulong(out_col)] = normed;
}

// 28. RGB u8 [H, W, 3] -> NCHW [3, H, W] in [-1, 1]
//     0=rgb_u8 (uchar), 1=dst, 8=IdParams
//     a_off=rgb_off, b_off=dst_off, m=H, n=W, flags: bit 0 dst_bf16
//     Grid: ((3 * H * W + 255)/256) * 256, tg 256
kernel void id_rgb_u8_to_nchw(
    device const uchar* rgb_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u) return;
    ulong hw = ulong(p.m) * ulong(p.n);
    ulong total = 3ul * hw;
    if (ulong(gid) >= total) return;

    bool dst_bf16 = (p.flags & 1u) != 0u;
    uint c = uint(ulong(gid) / hw);
    uint pix = uint(ulong(gid) % hw);
    uchar u = id_cptr_u8(rgb_buf, p.a_off)[ulong(pix) * 3ul + ulong(c)];
    float v = float(u) / 127.5f - 1.0f;
    id_store_val(dst_buf, p.b_off, ulong(gid), v, dst_bf16);
}

// 29. NCHW [3, H, W] in [-1, 1] -> RGB u8 [H, W, 3] (banker's rounding via rint)
//     0=src, 1=rgb_u8 (uchar), 8=IdParams
//     a_off=src_off, b_off=rgb_off, m=H, n=W, flags: bit 0 src_bf16
//     Grid: ((3 * H * W + 255)/256) * 256, tg 256
kernel void id_nchw_to_rgb_u8(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* rgb_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u) return;
    ulong hw = ulong(p.m) * ulong(p.n);
    ulong total = 3ul * hw;
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    uint pix = uint(ulong(gid) / 3ul);
    uint c = uint(ulong(gid) % 3ul);
    float val = id_load_val(src_buf, p.a_off, ulong(c) * hw + ulong(pix), src_bf16);
    val = clamp(val, -1.0f, 1.0f);
    uint u = uint(clamp(rint((val + 1.0f) * 127.5f), 0.0f, 255.0f));
    id_ptr_u8(rgb_buf, p.b_off)[ulong(gid)] = uchar(u);
}

// 30. Exact FP8 (e4m3fn) -> BF16 (u16 bits) weight unpack for load-time DiT promotion.
//     0=src_fp8 (uchar), 1=dst_bf16 (ushort), 8=IdParams
//     a_off=src_off, b_off=dst_off, m=rows, n=cols (total = m * n)
//     Grid: ((((total + 3)/4) + 255)/256) * 256, tg 256
kernel void id_unpack_fp8_to_bf16(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.m) * ulong(p.n);
    ulong base = ulong(gid) * 4ul;
    if (base >= total) return;

    device const uchar* s = src_buf + p.a_off;
    device ushort* d = (device ushort*)(dst_buf + p.b_off);

    if (base + 4ul <= total && (((ulong(s + base) & 3ul) == 0ul) && ((ulong(d + base) & 7ul) == 0ul))) {
        uint w4 = *(device const uint*)(s + base);
        ushort4 out4 = ushort4(
            id_f32_to_bf16(id_e4m3_to_f32(uchar(w4))),
            id_f32_to_bf16(id_e4m3_to_f32(uchar(w4 >> 8u))),
            id_f32_to_bf16(id_e4m3_to_f32(uchar(w4 >> 16u))),
            id_f32_to_bf16(id_e4m3_to_f32(uchar(w4 >> 24u))));
        *(device ushort4*)(d + base) = out4;
        return;
    }
    for (ulong j = 0ul; j < 4ul && base + j < total; ++j) {
        d[base + j] = id_f32_to_bf16(id_e4m3_to_f32(s[base + j]));
    }
}

// ============================================================================
// F. NHWC-Native Flux2 KL VAE Kernels ([H, W, C]) — Pure MSL 3.2
// ============================================================================

static inline void id_welford_merge(
    thread float& cnt_a, thread float& mean_a, thread float& m2_a,
    float cnt_b, float mean_b, float m2_b
) {
    if (cnt_b <= 0.0f) return;
    if (cnt_a <= 0.0f) {
        cnt_a = cnt_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }
    float total = cnt_a + cnt_b;
    float delta = mean_b - mean_a;
    mean_a = mean_a + delta * (cnt_b / total);
    m2_a = m2_a + m2_b + delta * delta * (cnt_a * (cnt_b / total));
    cnt_a = total;
}

// 31. Repack Conv3x3 weights from OIHW [O, I, 9] -> OHWI [O, col_k] (zero-padded to col_k >= I*9).
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off, m=O, n=I, k=col_k, flags: bit 0 is_bf16
//     Grid: ((O * col_k + 255)/256) * 256, tg 256
kernel void id_repack_conv3x3_oihw_to_ohwi(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    ulong total = ulong(p.m) * ulong(p.k);
    if (ulong(gid) >= total) return;

    bool is_bf16 = (p.flags & 1u) != 0u;
    uint o = uint(ulong(gid) / ulong(p.k));
    uint col = uint(ulong(gid) % ulong(p.k));
    uint k9_valid = p.n * 9u;
    float v = 0.0f;
    if (col < k9_valid) {
        uint k9 = col / p.n;
        uint ic = col % p.n;
        ulong src_idx = (ulong(o) * ulong(p.n) + ulong(ic)) * 9ul + ulong(k9);
        v = id_load_val(src_buf, p.a_off, src_idx, is_bf16);
    }
    id_store_val(dst_buf, p.b_off, ulong(gid), v, is_bf16);
}

// 32a. Parallel GroupNorm Pass 1 (NHWC [spatial, C]): per-(group, chunk) shifted Welford stats.
//      0=x, 1=stats_f32 ([num_groups * chunks * 3]), 8=IdParams
//      a_off=x_off, b_off=stats_off, m=spatial, n=C, extra0=num_groups, extra1=chunks (1..64)
//      flags: bit 0 x_bf16
//      Grid: (num_groups * chunks) TGs, 256 threads/TG
kernel void id_groupnorm_nhwc_stats(
    device const uchar* x_buf [[buffer(0)]],
    device uchar* stats_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u || p.extra0 == 0u || p.extra1 == 0u) return;
    uint chunks = p.extra1;
    uint g = tgid / chunks;
    uint ch_id = tgid % chunks;
    if (g >= p.extra0) return;

    uint g_ch = p.n / p.extra0;
    if (g_ch == 0u) return;
    uint c0 = g * g_ch;

    ulong spatial = ulong(p.m);
    ulong s0 = (spatial * ulong(ch_id)) / ulong(chunks);
    ulong s1 = (spatial * ulong(ch_id + 1u)) / ulong(chunks);
    ulong s_cnt = s1 - s0;

    bool x_bf16 = (p.flags & 1u) != 0u;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    if (s_cnt > 0ul) {
        bool vec4_ok = x_bf16 && ((g_ch & 3u) == 0u) && ((p.n & 3u) == 0u) && (((ulong(x_buf + p.a_off)) & 7ul) == 0ul);
        float x0 = 0.0f;
        bool has_x0 = false;
        float s1_acc = 0.0f;
        float s2_acc = 0.0f;

        if (vec4_ok) {
            uint g_ch4 = g_ch >> 2;
            ulong c4_stride = ulong(p.n >> 2);
            ulong c0_4 = ulong(c0 >> 2);
            ulong quads = s_cnt * ulong(g_ch4);
            device const ushort4* x4 = (device const ushort4*)(x_buf + p.a_off);
            for (ulong q = ulong(tid); q < quads; q += 256ul) {
                ulong s = s0 + q / ulong(g_ch4);
                ulong lc4 = q % ulong(g_ch4);
                ushort4 raw = x4[s * c4_stride + c0_4 + lc4];
                float v0 = id_bf16_to_f32(raw.x);
                float v1 = id_bf16_to_f32(raw.y);
                float v2 = id_bf16_to_f32(raw.z);
                float v3 = id_bf16_to_f32(raw.w);
                if (!has_x0) { x0 = v0; has_x0 = true; }
                float d0 = v0 - x0; s1_acc += d0; s2_acc = fma(d0, d0, s2_acc);
                float d1 = v1 - x0; s1_acc += d1; s2_acc = fma(d1, d1, s2_acc);
                float d2 = v2 - x0; s1_acc += d2; s2_acc = fma(d2, d2, s2_acc);
                float d3 = v3 - x0; s1_acc += d3; s2_acc = fma(d3, d3, s2_acc);
                cnt += 4.0f;
            }
        } else {
            ulong elems = s_cnt * ulong(g_ch);
            for (ulong idx = ulong(tid); idx < elems; idx += 256ul) {
                ulong s = s0 + idx / ulong(g_ch);
                uint lc = uint(idx % ulong(g_ch));
                float v = id_load_val(x_buf, p.a_off, s * ulong(p.n) + ulong(c0 + lc), x_bf16);
                if (!has_x0) { x0 = v; has_x0 = true; }
                float d = v - x0;
                s1_acc += d;
                s2_acc = fma(d, d, s2_acc);
                cnt += 1.0f;
            }
        }
        if (cnt > 0.0f) {
            float dm = s1_acc / cnt;
            mean = x0 + dm;
            m2 = max(0.0f, s2_acc - s1_acc * dm);
        }
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float c_b = simd_shuffle_down(cnt, off);
        float m_b = simd_shuffle_down(mean, off);
        float s_b = simd_shuffle_down(m2, off);
        id_welford_merge(cnt, mean, m2, c_b, m_b, s_b);
    }

    threadgroup float sm_cnt[8];
    threadgroup float sm_mean[8];
    threadgroup float sm_m2[8];
    if (lane == 0u) {
        sm_cnt[sg] = cnt;
        sm_mean[sg] = mean;
        sm_m2[sg] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        cnt = (lane < 8u) ? sm_cnt[lane] : 0.0f;
        mean = (lane < 8u) ? sm_mean[lane] : 0.0f;
        m2 = (lane < 8u) ? sm_m2[lane] : 0.0f;
        for (ushort off = 4u; off > 0u; off >>= 1) {
            float c_b = simd_shuffle_down(cnt, off);
            float m_b = simd_shuffle_down(mean, off);
            float s_b = simd_shuffle_down(m2, off);
            id_welford_merge(cnt, mean, m2, c_b, m_b, s_b);
        }
        if (lane == 0u) {
            device float* dst = id_ptr_f32(stats_buf, p.b_off);
            ulong base = ulong(tgid) * 3ul;
            dst[base + 0ul] = cnt;
            dst[base + 1ul] = mean;
            dst[base + 2ul] = m2;
        }
    }
}

// 32b. Parallel GroupNorm Pass 2: merge `chunks` (1..64) Welford stats per group -> [mean, inv_std].
//      0=stats_f32, 1=mean_inv_f32 ([num_groups * 2]), 8=IdParams
//      a_off=stats_off, b_off=mean_inv_off, extra0=num_groups, extra1=chunks (1..64), eps=eps
//      Grid: num_groups TGs, 64 threads/TG
kernel void id_groupnorm_nhwc_reduce(
    device const uchar* stats_buf [[buffer(0)]],
    device uchar* mean_inv_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (g >= p.extra0) return;
    uint chunks = p.extra1;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;
    if (tid < chunks) {
        device const float* src = id_cptr_f32(stats_buf, p.a_off);
        ulong base = (ulong(g) * ulong(chunks) + ulong(tid)) * 3ul;
        cnt = src[base + 0ul];
        mean = src[base + 1ul];
        m2 = src[base + 2ul];
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float c_b = simd_shuffle_down(cnt, off);
        float m_b = simd_shuffle_down(mean, off);
        float s_b = simd_shuffle_down(m2, off);
        id_welford_merge(cnt, mean, m2, c_b, m_b, s_b);
    }

    threadgroup float sm_cnt[2];
    threadgroup float sm_mean[2];
    threadgroup float sm_m2[2];
    if (lane == 0u) {
        sm_cnt[sg] = cnt;
        sm_mean[sg] = mean;
        sm_m2[sg] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float c0 = sm_cnt[0], m0 = sm_mean[0], s0 = sm_m2[0];
        id_welford_merge(c0, m0, s0, sm_cnt[1], sm_mean[1], sm_m2[1]);
        float var = (c0 > 0.0f) ? max(0.0f, s0 / c0) : 0.0f;
        float inv = 1.0f / metal::precise::sqrt(var + p.eps);
        device float* dst = id_ptr_f32(mean_inv_buf, p.b_off);
        dst[ulong(g) * 2ul + 0ul] = m0;
        dst[ulong(g) * 2ul + 1ul] = inv;
    }
}

// 32c. Parallel GroupNorm Pass 3 (NHWC [spatial, C]): normalize + optional SiLU (coalesced ushort4 fast path).
//      0=x, 1=gamma, 2=beta, 3=mean_inv, 4=out, 8=IdParams
//      a_off=x_off, b_off=gamma_off, c_off=beta_off, d_off=out_off, extra1/extra2=mean_inv_off (lo/hi)
//      m=spatial, n=C, extra0=num_groups
//      flags: bit 0 x_bf16, bit 1 wb_bf16, bit 2 out_bf16, bit 3 apply_silu
//      Grid: ((spatial * (C/4) + 255)/256)*256 when vec4_ok, else ((spatial * C + 255)/256)*256, tg 256
kernel void id_groupnorm_nhwc_apply(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* gamma_buf [[buffer(1)]],
    device const uchar* beta_buf [[buffer(2)]],
    device const uchar* mean_inv_buf [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.extra0 == 0u) return;
    uint g_ch = p.n / p.extra0;
    if (g_ch == 0u) return;

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool wb_bf16 = (p.flags & 2u) != 0u;
    bool out_bf16 = (p.flags & 4u) != 0u;
    bool apply_silu = (p.flags & 8u) != 0u;
    bool vec4_mode = ((p.flags & 16u) != 0u) && x_bf16 && out_bf16 && ((p.n & 3u) == 0u) && ((g_ch & 3u) == 0u) &&
        (((ulong(x_buf + p.a_off) | ulong(out_buf + p.d_off)) & 7ul) == 0ul);
    device const float* mi = id_cptr_f32(mean_inv_buf, id_u64_pair(p.extra1, p.extra2));

    if (vec4_mode) {
        uint c4 = p.n >> 2;
        ulong total4 = ulong(p.m) * ulong(c4);
        if (ulong(gid) >= total4) return;
        uint lc4 = uint(ulong(gid) % ulong(c4));
        uint c = lc4 << 2;
        uint g = c / g_ch;
        float mean = mi[g * 2u + 0u];
        float inv = mi[g * 2u + 1u];

        ushort4 x4 = ((device const ushort4*)(x_buf + p.a_off))[ulong(gid)];
        float4 xf = float4(id_bf16_to_f32(x4.x), id_bf16_to_f32(x4.y), id_bf16_to_f32(x4.z), id_bf16_to_f32(x4.w));
        float4 gf, bf;
        if (wb_bf16 && (((ulong(gamma_buf + p.b_off) | ulong(beta_buf + p.c_off)) & 7ul) == 0ul)) {
            ushort4 g4 = ((device const ushort4*)(gamma_buf + p.b_off))[lc4];
            ushort4 b4 = ((device const ushort4*)(beta_buf + p.c_off))[lc4];
            gf = float4(id_bf16_to_f32(g4.x), id_bf16_to_f32(g4.y), id_bf16_to_f32(g4.z), id_bf16_to_f32(g4.w));
            bf = float4(id_bf16_to_f32(b4.x), id_bf16_to_f32(b4.y), id_bf16_to_f32(b4.z), id_bf16_to_f32(b4.w));
        } else {
            gf = float4(
                id_load_val(gamma_buf, p.b_off, ulong(c + 0u), wb_bf16),
                id_load_val(gamma_buf, p.b_off, ulong(c + 1u), wb_bf16),
                id_load_val(gamma_buf, p.b_off, ulong(c + 2u), wb_bf16),
                id_load_val(gamma_buf, p.b_off, ulong(c + 3u), wb_bf16));
            bf = float4(
                id_load_val(beta_buf, p.c_off, ulong(c + 0u), wb_bf16),
                id_load_val(beta_buf, p.c_off, ulong(c + 1u), wb_bf16),
                id_load_val(beta_buf, p.c_off, ulong(c + 2u), wb_bf16),
                id_load_val(beta_buf, p.c_off, ulong(c + 3u), wb_bf16));
        }
        float4 vf = fma((xf - mean) * inv, gf, bf);
        if (apply_silu) {
            vf = float4(id_silu(vf.x), id_silu(vf.y), id_silu(vf.z), id_silu(vf.w));
        }
        ((device ushort4*)(out_buf + p.d_off))[ulong(gid)] = ushort4(
            id_f32_to_bf16(vf.x), id_f32_to_bf16(vf.y), id_f32_to_bf16(vf.z), id_f32_to_bf16(vf.w));
        return;
    }

    ulong total = ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;
    uint c = uint(ulong(gid) % ulong(p.n));
    uint g = c / g_ch;
    float mean = mi[g * 2u + 0u];
    float inv = mi[g * 2u + 1u];
    float x = id_load_val(x_buf, p.a_off, ulong(gid), x_bf16);
    float gamma = id_load_val(gamma_buf, p.b_off, ulong(c), wb_bf16);
    float beta = id_load_val(beta_buf, p.c_off, ulong(c), wb_bf16);
    float v = fma((x - mean) * inv, gamma, beta);
    if (apply_silu) v = id_silu(v);
    id_store_val(out_buf, p.d_off, ulong(gid), v, out_bf16);
}

// 33. Coalesced strip-tiled im2col 3x3 for NHWC [H, W, C] -> [out_pix_count, col_k] (OHWI tap order).
//     0=src (NHWC), 1=col, 8=IdParams
//     a_off=src_off, b_off=col_off
//     m=C, n=H, k=W, extra0=stride (1 or 2),
//     extra1=pad_mode (0=sym pad 1, 1=asym pad L=0 R=1 T=0 B=1),
//     extra2=out_h, extra3=out_w, extra4=out_pix_start, extra5=out_pix_count, extra6=col_k (>= C*9)
//     flags: bit 0 src_bf16, bit 1 col_bf16, bit 2 vec4_mode (bf16, C%4==0, col_k==C*9)
//     Grid: vec4_mode => ((out_pix_count * (col_k/4) + 255)/256)*256, else ((out_pix_count * col_k + 255)/256)*256
kernel void id_im2col_3x3_nhwc(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* col_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u || p.extra2 == 0u || p.extra3 == 0u || p.extra5 == 0u) return;
    uint col_k = p.extra6 ? p.extra6 : (p.m * 9u);
    int pad = (p.extra1 == 1u) ? 0 : 1;

    if (((p.flags & 4u) != 0u) && ((p.m & 3u) == 0u) && (col_k == p.m * 9u) &&
        (((ulong(src_buf + p.a_off) | ulong(col_buf + p.b_off)) & 7ul) == 0ul)) {
        uint c4 = p.m >> 2;
        uint col_k4 = col_k >> 2;
        ulong total4 = ulong(p.extra5) * ulong(col_k4);
        if (ulong(gid) >= total4) return;

        ulong local_pix = ulong(gid) / ulong(col_k4);
        uint kk4 = uint(ulong(gid) % ulong(col_k4));
        uint k9 = kk4 / c4;
        uint ic4 = kk4 % c4;
        uint ky = k9 / 3u;
        uint kx = k9 % 3u;

        uint global_pix = p.extra4 + uint(local_pix);
        uint oy = global_pix / p.extra3;
        uint ox = global_pix % p.extra3;
        int iy = int(oy * p.extra0 + ky) - pad;
        int ix = int(ox * p.extra0 + kx) - pad;

        ushort4 out4 = ushort4(0u);
        if (oy < p.extra2 && iy >= 0 && iy < int(p.n) && ix >= 0 && ix < int(p.k)) {
            ulong src_q = (ulong(iy) * ulong(p.k) + ulong(ix)) * ulong(c4) + ulong(ic4);
            out4 = ((device const ushort4*)(src_buf + p.a_off))[src_q];
        }
        ((device ushort4*)(col_buf + p.b_off))[ulong(gid)] = out4;
        return;
    }

    ulong total = ulong(p.extra5) * ulong(col_k);
    if (ulong(gid) >= total) return;

    bool src_bf16 = (p.flags & 1u) != 0u;
    bool col_bf16 = (p.flags & 2u) != 0u;

    ulong local_pix = ulong(gid) / ulong(col_k);
    uint kk = uint(ulong(gid) % ulong(col_k));
    uint valid_k = p.m * 9u;
    float v = 0.0f;
    if (kk < valid_k) {
        uint k9 = kk / p.m;
        uint ic = kk % p.m;
        uint ky = k9 / 3u;
        uint kx = k9 % 3u;

        uint global_pix = p.extra4 + uint(local_pix);
        uint oy = global_pix / p.extra3;
        uint ox = global_pix % p.extra3;
        int iy = int(oy * p.extra0 + ky) - pad;
        int ix = int(ox * p.extra0 + kx) - pad;

        if (oy < p.extra2 && iy >= 0 && iy < int(p.n) && ix >= 0 && ix < int(p.k)) {
            ulong src_idx = (ulong(iy) * ulong(p.k) + ulong(ix)) * ulong(p.m) + ulong(ic);
            v = id_load_val(src_buf, p.a_off, src_idx, src_bf16);
        }
    }
    id_store_val(col_buf, p.b_off, ulong(gid), v, col_bf16);
}

// 34. Nearest-neighbor 2x upsample on NHWC [H, W, C] -> [2H, 2W, C] (coalesced ushort4 fast path).
//     0=src, 1=dst, 8=IdParams
//     a_off=src_off, b_off=dst_off, m=C, n=H, k=W, flags: bit 0 src_bf16, bit 1 dst_bf16, bit 2 vec4_mode
kernel void id_upsample2x_nearest_nhwc(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    uint oh = p.n * 2u;
    uint ow = p.k * 2u;

    if (((p.flags & 4u) != 0u) && ((p.m & 3u) == 0u) &&
        (((ulong(src_buf + p.a_off) | ulong(dst_buf + p.b_off)) & 7ul) == 0ul)) {
        uint c4 = p.m >> 2;
        ulong total4 = ulong(oh) * ulong(ow) * ulong(c4);
        if (ulong(gid) >= total4) return;
        ulong pix = ulong(gid) / ulong(c4);
        uint ic4 = uint(ulong(gid) % ulong(c4));
        uint ox = uint(pix % ulong(ow));
        uint oy = uint(pix / ulong(ow));
        ulong src_q = (ulong(oy >> 1) * ulong(p.k) + ulong(ox >> 1)) * ulong(c4) + ulong(ic4);
        ((device ushort4*)(dst_buf + p.b_off))[ulong(gid)] = ((device const ushort4*)(src_buf + p.a_off))[src_q];
        return;
    }

    ulong total = ulong(oh) * ulong(ow) * ulong(p.m);
    if (ulong(gid) >= total) return;
    bool src_bf16 = (p.flags & 1u) != 0u;
    bool dst_bf16 = (p.flags & 2u) != 0u;

    ulong pix = ulong(gid) / ulong(p.m);
    uint c = uint(ulong(gid) % ulong(p.m));
    uint ox = uint(pix % ulong(ow));
    uint oy = uint(pix / ulong(ow));
    ulong src_idx = (ulong(oy >> 1) * ulong(p.k) + ulong(ox >> 1)) * ulong(p.m) + ulong(c);
    float v = id_load_val(src_buf, p.a_off, src_idx, src_bf16);
    id_store_val(dst_buf, p.b_off, ulong(gid), v, dst_bf16);
}

// 35. Unpatch + denormalize DiT latents: [gh*gw, ps*ps*ae_c] F32 -> NHWC [gh*ps, gw*ps, ae_c]
//     0=z_in (f32), 1=shift (f32), 2=scale (f32), 3=z_out (NHWC), 8=IdParams
kernel void id_unpatch_denorm_nhwc(
    device const uchar* z_in_buf [[buffer(0)]],
    device const uchar* shift_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device uchar* z_out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    uint ps = p.extra0 ? p.extra0 : 2u;
    uint d_dim = ps * ps * p.k;
    ulong total = ulong(p.m) * ulong(p.n) * ulong(d_dim);
    if (ulong(gid) >= total) return;

    bool out_bf16 = (p.flags & 1u) != 0u;

    uint d = uint(ulong(gid) % ulong(d_dim));
    uint tok = uint(ulong(gid) / ulong(d_dim));
    uint gx = tok % p.n;
    uint gy = tok / p.n;

    uint c = d % p.k;
    uint p_idx = d / p.k;
    uint pc = p_idx % ps;
    uint pr = p_idx / ps;

    uint ow = p.n * ps;
    uint oy = gy * ps + pr;
    uint ox = gx * ps + pc;

    float v = id_cptr_f32(z_in_buf, p.a_off)[ulong(gid)]
            * id_cptr_f32(scale_buf, p.c_off)[ulong(d)]
            + id_cptr_f32(shift_buf, p.b_off)[ulong(d)];
    ulong out_idx = (ulong(oy) * ulong(ow) + ulong(ox)) * ulong(p.k) + ulong(c);
    id_store_val(z_out_buf, p.d_off, out_idx, v, out_bf16);
}

// 36. Normalize VAE mean moments from NHWC [lh, lw, 2*ae_c] -> 4x4 patched [gh*gw, 16*ae_c] F32.
//     0=moments (NHWC), 1=shift (128 f32), 2=scale (128 f32), 3=ref_out (f32), 8=IdParams
//     m=lh, n=lw, k=ae_c (32), extra0=src_c (2*ae_c), flags: bit 0 moments_bf16
kernel void id_norm_patch4_nhwc(
    device const uchar* moments_buf [[buffer(0)]],
    device const uchar* shift_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device uchar* ref_out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u || (p.m & 3u) != 0u || (p.n & 3u) != 0u) return;
    ulong total = ulong(p.m) * ulong(p.n) * ulong(p.k);
    if (ulong(gid) >= total) return;

    bool moments_bf16 = (p.flags & 1u) != 0u;
    uint src_c = p.extra0 ? p.extra0 : (2u * p.k);

    ulong pix = ulong(gid) / ulong(p.k);
    uint c = uint(ulong(gid) % ulong(p.k));
    uint x = uint(pix % ulong(p.n));
    uint y = uint(pix / ulong(p.n));

    uint s_idx = ((y & 1u) * 2u + (x & 1u)) * p.k + c;
    float val = id_load_val(moments_buf, p.a_off, pix * ulong(src_c) + ulong(c), moments_bf16);
    float normed = (val - id_cptr_f32(shift_buf, p.b_off)[ulong(s_idx)])
                 / id_cptr_f32(scale_buf, p.c_off)[ulong(s_idx)];

    uint gw = p.n >> 2;
    uint gy = y >> 2;
    uint pr = y & 3u;
    uint gx = x >> 2;
    uint pc = x & 3u;
    uint out_row = gy * gw + gx;
    uint out_col = (pr * 4u + pc) * p.k + c;

    id_ptr_f32(ref_out_buf, p.d_off)[ulong(out_row) * ulong(16u * p.k) + ulong(out_col)] = normed;
}

// 37. RGB u8 [H, W, 3] -> NHWC [H, W, 3] in [-1, 1] (zero transpose!).
kernel void id_rgb_u8_to_nhwc(
    device const uchar* rgb_buf [[buffer(0)]],
    device uchar* dst_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.m) * ulong(p.n) * 3ul;
    if (ulong(gid) >= total) return;
    bool dst_bf16 = (p.flags & 1u) != 0u;
    uchar u = id_cptr_u8(rgb_buf, p.a_off)[ulong(gid)];
    id_store_val(dst_buf, p.b_off, ulong(gid), float(u) / 127.5f - 1.0f, dst_bf16);
}

// 38. NHWC [H, W, 3] in [-1, 1] -> RGB u8 [H, W, 3] (zero transpose!).
kernel void id_nhwc_to_rgb_u8(
    device const uchar* src_buf [[buffer(0)]],
    device uchar* rgb_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.m) * ulong(p.n) * 3ul;
    if (ulong(gid) >= total) return;
    bool src_bf16 = (p.flags & 1u) != 0u;
    float val = clamp(id_load_val(src_buf, p.a_off, ulong(gid), src_bf16), -1.0f, 1.0f);
    uint u = uint(clamp(rint((val + 1.0f) * 127.5f), 0.0f, 255.0f));
    id_ptr_u8(rgb_buf, p.b_off)[ulong(gid)] = uchar(u);
}

// 39. Fused direct Conv3x3 (out_c = 3, stride 1, sym pad 1) + clamp/rint -> RGB u8.
//     Eliminates 2.4 GB im2col write/read + GEMM + RGB pass for decoder.conv_out!
//     0=x (NHWC [H, W, in_c]), 1=w_ohwi ([3, col_k]), 2=bias ([3]), 3=rgb_u8 ([H, W, 3]), 8=IdParams
//     a_off=x_off, b_off=w_off, c_off=bias_off, d_off=rgb_off
//     m=H, n=W, k=in_c, extra0=col_k (>= in_c*9)
//     flags: bit 0 x_bf16, bit 1 w_bf16, bit 2 has_bias, bit 3 bias_bf16
//     Grid: (((W+15)/16) * ((H+15)/16)) TGs, 256 threads/TG (16x16 spatial tiles for L1 reuse)
kernel void id_conv3x3_nhwc_to_rgb_u8(
    device const uchar* x_buf [[buffer(0)]],
    device const uchar* w_buf [[buffer(1)]],
    device const uchar* bias_buf [[buffer(2)]],
    device uchar* rgb_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    uint tiles_x = (p.n + 15u) >> 4;
    uint ty = tgid / tiles_x;
    uint tx = tgid % tiles_x;
    uint oy = ty * 16u + (tid >> 4);
    uint ox = tx * 16u + (tid & 15u);
    if (oy >= p.m || ox >= p.n) return;

    bool x_bf16 = (p.flags & 1u) != 0u;
    bool w_bf16 = (p.flags & 2u) != 0u;
    bool has_bias = (p.flags & 4u) != 0u;
    bool bias_bf16 = (p.flags & 8u) != 0u;
    uint in_c = p.k;
    ulong col_k = ulong(p.extra0 ? p.extra0 : (in_c * 9u));

    float acc0 = has_bias ? id_load_val(bias_buf, p.c_off, 0ul, bias_bf16) : 0.0f;
    float acc1 = has_bias ? id_load_val(bias_buf, p.c_off, 1ul, bias_bf16) : 0.0f;
    float acc2 = has_bias ? id_load_val(bias_buf, p.c_off, 2ul, bias_bf16) : 0.0f;

    bool vec4_ok = x_bf16 && w_bf16 && ((in_c & 3u) == 0u) && ((col_k & 3ul) == 0ul) &&
        (((ulong(x_buf + p.a_off) | ulong(w_buf + p.b_off)) & 7ul) == 0ul);

    if (vec4_ok) {
        uint c4 = in_c >> 2;
        ulong col_k4 = col_k >> 2;
        device const ushort4* x4 = (device const ushort4*)(x_buf + p.a_off);
        device const ushort4* w4 = (device const ushort4*)(w_buf + p.b_off);
        for (int ky = 0; ky < 3; ++ky) {
            int iy = int(oy) + ky - 1;
            if (iy < 0 || iy >= int(p.m)) continue;
            for (int kx = 0; kx < 3; ++kx) {
                int ix = int(ox) + kx - 1;
                if (ix < 0 || ix >= int(p.n)) continue;
                ulong x_base = (ulong(iy) * ulong(p.n) + ulong(ix)) * ulong(c4);
                ulong tap_off = ulong(ky * 3 + kx) * ulong(c4);
                device const ushort4* w0 = w4 + 0ul * col_k4 + tap_off;
                device const ushort4* w1 = w4 + 1ul * col_k4 + tap_off;
                device const ushort4* w2 = w4 + 2ul * col_k4 + tap_off;
                for (uint j = 0u; j < c4; ++j) {
                    ushort4 xv = x4[x_base + ulong(j)];
                    float4 xf = float4(id_bf16_to_f32(xv.x), id_bf16_to_f32(xv.y), id_bf16_to_f32(xv.z), id_bf16_to_f32(xv.w));
                    ushort4 v0 = w0[j];
                    ushort4 v1 = w1[j];
                    ushort4 v2 = w2[j];
                    acc0 += dot(xf, float4(id_bf16_to_f32(v0.x), id_bf16_to_f32(v0.y), id_bf16_to_f32(v0.z), id_bf16_to_f32(v0.w)));
                    acc1 += dot(xf, float4(id_bf16_to_f32(v1.x), id_bf16_to_f32(v1.y), id_bf16_to_f32(v1.z), id_bf16_to_f32(v1.w)));
                    acc2 += dot(xf, float4(id_bf16_to_f32(v2.x), id_bf16_to_f32(v2.y), id_bf16_to_f32(v2.z), id_bf16_to_f32(v2.w)));
                }
            }
        }
    } else {
        for (int ky = 0; ky < 3; ++ky) {
            int iy = int(oy) + ky - 1;
            if (iy < 0 || iy >= int(p.m)) continue;
            for (int kx = 0; kx < 3; ++kx) {
                int ix = int(ox) + kx - 1;
                if (ix < 0 || ix >= int(p.n)) continue;
                ulong x_base = (ulong(iy) * ulong(p.n) + ulong(ix)) * ulong(in_c);
                ulong tap_off = ulong(ky * 3 + kx) * ulong(in_c);
                for (uint c = 0u; c < in_c; ++c) {
                    float xv = id_load_val(x_buf, p.a_off, x_base + ulong(c), x_bf16);
                    acc0 = fma(xv, id_load_val(w_buf, p.b_off, 0ul * col_k + tap_off + ulong(c), w_bf16), acc0);
                    acc1 = fma(xv, id_load_val(w_buf, p.b_off, 1ul * col_k + tap_off + ulong(c), w_bf16), acc1);
                    acc2 = fma(xv, id_load_val(w_buf, p.b_off, 2ul * col_k + tap_off + ulong(c), w_bf16), acc2);
                }
            }
        }
    }

    ulong out_base = (ulong(oy) * ulong(p.n) + ulong(ox)) * 3ul;
    device uchar* dst = id_ptr_u8(rgb_buf, p.d_off);
    dst[out_base + 0ul] = uchar(clamp(rint((clamp(acc0, -1.0f, 1.0f) + 1.0f) * 127.5f), 0.0f, 255.0f));
    dst[out_base + 1ul] = uchar(clamp(rint((clamp(acc1, -1.0f, 1.0f) + 1.0f) * 127.5f), 0.0f, 255.0f));
    dst[out_base + 2ul] = uchar(clamp(rint((clamp(acc2, -1.0f, 1.0f) + 1.0f) * 127.5f), 0.0f, 255.0f));
}

// 40. Normalize VAE mean moments from NHWC [lh, lw, 2*ae_c] -> 2x2 patched [gh*gw, 4*ae_c] F32.
//     Exact inverse of id_unpatch_denorm_nhwc.
//     0=moments (NHWC), 1=shift (128 f32), 2=scale (128 f32), 3=z_out (f32), 8=IdParams
//     a_off=moments_off, b_off=shift_off, c_off=scale_off, d_off=z_out_off
//     m=lh, n=lw, k=ae_c (32), extra0=src_c (0=>2*k), flags: bit 0 moments_bf16
//     Grid: ((lh * lw * ae_c + 255)/256) * 256, tg 256
kernel void id_norm_patch2_nhwc(
    device const uchar* moments_buf [[buffer(0)]],
    device const uchar* shift_buf [[buffer(1)]],
    device const uchar* scale_buf [[buffer(2)]],
    device uchar* z_out_buf [[buffer(3)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.m == 0u || p.n == 0u || p.k == 0u || (p.m & 1u) != 0u || (p.n & 1u) != 0u) return;
    ulong total = ulong(p.m) * ulong(p.n) * ulong(p.k);
    if (ulong(gid) >= total) return;

    bool moments_bf16 = (p.flags & 1u) != 0u;
    uint src_c = p.extra0 ? p.extra0 : (2u * p.k);

    ulong pix = ulong(gid) / ulong(p.k);
    uint c = uint(ulong(gid) % ulong(p.k));
    uint x = uint(pix % ulong(p.n));
    uint y = uint(pix / ulong(p.n));

    uint gy = y >> 1;
    uint gx = x >> 1;
    uint pr = y & 1u;
    uint pc = x & 1u;
    uint d = (pr * 2u + pc) * p.k + c;

    float val = id_load_val(moments_buf, p.a_off, pix * ulong(src_c) + ulong(c), moments_bf16);
    float normed = (val - id_cptr_f32(shift_buf, p.b_off)[ulong(d)])
                 / id_cptr_f32(scale_buf, p.c_off)[ulong(d)];

    uint gw = p.n >> 1;
    ulong out_row = ulong(gy) * ulong(gw) + ulong(gx);
    id_ptr_f32(z_out_buf, p.d_off)[out_row * ulong(4u * p.k) + ulong(d)] = normed;
}

// 41. Elementwise subtraction: dst[i] = a[i] - b[i]
//     0=a, 1=b, 2=dst, 8=IdParams
//     a_off=a_off, b_off=b_off, c_off=dst_off, m=count, flags: bit 0 is_bf16
//     Grid: ((count + 255)/256) * 256, tg 256
kernel void id_buf_sub(
    device const uchar* a_buf [[buffer(0)]],
    device const uchar* b_buf [[buffer(1)]],
    device uchar* dst_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.m) return;
    bool is_bf16 = (p.flags & 1u) != 0u;
    float a = id_load_val(a_buf, p.a_off, ulong(gid), is_bf16);
    float b = id_load_val(b_buf, p.b_off, ulong(gid), is_bf16);
    id_store_val(dst_buf, p.c_off, ulong(gid), a - b, is_bf16);
}

// 42a. Relative-L1 norm pass 1: partial sum(|a[i] - b[i]|) and sum(|b[i]|) per TG.
//      0=a, 1=b, 2=partials_f32 ([chunks * 2]), 8=IdParams
//      a_off=a_off, b_off=b_off, c_off=partials_off, m=count, extra0=chunks (1..64)
//      flags: bit 0 is_bf16
//      Grid: chunks TGs, 256 threads/TG
kernel void id_rel_l1_partials(
    device const uchar* a_buf [[buffer(0)]],
    device const uchar* b_buf [[buffer(1)]],
    device uchar* partials_buf [[buffer(2)]],
    constant IdParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint chunks = p.extra0;
    if (p.m == 0u || chunks == 0u || tgid >= chunks) return;

    bool is_bf16 = (p.flags & 1u) != 0u;
    ulong count = ulong(p.m);
    ulong start = (count * ulong(tgid)) / ulong(chunks);
    ulong end = (count * ulong(tgid + 1u)) / ulong(chunks);

    float sum_diff = 0.0f;
    float sum_ref = 0.0f;
    for (ulong i = start + ulong(tid); i < end; i += 256ul) {
        float av = id_load_val(a_buf, p.a_off, i, is_bf16);
        float bv = id_load_val(b_buf, p.b_off, i, is_bf16);
        sum_diff += fabs(av - bv);
        sum_ref += fabs(bv);
    }

    threadgroup float smem[8];
    float total_diff = id_tg_sum_256(sum_diff, tid, smem);
    float total_ref = id_tg_sum_256(sum_ref, tid, smem);
    if (tid == 0u) {
        device float* partials = id_ptr_f32(partials_buf, p.c_off);
        partials[ulong(tgid) * 2ul + 0ul] = total_diff;
        partials[ulong(tgid) * 2ul + 1ul] = total_ref;
    }
}

// 42b. Relative-L1 norm pass 2: merge `chunks` partials -> out_f32[0] = sum_diff / max(sum_ref, 1e-6f).
//      0=partials_f32 ([chunks * 2]), 1=out_f32 ([1]), 8=IdParams
//      a_off=partials_off, b_off=out_off, extra0=chunks (1..64)
//      Grid: 1 TG, 64 threads/TG
kernel void id_rel_l1_finalize(
    device const uchar* partials_buf [[buffer(0)]],
    device uchar* out_buf [[buffer(1)]],
    constant IdParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint chunks = p.extra0;
    device const float* partials = id_cptr_f32(partials_buf, p.a_off);

    float d = 0.0f;
    float r = 0.0f;
    for (uint i = tid; i < chunks; i += 64u) {
        d += partials[ulong(i) * 2ul + 0ul];
        r += partials[ulong(i) * 2ul + 1ul];
    }

    float sd = simd_sum(d);
    float sr = simd_sum(r);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    threadgroup float sm_d[2];
    threadgroup float sm_r[2];
    if (lane == 0u) {
        sm_d[sg] = sd;
        sm_r[sg] = sr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total_d = sm_d[0] + sm_d[1];
        float total_r = sm_r[0] + sm_r[1];
        id_ptr_f32(out_buf, p.b_off)[0] = total_d / max(total_r, 1e-6f);
    }
}
