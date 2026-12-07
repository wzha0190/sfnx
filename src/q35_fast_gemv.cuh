// Fast vectorized weight-reusing Q4_K / Q6_K GEMV, fused QKV, fused GDN
// qkvz+ab, direct-packed ssm_out, and fused MoE gate|up / SwiGLU+down kernels
// for unconstrained Qwen4-35B-A3B decode and MTP verify (T = 1..8).
// Included by kernels.cu inside the anonymous namespace (FNX_KPART == 1).
#pragma once

namespace {

// Aligned 32-bit loader for 16 consecutive bytes at a 2-byte aligned pointer
// (Q6_K blocks are 210 bytes = 2 mod 4). Cuts load instructions nearly in half
// compared to 16-bit loads on Volta.
__device__ __forceinline__ void ld_u32x4_align2(const uint8_t* p, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~(uintptr_t) 3);
    if (addr & 2u) {
        const uint32_t v0 = __ldg(p4), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3), v4 = __ldg(p4 + 4);
        a0 = __funnelshift_r(v0, v1, 16);
        a1 = __funnelshift_r(v1, v2, 16);
        a2 = __funnelshift_r(v2, v3, 16);
        a3 = __funnelshift_r(v3, v4, 16);
    } else {
        a0 = __ldg(p4);
        a1 = __ldg(p4 + 1);
        a2 = __ldg(p4 + 2);
        a3 = __ldg(p4 + 3);
    }
}

// Branchless aligned 32-bit loader for 32 contiguous bytes at a 2-byte aligned pointer
// (requires >= 2 readable bytes past p+32; always satisfied for Q6_K ql and qh).
__device__ __forceinline__ void ld_u32x8_align2_branchless(
        const uint8_t* p,
        uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
        uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~(uintptr_t) 3);
    const unsigned sh = (unsigned) ((addr & 2u) << 3);
    const uint32_t v0 = __ldg(p4),     v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3);
    const uint32_t v4 = __ldg(p4 + 4), v5 = __ldg(p4 + 5), v6 = __ldg(p4 + 6), v7 = __ldg(p4 + 7);
    const uint32_t v8 = __ldg(p4 + 8);
    a0 = __funnelshift_r(v0, v1, sh);
    a1 = __funnelshift_r(v1, v2, sh);
    a2 = __funnelshift_r(v2, v3, sh);
    a3 = __funnelshift_r(v3, v4, sh);
    a4 = __funnelshift_r(v4, v5, sh);
    a5 = __funnelshift_r(v5, v6, sh);
    a6 = __funnelshift_r(v6, v7, sh);
    a7 = __funnelshift_r(v7, v8, sh);
}

// Convert 4 unsigned 6-bit codes (each 0..63 in 4 bytes) to signed int8 (q - 32).
__device__ __forceinline__ int32_t q6_u8_to_s8x4(uint32_t q) {
    const uint32_t neg = (~q) & 0x20202020u;
    return (int32_t) ((q & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}

__device__ __forceinline__ int32_t q6_unpack4(uint32_t ql4, uint32_t qh4, int ql_shift, int qh_shift) {
    const uint32_t lo = (ql4 >> ql_shift) & 0x0F0F0F0Fu;
    const uint32_t hi = ((qh4 >> qh_shift) & 0x03030303u) << 4;
    return q6_u8_to_s8x4(lo | hi);
}

__device__ __forceinline__ void q35_q4k_sm(const uint4& hdr, int j, float& sc, float& m) {
    auto sb = [&](int k) -> unsigned {
        const uint32_t wd = k < 4 ? hdr.y : (k < 8 ? hdr.z : hdr.w);
        return (wd >> (8 * (k & 3))) & 0xFFu;
    };
    if (j < 4) {
        sc = (float) (sb(j) & 63u);
        m = (float) (sb(j + 4) & 63u);
    } else {
        sc = (float) ((sb(j + 4) & 15u) | ((sb(j - 4) >> 6) << 4));
        m = (float) ((sb(j + 4) >> 4) | ((sb(j) >> 6) << 4));
    }
}

// Helper: dot one Q4_K 64-weight group from already-loaded (hdr, q0, q1) against T q8_1 tokens.
template <int T>
__device__ __forceinline__ void q35_q4k_loaded_dot(
        const uint4& hdr, const uint4& q0, const uint4& q1, int b, int jg,
        const block_q8_1* __restrict__ y, int y_stride, float acc[T]) {
    const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
    float sc0, m0, sc1, m1;
    q35_q4k_sm(hdr, 2 * jg, sc0, m0);
    q35_q4k_sm(hdr, 2 * jg + 1, sc1, m1);
    const float ds0 = d * sc0, ds1 = d * sc1;
    const float dm0 = dmin * m0, dm1 = dmin * m1;

    constexpr uint32_t m4 = 0x0F0F0F0Fu;
    const int wl0 = (int) (q0.x & m4), wl1 = (int) (q0.y & m4), wl2 = (int) (q0.z & m4), wl3 = (int) (q0.w & m4);
    const int wl4 = (int) (q1.x & m4), wl5 = (int) (q1.y & m4), wl6 = (int) (q1.z & m4), wl7 = (int) (q1.w & m4);
    const int wh0 = (int) ((q0.x >> 4) & m4), wh1 = (int) ((q0.y >> 4) & m4), wh2 = (int) ((q0.z >> 4) & m4), wh3 = (int) ((q0.w >> 4) & m4);
    const int wh4 = (int) ((q1.x >> 4) & m4), wh5 = (int) ((q1.y >> 4) & m4), wh6 = (int) ((q1.z >> 4) & m4), wh7 = (int) ((q1.w >> 4) & m4);

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const block_q8_1* yb = y + (size_t) t * y_stride + (b * 8 + jg * 2);
        const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
        const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
        int dl = __dp4a(wl0, a0[0], 0);
        dl = __dp4a(wl1, a0[1], dl);
        dl = __dp4a(wl2, a0[2], dl);
        dl = __dp4a(wl3, a0[3], dl);
        dl = __dp4a(wl4, a0[4], dl);
        dl = __dp4a(wl5, a0[5], dl);
        dl = __dp4a(wl6, a0[6], dl);
        dl = __dp4a(wl7, a0[7], dl);

        int dh = __dp4a(wh0, a1[0], 0);
        dh = __dp4a(wh1, a1[1], dh);
        dh = __dp4a(wh2, a1[2], dh);
        dh = __dp4a(wh3, a1[3], dh);
        dh = __dp4a(wh4, a1[4], dh);
        dh = __dp4a(wh5, a1[5], dh);
        dh = __dp4a(wh6, a1[6], dh);
        dh = __dp4a(wh7, a1[7], dh);

        const float2 f0 = __half22float2(yb[0].ds);
        const float2 f1 = __half22float2(yb[1].ds);
        acc[t] += fmaf(ds0 * f0.x, (float) dl, fmaf(ds1 * f1.x, (float) dh, -(dm0 * f0.y + dm1 * f1.y)));
    }
}

// Helper: dot one Q4_K 64-weight group (2 sub-blocks) against T q8_1 tokens.
template <int T>
__device__ __forceinline__ void q35_q4k_group_dot(
        const uint8_t* wrow, int g, const block_q8_1* __restrict__ y, int y_stride, float acc[T]) {
    const int b = g >> 2, jg = g & 3;
    const uint8_t* blk = wrow + (size_t) b * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));
    q35_q4k_loaded_dot<T>(hdr, q0, q1, b, jg, y, y_stride, acc);
}

// Helper: issue TWO Q4_K groups (g and g + 16) upfront (MLP = 2) for ncols == 2048, LPR == 16.
template <int T>
__device__ __forceinline__ void q35_q4k_2group_dot(
        const uint8_t* wrow, int lane16, const block_q8_1* __restrict__ y, int y_stride, float acc[T]) {
    const int b0 = lane16 >> 2, jg = lane16 & 3;
    const uint8_t* blk0 = wrow + (size_t) b0 * 144;
    const uint8_t* blk1 = wrow + (size_t) (b0 + 4) * 144;
    const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
    const uint4 q00 = __ldg(reinterpret_cast<const uint4*>(blk0 + 16 + 32 * jg));
    const uint4 q01 = __ldg(reinterpret_cast<const uint4*>(blk0 + 32 + 32 * jg));
    const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
    const uint4 q10 = __ldg(reinterpret_cast<const uint4*>(blk1 + 16 + 32 * jg));
    const uint4 q11 = __ldg(reinterpret_cast<const uint4*>(blk1 + 32 + 32 * jg));
    q35_q4k_loaded_dot<T>(hdr0, q00, q01, b0, jg, y, y_stride, acc);
    q35_q4k_loaded_dot<T>(hdr1, q10, q11, b0 + 4, jg, y, y_stride, acc);
}

// Specialized 4-byte aligned and 2-byte aligned Q6_K loaders (eliminates branch!).
template <bool ALIGN2>
__device__ __forceinline__ void ld_u32x4_q6(const uint8_t* p, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    if constexpr (ALIGN2) {
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - 2);
        const uint32_t v0 = __ldg(p4), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3), v4 = __ldg(p4 + 4);
        a0 = __funnelshift_r(v0, v1, 16);
        a1 = __funnelshift_r(v1, v2, 16);
        a2 = __funnelshift_r(v2, v3, 16);
        a3 = __funnelshift_r(v3, v4, 16);
    } else {
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p);
        a0 = __ldg(p4);
        a1 = __ldg(p4 + 1);
        a2 = __ldg(p4 + 2);
        a3 = __ldg(p4 + 3);
    }
}

// Helper: dot one Q6_K 16-weight scale group (sg in 0..15 of block b) against T q8_1 tokens.
template <int T, int ALIGN_MODE = 2>
__device__ __forceinline__ void q35_q6k_sg_dot(
        const uint8_t* wrow, int b, int sg, const block_q8_1* __restrict__ y, int y_stride, float acc[T]) {
    const uint8_t* blk = wrow + (size_t) b * 210;
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
    const float d_sc = d * (float) (int8_t) __ldg(blk + 192 + sg);

    const int group = sg >> 3, quarter = (sg >> 1) & 3, half16 = sg & 1;
    const int ql_off = group * 64 + (quarter & 1) * 32 + half16 * 16;
    const int qh_off = 128 + group * 32 + half16 * 16;
    const int ql_sh = (quarter >> 1) * 4, qh_sh = quarter * 2;
    const int yb_in_blk = sg >> 1;

    uint32_t l0, l1, l2, l3, h0, h1, h2, h3;
    if constexpr (ALIGN_MODE == 0) {
        ld_u32x4_q6<false>(blk + ql_off, l0, l1, l2, l3);
        ld_u32x4_q6<false>(blk + qh_off, h0, h1, h2, h3);
    } else if constexpr (ALIGN_MODE == 1) {
        ld_u32x4_q6<true>(blk + ql_off, l0, l1, l2, l3);
        ld_u32x4_q6<true>(blk + qh_off, h0, h1, h2, h3);
    } else {
        ld_u32x4_align2(blk + ql_off, l0, l1, l2, l3);
        ld_u32x4_align2(blk + qh_off, h0, h1, h2, h3);
    }
    const int32_t w0 = q6_unpack4(l0, h0, ql_sh, qh_sh);
    const int32_t w1 = q6_unpack4(l1, h1, ql_sh, qh_sh);
    const int32_t w2 = q6_unpack4(l2, h2, ql_sh, qh_sh);
    const int32_t w3 = q6_unpack4(l3, h3, ql_sh, qh_sh);

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const block_q8_1* yb = y + (size_t) t * y_stride + (b * 8 + yb_in_blk);
        const int* a = reinterpret_cast<const int*>(yb->qs) + half16 * 4;
        int s = __dp4a(w0, a[0], 0);
        s = __dp4a(w1, a[1], s);
        s = __dp4a(w2, a[2], s);
        s = __dp4a(w3, a[3], s);
        acc[t] = fmaf(d_sc * __low2float(yb->ds), (float) s, acc[t]);
    }
}

// Helper: tail F32 GEMV block (1 warp per row, 8 rows per 256-thread block) for fused L.ab.
template <int T>
__device__ __forceinline__ void q35_tail_f32_block(
        const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ out, int nrows, int b_local) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = b_local * 8 + warp;
    if (row >= nrows) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 4
    for (int i = lane; i < N / 4; i += 32) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + (size_t) t * N) + i);
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) out[(size_t) t * nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Dense Q4_K x T q8_1 vectors (LPR = 8 for large nrows, LPR = 32 for <= 4096).
// Optional fused F32 tail (ab_W != nullptr) appended as extra grid blocks.
// -----------------------------------------------------------------------------
template <int T, int LPR>
__global__ void __launch_bounds__(256) k_q35_dense_q4k(
        const uint8_t* __restrict__ W, int nrows, int ncols,
        const block_q8_1* __restrict__ y, float* __restrict__ out,
        int q_blocks, const float* __restrict__ ab_W, const float* __restrict__ ab_x,
        float* __restrict__ ab_out, int ab_rows) {
    if (ab_W && (int) blockIdx.x >= q_blocks) {
        q35_tail_f32_block<T>(ab_W, ab_x, ab_out, ab_rows, (int) blockIdx.x - q_blocks);
        return;
    }
    const int row = blockIdx.x * (256 / LPR) + (threadIdx.x / LPR);
    const int laneg = threadIdx.x & (LPR - 1);
    if (row >= nrows) return;

    const int ngroups = ncols >> 6;
    const int y_stride = ncols >> 5;
    const uint8_t* wrow = W + (size_t) row * (size_t) (ncols >> 8) * 144;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;

    if constexpr (LPR == 16) {
        if (ngroups == 32) {
            q35_q4k_2group_dot<T>(wrow, laneg, y, y_stride, acc);
        } else {
            for (int g = laneg; g < ngroups; g += 16) q35_q4k_group_dot<T>(wrow, g, y, y_stride, acc);
        }
    } else {
        for (int g = laneg; g < ngroups; g += LPR) q35_q4k_group_dot<T>(wrow, g, y, y_stride, acc);
    }

    constexpr unsigned base_mask = (LPR == 32) ? 0xffffffffu : ((1u << (LPR & 31)) - 1u);
    const unsigned mask = (LPR == 32) ? 0xffffffffu : (base_mask << ((threadIdx.x & 31) & ~(LPR - 1)));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        if constexpr (LPR >= 32) v += __shfl_xor_sync(mask, v, 16);
        if constexpr (LPR >= 16) v += __shfl_xor_sync(mask, v, 8);
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        if (laneg == 0) out[(size_t) t * nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Dense Q6_K x T q8_1 vectors (LPR = 16 for large nrows, LPR = 32 for <= 4096).
// Optional fused F32 tail (ab_W != nullptr) appended as extra grid blocks.
// -----------------------------------------------------------------------------
template <int T, int LPR>
__global__ void __launch_bounds__(256) k_q35_dense_q6k(
        const uint8_t* __restrict__ W, int nrows, int ncols,
        const block_q8_1* __restrict__ y, float* __restrict__ out,
        int q_blocks, const float* __restrict__ ab_W, const float* __restrict__ ab_x,
        float* __restrict__ ab_out, int ab_rows) {
    if (ab_W && (int) blockIdx.x >= q_blocks) {
        q35_tail_f32_block<T>(ab_W, ab_x, ab_out, ab_rows, (int) blockIdx.x - q_blocks);
        return;
    }
    const int row = blockIdx.x * (256 / LPR) + (threadIdx.x / LPR);
    const int laneg = threadIdx.x & (LPR - 1);
    if (row >= nrows) return;

    const int nblocks = ncols >> 8;
    const int y_stride = ncols >> 5;
    const uint8_t* wrow = W + (size_t) row * (size_t) nblocks * 210;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;

    if constexpr (LPR == 16) {
        if ((nblocks & 1) == 0) {
            for (int b = 0; b < nblocks; b += 2) {
                q35_q6k_sg_dot<T, 0>(wrow, b,     laneg, y, y_stride, acc);
                q35_q6k_sg_dot<T, 1>(wrow, b + 1, laneg, y, y_stride, acc);
            }
        } else {
            for (int b = 0; b < nblocks; ++b) q35_q6k_sg_dot<T, 2>(wrow, b, laneg, y, y_stride, acc);
        }
    } else {
        const int nsg = ncols >> 4;
        for (int g = laneg; g < nsg; g += LPR) q35_q6k_sg_dot<T, 2>(wrow, g >> 4, g & 15, y, y_stride, acc);
    }

    constexpr unsigned base_mask = (LPR == 32) ? 0xffffffffu : ((1u << (LPR & 31)) - 1u);
    const unsigned mask = (LPR == 32) ? 0xffffffffu : (base_mask << ((threadIdx.x & 31) & ~(LPR - 1)));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        if constexpr (LPR >= 32) v += __shfl_xor_sync(mask, v, 16);
        v += __shfl_xor_sync(mask, v, 8);
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        if (laneg == 0) out[(size_t) t * nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Fused QKV (3 dense projections sharing input y, LPR = 16 -> 16 rows/block -> 320 blocks = 4 waves).
// Uses MLP = 2 2-group Q4_K loads for wq and branchless 2-block-unrolled Q6_K loads for wk/wv.
// -----------------------------------------------------------------------------
struct Q35Seg {
    const uint8_t* p;
    float* out;
    int nrows;
    int b0;     // starting block index in grid
    bool is_q4;
};

template <int T>
__global__ void __launch_bounds__(256) k_q35_qkv_fast(
        Q35Seg s0, Q35Seg s1, Q35Seg s2, int ncols, const block_q8_1* __restrict__ y) {
    const int bid = blockIdx.x;
    const Q35Seg seg = bid < s1.b0 ? s0 : (bid < s2.b0 ? s1 : s2);
    const int row = (bid - seg.b0) * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    if (row >= seg.nrows) return;

    const int y_stride = ncols >> 5;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;

    if (seg.is_q4) {
        const int ngroups = ncols >> 6;
        const uint8_t* wrow = seg.p + (size_t) row * (size_t) (ncols >> 8) * 144;
        if (ngroups == 32) {
            q35_q4k_2group_dot<T>(wrow, lane16, y, y_stride, acc);
        } else {
            for (int g = lane16; g < ngroups; g += 16) q35_q4k_group_dot<T>(wrow, g, y, y_stride, acc);
        }
    } else {
        const int nblocks = ncols >> 8;
        const uint8_t* wrow = seg.p + (size_t) row * (size_t) nblocks * 210;
        if ((nblocks & 1) == 0) {
            for (int b = 0; b < nblocks; b += 2) {
                q35_q6k_sg_dot<T, 0>(wrow, b,     lane16, y, y_stride, acc);
                q35_q6k_sg_dot<T, 1>(wrow, b + 1, lane16, y, y_stride, acc);
            }
        } else {
            for (int b = 0; b < nblocks; ++b) q35_q6k_sg_dot<T, 2>(wrow, b, lane16, y, y_stride, acc);
        }
    }

    const unsigned mask = 0xffffu << ((threadIdx.x & 31) & ~15);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += __shfl_xor_sync(mask, v, 8);
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        if (lane16 == 0) seg.out[(size_t) t * seg.nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Direct-packed GDN ssm_out Q4_K (LPR = 16 -> 16 rows/block -> 128 blocks, 100% active lanes + MLP=2).
// Eliminates k_q35_pack_q8_1 launch AND skips all zero-padded sub-blocks!
// -----------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256) k_q35_ssm_out_q4k(
        const uint8_t* __restrict__ W, int nrows, int padded_cols, int live_cols,
        const int* __restrict__ pack32, const block_q8_1* __restrict__ y, float* __restrict__ out) {
    constexpr int LPR = 16;
    const int row = blockIdx.x * (256 / LPR) + (threadIdx.x / LPR);
    const int lane16 = threadIdx.x & (LPR - 1);
    if (row >= nrows) return;

    const int ngroups = padded_cols >> 6;   // 20 (1280) or 24 (1536)
    const int y_stride = live_cols >> 5;
    const uint8_t* wrow = W + (size_t) row * (size_t) (padded_cols >> 8) * 144;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;

    for (int g = lane16; g < ngroups; g += LPR) {
        const int s0 = __ldg(pack32 + 2 * g);
        const int s1 = __ldg(pack32 + 2 * g + 1);
        if (s0 < 0 && s1 < 0) continue;

        const int b = g >> 2, jg = g & 3;
        const uint8_t* blk = wrow + (size_t) b * 144;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
        const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));

        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        float sc0, m0, sc1, m1;
        q35_q4k_sm(hdr, 2 * jg, sc0, m0);
        q35_q4k_sm(hdr, 2 * jg + 1, sc1, m1);
        const float ds0 = d * sc0, ds1 = d * sc1;
        const float dm0 = dmin * m0, dm1 = dmin * m1;

        constexpr uint32_t m4 = 0x0F0F0F0Fu;
        const int wl0 = (int) (q0.x & m4), wl1 = (int) (q0.y & m4), wl2 = (int) (q0.z & m4), wl3 = (int) (q0.w & m4);
        const int wl4 = (int) (q1.x & m4), wl5 = (int) (q1.y & m4), wl6 = (int) (q1.z & m4), wl7 = (int) (q1.w & m4);
        const int wh0 = (int) ((q0.x >> 4) & m4), wh1 = (int) ((q0.y >> 4) & m4), wh2 = (int) ((q0.z >> 4) & m4), wh3 = (int) ((q0.w >> 4) & m4);
        const int wh4 = (int) ((q1.x >> 4) & m4), wh5 = (int) ((q1.y >> 4) & m4), wh6 = (int) ((q1.z >> 4) & m4), wh7 = (int) ((q1.w >> 4) & m4);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yt = y + (size_t) t * y_stride;
            if (s0 >= 0) {
                const block_q8_1& yb = yt[s0];
                const int* a = reinterpret_cast<const int*>(yb.qs);
                int dl = __dp4a(wl0, a[0], 0);
                dl = __dp4a(wl1, a[1], dl);
                dl = __dp4a(wl2, a[2], dl);
                dl = __dp4a(wl3, a[3], dl);
                dl = __dp4a(wl4, a[4], dl);
                dl = __dp4a(wl5, a[5], dl);
                dl = __dp4a(wl6, a[6], dl);
                dl = __dp4a(wl7, a[7], dl);
                const float2 f = __half22float2(yb.ds);
                acc[t] += fmaf(ds0 * f.x, (float) dl, -(dm0 * f.y));
            }
            if (s1 >= 0) {
                const block_q8_1& yb = yt[s1];
                const int* a = reinterpret_cast<const int*>(yb.qs);
                int dh = __dp4a(wh0, a[0], 0);
                dh = __dp4a(wh1, a[1], dh);
                dh = __dp4a(wh2, a[2], dh);
                dh = __dp4a(wh3, a[3], dh);
                dh = __dp4a(wh4, a[4], dh);
                dh = __dp4a(wh5, a[5], dh);
                dh = __dp4a(wh6, a[6], dh);
                dh = __dp4a(wh7, a[7], dh);
                const float2 f = __half22float2(yb.ds);
                acc[t] += fmaf(ds1 * f.x, (float) dh, -(dm1 * f.y));
            }
        }
    }

    const unsigned mask = 0xffffu << ((threadIdx.x & 31) & ~15);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += __shfl_xor_sync(mask, v, 8);
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        if (lane16 == 0) out[(size_t) t * nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Fast MoE Gate|Up Q4_K (LPR = 16 -> 16 rows/block -> 200-240 blocks on 80 SMs, MLP = 2!).
// Loads 2 groups (g and g + 16) upfront per lane to hide DRAM latency, reuses across T tokens.
// -----------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256) k_q35_moe_gu_q4k(
        const uint8_t* __restrict__ wbase, size_t w_stride, size_t row_bytes, int nrows,
        const Job* __restrict__ jobs, const int* __restrict__ njobs,
        const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;

    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();

    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;   // N == 2048 -> 32 groups (2 per lane: lane16 and lane16 + 16!)
    if (row >= nrows) return;
    static_assert(N == 2048, "k_q35_moe_gu_q4k assumes N == 2048 (32 groups)");

    const int n = jb.n;
    const int b0 = lane16 >> 2, jg = lane16 & 3;
    const uint8_t* wrow = wbase + (size_t) jb.w * w_stride + (size_t) row * row_bytes;
    const uint8_t* blk0 = wrow + (size_t) b0 * 144;
    const uint8_t* blk1 = wrow + (size_t) (b0 + 4) * 144;
    // Issue both groups' loads together for MLP = 2!
    const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
    const uint4 q00  = __ldg(reinterpret_cast<const uint4*>(blk0 + 16 + 32 * jg));
    const uint4 q01  = __ldg(reinterpret_cast<const uint4*>(blk0 + 32 + 32 * jg));
    const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
    const uint4 q10  = __ldg(reinterpret_cast<const uint4*>(blk1 + 16 + 32 * jg));
    const uint4 q11  = __ldg(reinterpret_cast<const uint4*>(blk1 + 32 + 32 * jg));

    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) acc[j] = 0.f;

    constexpr uint32_t m4 = 0x0F0F0F0Fu;
    constexpr int y_stride = N / 32;
    auto dot_group = [&](const uint4& hdr, const uint4& q0, const uint4& q1, int b) {
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        float sc0, m0, sc1, m1;
        q35_q4k_sm(hdr, 2 * jg, sc0, m0);
        q35_q4k_sm(hdr, 2 * jg + 1, sc1, m1);
        const float ds0 = d * sc0, ds1 = d * sc1;
        const float dm0 = dmin * m0, dm1 = dmin * m1;

        const int wl0 = (int) (q0.x & m4), wl1 = (int) (q0.y & m4), wl2 = (int) (q0.z & m4), wl3 = (int) (q0.w & m4);
        const int wl4 = (int) (q1.x & m4), wl5 = (int) (q1.y & m4), wl6 = (int) (q1.z & m4), wl7 = (int) (q1.w & m4);
        const int wh0 = (int) ((q0.x >> 4) & m4), wh1 = (int) ((q0.y >> 4) & m4), wh2 = (int) ((q0.z >> 4) & m4), wh3 = (int) ((q0.w >> 4) & m4);
        const int wh4 = (int) ((q1.x >> 4) & m4), wh5 = (int) ((q1.y >> 4) & m4), wh6 = (int) ((q1.z >> 4) & m4), wh7 = (int) ((q1.w >> 4) & m4);

#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const block_q8_1* yb = y + (size_t) jb.y[j] * y_stride + (b * 8 + jg * 2);
            const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
            const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
            int dl = __dp4a(wl0, a0[0], 0);
            dl = __dp4a(wl1, a0[1], dl);
            dl = __dp4a(wl2, a0[2], dl);
            dl = __dp4a(wl3, a0[3], dl);
            dl = __dp4a(wl4, a0[4], dl);
            dl = __dp4a(wl5, a0[5], dl);
            dl = __dp4a(wl6, a0[6], dl);
            dl = __dp4a(wl7, a0[7], dl);

            int dh = __dp4a(wh0, a1[0], 0);
            dh = __dp4a(wh1, a1[1], dh);
            dh = __dp4a(wh2, a1[2], dh);
            dh = __dp4a(wh3, a1[3], dh);
            dh = __dp4a(wh4, a1[4], dh);
            dh = __dp4a(wh5, a1[5], dh);
            dh = __dp4a(wh6, a1[6], dh);
            dh = __dp4a(wh7, a1[7], dh);

            const float2 f0 = __half22float2(yb[0].ds);
            const float2 f1 = __half22float2(yb[1].ds);
            acc[j] += fmaf(ds0 * f0.x, (float) dl, fmaf(ds1 * f1.x, (float) dh, -(dm0 * f0.y + dm1 * f1.y)));
        }
    };
    dot_group(hdr0, q00, q01, b0);
    dot_group(hdr1, q10, q11, b0 + 4);

    const unsigned mask = 0xffffu << ((threadIdx.x & 31) & ~15);
#pragma unroll
    for (int j = 0; j < T; ++j) {
        if (j >= n) break;
        float v = acc[j];
        v += __shfl_xor_sync(mask, v, 8);
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        if (lane16 == 0) out[(size_t) jb.out[j] * nrows + row] = v;
    }
}

// -----------------------------------------------------------------------------
// Fused SwiGLU + Q8_1 quant + Owned-Subblock-Only MoE Down (Q4_K and Q6_K).
// Q4_K: LPR = 4 (64 rows/block, 1 pair of 64 weights/lane -> zero duplicate loads).
// Q6_K: LPR = 8 (32 rows/block, 1 full 32-weight quarter/lane, aligned u32 loads).
// -----------------------------------------------------------------------------
template <int T, bool IS_Q4>
__global__ void __launch_bounds__(256) k_q35_moe_down_fused(
        const uint8_t* __restrict__ wbase, size_t w_stride, size_t row_bytes,
        int nrows, int ffs, int ff_at,
        const Job* __restrict__ jobs, const int* __restrict__ njobs,
        const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (njobs && ji >= *njobs) return;

    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();

    const int n = jb.n;
    const int nb_live = ffs >> 5;   // 5 (160) or 6 (192) live 32-weight blocks
    __shared__ block_q8_1 sq[T * 8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int it = warp; it < n * nb_live; it += 8) {
        const int j = it / nb_live, lb = it % nb_live;
        const float* row_gu = gu + (size_t) jb.y[j] * (2 * ffs);
        const float g = row_gu[lb * 32 + lane];
        const float u = row_gu[ffs + lb * 32 + lane];
        const float xi = (g / (1.0f + __expf(-g))) * u;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d8 = amax / 127.0f;
        block_q8_1& dst = sq[j * nb_live + lb];
        dst.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d8);
        if (lane == 0) dst.ds = make_half2(__float2half(d8), __float2half(sm));
    }
    __syncthreads();

    const int sb0 = ff_at >> 5;

    if constexpr (IS_Q4) {
        constexpr int LPR = 4;
        const int row = blockIdx.x * (256 / LPR) + (threadIdx.x / LPR);
        const int lane4 = threadIdx.x & (LPR - 1);
        if (row >= nrows) return;

        float acc[T];
#pragma unroll
        for (int j = 0; j < T; ++j) acc[j] = 0.f;

        const int pair0 = sb0 >> 1;
        const int gpair = pair0 + lane4;
        const int lb_lo = gpair * 2 - sb0;
        const int lb_hi = lb_lo + 1;
        const bool has_lo = lb_lo >= 0 && lb_lo < nb_live;
        const bool has_hi = lb_hi >= 0 && lb_hi < nb_live;

        if (has_lo || has_hi) {
            const int b = gpair >> 2, jg = gpair & 3;
            const uint8_t* blk = wbase + (size_t) jb.w * w_stride + (size_t) row * row_bytes + (size_t) b * 144;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));

            const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
            float sc0, m0, sc1, m1;
            q35_q4k_sm(hdr, 2 * jg, sc0, m0);
            q35_q4k_sm(hdr, 2 * jg + 1, sc1, m1);
            const float ds0 = d * sc0, ds1 = d * sc1;
            const float dm0 = dmin * m0, dm1 = dmin * m1;

            constexpr uint32_t m4 = 0x0F0F0F0Fu;
            const int wl0 = (int) (q0.x & m4), wl1 = (int) (q0.y & m4), wl2 = (int) (q0.z & m4), wl3 = (int) (q0.w & m4);
            const int wl4 = (int) (q1.x & m4), wl5 = (int) (q1.y & m4), wl6 = (int) (q1.z & m4), wl7 = (int) (q1.w & m4);
            const int wh0 = (int) ((q0.x >> 4) & m4), wh1 = (int) ((q0.y >> 4) & m4), wh2 = (int) ((q0.z >> 4) & m4), wh3 = (int) ((q0.w >> 4) & m4);
            const int wh4 = (int) ((q1.x >> 4) & m4), wh5 = (int) ((q1.y >> 4) & m4), wh6 = (int) ((q1.z >> 4) & m4), wh7 = (int) ((q1.w >> 4) & m4);

#pragma unroll 1
            for (int j = 0; j < n; ++j) {
                float s = 0.f;
                if (has_lo) {
                    const block_q8_1& yb = sq[j * nb_live + lb_lo];
                    const int* a = reinterpret_cast<const int*>(yb.qs);
                    int dl = __dp4a(wl0, a[0], 0);
                    dl = __dp4a(wl1, a[1], dl);
                    dl = __dp4a(wl2, a[2], dl);
                    dl = __dp4a(wl3, a[3], dl);
                    dl = __dp4a(wl4, a[4], dl);
                    dl = __dp4a(wl5, a[5], dl);
                    dl = __dp4a(wl6, a[6], dl);
                    dl = __dp4a(wl7, a[7], dl);
                    const float2 f = __half22float2(yb.ds);
                    s += fmaf(ds0 * f.x, (float) dl, -(dm0 * f.y));
                }
                if (has_hi) {
                    const block_q8_1& yb = sq[j * nb_live + lb_hi];
                    const int* a = reinterpret_cast<const int*>(yb.qs);
                    int dh = __dp4a(wh0, a[0], 0);
                    dh = __dp4a(wh1, a[1], dh);
                    dh = __dp4a(wh2, a[2], dh);
                    dh = __dp4a(wh3, a[3], dh);
                    dh = __dp4a(wh4, a[4], dh);
                    dh = __dp4a(wh5, a[5], dh);
                    dh = __dp4a(wh6, a[6], dh);
                    dh = __dp4a(wh7, a[7], dh);
                    const float2 f = __half22float2(yb.ds);
                    s += fmaf(ds1 * f.x, (float) dh, -(dm1 * f.y));
                }
                acc[j] = s;
            }
        }

        const unsigned mask = 0xfu << ((threadIdx.x & 31) & ~3);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if (j >= n) break;
            float v = acc[j];
            v += __shfl_xor_sync(mask, v, 2);
            v += __shfl_xor_sync(mask, v, 1);
            if (lane4 == 0) out[(size_t) jb.out[j] * nrows + row] = v;
        }
    } else {
        // Q6_K: 8 lanes per row -> 32 rows per 256-thread block.
        // Each active lane (lane8 < nb_live) covers one full 32-weight quarter (2 scale halves).
        constexpr int LPR = 8;
        const int row = blockIdx.x * (256 / LPR) + (threadIdx.x / LPR);
        const int lane8 = threadIdx.x & (LPR - 1);
        if (row >= nrows) return;

        float acc[T];
#pragma unroll
        for (int j = 0; j < T; ++j) acc[j] = 0.f;

        if (lane8 < nb_live) {
            const int gsb = sb0 + lane8;
            const int b = gsb >> 3, sb = gsb & 7;
            const int group = sb >> 2, quarter = sb & 3;
            const uint8_t* blk = wbase + (size_t) jb.w * w_stride + (size_t) row * row_bytes + (size_t) b * 210;
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const float ds0 = d * (float) (int8_t) __ldg(blk + 192 + sb * 2);
            const float ds1 = d * (float) (int8_t) __ldg(blk + 192 + sb * 2 + 1);

            const int ql_off = group * 64 + (quarter & 1) * 32;
            const int qh_off = 128 + group * 32;
            const int ql_sh = (quarter >> 1) * 4, qh_sh = quarter * 2;

            uint32_t l0, l1, l2, l3, l4, l5, l6, l7;
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            ld_u32x8_align2_branchless(blk + ql_off, l0, l1, l2, l3, l4, l5, l6, l7);
            ld_u32x8_align2_branchless(blk + qh_off, h0, h1, h2, h3, h4, h5, h6, h7);

            const int32_t w0 = q6_unpack4(l0, h0, ql_sh, qh_sh);
            const int32_t w1 = q6_unpack4(l1, h1, ql_sh, qh_sh);
            const int32_t w2 = q6_unpack4(l2, h2, ql_sh, qh_sh);
            const int32_t w3 = q6_unpack4(l3, h3, ql_sh, qh_sh);
            const int32_t w4 = q6_unpack4(l4, h4, ql_sh, qh_sh);
            const int32_t w5 = q6_unpack4(l5, h5, ql_sh, qh_sh);
            const int32_t w6 = q6_unpack4(l6, h6, ql_sh, qh_sh);
            const int32_t w7 = q6_unpack4(l7, h7, ql_sh, qh_sh);

#pragma unroll 1
            for (int j = 0; j < n; ++j) {
                const block_q8_1& yb = sq[j * nb_live + lane8];
                const int* a = reinterpret_cast<const int*>(yb.qs);
                int s0 = __dp4a(w0, a[0], 0);
                s0 = __dp4a(w1, a[1], s0);
                s0 = __dp4a(w2, a[2], s0);
                s0 = __dp4a(w3, a[3], s0);
                int s1 = __dp4a(w4, a[4], 0);
                s1 = __dp4a(w5, a[5], s1);
                s1 = __dp4a(w6, a[6], s1);
                s1 = __dp4a(w7, a[7], s1);
                const float d8 = __low2float(yb.ds);
                acc[j] = d8 * fmaf(ds0, (float) s0, ds1 * (float) s1);
            }
        }

        const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if (j >= n) break;
            float v = acc[j];
            v += __shfl_xor_sync(mask, v, 4);
            v += __shfl_xor_sync(mask, v, 2);
            v += __shfl_xor_sync(mask, v, 1);
            if (lane8 == 0) out[(size_t) jb.out[j] * nrows + row] = v;
        }
    }
}

}  // namespace
