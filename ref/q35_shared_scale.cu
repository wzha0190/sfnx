// Matched-input prototype: reduce canonical Q8_K signed extrema before projections.
// Kept outside the engine until its byte and timing controls pass in an exclusive window.
#include "q35_shared_scale.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
using fnx::q35::Q8KExtremum;
using fnx::q35::merge_q8k_extremum;

constexpr int QK = 256;

struct Block {
    float scale;
    int8_t code[QK];
    int16_t sum[QK / 16];
};
static_assert(sizeof(Block) == 292, "GGML Q8_K interchange layout");

template <bool Q4>
__global__ void project(const uint8_t* w, const Block* x, float* out, int blocks, int cols) {
    constexpr int bytes = Q4 ? 144 : 210;
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (o >= cols) return;
    const int lane = threadIdx.x % 32;
    const int subgroup = lane / 8;
    const int group = lane % 8;
    float lane_sum = 0.f;
    const auto* input = x + (size_t) blockIdx.y * blocks;
    const auto* weights = w + (size_t) o * blocks * bytes;
    for (int base = 0; base < blocks; base += 4) {
        const int b = base + subgroup;
        fnx::q35::Q8KDotTerms term{};
        float d = 0.f, m = 0.f;
        if (b < blocks) {
            const auto* p = weights + b * bytes;
            const auto& a = input[b];
            const int j = group * 32;
            const auto* v = reinterpret_cast<const int*>(a.code + j);
            if constexpr (Q4) {
                const auto* q = reinterpret_cast<const unsigned*>(p + 16 + group / 2 * 32);
                int dot = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    dot = __dp4a(int((q[i] >> (4 * (group % 2))) & 0x0f0f0f0fu), v[i], dot);
                const auto c = fnx::q35::q4_k_components(p, j);
                term = {c.scale * dot, c.min * (int(a.sum[2 * group]) + int(a.sum[2 * group + 1]))};
                d = __half2float(__ushort_as_half(fnx::q35::le16(p))) * a.scale;
                m = __half2float(__ushort_as_half(fnx::q35::le16(p + 2))) * a.scale;
            } else {
                int dot[2] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned q = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const auto c = fnx::q35::q6_k_components(p, j + i * 4 + k);
                        q |= (unsigned(c.code) & 255u) << (8 * k);
                    }
                    dot[i / 4] = __dp4a(int(q), v[i], dot[i / 4]);
                }
                term.product = int(int8_t(p[192 + 2 * group])) * dot[0] + int(int8_t(p[193 + 2 * group])) * dot[1];
                d = __half2float(__ushort_as_half(fnx::q35::le16(p + 208))) * a.scale;
            }
        }
#pragma unroll
        for (int step = 4; step > 0; step /= 2) {
            term.product += __shfl_xor_sync(0xffffffff, term.product, step, 8);
            term.offset += __shfl_xor_sync(0xffffffff, term.offset, step, 8);
        }
        if (group == 0)
            lane_sum += __fsub_rn(__fmul_rn(d, float(term.product)), __fmul_rn(m, float(term.offset)));
    }
    lane_sum += __shfl_xor_sync(0xffffffff, lane_sum, 16);
    lane_sum += __shfl_xor_sync(0xffffffff, lane_sum, 8);
    if (lane == 0) out[(size_t) blockIdx.y * cols + o] = lane_sum;
}

__device__ Q8KExtremum warp_max(Q8KExtremum e) {
    for (int d = 16; d > 0; d /= 2) {
        const Q8KExtremum other{__shfl_xor_sync(0xffffffff, e.value, d),
                               __shfl_xor_sync(0xffffffff, e.column, d)};
        e = merge_q8k_extremum(e, other);
    }
    return e;
}

// One CUDA block per (row, original K block). The fixed ownership mask
// repeats across the rows of a projection.
__global__ void collect(const float* x, const uint8_t* owned, Q8KExtremum* extrema, int blocks_per_row) {
    const int col = threadIdx.x;
    const float* a = x + blockIdx.x * QK;
    const uint8_t* mask = owned + (blockIdx.x % blocks_per_row) * QK;
    Q8KExtremum e = mask[col] ? Q8KExtremum{a[col], col} : Q8KExtremum{0.f, QK};
    e = warp_max(e);
    __shared__ Q8KExtremum warp[8];
    if (col % 32 == 0) warp[col / 32] = e;
    __syncthreads();
    if (col < 32) {
        e = warp_max(col < 8 ? warp[col] : Q8KExtremum{0.f, QK});
        if (col == 0) extrema[blockIdx.x] = e;
    }
}

__global__ void quantize(const float* x, const uint8_t* owned, const Q8KExtremum* combined, Block* out, int blocks_per_row) {
    const int col = threadIdx.x;
    const float peak = combined[blockIdx.x].value;
    const float inv = peak == 0.f ? 0.f : __fdiv_rn(-127.f, peak);
    const auto i = blockIdx.x * QK + col;
    int q = 0;
    if (inv != 0.f && owned[(blockIdx.x % blocks_per_row) * QK + col]) {
        q = min(127, __float2int_rn(__fmul_rn(x[i], inv)));
    }
    out[blockIdx.x].code[col] = int8_t(q);
    for (int d = 8; d > 0; d /= 2) q += __shfl_xor_sync(0xffffffff, q, d);
    if (col % 16 == 0) out[blockIdx.x].sum[col / 16] = int16_t(q);
    if (col == 0) out[blockIdx.x].scale = inv == 0.f ? 0.f : __fdiv_rn(1.f, inv);
}

// Each projection row has the same block ownership. The fast path for an
// unsplit block is the local peak; crossing blocks read one peak per owner.
__global__ void combine(const Q8KExtremum* local, const Q8KExtremum* peer_a, const Q8KExtremum* peer_b,
                        const uint8_t* owners, int blocks_per_row, int count, Q8KExtremum* merged) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint8_t needs = owners[i % blocks_per_row];
    auto e = local[i];
    if (needs & 1) e = merge_q8k_extremum(e, peer_a[i]);
    if (needs & 2) e = merge_q8k_extremum(e, peer_b[i]);
    merged[i] = e;
}
}  // namespace

extern "C" cudaError_t q35_collect_q8k_extrema(const float* x, const uint8_t* owned,
                                              Q8KExtremum* extrema, int block_count, int blocks_per_row,
                                              cudaStream_t stream) {
    if (!x || !owned || !extrema || block_count <= 0 || blocks_per_row <= 0 ||
            block_count % blocks_per_row) return cudaErrorInvalidValue;
    collect<<<block_count, QK, 0, stream>>>(x, owned, extrema, blocks_per_row);
    return cudaGetLastError();
}

extern "C" cudaError_t q35_combine_q8k_extrema(const Q8KExtremum* local, const Q8KExtremum* peer_a,
                                               const Q8KExtremum* peer_b, const uint8_t* owners, Q8KExtremum* merged,
                                               int block_count, int blocks_per_row, cudaStream_t stream) {
    if (!local || !peer_a || !peer_b || !owners || !merged || block_count <= 0 || blocks_per_row <= 0 ||
            block_count % blocks_per_row) return cudaErrorInvalidValue;
    // The caller must establish peer visibility and enqueue dependencies
    // on each producing stream before launching this consumer.
    constexpr int threads = 256;
    combine<<<(block_count + threads - 1) / threads, threads, 0, stream>>>(local, peer_a, peer_b, owners,
                                                                         blocks_per_row, block_count, merged);
    return cudaGetLastError();
}

extern "C" cudaError_t q35_quantize_q8k_masked(const float* x, const uint8_t* owned,
                                              const Q8KExtremum* combined, void* out,
                                              int block_count, int blocks_per_row, cudaStream_t stream) {
    if (!x || !owned || !combined || !out || block_count <= 0 || blocks_per_row <= 0 ||
            block_count % blocks_per_row) return cudaErrorInvalidValue;
    quantize<<<block_count, QK, 0, stream>>>(x, owned, combined, static_cast<Block*>(out), blocks_per_row);
    return cudaGetLastError();
}

extern "C" cudaError_t q35_project_q8k_native(const uint8_t* weights, const void* packed, float* output,
                                             int blocks, int cols, int rows, bool q4, cudaStream_t stream) {
    if (!weights || !packed || !output || blocks <= 0 || cols <= 0 || rows <= 0 || rows > 512)
        return cudaErrorInvalidValue;
    const dim3 grid((cols + 7) / 8, rows);
    if (q4) project<true><<<grid, 256, 0, stream>>>(weights, static_cast<const Block*>(packed), output, blocks, cols);
    else project<false><<<grid, 256, 0, stream>>>(weights, static_cast<const Block*>(packed), output, blocks, cols);
    return cudaGetLastError();
}
