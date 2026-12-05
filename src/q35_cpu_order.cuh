// CPU-order Q4_K/Q6_K projections from complete original GGUF rows. Eight
// lanes cooperate on one output; only integer partials change hands before
// the CPU's floating-point accumulation order.
#pragma once

#include "q35_quant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fnx::q35 {

struct Q8KBlock {
    float scale;
    int8_t codes[256];
    int16_t sums[16];
};
static_assert(sizeof(Q8KBlock) == 292);

__device__ inline float weight_scale(const uint8_t* p) {
    return __half2float(__ushort_as_half(le16(p)));
}

template <bool Tiled>
__device__ inline float q6_cpu_order(const uint8_t* weight, const Q8KBlock* input, int blocks,
                                      unsigned mask, int lane) {
    float acc = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const auto* w = weight + b * 210;
        const auto* sc = reinterpret_cast<const int8_t*>(w + 192);
        const auto& a = input[b];
        int sum = -32 * (a.sums[2 * lane] * sc[2 * lane] + a.sums[2 * lane + 1] * sc[2 * lane + 1]);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int index = g * 32 + lane * 4;
            unsigned codes = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                codes |= unsigned(q6_k_components(w, index + j).code + 32) << (8 * j);
            const int x = reinterpret_cast<const int*>(a.codes)[index / 4];
            sum += __dp4a(int(codes), x, 0) * sc[index / 16];
        }
        const float d = weight_scale(w + 208);
        if constexpr (Tiled) {
            sum += __shfl_xor_sync(mask, sum, 4, 8);
            sum += __shfl_xor_sync(mask, sum, 2, 8);
            sum += __shfl_xor_sync(mask, sum, 1, 8);
            acc = __fmaf_rn(__fmul_rn(d, float(sum)), a.scale, acc);
        } else {
            acc = __fmaf_rn(__fmul_rn(d, a.scale), float(sum), acc);
        }
    }
    if constexpr (!Tiled) {
        acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 4, 8));
        acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 2, 8));
        acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 1, 8));
    }
    return acc;
}

__device__ inline float q4_cpu_order(const uint8_t* weight, const Q8KBlock* input, int blocks,
                                      unsigned mask, int lane, bool gemm) {
    float acc = 0.f, correction = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const auto* w = weight + b * 144;
        const auto& a = input[b];
        const auto* q4 = reinterpret_cast<const uint32_t*>(w + 16 + (lane / 2) * 32);
        const auto* q8 = reinterpret_cast<const int*>(a.codes + lane * 32);
        int dot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dot = __dp4a(int((q4[i] >> (4 * (lane % 2))) & 0x0f0f0f0f), q8[i], dot);
        const auto block = q4_k_components(w, lane * 32);
        int product = block.scale * dot;
        int offset = block.min * (a.sums[lane * 2] + a.sums[lane * 2 + 1]);
        const float d = __fmul_rn(weight_scale(w), a.scale);
        const float dm = __fmul_rn(weight_scale(w + 2), a.scale);
        product += __shfl_xor_sync(mask, product, 1, 8);
        offset += __shfl_xor_sync(mask, offset, 1, 8);
        if (gemm) {
#pragma unroll
            for (int group = 0; group < 8; group += 2) {
                const int p = __shfl_sync(mask, product, group, 8);
                const int m = __shfl_sync(mask, offset, group, 8);
                acc = __fmaf_rn(float(p), d, acc);
                correction = __fmaf_rn(float(m), dm, correction);
            }
        } else {
            product += __shfl_xor_sync(mask, product, 2, 8);
            product += __shfl_xor_sync(mask, product, 4, 8);
            offset += __shfl_xor_sync(mask, offset, 2, 8);
            offset += __shfl_xor_sync(mask, offset, 4, 8);
            acc = __fmaf_rn(float(product), d, acc);
            correction = __fmaf_rn(float(offset), dm, correction);
        }
    }
    return __fsub_rn(acc, correction);
}

// logical_rows and row_offset identify the CPU prompt dispatch independently
// of how many rows are in this launch. Independent decode lanes use (1, 0).
template <bool Q4, bool TiledQ6 = false>
static __global__ void project_cpu_order(const uint8_t* weights, const Q8KBlock* input, float* output,
                                         int blocks, int cols, int logical_rows, int row_offset) {
    constexpr int row_block_bytes = Q4 ? 144 : 210;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (col >= cols) return;
    const int lane = threadIdx.x % 8;
    const unsigned mask = 0xffu << ((threadIdx.x % 32) / 8 * 8);
    const auto* w = weights + size_t(col) * blocks * row_block_bytes;
    const auto* a = input + size_t(blockIdx.y) * blocks;
    float result;
    if constexpr (Q4) {
        const int row = row_offset + blockIdx.y;
        result = q4_cpu_order(w, a, blocks, mask, lane, row < logical_rows - logical_rows % 4);
    } else {
        result = q6_cpu_order<TiledQ6>(w, a, blocks, mask, lane);
    }
    if (lane == 0) output[size_t(blockIdx.y) * cols + col] = result;
}

}  // namespace fnx::q35
