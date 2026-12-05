// CPU-order indexer from prepared F32 queries and F16 pooled keys.
#pragma once

#include "q35_pool_top.hpp"
#include "q35_shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fnx::q35 {

__device__ inline float qsa_cpu_score(const float* q, const __half* k, int lane) {
    const float scale = __fdiv_rn(1.f, __fsqrt_rn(float(idx_dim)));
    float total = 0.f;
    for (int h = 0; h < idx_heads; ++h) {
        float value = 0.f;
        for (int i = lane; i < idx_dim; i += 32)
            value = __fmaf_rn(q[h * idx_dim + i], __half2float(k[i]), value);
        // AVX2 ggml_vec_dot_f32 sums four 8-lane accumulators as
        // (a0 + a2) + (a1 + a3), then ((b0+b4)+(b1+b5))+((b2+b6)+(b3+b7)).
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, 16));
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, 8));
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, 4));
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, 1));
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, 2));
        total = __fadd_rn(total, __fmul_rn(fmaxf(value, 0.f), scale));
    }
    return total;
}

static __global__ void qsa_scores_cpu_order(const float* query, const __half* keys, float* scores,
                                            int first, int padded) {
    const int r = blockIdx.y;
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (p >= padded) return;
    const int lane = threadIdx.x % 32;
    const int visible = (first + r + 1) / idx_pool;
    const float score = p < visible ? qsa_cpu_score(query + size_t(r) * idx_heads * idx_dim, keys + p * idx_dim, lane)
                                    : -INFINITY;
    if (lane == 0) scores[size_t(r) * padded + p] = score;
}

static __global__ void qsa_mask_cpu_order(const float* scores, uint8_t* mask, int first, int kv_rows, int padded) {
    constexpr int top = idx_top / idx_pool;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = first + row;
    if (pos >= kv_rows) return;
    const int count = (pos + 1) / idx_pool;
    uint8_t* visible = mask + size_t(row) * kv_rows;
    if (count <= top) {
        for (int i = 0; i <= pos; ++i) visible[i] = 1;
        return;
    }
    int heap[top];
    qsa_top_pools(scores + size_t(row) * padded, padded, heap, top);
    for (int j = 0; j < top; ++j)
        for (int i = 0; i < idx_pool; ++i)
            visible[heap[j] * idx_pool + i] = 1;
    for (int i = count * idx_pool; i <= pos; ++i) visible[i] = 1;
}

}  // namespace fnx::q35
