// CPU-order router and top-8 weights; the shared gate uses vec_dot at every width.
#pragma once

#include "q35_cpu_hc.cuh"
#include "q35_router_order.hpp"

namespace fnx::q35 {

template <bool Tiny>
__device__ inline float router_dot(const float* weight, const float* input) {
    constexpr int lanes = Tiny ? 8 : 32;
    constexpr unsigned mask = Tiny ? 0xffu : 0xffffffffu;
    const int lane = threadIdx.x % 32;
    if (lane >= lanes) return 0.f;
    float sum = 0.f;
    for (int i = lane; i < width; i += lanes)
        sum = __fmaf_rn(weight[i], input[i], sum);
    if constexpr (!Tiny) {
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 16));
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 8));
    }
    sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 4));
    if constexpr (Tiny) {
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 2));
        return __fadd_rn(sum, __shfl_xor_sync(mask, sum, 1));
    } else {
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 1));
        return __fadd_rn(sum, __shfl_xor_sync(mask, sum, 2));
    }
}

template <bool Tiny>
static __global__ void router_logits_cpu_order(const float* weight, const float* input, float* logits) {
    constexpr int outputs = experts + 1;
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32, row = blockIdx.y;
    if (o >= outputs) return;
    const float* w = weight + size_t(o) * width;
    const float* x = input + size_t(row) * width;
    const float sum = o == experts ? router_dot<false>(w, x) : router_dot<Tiny>(w, x);
    if (threadIdx.x % 32 == 0) logits[size_t(row) * outputs + o] = sum;
}

static __global__ void route_cpu_order(const float* logits, int* ids, float* weights) {
    const int r = blockIdx.x, i = threadIdx.x;
    const float* src = logits + size_t(r) * (experts + 1);
    __shared__ float probs[experts], accum[experts / 8], peaks[experts / 32], reciprocal;
    __shared__ int ranked[experts];
    float peak = src[i];
    for (int offset = 16; offset != 0; offset /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    if (i % 32 == 0) peaks[i / 32] = peak;
    __syncthreads();
    peak = peaks[0];
    for (int j = 1; j < experts / 32; ++j) peak = fmaxf(peak, peaks[j]);
    probs[i] = cpu_vec_exp(__fsub_rn(src[i], peak));
    __syncthreads();
    if (i < experts / 8) {
        const float* p = probs + i * 8;
        const float a = __fadd_rn(p[0], p[4]), b = __fadd_rn(p[1], p[5]);
        const float c = __fadd_rn(p[2], p[6]), d = __fadd_rn(p[3], p[7]);
        accum[i] = __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
    }
    __syncthreads();
    if (i == 0) {
        double sum = 0;
        for (int j = 0; j < experts / 8; ++j) sum += double(accum[j]);
        reciprocal = float(1.0 / sum);
    }
    __syncthreads();
    probs[i] = __fmul_rn(probs[i], reciprocal);
    __syncthreads();
    if (i == 0) {
        router_top(probs, ranked);
        double sum = 0;
        for (int j = 0; j < top_experts; ++j) sum += double(probs[ranked[j]]);
        const float divisor = fmaxf(float(sum), 6.103515625e-5f);
        for (int j = 0; j < top_experts; ++j) {
            ids[r * top_experts + j] = ranked[j];
            weights[r * top_experts + j] = __fdiv_rn(probs[ranked[j]], divisor);
        }
    }
}

}  // namespace fnx::q35
