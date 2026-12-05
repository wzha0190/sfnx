// Complete CPU-order expert dots. Gate/up channels are sharded; down rows
// are sharded after gathering the activations, so each rank can combine all
// eight routed experts and the shared expert in the original order.
#pragma once

#include "q35_cpu_hc.cuh"
#include "q35_cpu_order.cuh"

namespace fnx::q35 {

__device__ inline float ffn_swiglu(float gate, float up) {
    const float silu = __fdiv_rn(gate, __fadd_rn(1.f, cpu_vec_exp(__fsub_rn(0.f, gate))));
    return __fmul_rn(silu, up);
}

template <bool Q4, int Blocks>
__device__ inline float ffn_dot(const uint8_t* w, const Q8KBlock* x, unsigned mask, int lane, bool grouped) {
    if constexpr (Q4) return q4_cpu_order(w, x, Blocks, mask, lane, grouped);
    if (grouped) return q6_cpu_order<true>(w, x, Blocks, mask, lane);
    return q6_cpu_order<false>(w, x, Blocks, mask, lane);
}

template <bool Q4>
static __global__ void ffn_gate_cpu_order(const uint8_t* weights, size_t stride, const Q8KBlock* input,
                                         const int* ids, const int* counts, float* halves, int rows, int first,
                                         int channels) {
    constexpr int blocks = width / 256, row_bytes = blocks * (Q4 ? 144 : 210);
    constexpr int picks_per_half = width / ff;
    static_assert(2 * picks_per_half == top_experts);
    const int channel = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (channel >= channels) return;
    const int route = blockIdx.y, row = route / top_experts, pick = route % top_experts;
    const int expert = ids[route];
    const int lane = threadIdx.x % 8;
    const unsigned mask = 0xffu << ((threadIdx.x % 32) / 8 * 8);
    const auto* w = weights + size_t(expert) * stride + channel * row_bytes;
    const auto* x = input + size_t(row) * blocks;
    // ggml's Q4_K expert path always uses the repacked GEMV order.
    const bool tiled = !Q4 && counts && counts[expert] >= 8;
    const float g = ffn_dot<Q4, blocks>(w, x, mask, lane, tiled);
    const float u = ffn_dot<Q4, blocks>(w + channels * row_bytes, x, mask, lane, tiled);
    if (lane == 0) {
        const size_t at = (size_t(pick / picks_per_half) * rows + row) * width
                        + (pick % picks_per_half) * ff + first + channel;
        halves[at] = ffn_swiglu(g, u);
    }
}

static __global__ void ffn_shared_act_cpu_order(const float* gate_up, float* act, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * ff) return;
    const float* row = gate_up + (i / ff) * 2 * ff;
    const int ch = i % ff;
    act[i] = ffn_swiglu(row[ch], row[ch + ff]);
}

template <bool Q4, bool SharedQ4>
static __global__ void ffn_down_cpu_order(const uint8_t* down, size_t stride, const uint8_t* shared,
                                         const Q8KBlock* packed, const int* ids, const float* top_weights,
                                         const int* counts, const float* logits, float* out, int rows,
                                         int logical_rows, int row_offset, int start, int columns) {
    constexpr int blocks = ff / 256;
    constexpr int down_bytes = blocks * (Q4 ? 144 : 210);
    constexpr int shared_bytes = blocks * (SharedQ4 ? 144 : 210);
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (col >= columns) return;
    const int row = blockIdx.y;
    const int lane = threadIdx.x % 8;
    const unsigned mask = 0xffu << ((threadIdx.x % 32) / 8 * 8);
    float sum = 0.f;
    for (int k = 0; k < top_experts; ++k) {
        const int route = row * top_experts + k, expert = ids[route];
        const bool tiled = !Q4 && counts && counts[expert] >= 8;
        const auto* w = down + size_t(expert) * stride + col * down_bytes;
        const float dot = ffn_dot<Q4, blocks>(w, packed + size_t(route) * blocks, mask, lane, tiled);
        if (lane == 0) {
            const float value = __fmul_rn(dot, top_weights[route]);
            sum = k == 0 ? value : __fadd_rn(sum, value);
        }
    }
    const bool grouped = SharedQ4 ? row_offset + row < logical_rows - logical_rows % 4 : logical_rows >= 8;
    const auto* a = packed + (size_t(rows) * top_experts + row) * blocks;
    const float sh = ffn_dot<SharedQ4, blocks>(shared + col * shared_bytes, a, mask, lane, grouped);
    if (lane == 0) {
        const float gate = cpu_sigmoid(logits[row * (experts + 1) + experts]);
        out[size_t(row) * width + start + col] = __fadd_rn(sum, __fmul_rn(sh, gate));
    }
}

}  // namespace fnx::q35
