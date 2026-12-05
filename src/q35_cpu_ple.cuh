// CPU-order PLE after the two original Q4_K projections.
#pragma once

#include "q35_cpu_hc.cuh"

namespace fnx::q35 {

__device__ inline float ple_rms(const float* x, float eps) {
    double sum = 0.0;
    for (int i = 0; i < width; ++i) sum += double(__fmul_rn(x[i], x[i]));
    return __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(float(sum / width), eps)));
}

static __global__ void ple_gate_cpu_order(const float* residual, const float* key, const float* value,
                                          const float* kn, const float* qn, const float* cn, float eps,
                                          float* gated, float* normalized) {
    const int row = blockIdx.x, stream = blockIdx.y;
    const size_t offset = size_t(row) * hc_width + stream * width;
    const float* k = key + offset;
    const float* q = residual + offset;
    const float* v = value + size_t(row) * width;
    __shared__ float scales[2], products[width];
    __shared__ float gate, gs;
    if (threadIdx.x == 0) scales[0] = ple_rms(k, eps);
    if (threadIdx.x == 1) scales[1] = ple_rms(q, eps);
    __syncthreads();
    kn += stream * width;
    qn += stream * width;
    cn += stream * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float a = __fmul_rn(__fmul_rn(k[i], scales[0]), kn[i]);
        const float b = __fmul_rn(__fmul_rn(q[i], scales[1]), qn[i]);
        products[i] = __fmul_rn(a, b);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0;
        for (int i = 0; i < width; ++i) sum += double(products[i]);
        const float score = __fmul_rn(float(sum), __fdiv_rn(1.f, __fsqrt_rn(float(width))));
        const float sign = float((score > 0.f) - (score < 0.f));
        gate = cpu_sigmoid(__fmul_rn(sign, __fsqrt_rn(fmaxf(fabsf(score), 1e-6f))));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) gated[offset + i] = __fmul_rn(v[i], gate);
    __syncthreads();
    if (threadIdx.x == 0) gs = ple_rms(gated + offset, eps);
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        normalized[offset + i] = __fmul_rn(__fmul_rn(gated[offset + i], gs), cn[i]);
}

template <int MaxRows>
static __global__ void ple_conv_cpu_order(float* residual, const float* gated, const float* normalized,
                                          const float* conv, float* history, float* snapshots, int rows) {
    constexpr int history_rows = 9, dilation = 3;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_width) return;
    float pad[history_rows + MaxRows];
    for (int r = 0; r < history_rows; ++r) pad[r] = history[r * hc_width + ch];
    for (int r = 0; r < rows; ++r) pad[history_rows + r] = normalized[r * hc_width + ch];
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int j = 0; j < 4; ++j)
            sum += double(__fmul_rn(conv[ch * 4 + j], bf_round(pad[r + j * dilation])));
        const float a = float(sum);
        const float silu = __fdiv_rn(a, __fadd_rn(1.f, cpu_vec_exp(__fsub_rn(0.f, a))));
        const int at = r * hc_width + ch;
        residual[at] = __fadd_rn(residual[at], __fadd_rn(gated[at], silu));
    }
    for (int r = 0; r < history_rows; ++r) history[r * hc_width + ch] = pad[rows + r];
    for (int keep = 1; keep < rows; ++keep)
        for (int r = 0; r < history_rows; ++r)
            snapshots[((keep - 1) * history_rows + r) * hc_width + ch] = pad[keep + r];
}

}  // namespace fnx::q35
