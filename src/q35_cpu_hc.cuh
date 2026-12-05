// CPU-order BF16 hyper-connection kernels for the strict 35B trial build.
#pragma once

#include "q35_glibc_math.hpp"
#include "q35_shape.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace fnx::q35 {

__device__ inline float cpu_sigmoid(float x) {
    return __fdiv_rn(1.f, __fadd_rn(1.f, glibc::expf<true>(-x)));
}

__device__ inline float cpu_vec_exp(float x) {
    const float r = 0x1.8p23f, z = __fmaf_rn(x, 0x1.715476p+0f, r), n = __fsub_rn(z, r);
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f, __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + __float_as_uint(1.0f)), u = __fmul_rn(b, b);
    const float j = __fmaf_rn(__fmaf_rn(__fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                       __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, __fmul_rn(0x1.ffffecp-1f, b));
    if (!(fabsf(n) > 126.f)) return __fmaf_rn(j, k, k);
    const uint32_t shift = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = __uint_as_float(shift + 0x7f000000u), s2 = __uint_as_float(e - shift);
    if (fabsf(n) > 192.f) return __fmul_rn(s1, s1);
    return __fmul_rn(__fmaf_rn(s2, j, s2), s1);
}

__device__ inline float bf_value(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}

__device__ inline float bf_round(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return bf_value(uint16_t((u >> 16) | 64));
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

template <bool WeightBf16, bool Tiny>
__device__ inline float bf16_cpu_dot(const void* w, const float* x, int width) {
    const int lane = threadIdx.x % 32;
    constexpr int step = Tiny ? 8 : 32;
    constexpr unsigned mask = Tiny ? 0xffu : 0xffffffffu;
    if (lane >= step) return 0.f;
    float sum = 0.f;
    for (int i = lane; i < width; i += step) {
        const float a = WeightBf16 ? bf_value(static_cast<const uint16_t*>(w)[i]) : static_cast<const float*>(w)[i];
        sum = __fmaf_rn(a, bf_round(x[i]), sum);
    }
    for (int off = step / 2; off; off /= 2)
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, off));
    return sum;
}

__device__ inline float hc_write_scale(float raw_inject) {
    return __fmul_rn(2.f, cpu_sigmoid(__fmul_rn(raw_inject, 0.25f)));
}

static __global__ void hc_scatter_cpu_order(float* residual, const float* branch, const float* raw_inject) {
    const int row = blockIdx.x, stream = blockIdx.y;
    __shared__ float scale;
    if (threadIdx.x == 0) scale = hc_write_scale(raw_inject[row * streams + stream]);
    __syncthreads();
    float* dst = residual + size_t(row) * hc_width + stream * width;
    const float* src = branch + size_t(row) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dst[i] = __fadd_rn(dst[i], __fmul_rn(scale, src[i]));
}

static __global__ void hc_norm_cpu_order(const float* residual, const float* gamma, float eps, float* out) {
    const int row = blockIdx.x, stream = blockIdx.y;
    const size_t offset = size_t(row) * hc_width + stream * width;
    const float* src = residual + offset;
    __shared__ float scale;
    if (threadIdx.x == 0) {
        double sum = 0;
        for (int i = 0; i < width; ++i) sum += double(__fmul_rn(src[i], src[i]));
        scale = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(float(sum / width), eps)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[offset + i] = __fmul_rn(__fmul_rn(src[i], scale), gamma[stream * width + i]);
}

template <bool Tiny>
static __global__ void hc_down_cpu_order(const uint16_t* weight, const float* x, float* lo, float* inject,
                                         int outputs) {
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32, r = blockIdx.y;
    if (o >= outputs) return;
    const float dot = bf16_cpu_dot<true, Tiny>(weight + size_t(o) * hc_width, x + size_t(r) * hc_width, hc_width);
    if (threadIdx.x % 32 == 0) {
        if (o < hc_rank) {
            const float a = __fmul_rn(dot, 0.25f);
            lo[size_t(r) * hc_rank + o] = __fdiv_rn(a, __fadd_rn(1.f, cpu_vec_exp(__fsub_rn(0.f, a))));
        } else {
            inject[r * streams + o - hc_rank] = dot;  // the native residual stores unscaled inject
        }
    }
}

template <bool Tiny>
static __global__ void hc_up_cpu_order(const uint16_t* weight, const float* x, const float* lo, float* mix,
                                       bool head) {
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32, r = blockIdx.y;
    if (o >= width) return;
    float sum = 0.f;
    for (int s = 0; s < streams; ++s) {
        const int i = s * width + o;
        const float dot = bf16_cpu_dot<true, Tiny>(weight + size_t(i) * hc_rank, lo + size_t(r) * hc_rank, hc_rank);
        if (threadIdx.x % 32 == 0) {
            const float part = __fmul_rn(x[size_t(r) * hc_width + i], cpu_sigmoid(dot));
            sum = head && s == 0 ? part : __fadd_rn(sum, part);
        }
    }
    if (threadIdx.x % 32 == 0) mix[size_t(r) * width + o] = __fmul_rn(sum, 0.25f);
}

template <bool Tiny>
static __global__ void hc_up_gates(const uint16_t* weight, const float* low, float* gate, int rows) {
    constexpr int lanes = Tiny ? 8 : 32, tile_rows = Tiny ? 4 : 1;
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
    const int lane = threadIdx.x % lanes, r0 = blockIdx.y * tile_rows;
    const unsigned mask = Tiny ? 0xffu << ((threadIdx.x % 32) / lanes * lanes) : 0xffffffffu;
    const auto* w = weight + size_t(o) * hc_rank;
    float dot[tile_rows] = {};
    for (int i = lane; i < hc_rank; i += lanes) {
        const float a = bf_value(w[i]);
#pragma unroll
        for (int j = 0; j < tile_rows; ++j) {
            const int row = r0 + j;
            if (row < rows) dot[j] = __fmaf_rn(a, bf_round(low[size_t(row) * hc_rank + i]), dot[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < tile_rows; ++j) {
        if (r0 + j >= rows) break;
        float v = dot[j];
        for (int off = lanes / 2; off; off /= 2)
            v = __fadd_rn(v, __shfl_xor_sync(mask, v, off, lanes));
        if (lane == 0) gate[size_t(r0 + j) * hc_width + o] = v;
    }
}

static __global__ void hc_mix_gates(const float* normalized, const float* gate, float* mix, bool head) {
    const int r = blockIdx.y, o = blockIdx.x * blockDim.x + threadIdx.x;
    const float* x = normalized + size_t(r) * hc_width + o;
    const float* g = gate + size_t(r) * hc_width + o;
    float sum = 0.f;
    for (int s = 0; s < streams; ++s) {
        const float part = __fmul_rn(x[s * width], cpu_sigmoid(g[s * width]));
        sum = head && s == 0 ? part : __fadd_rn(sum, part);
    }
    mix[size_t(r) * width + o] = __fmul_rn(sum, 0.25f);
}

template <bool Tiny>
static __global__ void ab_cpu_order(const float* weight, const float* x, float* output, int cols) {
    const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32, r = blockIdx.y;
    if (o >= cols) return;
    const float dot = bf16_cpu_dot<false, Tiny>(weight + size_t(o) * width, x + size_t(r) * width, width);
    if (threadIdx.x % 32 == 0) output[size_t(r) * cols + o] = dot;
}

}  // namespace fnx::q35
