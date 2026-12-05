// Sequential CPU-order GDN prompt update over native, transposed card state.
#pragma once

#include "q35_cpu_hc.cuh"

namespace fnx::q35 {

constexpr int cpu_gdn_head = 128;

struct GdnCpuSegments {
    float* const* state = nullptr;
    float* const* history = nullptr;
    const int* const* ctl = nullptr;
    const int* row0 = nullptr;
    float* snap = nullptr;
    float* hsnap = nullptr;
    bool decode = false;

    __device__ int start(int segment, int rows) const {
        return row0 ? row0[segment] : segment * rows;
    }

    __device__ const int* control(const int* single, int segment) const {
        return ctl ? ctl[segment] : single;
    }
};

static __global__ void gdn_conv_cpu_order(const float* qkvz, const float* history, const float* weights,
                                          const int* ctl, int nk, int nv, int rows, float eps, float* mixed,
                                          GdnCpuSegments batch) {
    constexpr int H = cpu_gdn_head;
    const int r = blockIdx.x, head = blockIdx.y, i = threadIdx.x;
    const int ch = (2 * nk + nv) * H, index = head * H + i;
    const int segment = blockIdx.z, start = batch.start(segment, rows);
    const int* tags = batch.control(ctl, segment);
    const unsigned parity = unsigned(tags[batch.decode ? 1 : 3]) & 1u;
    const float* hist = (batch.history ? batch.history[segment] : history) + size_t(parity) * 3 * ch;
    qkvz += size_t(start) * (ch + nv * H);
    float sum = 0.f;
    for (int j = 0; j < 4; ++j) {
        const int t = r - 3 + j;
        const float prev = t < 0 ? hist[(t + 3) * ch + index] : qkvz[size_t(t) * (ch + nv * H) + index];
        sum = __fadd_rn(sum, __fmul_rn(prev, weights[index * 4 + j]));
    }
    float val = __fdiv_rn(sum, __fadd_rn(1.f, cpu_vec_exp(__fsub_rn(0.f, sum))));
    if (head < 2 * nk) {
        __shared__ float x[H], norm;
        x[i] = val;
        __syncthreads();
        if (i == 0) {
            double sq = 0;
            for (int j = 0; j < H; ++j) sq += double(__fmul_rn(x[j], x[j]));
            norm = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(float(sq / H), __fdiv_rn(eps, float(H)))));
        }
        __syncthreads();
        val = __fmul_rn(__fmul_rn(val, norm), __fdiv_rn(1.f, __fsqrt_rn(float(H))));
    }
    mixed[size_t(start + r) * ch + index] = val;
}

static __global__ void gdn_history_cpu_order(const float* qkvz, float* history, const int* ctl, int ch, int stride,
                                             int rows, GdnCpuSegments batch) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ch) return;
    const int segment = blockIdx.z, start = batch.start(segment, rows);
    const unsigned parity = unsigned(batch.control(ctl, segment)[1]) & 1u;
    float* lane = batch.history ? batch.history[segment] : history;
    const float* in = lane + size_t(parity) * 3 * ch;
    float* out = lane + size_t(parity ^ 1u) * 3 * ch;
    qkvz += size_t(start) * stride;
    for (int keep = 1; keep <= rows; ++keep) {
        float* dst = keep == rows ? out : batch.hsnap + size_t(start + keep - 1) * 3 * ch;
        for (int j = 0; j < 3; ++j) {
            const int r = keep - 3 + j;
            dst[j * ch + col] = r >= 0 ? qkvz[size_t(r) * stride + col] : in[(r + 3) * ch + col];
        }
    }
}

__device__ inline float gdn_cpu_dot(const float* x, const float* y) {
    float acc[32] = {};
    for (int j = 0; j < cpu_gdn_head; j += 32)
        for (int i = 0; i < 32; ++i)
            acc[i] = __fmaf_rn(x[j + i], y[j + i], acc[i]);
    float low[4];
    for (int i = 0; i < 4; ++i) {
        const float lo = __fadd_rn(__fadd_rn(acc[i], acc[i + 16]), __fadd_rn(acc[i + 8], acc[i + 24]));
        const float hi = __fadd_rn(__fadd_rn(acc[i + 4], acc[i + 20]), __fadd_rn(acc[i + 12], acc[i + 28]));
        low[i] = __fadd_rn(lo, hi);
    }
    return __fadd_rn(__fadd_rn(low[0], low[1]), __fadd_rn(low[2], low[3]));
}

static __global__ void gdn_scan_cpu_order(const float* mixed, const float* ab, const float* dt, const float* a,
                                         float* state, const int* vmap, int nk, int nv, int rows, float* out,
                                         GdnCpuSegments batch) {
    constexpr int H = cpu_gdn_head, cols = 32;
    const int h = blockIdx.x, col = blockIdx.y * cols + threadIdx.x;
    const int kh = vmap[h] & 255, ch = (2 * nk + nv) * H;
    const int segment = blockIdx.z, start = batch.start(segment, rows);
    float* saved = (batch.state ? batch.state[segment] : state) + size_t(h) * H * H + col;
    float st[H];
    for (int i = 0; i < H; ++i) st[i] = saved[i * H];
    for (int r = start; r < start + rows; ++r) {
        const float* q = mixed + size_t(r) * ch + kh * H;
        const float* k = q + nk * H;
        const float v = mixed[size_t(r) * ch + (2 * nk + h) * H + col];
        // Native beta/alpha projection lays the alpha rows before beta.
        const float raw = __fadd_rn(ab[size_t(r) * 2 * nv + h], dt[h]);
        const float soft = raw > 20.f ? raw : glibc::log1pf(glibc::expf<true>(raw));
        const float decay = glibc::expf<true>(__fmul_rn(soft, a[h]));
        const float beta = cpu_sigmoid(ab[size_t(r) * 2 * nv + nv + h]);
        for (int i = 0; i < H; ++i) st[i] = __fmul_rn(st[i], decay);
        const float delta = __fmul_rn(__fsub_rn(v, gdn_cpu_dot(st, k)), beta);
        for (int i = 0; i < H; ++i) st[i] = __fmaf_rn(k[i], delta, st[i]);
        out[(size_t(r) * nv + h) * H + col] = __fmul_rn(gdn_cpu_dot(st, q), __fdiv_rn(1.f, __fsqrt_rn(float(H))));
        if (batch.snap && r + 1 < start + rows) {
            float* dst = batch.snap + (size_t(r) * nv + h) * H * H + col;
            for (int i = 0; i < H; ++i) dst[i * H] = st[i];
        }
    }
    for (int i = 0; i < H; ++i) saved[i * H] = st[i];
}

static __global__ void gdn_gate_cpu_order(const float* qkvz, const float* gamma, int nk, int nv, int rows,
                                          float eps, float* out, GdnCpuSegments batch) {
    constexpr int H = cpu_gdn_head;
    const int r = batch.start(blockIdx.z, rows) + blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int ch = (2 * nk + nv) * H;
    float* row = out + (size_t(r) * nv + h) * H;
    __shared__ float norm;
    if (i == 0) {
        double sq = 0;
        for (int j = 0; j < H; ++j) sq += double(__fmul_rn(row[j], row[j]));
        norm = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(float(sq / H), eps)));
    }
    __syncthreads();
    const float z = qkvz[size_t(r) * (ch + nv * H) + ch + h * H + i];
    row[i] = __fmul_rn(__fmul_rn(__fmul_rn(row[i], norm), gamma[i]), cpu_sigmoid(z));
}

}  // namespace fnx::q35
