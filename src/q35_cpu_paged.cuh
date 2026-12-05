// CPU-order QSA and attention on the native F16 page pool.
#pragma once

#include "kernels.hpp"
#include "q35_cpu_attention.cuh"
#include "q35_cpu_hc.cuh"
#include "q35_cpu_qsa.cuh"

namespace fnx::q35 {

template <int D>
__device__ float cpu_norm_rope(float value, const float* gamma, float eps, const float* angles,
                              Rope rope, int pos, float* values, float& scale) {
    const int ch = threadIdx.x;
    values[ch] = value;
    __syncthreads();
    if (ch == 0) {
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += double(__fmul_rn(values[i], values[i]));
        scale = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(float(sum / D), eps)));
    }
    __syncthreads();
    float x = __fmul_rn(__fmul_rn(value, scale), gamma[ch]);
    __syncthreads();
    values[ch] = x;
    __syncthreads();
    if (ch < rope_dim) {
        const int pair = ch % (rope_dim / 2);
        const float* r = angles + size_t(rope_pos(rope, pos, pair)) * rope_dim + 2 * pair;
        const float lo = values[pair], hi = values[pair + rope_dim / 2];
        x = ch < rope_dim / 2 ? __fmaf_rn(lo, r[0], -__fmul_rn(hi, r[1]))
                              : __fmaf_rn(lo, r[1], __fmul_rn(hi, r[0]));
    }
    return x;
}

template <bool Tiny>
static __global__ void qsa_project_cpu_order(const uint16_t* wq, const uint16_t* wk, const float* input,
                                             float* out) {
    constexpr int nq = idx_dim * idx_heads, outputs = nq + idx_dim;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32, row = blockIdx.y;
    if (col >= outputs) return;
    const auto* w = col < nq ? wq + size_t(col) * width : wk + size_t(col - nq) * width;
    const float result = bf16_cpu_dot<true, Tiny>(w, input + size_t(row) * width, width);
    if (threadIdx.x % 32 == 0) out[size_t(row) * outputs + col] = result;
}

static __global__ void qsa_append_cpu_order(float* projected, const float* qn, const float* kn, float eps,
                                            const float* angles, Rope rope, const int* ctl,
                                            __half* ring, int ring_rows, __half* pooled, KvPages pg) {
    constexpr int nq = idx_dim * idx_heads, outputs = nq + idx_dim;
    const int row = blockIdx.x, part = blockIdx.y, i = threadIdx.x;
    const int first = *ctl, pos = first + row;
    __shared__ float values[idx_dim], scale;
    float* src = projected + size_t(row) * outputs + part * idx_dim;
    if (part < idx_heads) {
        src[i] = cpu_norm_rope<idx_dim>(src[i], qn, eps, angles, rope, pos, values, scale);
    } else if (part == idx_heads) {
        ring[size_t(pos % ring_rows) * idx_dim + i] = __float2half_rn(src[i]);
    } else if ((pos + 1) % idx_pool == 0) {
        const int start = pos + 1 - idx_pool;
        float sum = 0.f;
        for (int p = start; p <= pos; ++p) {
            const __half k = p >= first
                ? __float2half_rn(projected[size_t(p - first) * outputs + nq + i])
                : ring[size_t(p % ring_rows) * idx_dim + i];
            sum = __fadd_rn(sum, __half2float(k));
        }
        const float v = cpu_norm_rope<idx_dim>(__fmul_rn(sum, 1.f / idx_pool), kn, eps,
                                               angles, rope, start, values, scale);
        pooled[kvp_block(pg, start / idx_pool) + i] = __float2half_rn(v);
    }
}

static __global__ void qsa_pages_scores(const float* projected, const __half* pooled, KvPages pg,
                                        const int* ctl, int score_stride, float* scores) {
    const int r = blockIdx.y, p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int count = (*ctl + r + 1) / idx_pool;
    if (count <= idx_top / idx_pool || p >= score_stride) return;
    constexpr int outputs = idx_dim * (idx_heads + 1);
    const int lane = threadIdx.x % 32;
    const float score = p < count ? qsa_cpu_score(projected + size_t(r) * outputs, pooled + kvp_block(pg, p), lane)
                                  : -INFINITY;
    if (lane == 0) scores[size_t(r) * score_stride + p] = score;
}

static __global__ void qsa_pages_mask(const float* scores, const int* ctl, int logical_rows,
                                      int row_offset, int score_stride, int mask_stride, uint8_t* mask) {
    constexpr int top = idx_top / idx_pool;
    const int row = blockIdx.x, pos = *ctl + row;
    const int count = (pos + 1) / idx_pool;
    uint8_t* row_mask = mask + size_t(row) * mask_stride;
    if (count <= top) {
        for (int i = threadIdx.x; i <= pos; i += blockDim.x) row_mask[i] = 1;
        return;
    }
    if (threadIdx.x == 0) {
        const int end = logical_rows == 1 ? pos + 1 : *ctl + logical_rows - row_offset;
        const int padded = (end / idx_pool + 64) / 64 * 64;
        int heap[top];
        qsa_top_pools(scores + size_t(row) * score_stride, padded, heap, top);
        for (int j = 0; j < top; ++j)
            for (int i = 0; i < idx_pool; ++i)
                row_mask[heap[j] * idx_pool + i] = 1;
        for (int i = count * idx_pool; i <= pos; ++i) row_mask[i] = 1;
    }
}

static __global__ void attn_append_cpu_order(float* qg, const float* key, const float* value,
                                             const float* qn, const float* kn, float eps, const float* angles,
                                             Rope rope, const int* ctl, __half* kc, __half* vc, KvPages pg,
                                             int query_heads) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, pos = *ctl + r;
    __shared__ float values[attn_dim], scale;
    if (h < query_heads) {
        float* q = qg + (size_t(r) * query_heads + h) * 2 * attn_dim;
        q[d] = cpu_norm_rope<attn_dim>(q[d], qn, eps, angles, rope, pos, values, scale);
    } else {
        const int kvh = h - query_heads;
        const size_t i = (size_t(r) * attn_kv_heads + kvh) * attn_dim + d;
        const size_t at = kvp_row(pg, pos) + kvh * attn_dim + d;
        const float k = cpu_norm_rope<attn_dim>(key[i], kn, eps, angles, rope, pos, values, scale);
        kc[at] = __float2half_rn(k);
        vc[at] = __float2half_rn(value[i]);
    }
}

struct PagedCpuKV {
    const __half* key;
    const __half* value;
    KvPages pg;
    __device__ const __half* key_at(int row) const { return key + kvp_row(pg, row); }
    __device__ const __half* value_at(int row) const { return value + kvp_row(pg, row); }
};

static __global__ void attn_pages_parts(const float* qg, const __half* key, const __half* value,
                                        KvPages pg, const int* ctl, int first_head, int heads,
                                        const uint8_t* mask, int mask_stride, float* parts) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, segment = blockIdx.z;
    const int pos = *ctl + r, padded = (pos + 256) / 256 * 256;
    const bool split = padded >= 512;
    if (!split && segment != 0) return;
    const int chunk = split ? padded / cpu_attention_chunks : padded;
    const int begin = segment * chunk, end = min(begin + chunk, pos + 1);
    const int kvh = (first_head + h) / (attn_heads / attn_kv_heads);
    const size_t head = size_t(r) * heads + h;
    const PagedCpuKV kv{key + kvh * attn_dim, value + kvh * attn_dim, pg};
    constexpr int tile = attn_dim / 32;
    __shared__ float scores[tile], previous[tile], weight[tile];
    const uint8_t* visible = mask + size_t(r) * mask_stride;
    const float* q = qg + head * 2 * attn_dim;
    const int warp = d / 32, lane = d % 32;
    float sum = 0.f, peak = -INFINITY, part = 0.f;
    for (int t = begin; t < end; t += tile) {
        // Eight independent dot products; only the softmax scan depends on
        // the preceding cell. No change to the floating-point order.
        const int j = t + warp;
        if (j < end && visible[j]) {
            const float dot = cpu_attention_dot(q, kv.key_at(j), lane);
            if (lane == 0) scores[warp] = __fadd_rn(__fmul_rn(dot, 1.f / 16.f), 0.f);
        }
        __syncthreads();
        if (d == 0) {
            for (int i = 0; i < tile && t + i < end; ++i) {
                if (!visible[t + i]) continue;
                const float score = scores[i];
                float ms = 1.f, vs = 1.f;
                if (score > peak) {
                    ms = cpu_attention_exp(__fsub_rn(peak, score));
                    peak = score;
                } else {
                    vs = cpu_attention_exp(__fsub_rn(score, peak));
                }
                sum = __fmaf_rn(sum, ms, vs);
                previous[i] = ms;
                weight[i] = vs;
            }
        }
        __syncthreads();
        for (int i = 0; i < tile && t + i < end; ++i) {
            if (visible[t + i]) part = __fmaf_rn(__half2float(kv.value_at(t + i)[d]), weight[i], __fmul_rn(part, previous[i]));
        }
        __syncthreads();
    }
    float* dest = parts + (head * cpu_attention_chunks + segment) * (attn_dim + 2);
    dest[d] = part;
    if (d == 0) {
        dest[attn_dim] = sum;
        dest[attn_dim + 1] = peak;
    }
}

static __global__ void attn_pages_merge(const float* qg, const int* ctl, const float* parts, int heads, float* out) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool split = *ctl + r >= 256;
    const size_t head = size_t(r) * heads + h;
    const float* partials = parts + head * cpu_attention_chunks * (attn_dim + 2);
    float value = partials[d], norm = partials[attn_dim];
    if (split) {
        __shared__ float old_scale[cpu_attention_chunks], new_scale[cpu_attention_chunks], sum;
        if (d == 0) {
            float peak = -INFINITY;
            sum = 0.f;
            for (int j = 0; j < cpu_attention_chunks; ++j) {
                const float* p = partials + j * (attn_dim + 2);
                const float s = p[attn_dim], m = p[attn_dim + 1];
                if (s == 0.f) continue;
                const float next = fmaxf(peak, m);
                old_scale[j] = cpu_attention_exp(__fsub_rn(peak, next));
                new_scale[j] = cpu_attention_exp(__fsub_rn(m, next));
                sum = __fmaf_rn(sum, old_scale[j], __fmul_rn(s, new_scale[j]));
                peak = next;
            }
        }
        __syncthreads();
        value = 0.f;
        for (int j = 0; j < cpu_attention_chunks; ++j) {
            const float* p = partials + j * (attn_dim + 2);
            if (p[attn_dim] != 0.f) value = __fmaf_rn(value, old_scale[j], __fmul_rn(p[d], new_scale[j]));
        }
        norm = sum;
    }
    const float inv = norm == 0.f ? 0.f : __fdiv_rn(1.f, norm);
    const float gate = cpu_sigmoid(qg[head * 2 * attn_dim + attn_dim + d]);
    out[head * attn_dim + d] = __fmul_rn(__fmul_rn(value, inv), gate);
}

static __global__ void attn_pages_cpu_order(const float* qg, const __half* key, const __half* value,
                                            KvPages pg, const int* ctl, int first_head, int heads,
                                            int rows, int logical_rows, const uint8_t* mask, int mask_stride,
                                            float* output) {
    constexpr int scale_divisor = 16;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, start = *ctl;
    const int kvh = (first_head + h) / (attn_heads / attn_kv_heads);
    const int total = start + (logical_rows > 1 ? rows : r + 1);
    const int padded = (total + 255) / 256 * 256;
    const size_t qi = (size_t(r) * heads + h) * attn_dim;
    const float* q = qg + qi * 2;
    const PagedCpuKV kv{key + kvh * attn_dim, value + kvh * attn_dim, pg};
    output[qi + d] = cpu_attention(q, q + attn_dim, kv, logical_rows, start + r, total, padded, cpu_attention_chunks,
                                    1.f / scale_divisor, mask + size_t(r) * mask_stride);
}

}  // namespace fnx::q35
