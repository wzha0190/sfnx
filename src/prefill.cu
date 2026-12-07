// fnx prompt path: a prompt's rows in chunks of up to FNX_PF_ROWS (default 4096), as llama.cpp's CUDA backend runs a batch on a V100: the
// dense matrices dequantized to f16 and multiplied with cuBLAS on the tensor cores (f16 x f16, fp32 accumulation; FNX_PF_F16ACC=1
// accumulates in f16 as llama.cpp's COMPUTE_16F does), the f32 router and the bf16 indexer projections as f32 sgemm, the
// routed experts through the decode kernels' arithmetic in jobs of up to PF_JOB rows per expert. The recurrent core and the attention
// run per group of MAXT rows through the decode kernels (each group with its own position and tag, so the recurrent
// history's parity steps as it does window by window). The sums across the cards use a ring sized for a chunk.
// What the chunk leaves is the state a run of windows over the same rows leaves: K/V, recurrent states and
// histories, the PLE history, the QSA keys, and with the draft layer attached its K/V and QSA keys too (the draft layer
// over the chunk's final residuals in windows of MAXT rows).
#include "pf_common.cuh"
#include "engine.hpp"
#include "engine_impl.hpp"
#include "env.hpp"
#include "pf_ring_plan.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "q35_quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace fnx {

namespace {

constexpr size_t PF_WH = (size_t) 16 << 20;                      // halves: a dense matrix's f16 staging (larger ones go in slices)

// buffers carved from a block (aligned to 256 bytes); with base null it only sums the sizes
struct Arena {
    char* base;
    size_t size, off = 0;
    bool fits(size_t bytes) const { return ((off + 255) & ~(size_t) 255) + bytes <= size; }
    template <typename T> T* take(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        if (off + n * sizeof(T) > size) throw std::runtime_error("prefill: an arena overflowed");
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

__device__ __forceinline__ float pf_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float pf_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float pf_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = pf_wsum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < nw; ++w) r += sh[w];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------- conversions
__global__ void k_f16_f32(const __half* __restrict__ x, int rows, int cols, float* __restrict__ y, int ldy) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) rows * cols; e += (size_t) gridDim.x * blockDim.x)
        y[(e / cols) * ldy + e % cols] = __half2float(x[e]);
}
__global__ void k_bf16_f32(const uint16_t* __restrict__ x, size_t n, float* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        y[e] = __uint_as_float((unsigned) x[e] << 16);
}
__global__ void k_bf16_f16(const uint16_t* __restrict__ x, size_t n, __half* __restrict__ y) {
    const size_t n8 = n >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* y4 = reinterpret_cast<uint4*>(y);
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n8; e += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(x4 + e);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
        __align__(16) __half o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = __float2half_rn(__uint_as_float((unsigned) h[k] << 16));
        y4[e] = *reinterpret_cast<const uint4*>(o);
    }
}

// ---------------------------------------------------------------- hyper-connection read, batched
// row t: R' = R + bo * 2 sigmoid(inj / HC) per stream (written back), rs[t][c] = 1 / sqrt(mean R'^2 + eps), and
// xn = R' * w_norm * rs as f16 (the down mix's input); with w_inj (bf16 rows of D) also inject_out[t][r] = w_inj[r] . xn
// from the same f32 xn while it is in registers (k_hcb_mixinj then needs no second pass over R)
constexpr int HCB_THREADS = 256, HCB_PER = N / HCB_THREADS;
static_assert(N % HCB_THREADS == 0, "stream elements per thread");
__global__ void __launch_bounds__(HCB_THREADS) k_hcb_prep(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                                          const float* __restrict__ wn, float* __restrict__ rs, __half* __restrict__ xh,
                                                          float eps, const uint16_t* __restrict__ w_inj, float* __restrict__ inject_out
#if FNX_35B
                                                          , float* __restrict__ xf
#endif
                                                          ) {
    const int t = blockIdx.x, i0 = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float shi[HC][HCB_THREADS / 32];
    float acc[HC] = {};
#if FNX_35B
    // Vectorized float4 loads/stores for N=2048 (256 threads x 2 float4s = 8 elems/thread).
    constexpr int VPER = HCB_PER / 4;
    static_assert(HCB_PER % 4 == 0, "float4 HCB_PER");
    for (int c = 0; c < HC; ++c) {
        float4 v[VPER];
        float ss = 0.f;
        const float g = bo ? 2.0f * pf_sigm(inj[t * HC + c] / (float) HC) : 0.f;
        float4* R4 = reinterpret_cast<float4*>(R + (size_t) t * D + c * N);
        const float4* bo4 = bo ? reinterpret_cast<const float4*>(bo + (size_t) t * N) : nullptr;
#pragma unroll
        for (int k = 0; k < VPER; ++k) {
            const int idx = i0 + k * HCB_THREADS;
            float4 r = R4[idx];
            if (bo4) {
                const float4 bv = bo4[idx];
                r.x = fmaf(bv.x, g, r.x); r.y = fmaf(bv.y, g, r.y);
                r.z = fmaf(bv.z, g, r.z); r.w = fmaf(bv.w, g, r.w);
                R4[idx] = r;
            }
            v[k] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        const float r_s = rsqrtf(pf_block_sum(ss, sh) / (float) N + eps);
        if (i0 == 0) rs[t * HC + c] = r_s;
        const float4* wn4 = reinterpret_cast<const float4*>(wn + c * N);
        float4* xf4 = xf ? reinterpret_cast<float4*>(xf + (size_t) t * D + c * N) : nullptr;
        uint2* xh2 = xh ? reinterpret_cast<uint2*>(xh + (size_t) t * D + c * N) : nullptr;
#pragma unroll
        for (int k = 0; k < VPER; ++k) {
            const int idx = i0 + k * HCB_THREADS;
            const float4 wv = __ldg(wn4 + idx);
            const float4 xn = make_float4(v[k].x * wv.x * r_s, v[k].y * wv.y * r_s,
                                          v[k].z * wv.z * r_s, v[k].w * wv.w * r_s);
            if (xf4) xf4[idx] = xn;
            if (xh2) {
                __half2 h0 = __floats2half2_rn(xn.x, xn.y), h1 = __floats2half2_rn(xn.z, xn.w);
                xh2[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
            if (w_inj) {
#pragma unroll
                for (int r = 0; r < HC; ++r) {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(w_inj + (size_t) r * D + c * N) + idx);
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&w2);
                    acc[r] = fmaf(__uint_as_float((unsigned) h[0] << 16), xn.x,
                             fmaf(__uint_as_float((unsigned) h[1] << 16), xn.y,
                             fmaf(__uint_as_float((unsigned) h[2] << 16), xn.z,
                             fmaf(__uint_as_float((unsigned) h[3] << 16), xn.w, acc[r]))));
                }
            }
        }
    }
#else
    for (int c = 0; c < HC; ++c) {
        float v[HCB_PER];
        float ss = 0.f;
        const float g = bo ? 2.0f * pf_sigm(inj[t * HC + c] / (float) HC) : 0.f;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            float r = R[(size_t) t * D + c * N + i];
            if (bo) {
                r = fmaf(bo[(size_t) t * N + i], g, r);
                R[(size_t) t * D + c * N + i] = r;
            }
            v[k] = r;
            ss += r * r;
        }
        const float r_s = rsqrtf(pf_block_sum(ss, sh) / (float) N + eps);
        if (i0 == 0) rs[t * HC + c] = r_s;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            const float xn = v[k] * wn[c * N + i] * r_s;
            xh[(size_t) t * D + c * N + i] = __float2half(xn);
            if (w_inj)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc[r] = fmaf(__uint_as_float((unsigned) w_inj[(size_t) r * D + c * N + i] << 16), xn, acc[r]);
        }
    }
#endif
    if (!w_inj) return;
    const int lane = i0 & 31, warp = i0 >> 5;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const float s = pf_wsum(acc[r]);
        if (lane == 0) shi[r][warp] = s;
    }
    __syncthreads();
    if (i0 < HC) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HCB_THREADS / 32; ++w) s += shi[i0][w];
        inject_out[t * HC + i0] = s;
    }
}
// lo = silu(down / HC) as f16
__global__ void k_hcb_lo(const float* __restrict__ down, int n, __half* __restrict__ lo) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) lo[e] = __float2half(pf_silu(down[e] / (float) HC));
}
#if FNX_35B
__global__ void k_hcb_lo_f32(float* lo, int n) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) lo[e] = pf_silu(lo[e] / (float) HC);
}
__global__ void k_hcb_lo_inject(const float* down, float* lo, float* inj, int C) {
    constexpr int width = LR + HC;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * width; e += gridDim.x * blockDim.x) {
        const int t = e / width, r = e % width;
        if (r < LR) lo[t * LR + r] = pf_silu(down[e] / (float) HC);
        else inj[t * HC + r - LR] = down[e];  // the native scatter divides by HC
    }
}
#endif
// per row t: mixed[t][i] = mean_c xn_c[i] * sigmoid(up_c[i]), then (with w_inj: bf16 rows of D) inject[t][r] =
// w_inj[r] . xn[t]: warps 4 r .. 4 r + 3 take a quarter of D each, their sums added in order. xn = R wn rs,
// recomputed with k_hcb_prep's operations (so its values) rather than kept as a copy
constexpr int HCM_THREADS = 512, HCM_WPR = HCM_THREADS / 32 / HC;   // warps per inject row
__global__ void __launch_bounds__(HCM_THREADS) k_hcb_mixinj(const float* __restrict__ R, const float* __restrict__ wn,
                                                            const float* __restrict__ rs, const float* __restrict__ up,
                                                            float* __restrict__ mixed, __half* __restrict__ mixh,
                                                            const uint16_t* __restrict__ w_inj,
                                                            float* __restrict__ inj) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* Rt = R + (size_t) t * D;
    float r_s[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) r_s[c] = rs[t * HC + c];
#if FNX_35B
    // Vectorized float4 path: 512 threads x 4 floats = 2048 == N (single pass!).
    static_assert(N == HCM_THREADS * 4, "vectorized k_hcb_mixinj assumes N == 2048");
    {
        float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float4 rv = __ldg(reinterpret_cast<const float4*>(Rt + c * N) + tid);
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wn + c * N) + tid);
            const float4 uv = __ldg(reinterpret_cast<const float4*>(up + (size_t) t * D + c * N) + tid);
            const float sc = r_s[c];
            acc4.x = fmaf(pf_sigm(uv.x), rv.x * wv.x * sc, acc4.x);
            acc4.y = fmaf(pf_sigm(uv.y), rv.y * wv.y * sc, acc4.y);
            acc4.z = fmaf(pf_sigm(uv.z), rv.z * wv.z * sc, acc4.z);
            acc4.w = fmaf(pf_sigm(uv.w), rv.w * wv.w * sc, acc4.w);
        }
        const float inv = 1.0f / (float) HC;
        acc4.x *= inv; acc4.y *= inv; acc4.z *= inv; acc4.w *= inv;
        reinterpret_cast<float4*>(mixed + (size_t) t * N)[tid] = acc4;
        const __half2 h0 = __floats2half2_rn(acc4.x, acc4.y), h1 = __floats2half2_rn(acc4.z, acc4.w);
        reinterpret_cast<uint2*>(mixh + (size_t) t * N)[tid] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
#else
    for (int i = tid; i < N; i += HCM_THREADS) {
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) g[c] = pf_sigm(up[(size_t) t * D + c * N + i]) * (Rt[c * N + i] * wn[c * N + i] * r_s[c]);
        const float m = (g[0] + g[1] + g[2] + g[3]) / (float) HC;
        mixed[(size_t) t * N + i] = m;
        mixh[(size_t) t * N + i] = __float2half(m);
    }
#endif
    if (!w_inj) return;
    __shared__ float part[HC][HCM_WPR];
    const int r = warp / HCM_WPR, q = warp % HCM_WPR;
    constexpr int QLEN = D / HCM_WPR;
    float acc = 0.f;
    for (int i = q * QLEN + lane; i < (q + 1) * QLEN; i += 32)
        acc += __uint_as_float((unsigned) w_inj[(size_t) r * D + i] << 16) * (Rt[i] * wn[i] * r_s[i / N]);
    acc = pf_wsum(acc);
    if (lane == 0) part[r][q] = acc;
    __syncthreads();
    if (tid < HC) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < HCM_WPR; ++k) s += part[tid][k];
        inj[t * HC + tid] = s;
    }
}

// ---------------------------------------------------------------- routing
// row t (a warp): top 10 of the NEXP logits (the lower index on a tie), weights the selected softmax renormalized
__global__ void k_pf_top10(const float* __restrict__ logits, int C, int* __restrict__ topi, float* __restrict__ topw) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= C) return;
    float v[NEXP / 32];
#pragma unroll
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * (NEXP + 1) + lane + 32 * i];
    unsigned taken = 0;
    float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (k == 0) top0 = bv;
        const float ek = __expf(bv - top0);
        z += ek;
        if (lane == k) {
            wk = ek;
            topi[t * TOPK + k] = bi;
        }
    }
    if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
}
__global__ void k_pf_count(const int* __restrict__ topi, int P, int* __restrict__ cnt) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < P) atomicAdd(&cnt[topi[p]], 1);
}
// one block of NEXP threads: each expert's first job (ceil(count / PF_JOB) jobs each), the job count
__global__ void k_pf_jobbase(const int* __restrict__ cnt, int* __restrict__ jbase, int* __restrict__ njobs) {
    __shared__ int s[NEXP];
    const int e = threadIdx.x;
    const int nj = (cnt[e] + PF_JOB - 1) / PF_JOB;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < NEXP; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    jbase[e] = s[e] - nj;
    if (e == NEXP - 1) njobs[0] = s[e];
}
// pair p into the next slot of its expert's jobs (the order inside an expert does not matter: each pair's row is
// computed on its own)
// in index order, so a pair always lands in the same job: the expert kernel splits the k-range of small jobs, so which
// job a pair's row is in decides its summation order. A block per expert scans the pairs, a ballot prefix sum per pass
constexpr int PF_FILL_THREADS = 256;
__global__ void __launch_bounds__(PF_FILL_THREADS) k_pf_fill(const int* __restrict__ topi, int P, const int* __restrict__ cnt,
                                                             const int* __restrict__ jbase, BigJob* __restrict__ gu, BigJob* __restrict__ dn) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0) return;
    __shared__ int wsum[PF_FILL_THREADS / 32];
    int base = 0;
    for (int p0 = 0; p0 < P; p0 += PF_FILL_THREADS) {
        const int p = p0 + tid;
        const bool mine = p < P && topi[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < PF_FILL_THREADS / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u)), j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = p;
            dn[j].y[k] = p;
            dn[j].out[k] = p;
            if (k == 0) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - (s / PF_JOB) * PF_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}
// h = silu(gate) * up as f16 (the shared expert's down input)
__global__ void k_pf_swiglu(const float* __restrict__ gu, int ffs, int C, __half* __restrict__ h) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * ffs; e += gridDim.x * blockDim.x) {
        const int t = e / ffs, i = e % ffs;
        h[e] = __float2half(pf_silu(gu[(size_t) t * 2 * ffs + i]) * gu[(size_t) t * 2 * ffs + ffs + i]);
    }
}

}  // namespace

// ---------------------------------------------------------------- per-card buffers
// the chunk sums on the copy engines: f16 rows (parts of the chunk's rows, one a card), two sets by the sum's parity,
// a receive slot per reduce hop, flags [2 sets][PF_RING_STEPS] set by the previous card's stream; n*: the next card's;
// plan: this card's steps (pf_ring_plan.hpp)
struct Engine::PfRing {
    using Value = __half;
    Value *send, *in[NCARD - 1][2], *ag[2];
    Value *nin[NCARD - 1][2], *nag[2];
    unsigned *flags, *nflags;
    int next_dev = 0;
    std::vector<PfRingOp> plan;
};

constexpr int ATT_PIECES_MAX = 8;   // the attention exchange's pieces at most (FNX_PF_ATT_PIECES)
// rows of a card's attention-exchange flags (aflags [row][piece], row k set by card + k + 1): one per other card, with
// a floor of two, so two cards' flag allocation is three cards'. A flag count only: the receive blocks (arecv) and
// every loop over the senders take NCARD - 1
constexpr int ATT_FLAG_ROWS = NCARD - 1 > 2 ? NCARD - 1 : 2;

struct Engine::Pf {
    cublasHandle_t blas = nullptr;
    __half* wh;                       // a dense matrix as f16
    float* widx;                      // the indexer projections as f32 [640][N]
    __half* xh;                       // f16 activations, up to a chunk's rows of D
    float *R, *xf, *rs, *lo32, *up32, *mixed, *bo_a, *bo_f, *inj_a, *inj_f;
    __half* lo16;
    void* xq;                         // mixed as q8_1 (with a twin), for the experts through the decode kernels
#if FNX_35B
    void* ff_xq;                      // padded SwiGLU rows in original K-block coordinates
    void* q35_mmq = nullptr;
    void* q35_rec_q8k = nullptr;
    void* q35_gather_pack = nullptr;
    float* q35_gather_halves = nullptr;
    float* q35_gather_stripe = nullptr;
    float* q35_gather_shared = nullptr;
    float* q35_attn_scores = nullptr;
    uint8_t* q35_attn_mask = nullptr;
    float* q35_attn_tiles = nullptr;
#endif
    uint16_t* h16;                    // the experts' swiglu rows as f16, for the tensor-core down product
    bool moe_q8 = false;              // FNX_PF_MOE_Q8=1: the experts through the decode kernels' q8_1 arithmetic
    float *logits, *topw, *gu, *part, *shg;
    __half* shh;
    int *topi, *cnt, *jbase, *njobs;
    BigJob *jobs_gu, *jobs_dn;
    float *qkvz, *ab, *y32;
    float *gdn_xc, *gdn_sq;           // the recurrent core's conv outputs (rows of ch) and output square sums
    float* gdn_ch;                    // its sub-chunks' state-free parts (gdn_prompt_work_floats)
    // the chunk sums on the copy engines (FNX_PF_RING_SM=1: the SM ring instead): f16 rows in parts of the chunk,
    // two sets by the sum's parity; flags [2 sets][PF_RING_STEPS], set by the previous card's stream (seq: the sum's number)
    bool ring_sm = false;
    PfRing ring_ce;                   // the chunk sums on the copy engines
    int dev = 0;
    unsigned seq = 0;
    // attention partials (attn_prompt's blocks per owner card) and those received from the other cards; each card's
    // receive slots and flags (slot k: from card + k + 1). FNX_PF_ATTN_DEC=1: the decode attention
    bool attn_dec = false;
    // two sets by the chunk's parity: with the overlap a chunk's merge waits until the next chunk's hc read is issued
    // (its exchange meanwhile on the links), so the next chunk's exchange must not land in the same buffers
    float *apart[2] = {}, *arecv[2] = {};
    unsigned* aflags[2] = {};         // [slot][piece]
    // the exchange in att_pieces pieces of the chunk's rows (FNX_PF_ATT_PIECES): a piece's partials go while the next
    // piece is computed, so only the last one's copy waits; ev_piece: a piece computed, ev_j: a set's sends on st2 done
    int att_pieces = 4;
    cudaEvent_t ev_piece[ATT_PIECES_MAX], ev_j[2];
    unsigned att_seq[2] = {};         // a set's exchange's sequence number
    int att_pend = -1, att_pend_rows = 0;   // the chunk whose merge waits (-1: none), its rows
    float* parecv[2][NCARD];
    unsigned* paflags[2][NCARD];
    int pdev[NCARD];
    float *qg, *k, *v, *att, *yidx, *qidx;
    int *cells, *ncells;
    float* scores;                    // QSA scores of a group's rows
    int qsa_pf_rows = 256;            // a group's rows for QSA's block selection (FNX_PF_QSA_ROWS, a multiple of MAXT)
    float *ple_emb, *ple_key, *ple_val, *ple_tmp;
    int* ctl;                         // [1 + chunk rows / MAXT][2]: the chunk's (position, tag), then each group's
    Ring ring;
    bool f16acc = false;
#if FNX_35B
    cublasHandle_t q35_hc_blas = nullptr;
    float* q35_hc_bf16_scratch = nullptr;
#endif
    // a pass's chunks: what a chunk carries from one layer, or one half, to the next (R, ctl, bo_f, inj_f, bo_a, inj_a
    // above point at the chunk's while it runs; [0] are those)
    int pass = 1;                     // chunks per pass: FNX_PF_PASS (default 2; 4 with an ExpertCache)
    float *Rk[Engine::PF_PASS], *bofk[Engine::PF_PASS], *injfk[Engine::PF_PASS], *boak[Engine::PF_PASS],
        *injak[Engine::PF_PASS];
    int* ctlk[Engine::PF_PASS];
    // FNX_PF_OVERLAP (default on): each chunk's sums go round the ring on ring_st while the next chunk of the pass computes;
    // ev_go: a half's output ready for its sum, ev_ra / ev_rf: its attention / FFN sum done
    bool overlap = false;
    cudaStream_t ring_st = nullptr;
    cudaEvent_t ev_go[Engine::PF_PASS], ev_ra[Engine::PF_PASS], ev_rf[Engine::PF_PASS];
    // with an ExpertCache: a pass's expert tables (device, [NL][NEXP]; pinned copies to build them in) and the copies
    // into stage[l & 1] (on cs) of layer l's experts not in a slot, as many as fit; the rest are read in place
    char* stage[2] = {};
    size_t stage_bytes = 0;
    size_t alloc_bytes = 0;           // what the prompt path holds on this card (palloc's tally; the stages added later)
    int stage_rows = 0;               // FNX_PF_STAGE_ROWS (default 2048): shorter reads take the experts in place
    const char **ep_gu = nullptr, **ep_dn = nullptr, **ep_hgu = nullptr, **ep_hdn = nullptr;
    int* slot_h = nullptr;            // pinned: the ExpertCache's slot_of at the pass's start
    struct Copy {
        const char* src;
        char* dst;
        size_t n;
    };
    std::vector<Copy> copies[NL];
    size_t staged = 0, in_place = 0;  // the pass's expert bytes copied in, and left in RAM
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_ready[2], ev_done[2];   // stage[k] filled; its layer's experts done with
};

namespace {
// out[t * ldo + r] = W[r] . X[t] for t < C: W f16 [rows][cols], X f16 [C][cols]
void pf_gemm(Engine::Pf& p, const __half* W, int rows, int cols, const __half* X, int C, float* out, int ldo, cudaStream_t s) {
    if (std::getenv("FNX_PF_GEMM_LOG")) {   // each shape once (for tools/gemm_bench.cu)
        static std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert({rows, cols, C, ldo}).second) std::fprintf(stderr, "pf_gemm: rows %d cols %d C %d ldo %d\n", rows, cols, C, ldo);
    }
    if (p.f16acc) {
        // f16 accumulation and output (llama.cpp's COMPUTE_16F on a V100), then to f32
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        __half* tmp = reinterpret_cast<__half*>(p.up32);   // up32 is free outside the hc read
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, tmp,
                         CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16");
        k_f16_f32<<<grid_for((size_t) rows * C), 256, 0, s>>>(tmp, C, rows, out, ldo);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out,
                         CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm");
    }
}
// out = W . xh for a split-layout Q8_0 matrix (dequantized to f16), xh: C rows of cols as f16 already in p.xh
void pf_dense_xh(Engine::Pf& p, const Q8S& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
    if (!w.q) throw std::runtime_error("prefill: a dense matrix without the split Q8_0 layout");
    if (cols % 32 != 0 || (size_t) cols > PF_WH) throw std::runtime_error("prefill: a dense matrix's rows don't fit the f16 staging");
    // in slices of rows that fit the staging buffer (each slice: its rows of out)
    const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);   // whole 128-row tiles
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        k_q8s_f16<<<grid_for((size_t) nr * cols), 256, 0, s>>>(w.q + (size_t) r0 * cols, w.d + (size_t) r0 * cols / 32, (size_t) nr * cols, p.wh);
        pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
    }
}
// the same from x (f32, C rows of cols), converted into p.xh first
void pf_dense(Engine::Pf& p, const Q8S& w, int rows, int cols, const float* x, int C, float* out, int ldo, cudaStream_t s) {
    k_f32_f16<<<grid_for((size_t) C * cols), 256, 0, s>>>(x, (size_t) C * cols, p.xh);
    pf_dense_xh(p, w, rows, cols, C, out, ldo, s);
}

#if FNX_35B
// Vectorized block-per-warp dequantization for dense Q4_K / Q6_K -> FP16.
// One warp (32 threads) decodes one 256-weight block (8 contiguous weights per
// thread) and emits one coalesced 16-byte uint4 store to FP16 staging.
template <GgmlType TYPE>
__global__ void k_q35_dense_f16(const uint8_t* __restrict__ raw, int cols, int rows, __half* __restrict__ out) {
    const size_t nblocks = ((size_t) cols * rows) >> 8;
    const int lane = threadIdx.x & 31;
    const size_t warp_id = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t nwarps = ((size_t) gridDim.x * blockDim.x) >> 5;
    if constexpr (TYPE == T_Q4_K) {
        const int sb = lane >> 2;         // 0..7 (32-weight sub-block)
        const int pair = sb >> 1;         // 0..3 (64-weight nibble pair)
        const int hi = sb & 1;            // 0 = low nibble, 1 = high nibble
        const int off8 = (lane & 3) * 8;  // 0, 8, 16, 24 inside sub-block
        for (size_t b = warp_id; b < nblocks; b += nwarps) {
            const uint8_t* blk = raw + b * 144;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
            auto sbyte = [&](int k) -> unsigned {
                const uint32_t wd = k < 4 ? hdr.y : (k < 8 ? hdr.z : hdr.w);
                return (wd >> (8 * (k & 3))) & 0xFFu;
            };
            float sc, m;
            if (sb < 4) {
                sc = (float) (sbyte(sb) & 63u);
                m = (float) (sbyte(sb + 4) & 63u);
            } else {
                sc = (float) ((sbyte(sb + 4) & 15u) | ((sbyte(sb - 4) >> 6) << 4));
                m = (float) ((sbyte(sb + 4) >> 4) | ((sbyte(sb) >> 6) << 4));
            }
            const float ds = d * sc, nm = -(dmin * m);
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + pair * 32 + off8));
            const uint32_t w0 = (qv.x >> (hi * 4)) & 0x0F0F0F0Fu;
            const uint32_t w1 = (qv.y >> (hi * 4)) & 0x0F0F0F0Fu;
            __align__(16) __half h[8];
            h[0] = __float2half_rn(fmaf(ds, (float) (w0 & 15u), nm));
            h[1] = __float2half_rn(fmaf(ds, (float) ((w0 >> 8) & 15u), nm));
            h[2] = __float2half_rn(fmaf(ds, (float) ((w0 >> 16) & 15u), nm));
            h[3] = __float2half_rn(fmaf(ds, (float) ((w0 >> 24) & 15u), nm));
            h[4] = __float2half_rn(fmaf(ds, (float) (w1 & 15u), nm));
            h[5] = __float2half_rn(fmaf(ds, (float) ((w1 >> 8) & 15u), nm));
            h[6] = __float2half_rn(fmaf(ds, (float) ((w1 >> 16) & 15u), nm));
            h[7] = __float2half_rn(fmaf(ds, (float) ((w1 >> 24) & 15u), nm));
            reinterpret_cast<uint4*>(out)[b * 32 + lane] = *reinterpret_cast<const uint4*>(h);
        }
    } else {
        // Q6_K: 32 lanes -> 8 contiguous weights per lane (2 lanes per 16-weight scale!)
        const int sb = lane >> 2;         // 0..7 (32-weight quarter)
        const int group = sb >> 2;        // 0 or 1
        const int quarter = sb & 3;       // 0..3
        const int sc_idx = lane >> 1;     // 0..15 (16-weight scale)
        const int off8 = (lane & 3) * 8;  // 0, 8, 16, 24 inside 32-weight quarter
        const int ql_sh = (quarter >> 1) * 4;
        const int qh_sh = quarter * 2;
        for (size_t b = warp_id; b < nblocks; b += nwarps) {
            const uint8_t* blk = raw + b * 210;
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const float ds = d * (float) (int8_t) __ldg(blk + 192 + sc_idx);
            const uint16_t* pql = reinterpret_cast<const uint16_t*>(blk + group * 64 + (quarter & 1) * 32 + off8);
            const uint16_t* pqh = reinterpret_cast<const uint16_t*>(blk + 128 + group * 32 + off8);
            const uint32_t ql0 = (uint32_t) __ldg(pql) | ((uint32_t) __ldg(pql + 1) << 16);
            const uint32_t ql1 = (uint32_t) __ldg(pql + 2) | ((uint32_t) __ldg(pql + 3) << 16);
            const uint32_t qh0 = (uint32_t) __ldg(pqh) | ((uint32_t) __ldg(pqh + 1) << 16);
            const uint32_t qh1 = (uint32_t) __ldg(pqh + 2) | ((uint32_t) __ldg(pqh + 3) << 16);
            const uint32_t a0 = ((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
            const uint32_t a1 = ((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
            __align__(16) __half h[8];
            h[0] = __float2half_rn(ds * (float) ((int) (a0 & 63u) - 32));
            h[1] = __float2half_rn(ds * (float) ((int) ((a0 >> 8) & 63u) - 32));
            h[2] = __float2half_rn(ds * (float) ((int) ((a0 >> 16) & 63u) - 32));
            h[3] = __float2half_rn(ds * (float) ((int) ((a0 >> 24) & 63u) - 32));
            h[4] = __float2half_rn(ds * (float) ((int) (a1 & 63u) - 32));
            h[5] = __float2half_rn(ds * (float) ((int) ((a1 >> 8) & 63u) - 32));
            h[6] = __float2half_rn(ds * (float) ((int) ((a1 >> 16) & 63u) - 32));
            h[7] = __float2half_rn(ds * (float) ((int) ((a1 >> 24) & 63u) - 32));
            reinterpret_cast<uint4*>(out)[b * 32 + lane] = *reinterpret_cast<const uint4*>(h);
        }
    }
}

__global__ void k_q35_packed_f16(const float* x, int live, const int* from, int cols, int rows, __half* out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) rows * cols;
         i += (size_t) gridDim.x * blockDim.x) {
        const int c = i % cols, b = from[c / 32];
        out[i] = __float2half_rn(b < 0 ? 0.0f : x[i / cols * live + b * 32 + c % 32]);
    }
}

void pf_q35_xh(Engine::Pf& p, const DW& w, int C, float* out, int ldo, cudaStream_t s) {
    const int cols = w.n_in, rows = w.n_out;
    if (!w.p || cols < 256 || cols % 256 || rows < 1 || rows > ldo ||
        (w.type != T_Q4_K && w.type != T_Q6_K) ||
        w.row_bytes != (size_t) (cols / 256) * (w.type == T_Q4_K ? 144 : 210))
        throw std::runtime_error("35b: unexpected quantized prefill matrix");
    const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);
    if (slice < 1) throw std::runtime_error("35b: quantized prefill matrix exceeds staging capacity");
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        const auto* src = (const uint8_t*) w.p + (size_t) r0 * w.row_bytes;
        const size_t nblocks = ((size_t) nr * cols) >> 8;
        const unsigned blocks = (unsigned) std::min<size_t>(4096, (nblocks + 7) / 8);  // 8 warps (256 threads) per CTA
        if (w.type == T_Q4_K) k_q35_dense_f16<T_Q4_K><<<blocks, 256, 0, s>>>(src, cols, nr, p.wh);
        else k_q35_dense_f16<T_Q6_K><<<blocks, 256, 0, s>>>(src, cols, nr, p.wh);
        ckc(cudaGetLastError(), "35b quantized prefill");
        pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
    }
}
void pf_q35(Engine::Pf& p, const DW& w, const float* x, int C, float* out, cudaStream_t s) {
    k_f32_f16<<<grid_for((size_t) C * w.n_in), 256, 0, s>>>(x, (size_t) C * w.n_in, p.xh);
    pf_q35_xh(p, w, C, out, w.n_out, s);
}
#endif
// out = W . x, f32 weights [rows][cols] and activations
void pf_sgemm(Engine::Pf& p, const float* W, int rows, int cols, const float* x, int C, float* out, int ldo) {
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasSgemm(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, cols, x, cols, &zero, out, ldo), "sgemm");
}
// the hyper-connection read for C rows (see hc.cuh for what it computes)
void pf_hc_read(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
                 const uint16_t* w_inj, float eps, float* mixed, float* inject, int C, cudaStream_t s,
                 [[maybe_unused]] int logical_rows = 0) {
#if FNX_35B
    if (!w_down.bf16 || !w_up.bf16 || (w_inj && w_inj != w_down.bf16 + (size_t) LR * D))
        throw std::runtime_error("35b: prefill HC needs BF16 down[/inject] and up");
    if (p.q35_hc_bf16_scratch) {
        q35_hc_bf16(R, bo, inj_prev, w_norm, w_down, w_up, w_inj ? inject : nullptr, mixed,
                    p.q35_hc_bf16_scratch, eps, C, s, (logical_rows ? logical_rows : C) >= 2);
        k_f32_f16<<<grid_for((size_t) C * N), 256, 0, s>>>(mixed, (size_t) C * N, p.xh);
        ckc(cudaGetLastError(), "35b BF16 HC mixed to F16");
        return;
    }
    if (p.q35_hc_blas && w_inj && C > 8) {
        float* wf = reinterpret_cast<float*>(p.wh);
        k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, nullptr, eps, nullptr, inject, p.xf);
        const int rows = LR + HC;
        k_bf16_f32<<<grid_for((size_t) rows * D), 256, 0, s>>>(w_down.bf16, (size_t) rows * D, wf);
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasSgemm(p.q35_hc_blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, D, &one, wf, D,
                       p.xf, D, &zero, p.up32, rows), "HC down/inject");
        k_hcb_lo_inject<<<grid_for((size_t) C * rows), 256, 0, s>>>(p.up32, p.lo32, inject, C);
        k_bf16_f32<<<grid_for((size_t) D * LR), 256, 0, s>>>(w_up.bf16, (size_t) D * LR, wf);
        ckb(cublasSgemm(p.q35_hc_blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, wf, LR,
                       p.lo32, LR, &zero, p.up32, D), "HC up");
    } else {
        // Unconstrained fast path: Q8_0 (or BF16 fallback) -> FP16 + Volta FP16 Tensor Core GEMMs (112 TFLOPS!)
        k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, p.xh, eps, w_inj, inject, nullptr);
        if (w_down.q && w_up.q) {
            k_q8s_f16<<<grid_for((size_t) LR * D), 256, 0, s>>>(w_down.q, w_down.d, (size_t) LR * D, p.wh);
        } else {
            k_bf16_f16<<<grid_for(((size_t) LR * D) >> 3), 256, 0, s>>>(w_down.bf16, (size_t) LR * D, p.wh);
        }
        pf_gemm(p, p.wh, LR, D, p.xh, C, p.lo32, LR, s);
        k_hcb_lo<<<grid_for((size_t) C * LR), 256, 0, s>>>(p.lo32, C * LR, p.lo16);
        if (w_down.q && w_up.q) {
            k_q8s_f16<<<grid_for((size_t) D * LR), 256, 0, s>>>(w_up.q, w_up.d, (size_t) D * LR, p.wh);
        } else {
            k_bf16_f16<<<grid_for(((size_t) D * LR) >> 3), 256, 0, s>>>(w_up.bf16, (size_t) D * LR, p.wh);
        }
        if (p.f16acc) {
            const __half one = __float2half(1.0f), zero = __float2half(0.0f);
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.xh,
                             CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
            k_f16_f32<<<grid_for((size_t) D * C), 256, 0, s>>>(p.xh, C, D, p.up32, D);
        } else {
            const float one = 1.0f, zero = 0.0f;
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.up32,
                             CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
        }
    }
#else
    k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, p.xh, eps, w_inj, inject);   // the inject rows here
    k_q8s_f16<<<grid_for((size_t) LR * D), 256, 0, s>>>(w_down.q, w_down.d, (size_t) LR * D, p.wh);
    pf_gemm(p, p.wh, LR, D, p.xh, C, p.lo32, LR, s);
    k_hcb_lo<<<grid_for((size_t) C * LR), 256, 0, s>>>(p.lo32, C * LR, p.lo16);
    k_q8s_f16<<<grid_for((size_t) D * LR), 256, 0, s>>>(w_up.q, w_up.d, (size_t) D * LR, p.wh);
    if (p.f16acc) {
        // pf_gemm's f16 path stages through up32: here up32 is the result, so stage through xh (free once lo is made)
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.xh,
                         CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
        k_f16_f32<<<grid_for((size_t) D * C), 256, 0, s>>>(p.xh, C, D, p.up32, D);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.up32,
                         CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
    }
#endif
    k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, mixed, p.xh, nullptr, nullptr);   // prep made the inject rows
    // FNX_PF_HC_CHECK=1 (debugging): the inject rows the way k_hcb_mixinj made them, against prep's
    static const bool check = std::getenv("FNX_PF_HC_CHECK") != nullptr;
    if (check && w_inj) {
        float* ref = nullptr;
        float* scratch = nullptr;
        ckc(cudaMalloc(&ref, (size_t) C * HC * 4), "hc check");
        ckc(cudaMalloc(&scratch, (size_t) C * N * 4 * 2), "hc check");
        k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, scratch, reinterpret_cast<__half*>(scratch + (size_t) C * N), w_inj, ref);
        std::vector<float> a((size_t) C * HC), b(a.size());
        ckc(cudaMemcpyAsync(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaMemcpyAsync(b.data(), inject, b.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaStreamSynchronize(s), "hc check");
        double md = 0, mv = 0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double) std::fabs(a[i] - b[i])), mv = std::max(mv, (double) std::fabs(a[i]));
        std::fprintf(stderr, "hc check: inject largest difference %.3g of largest value %.3g\n", md, mv);
        cudaFree(ref), cudaFree(scratch);
    }
    ckc(cudaGetLastError(), "hc read");
}

// R = the embedding row in every stream
__global__ void k_pf_streams(const float* __restrict__ emb, float* __restrict__ R, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * D; e += (size_t) gridDim.x * blockDim.x)
        R[e] = emb[e / D * N + e % N];
}

// ---- the chunk sum on the copy engines
// this card's addend into x: the routed experts' weighted rows plus the gated shared row (as ring_x makes it)
__global__ void k_pfr_addend(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ topw,
                             const float* __restrict__ logits, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
        x[e] = fmaf(pf_sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) C * TOPK + t) * N + i], s);
    }
}


// the sum of x (C rows of N) over the cards on card g, one way round (each card's link is busy both ways already: it
// sends to g + 1 while it takes from g - 1; measured, the other direction at once halves both)
void pf_ring(Engine::Pf& p, int g, float* x, int C, const RingMoe* m, unsigned* err, cudaStream_t s) {
    const unsigned seq = ++p.seq;
    if (m) k_pfr_addend<<<grid_for((size_t) C * N), 256, 0, s>>>(x, m->part, m->topw, m->logits, C);
    pf_ring_run<Engine::PfRing::Value>(p.ring_ce, p.dev, g, x, C, seq, err, s);
    ckc(cudaGetLastError(), "ring");
}

#if FNX_35B
void pf_q35_gather(Engine::Pf& p, int card, int rows, unsigned* err, cudaStream_t stream) {
    // Each activation column has a single owner. Transfer the two sparse
    // halves in F32 using the existing prompt copy-engine ring.
    pf_ring(p, card, p.q35_gather_halves, rows, nullptr, err, stream);
    pf_ring(p, card, p.q35_gather_halves + size_t(rows) * N, rows, nullptr, err, stream);
}
#endif

// the attention partials to their heads' cards: block k of apart to card k (into its slot for this card), then wait
// for the other cards' blocks of this card's heads. One receive set: a card's next exchange comes after a chunk sum that
// needs every card past its merge
// rows [r0, r0 + nr) of the partials to their heads' cards (piece i of the exchange, flag [slot][i] there)
void pf_attn_send(Engine::Pf& p, int set, int g, int C, int r0, int nr, int i, unsigned seq, cudaStream_t s) {
    const size_t blk = attn_prompt_block_floats(C), off = attn_prompt_block_floats(r0);
    for (int d = 1; d < NCARD; ++d) {
        const int k = (g + d) % NCARD, slot = (g - k + NCARD) % NCARD - 1;
        ckc(cudaMemcpyPeerAsync(p.parecv[set][k] + slot * blk + off, p.pdev[k], p.apart[set] + k * blk + off, p.dev,
                                attn_prompt_block_floats(nr) * sizeof(float), s), "attn copy");
        cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) (p.paflags[set][k] + slot * ATT_PIECES_MAX + i), seq, 0), "attn flag");
    }
}

// a prompt chunk's attention and the sends of its exchange (buffer set `set`): each piece of the rows' partials goes to
// its heads' cards (on st2) while the next piece is computed
void pf_attn_start(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, int set, cudaStream_t s) {
    const unsigned seq = p.att_seq[set] = ++p.seq;
    const int n = p.att_pieces;
    for (int i = 0; i < n; ++i) {
        const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
        attn_prompt(p.qg, kc, vc, b.pg, p.ctl, p.cells, p.ncells, g, C, r0, r1 - r0, p.apart[set], s);
        ckc(cudaEventRecord(p.ev_piece[i], s), "attn event");
        ckc(cudaStreamWaitEvent(b.st2, p.ev_piece[i], 0), "attn wait piece");
        pf_attn_send(p, set, g, C, r0, r1 - r0, i, seq, b.st2);
    }
    ckc(cudaEventRecord(p.ev_j[set], b.st2), "attn event");
}
// its merge into att once the other cards' pieces are here and this card's sends are done; qg must still be the
// chunk's (the merge reads its gates)
void pf_attn_finish(Engine::Pf& p, int g, int C, int set, cudaStream_t s) {
    for (int slot = 0; slot < NCARD - 1; ++slot)
        for (int i = 0; i < p.att_pieces; ++i)
            cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (p.aflags[set] + slot * ATT_PIECES_MAX + i), p.att_seq[set],
                                    CU_STREAM_WAIT_VALUE_GEQ),
                "attn wait");
    ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
    attn_prompt_merge(p.apart[set] + (size_t) g * attn_prompt_block_floats(C), p.arecv[set], p.qg, p.att, C, g, s);
}
void pf_attention(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, cudaStream_t s) {
    pf_attn_start(p, b, kc, vc, g, C, 0, s);
    pf_attn_finish(p, g, C, 0, s);
}
}  // namespace

void Engine::pf_clear_ring(int c) {
    const Pf& p = *pf_[(size_t) c];
    if (!p.ring_sm) return;   // the decode ring's buffers otherwise
    ckc(cudaMemset(p.ring.in, 0, ring_in_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.ag, 0, ring_ag_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.flags, 0, ring_flag_words() * sizeof(unsigned)), "prompt ring clear");
}

void Engine::pf_seq_reset(unsigned start) {
    // every card idle first: a card's stream writes its numbers into the next cards' flags
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[(size_t) c];
        if (p.att_pend >= 0) throw std::runtime_error("prefill: sequence numbers restarted with an attention merge pending");
        ckc(cudaSetDevice(p.dev), "set");
        ckc(cudaMemset(p.ring_ce.flags, 0, 2 * PF_RING_STEPS * sizeof(unsigned)), "prompt ring flags");
        for (unsigned* f : p.aflags) ckc(cudaMemset(f, 0, ATT_FLAG_ROWS * ATT_PIECES_MAX * sizeof(unsigned)), "attention exchange flags");
        p.seq = p.att_seq[0] = p.att_seq[1] = start;
    }
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
}

void Engine::prefill_alloc() {
    if (!pf_.empty()) throw std::runtime_error("prefill_alloc: the prompt path's buffers exist already");
    pf_.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ckc(cudaSetDevice(b.dev), "set");
        size_t free0 = 0, tot0 = 0;
        ckc(cudaMemGetInfo(&free0, &tot0), "mem info");
        pf_card_bytes = 0;
        Pf* p = new Pf;
        ckb(cublasCreate(&p->blas), "create");
        {
            const int d = current_card();
            cublasHandle_t h = p->blas;
            own([d, h] { cudaSetDevice(d); cublasDestroy(h); });
            own([p] { delete p; });
        }
        ckb(cublasSetStream(p->blas, b.st), "stream");
        ckb(cublasSetMathMode(p->blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        p->f16acc = env_flag("FNX_PF_F16ACC");
#if FNX_35B
        if (env_flag("FNX_Q35_PF_HC_VOLTA")) {
            // Pinned ggml handle settings, dedicated to large HC
            // projections so the rest of the prompt math stays fixed.
            constexpr size_t bytes = 4 * 1024 * 1024;
            auto* workspace = palloc<uint8_t>(bytes);
            ckb(cublasCreate(&p->q35_hc_blas), "HC handle");
            own([d = b.dev, h = p->q35_hc_blas] { cudaSetDevice(d); cublasDestroy(h); });
            ckb(cublasSetMathMode(p->q35_hc_blas, CUBLAS_TF32_TENSOR_OP_MATH), "HC math mode");
            ckb(cublasSetStream(p->q35_hc_blas, b.st), "HC stream");
            ckb(cublasSetWorkspace(p->q35_hc_blas, workspace, bytes), "HC workspace");
        }
#endif
        const int ffs = w.ff1 - w.ff0, rs_qkvz = w.conv_ch() + w.nv() * HS;
        // the borrowed block (the recurrent snapshots): the phase region, then whole-chunk scratch; the rest on its own
        Arena big{(char*) b.snap_block, b.snap_block_bytes};
        // one region for the buffers of each phase of a layer: they never live at once (the FFN half's are read last
        // by the chunk sum's addend, on the stream before the next half starts)
        auto ffn_set = [&](Arena& a) {
            p->gu = a.take<float>((size_t) pf_c_ * TOPK * 2 * ffs);
            p->part = a.take<float>((size_t) (pf_c_ * TOPK + pf_c_) * N);
            p->shg = a.take<float>((size_t) pf_c_ * 2 * ffs);
            p->shh = a.take<__half>((size_t) pf_c_ * ffs);
            p->h16 = a.take<uint16_t>((size_t) pf_c_ * TOPK * (FNX_35B ? q35::ff_k_padded_capacity : ffs));
        };
        auto attn_set = [&](Arena& a) {
            p->qg = a.take<float>((size_t) pf_c_ * NQH * 2 * HD);
            p->k = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->v = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->att = a.take<float>((size_t) pf_c_ * w.nq * HD);
            p->yidx = a.take<float>((size_t) pf_c_ * qsa_rows());
            p->qidx = a.take<float>((size_t) pf_c_ * 512);
            p->cells = a.take<int>((size_t) pf_c_ * qsa_maxsel());
            p->ncells = a.take<int>(pf_c_);
            if (const char* qr = std::getenv("FNX_PF_QSA_ROWS")) {
                char* end = nullptr;
                const long v = std::strtol(qr, &end, 10);
                if (end == qr || *end || v < MAXT || v % MAXT)
                    throw std::runtime_error("FNX_PF_QSA_ROWS: a positive multiple of " + std::to_string(MAXT) + ", not '" + qr + "'");
                p->qsa_pf_rows = (int) v;
            }
            p->scores = a.take<float>((size_t) std::max(attn_rows(), p->qsa_pf_rows) * (max_ctx_ / 4));
            p->apart[0] = a.take<float>(NCARD * attn_prompt_block_floats(pf_c_));
        };
        auto rec_set = [&](Arena& a) {
            p->qkvz = a.take<float>((size_t) pf_c_ * rs_qkvz);
            p->ab = a.take<float>((size_t) pf_c_ * 2 * w.nv());
            p->y32 = a.take<float>((size_t) pf_c_ * w.nv() * HS);
            p->gdn_xc = a.take<float>((size_t) pf_c_ * w.conv_ch());
            p->gdn_sq = a.take<float>((size_t) pf_c_ * w.nv() * 4);
            p->gdn_ch = a.take<float>(gdn_prompt_work_floats(pf_c_, w.nv()));
        };
        auto ple_set = [&](Arena& a) {
            p->ple_key = a.take<float>((size_t) pf_c_ * D);
            p->ple_val = a.take<float>((size_t) pf_c_ * N);
            p->ple_tmp = a.take<float>((size_t) 2 * MAXT * D);
        };
        size_t phase = 0;
        {
            Arena dry{nullptr, SIZE_MAX};
            ffn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            attn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            rec_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            ple_set(dry), phase = std::max(phase, dry.off);
        }
        char* region = big.fits(phase) ? big.take<char>(phase) : palloc<char>(phase);
        for (auto set : {0, 1, 2, 3}) {
            Arena a{region, phase};
            if (set == 0) ffn_set(a);
            else if (set == 1) attn_set(a);
            else if (set == 2) rec_set(a);
            else ple_set(a);
        }
        auto from_big = [&](size_t floats) { return big.fits(floats * sizeof(float)) ? big.take<float>(floats) : palloc<float>(floats); };
        p->up32 = from_big(std::max<size_t>((size_t) pf_c_ * D, (size_t) pf_c_ * NQH * 2 * HD / 2 + 16));
        p->xf = from_big((size_t) pf_c_ * D);
        p->bo_a = from_big((size_t) pf_c_ * N);
        p->widx = from_big((size_t) qsa_rows() * N);
        p->wh = palloc<__half>(PF_WH);
        p->xh = palloc<__half>((size_t) pf_c_ * D);
        p->R = palloc<float>((size_t) pf_c_ * D);
        p->rs = palloc<float>((size_t) pf_c_ * HC);
        p->lo32 = palloc<float>((size_t) pf_c_ * LR);
        p->lo16 = palloc<__half>((size_t) pf_c_ * LR);
        p->mixed = palloc<float>((size_t) pf_c_ * N);
        p->bo_f = palloc<float>((size_t) pf_c_ * N);
        p->inj_a = palloc<float>((size_t) pf_c_ * HC);
        p->inj_f = palloc<float>((size_t) pf_c_ * HC);
        p->moe_q8 = env_flag("FNX_PF_MOE_Q8");
#if FNX_35B
        if (w.q35_rec_q8k)
            p->q35_rec_q8k = palloc<uint8_t>((size_t) pf_c_ *
                ((w.q35_qkvz_q8k ? N : w.nv() * HS) / 256) * Q35_Q8K_BLOCK_BYTES);
        if (w.q35_rec_from && env_flag("FNX_Q35_BULK_GATHER")) {
            if (pf_c_ > q35_prompt_width)
                throw std::runtime_error("35b: bulk CPU-order gathers require at most 512 prompt rows");
            p->q35_gather_pack = palloc<uint8_t>(size_t(pf_c_) * (2 * N + q35::ff) / 256 * Q35_Q8K_BLOCK_BYTES);
            p->q35_gather_halves = palloc<float>(size_t(pf_c_) * 2 * N);
            p->q35_gather_stripe = palloc<float>(size_t(pf_c_) * (N / NCARD + 1));
            p->q35_gather_shared = palloc<float>(size_t(pf_c_) * 3 * q35::ff);
        }
        if (env_flag("FNX_Q35_HC_BF16"))
            p->q35_hc_bf16_scratch = palloc<float>(q35_hc_bf16_floats(pf_c_));
        if (b.q35_mmq_trunk || env_flag("FNX_Q35_PREFILL_MMQ")) {
            const int cols = std::max({N, w.ssm_pack_cols, TOPK * w.ff_pack_cols});
            p->q35_mmq = palloc<uint8_t>((size_t) pf_c_ * cols / 32 * Q35_MMQ_GROUP_BYTES);
        }
#endif
        if (p->moe_q8) {
            p->xq = palloc<uint8_t>((size_t) pf_c_ * q8_1_bytes(N));
#if FNX_35B
            p->ff_xq = palloc<uint8_t>((size_t) pf_c_ * TOPK * q8_1_bytes(w.ff_pack_cols));
#else
            q8_twin(p->xq, (size_t) pf_c_ * q8_1_bytes(N), palloc<int8_t>((size_t) pf_c_ * N), palloc<float>((size_t) pf_c_ * N / 32));
            const void* q = p->xq;
            own([q] { q8_untwin(q); });
#endif
        }
        p->logits = palloc<float>((size_t) pf_c_ * (NEXP + 1));
        p->topw = palloc<float>((size_t) pf_c_ * TOPK);
        p->topi = palloc<int>((size_t) pf_c_ * TOPK);
        p->cnt = palloc<int>(NEXP);
        p->jbase = palloc<int>(NEXP);
        p->njobs = palloc<int>(2);
#if FNX_35B
        if (b.q35_angles) {
            p->q35_attn_scores = palloc<float>(size_t(pf_c_) * q35_score_stride(max_ctx_));
            p->q35_attn_mask = palloc<uint8_t>(size_t(pf_c_) * max_ctx_);
            if (env_flag("FNX_Q35_PARALLEL_KV") && max_ctx_ <= 8192)
                p->q35_attn_tiles = palloc<float>(q35_attention_tile_floats(pf_c_, w.nq, max_ctx_));
        }
#endif
        p->jobs_gu = palloc<BigJob>(pf_jobs_);
        p->jobs_dn = palloc<BigJob>(pf_jobs_);
        p->ple_emb = palloc<float>((size_t) pf_c_ * N);
        p->ctl = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
        p->ring_sm = env_flag("FNX_PF_RING_SM");
        if (p->ring_sm && b.ring.f32)
            throw std::runtime_error("FNX_PF_RING_SM: the SM ring carries fp16 only, and FNX_RING_F32=1 makes the ring fp32");
        p->ring = b.ring;
        if (p->ring_sm) {   // ~140 MB a card at 1,024 rows a chunk
            p->ring.rows = pf_c_;
            p->ring.in = palloc<unsigned long long>(ring_in_words(pf_c_));
            p->ring.ag = palloc<unsigned long long>(ring_ag_words(pf_c_));
            p->ring.flags = palloc<unsigned>(ring_flag_words());
        }
        {
            PfRing& r = p->ring_ce;
            const size_t share = (size_t) (pf_c_ + NCARD - 1) / NCARD * N;   // a card's share of the rows
            r.send = palloc<PfRing::Value>(share);
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = palloc<PfRing::Value>(share);   // a slot per reduce hop
                r.ag[k] = palloc<PfRing::Value>((size_t) pf_c_ * N);
            }
            r.flags = palloc<unsigned>(2 * PF_RING_STEPS);
        }
        p->dev = b.dev;
        p->attn_dec = env_flag("FNX_PF_ATTN_DEC");
        p->apart[1] = palloc<float>(NCARD * attn_prompt_block_floats(pf_c_));   // set 0 is in the attention phase's region
        for (int s = 0; s < 2; ++s) {
            p->arecv[s] = palloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
            p->aflags[s] = palloc<unsigned>(ATT_FLAG_ROWS * ATT_PIECES_MAX);   // [slot][piece]
        }
        if (const char* ap = std::getenv("FNX_PF_ATT_PIECES")) {
            char* end = nullptr;
            const long v = std::strtol(ap, &end, 10);
            if (end == ap || *end || v < 1 || v > ATT_PIECES_MAX)
                throw std::runtime_error("FNX_PF_ATT_PIECES: 1 to " + std::to_string(ATT_PIECES_MAX) + ", not '" + ap + "'");
            p->att_pieces = (int) v;
        }
        for (cudaEvent_t& e : p->ev_piece) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        for (cudaEvent_t& e : p->ev_j) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        p->Rk[0] = p->R, p->bofk[0] = p->bo_f, p->injfk[0] = p->inj_f, p->ctlk[0] = p->ctl, p->boak[0] = p->bo_a,
        p->injak[0] = p->inj_a;
        {
            const long long pass = env_int("FNX_PF_PASS", w.ec.n_slots ? 4 : 2);   // with an ExpertCache, staging amortizes over more
            if (pass < 1 || pass > PF_PASS) throw std::runtime_error("FNX_PF_PASS: 1 to " + std::to_string(PF_PASS) + ", got " + std::to_string(pass));
            p->pass = (int) pass;
            for (int k = 1; k < p->pass; ++k) {
                p->Rk[k] = palloc<float>((size_t) pf_c_ * D);
                p->bofk[k] = palloc<float>((size_t) pf_c_ * N);
                p->injfk[k] = palloc<float>((size_t) pf_c_ * HC);
                p->ctlk[k] = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
                p->boak[k] = palloc<float>((size_t) pf_c_ * N);
                p->injak[k] = palloc<float>((size_t) pf_c_ * HC);
            }
            p->overlap = !p->ring_sm && env_int("FNX_PF_OVERLAP", 1) != 0;
#if FNX_35B
            // Bulk gathers and projected sums reuse the same receive slots.
            // Keep that sequence on the chunk's compute stream.
            if (p->q35_gather_halves) p->overlap = false;
#endif
            if (p->overlap) {
                ckc(cudaStreamCreateWithFlags(&p->ring_st, cudaStreamNonBlocking), "ring stream");
                own_stream(p->ring_st);
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_go[k], &p->ev_ra[k], &p->ev_rf[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
        }
        if (w.ec.n_slots) {   // the stages themselves: prefill_stages, once the experts' places are final
            const long long stage_rows = env_int("FNX_PF_STAGE_ROWS", 2048);
            if (stage_rows < 0 || stage_rows > INT32_MAX)
                throw std::runtime_error("FNX_PF_STAGE_ROWS: want tokens >= 0, got " + std::to_string(stage_rows));
            p->stage_rows = (int) stage_rows;
            p->ep_gu = (const char**) palloc<char*>((size_t) NL * NEXP);
            p->ep_dn = (const char**) palloc<char*>((size_t) NL * NEXP);
            ckc(cudaMallocHost(&p->ep_hgu, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hgu);
            ckc(cudaMallocHost(&p->ep_hdn, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hdn);
            ckc(cudaMallocHost(&p->slot_h, (size_t) NL * NEXP * sizeof(int)), "pinned slots");
            own_pinned(p->slot_h);
            ckc(cudaStreamCreateWithFlags(&p->cs, cudaStreamNonBlocking), "copy stream");
            own_stream(p->cs);
            for (int k = 0; k < 2; ++k)
                for (cudaEvent_t* e : {&p->ev_ready[k], &p->ev_done[k]}) {
                    ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                    own_event(*e);
                }
        }
        p->alloc_bytes = pf_card_bytes;
        pf_[c] = p;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill buffers on card %d: %zu MiB (%zu MiB free before)\n", c, pf_card_bytes >> 20, free0 >> 20);
    }
    for (int c = 0; c < NCARD; ++c)
        for (int k = 0; k < NCARD; ++k) {
            for (int s = 0; s < 2; ++s) {
                pf_[c]->parecv[s][k] = pf_[k]->arecv[s];
                pf_[c]->paflags[s][k] = pf_[k]->aflags[s];
            }
            pf_[c]->pdev[k] = pf_[k]->dev;
        }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        const Pf& n = *pf_[(c + 1) % NCARD];
        p.ring.next_in = n.ring.in;
        p.ring.next_ag = n.ring.ag;
        p.ring.next_flags = n.ring.flags;
        PfRing& r = p.ring_ce;
        for (int k = 0; k < 2; ++k) {
            for (int h = 0; h < NCARD - 1; ++h) r.nin[h][k] = n.ring_ce.in[h][k];
            r.nag[k] = n.ring_ce.ag[k];
        }
        r.nflags = n.ring_ce.flags;
        r.next_dev = n.dev;
        r.plan = pf_ring_plan(NCARD, c);
    }
    // the flags as cudaMalloc left them could hold anything, and a wait passes on any flag >= its number
    const long long seq0 = env_int("FNX_PF_SEQ_START", 0);
    if (seq0 < 0 || seq0 > (long long) UINT32_MAX)
        throw std::runtime_error("FNX_PF_SEQ_START: want 0.." + std::to_string(UINT32_MAX) + ", got " + std::to_string(seq0));
    pf_seq_reset((unsigned) seq0);
}

size_t Engine::pf_stage_bytes(int c) const {
    const CardW& w = m_.cards[c];
    if (!w.ec.n_slots) return 0;
    // a stage holds the largest layer's experts not in a slot at the start, FNX_PF_STAGE_MIB at most
    size_t most = 0;
    for (int l = 0; l < NL; ++l) {
        size_t n = 0;
        for (int e = 0; e < NEXP; ++e) n += m_.resident[(size_t) l][(size_t) e] ? 0 : 1;
        most = std::max(most, n * (w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride));
    }
    const long long stage_mib = env_int("FNX_PF_STAGE_MIB", 384);
    if (stage_mib < 0) throw std::runtime_error("FNX_PF_STAGE_MIB: want MiB >= 0, got " + std::to_string(stage_mib));
    return std::min(most, (size_t) stage_mib << 20);
}

void Engine::prefill_stages() {
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        if (p.stage[0]) throw std::runtime_error("prefill_stages: card " + std::to_string(c) + " has its stages already");
        p.stage_bytes = pf_stage_bytes(c);
        if (!p.stage_bytes) continue;
        ckc(cudaSetDevice(p.dev), "set");
        pf_card_bytes = p.alloc_bytes;   // palloc's out-of-memory message says what this card's prompt path holds
        for (char*& st : p.stage) st = palloc<char>(p.stage_bytes);
        p.alloc_bytes = pf_card_bytes;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill on card %d: passes of %d chunks, stages of %zu MiB\n", c, p.pass, p.stage_bytes >> 20);
    }
}

// the draft layer over a chunk's rows, for its state only (its K/V and QSA keys; its outputs over a prompt are never
// read): row t's source is the chunk's final residual (p.R, as the last layer's FFN-half read leaves it), paired with
// the token after the row. As mtp_enqueue up to its attention, every card computing every row (no sums across them)
void Engine::prefill_draft(int C, int set) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        Pf& p = *pf_[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        cudaStream_t s = b.st;
        ckc(cudaSetDevice(b.dev), "set");
        // the next tokens' embeddings: rows 1.. of this chunk's, then the token after it (ple_emb is free past the PLE layer)
        if (C > 1) ckc(cudaMemcpyAsync(p.ple_emb, pf_emb_[set] + N, (size_t) (C - 1) * N * 4, cudaMemcpyHostToDevice, s), "draft emb");
        ckc(cudaMemcpyAsync(p.ple_emb + (size_t) (C - 1) * N, pf_after_[set], (size_t) N * 4, cudaMemcpyHostToDevice, s), "draft after");
        rms_norm_rows(p.ple_emb, mc.norm_emb, p.mixed, C, N, eps, s);   // mixed: free until the hc read below
#if FNX_35B
        // Native 35B MTP: fuse post-FFN residual into p.R first, then per-stream [enorm(e); hnorm(h)] -> eh_proj
        const int eh_chunk = std::max(1, pf_c_ / 2);
        for (int r0 = 0; r0 < C; r0 += eh_chunk) {
            const int nr = std::min(eh_chunk, C - r0);
            q35_mtp_eh(p.mixed + (size_t) r0 * N, p.R + (size_t) r0 * D, mc.norm_hid, p.xf, nr, eps, s);
            pf_q35(p, mc.eh_proj, p.xf, HC * nr, p.R + (size_t) r0 * D, s);
        }
#else
        pf_dense(p, mc.fc_emb.s, N, N, p.mixed, C, p.bo_f, N, s);
        // the source: one RMS over the four streams, then fc_hidden per stream (HC * C rows of N)
        rms_norm_rows(p.R, mc.norm_hid, p.xf, C, D, eps, s);
        pf_dense(p, mc.fc_hid.s, N, N, p.xf, HC * C, p.up32, N, s);
        add_streams(p.up32, p.bo_f, p.R, C, s);
#endif
        pf_hc_read(p, p.R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], nullptr, eps, p.mixed, nullptr, C, s);
        if (L.idx_wq) {
#if FNX_35B
            k_bf16_f16<<<grid_for(((size_t) 512 * N) >> 3), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.wh);
            k_bf16_f16<<<grid_for(((size_t) 128 * N) >> 3), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.wh + (size_t) 512 * N);
            k_f32_f16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, p.xh);
            pf_gemm(p, p.wh, qsa_rows(), N, p.xh, C, p.yidx, qsa_rows(), s);
#else
            k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
            k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
            pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
#endif
        } else {
            pf_dense(p, L.idx_qk.s, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows(), s);
        }
        qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.mtp_qsa_ring, b.mtp_qsa_pooled, b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope), s);
#if FNX_35B
        pf_q35(p, L.wk, p.mixed, C, p.k, s);
        pf_q35_xh(p, L.wv, C, p.v, NKVH * HD, s);
#else
        pf_dense(p, L.wk.s, NKVH * HD, N, p.mixed, C, p.k, NKVH * HD, s);
        pf_dense(p, L.wv.s, NKVH * HD, N, p.mixed, C, p.v, NKVH * HD, s);
#endif
        attn_prep(nullptr, p.k, L.q_norm, L.k_norm, 0, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
        kv_append(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, C, p.ctl, s);
        ckc(cudaGetLastError(), "draft layer (prompt)");
    }
}

#if FNX_35B
void Engine::plan_prompt_arithmetic(const std::vector<int>& tokens) {
    if (!cb_[0]->q35_prompt_counts || pf_c_ != q35_prompt_width ||
        !pending_.empty() || !rows_pending_.lanes.empty() ||
        tokens.empty() || tokens.size() > size_t(max_ctx_))
        throw std::runtime_error("35b: prompt planning needs committed state and 512-row batches");
    const auto images = lanes_[(size_t) cur_].images;
    if (pos_ > 0 && (size_t(pos_) >= tokens.size() ||
                     !std::equal(history_.begin(), history_.end(), tokens.begin())))
        throw std::runtime_error("35b: retained prefix does not match the prompt plan");
    const bool same_text = images.empty() && q35_text_plan_ready_;
    const bool active = cur_ == q35_prompt_lane_ && q35_prompt_end_ > pos_;
    if ((same_text || (pos_ > 0 && active)) && tokens == q35_prompt_ids_) {
        q35_prompt_lane_ = cur_;
        q35_prompt_end_ = int(tokens.size());
        return;
    }
    // Cached prefix rows keep the arithmetic of their original execution.
    // A changed prompt needs new counts; don't replay or invalidate its cache.
    if (pos_ > 0) {
        if (cur_ == q35_prompt_lane_) q35_prompt_end_ = 0;
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    q35_text_plan_ready_ = false;
    q35_prompt_lane_ = cur_;
    q35_prompt_ids_ = tokens;
    q35_prompt_end_ = int(tokens.size());
    q35_planning_ = true;
    try {
        prefill(tokens);
        reset();
        set_images(images);
    } catch (...) {
        q35_planning_ = false;
        reset();
        throw;
    }
    q35_planning_ = false;
    q35_prompt_end_ = int(tokens.size());
    q35_text_plan_ready_ = images.empty();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "35b: planned expert counts for %zu prompt tokens in %.3f s\n", tokens.size(), seconds);
}

void Engine::prefill_last_logits(const std::vector<int>& tokens) {
    if (tokens.empty() || mtp_ || q35_planning_ || pf_c_ != q35_prompt_width ||
        !cb_[0]->q35_angles || !cb_[0]->q35_ffn_q8k || !m_.cards[0].q35_rec_from)
        throw std::runtime_error("35b: prefill logits need CPU-order attention and FFN, MTP off and 512-row batches");
    if (cur_ == q35_prompt_lane_) q35_prompt_end_ = 0;
    prefill_impl(tokens, -1, true);
}
#endif

void Engine::prefill(const std::vector<int>& tokens, int after) {
    prefill_impl(tokens, after, false);
}

void Engine::prefill_impl(const std::vector<int>& tokens, int after, bool last_logits) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    bool draft = mtp_ != nullptr;
#if FNX_35B
    draft = draft && !q35_planning_;
    q35_check_prompt_tokens(tokens);
    const bool planned = cur_ == q35_prompt_lane_ && pos_ < q35_prompt_end_;
#endif
    if (draft && after < 0) throw std::runtime_error("prefill: the draft layer needs the token after the last row");
    if (pf_[0]->seq >= PF_SEQ_RESET) {
        std::fprintf(stderr, "fnx: prompt ring sequence numbers at %u: flags zeroed, numbers from 0 again\n", pf_[0]->seq);
        pf_seq_reset(0);
    }
    // a prompt shorter than FNX_PF_STAGE_ROWS reads the experts in RAM in place, a chunk at a time
    const bool staging = pf_[0]->stage[0] && (int) tokens.size() >= pf_[0]->stage_rows;
    int K = PF_PASS;
    for (const Pf* p : pf_) K = std::min(K, p->pass);
    for (int k = 0; k < 2 * K; ++k)
        if (!pf_emb_[k]) {
            ckc(cudaMallocHost(&pf_emb_[k], (size_t) pf_c_ * N * sizeof(float)), "pinned emb");
            own_pinned(pf_emb_[k]);
            ckc(cudaMallocHost(&pf_ple_[k], (size_t) pf_c_ * N * sizeof(float)), "pinned ple");
            own_pinned(pf_ple_[k]);
            ckc(cudaMallocHost(&pf_ctl_[k], (size_t) (1 + (pf_c_ / MAXT)) * 2 * sizeof(int)), "pinned ctl");
            own_pinned(pf_ctl_[k]);
            ckc(cudaMallocHost(&pf_after_[k], (size_t) N * sizeof(float)), "pinned after");
            own_pinned(pf_after_[k]);
        }
    // every pass's rows embedded on the host while the cards run the pass before; passes alternate between the two
    // halves of the sets
    const int h0 = (int) history_.size();
    const auto tok_at = [&](int q) -> int { return q < h0 ? history_[q] : tokens[q - h0]; };
    const size_t nt = tokens.size();
    size_t chunk_rows = pf_c_;   // capacity, unless the lab selects a smaller scheduling unit
#if FNX_ARCH == 70 && !FNX_27B && FNX_NCARD == 3
    // 2026-11-19: test the measured 4K knee without making the 16K
    // workload take smaller chunks or shrinking any scratch buffer.
    static const bool mid_chunks = env_flag("FNX_RM400_PF_MID_CHUNKS");
    if (mid_chunks && pos_ == 0 && pf_c_ == 4096 && nt >= 3584 && nt <= 6144) chunk_rows = 2048;
#endif
    const size_t per = (size_t) K * chunk_rows;
    // FNX_NGRAM=disk: the first pass's rows are read before anything runs to hide them (~1.6 s for 16,384 rows on this
    // box's NVMe), so the passes start at one chunk and double: a pass hides the next one's reads while those take less
    // than its GPU time (~0.1 ms of reads against ~0.26 ms a row), and a one-chunk pass followed by a whole one did not
    // (2.0 s for the one chunk's 1.06)
    const size_t first = m_.ple_rows->mode() == PleRows::Mode::DISK ? std::min(per, chunk_rows) : per;
    auto chunks_of = [&](size_t i0, int half, size_t span) {
        std::vector<PfChunk> ch;
        for (size_t i = i0; i < std::min(nt, i0 + span) && (int) ch.size() < K;) {
            size_t e = std::min(nt, i + chunk_rows);
#if FNX_35B
            if (planned) {
                const size_t logical_end = (size_t(h0 + i) / q35_prompt_width + 1) * q35_prompt_width;
                e = std::min(e, logical_end - h0);
            }
#endif
            ch.push_back({std::vector<int>(tokens.begin() + i, tokens.begin() + e), e < nt ? tokens[e] : after, half * K + (int) ch.size()});
            i = e;
        }
        return ch;
    };
    // 2026-11-19: the first pass's RAM rows are on the critical path.
    // Parallelize only host preparation, with disjoint output ranges and
    // the same lookup/dequantization routine. The disk gather stays whole.
    static const bool host_parallel = env_flag("FNX_RM400_PF_HOST_PARALLEL");
    static const bool host_timing = env_flag("FNX_RM400_PF_HOST_TIMING");
    const bool ram = m_.ple_rows->mode() == PleRows::Mode::RAM;
#if FNX_35B
    const auto images = env_flag("FNX_Q35_IMAGE_BATCH_PLE") ? lanes_[(size_t) cur_].images : std::vector<Image>{};
    const auto temporal_pos = [&](int cell) {
        int reduction = 0;
        for (const auto& image : images) {
            if (cell < image.cell) break;
            if (cell < image.cell + image.n) return image.cell - reduction;
            reduction += image.n - std::max(image.nx, image.ny);
        }
        return cell - reduction;
    };
#endif
    auto embed = [&](size_t i0, const std::vector<PfChunk>& ch) {
        size_t i = i0;
        for (const PfChunk& c : ch) {
            const int begin = h0 + (int) i, n = (int) c.tokens.size();
            float* const emb = pf_emb_[c.set];
            float* const ple = pf_ple_[c.set];
            std::function<int(int)> token_at = tok_at;
#if FNX_35B
            if (std::any_of(images.begin(), images.end(), [&](const Image& image) {
                    return begin >= image.cell && begin + n <= image.cell + image.n;
                })) {
                const int first_pos = temporal_pos(begin);
                // mtmd's embedding batch resolves its own prefix by row,
                // but predecessors outside that batch by temporal position.
                token_at = [&, begin, first_pos](int cell) {
                    if (cell >= begin) return tok_at(cell);
                    const int position = first_pos + cell - begin;
                    int left = 0, right = begin;
                    while (left < right) {
                        const int middle = left + (right - left) / 2;
                        if (temporal_pos(middle) <= position) left = middle + 1;
                        else right = middle;
                    }
                    return left == 0 ? -1 : tok_at(left - 1);
                };
            }
#endif
            if (host_parallel && ram && i0 == 0 && n >= 256) {
                const auto prepare = [&](int part) {
                    const int lo = part * n / 4, hi = (part + 1) * n / 4;
                    embed_rows(begin + lo, hi - lo, token_at, emb + (size_t) lo * N, ple + (size_t) lo * N);
                };
                // Destroy/join futures before the callable on any exception.
                std::future<void> workers[3];
                for (int w = 0; w < 3; ++w) workers[w] = std::async(std::launch::async, prepare, w);
                prepare(3);
                for (auto& worker : workers) worker.get();
            } else {
                embed_rows(begin, n, token_at, emb, ple);
            }
            i += c.tokens.size();
        }
    };
    std::vector<PfChunk> ch = chunks_of(0, 0, first);
    const auto embed_begin = std::chrono::steady_clock::now();
    embed(0, ch);
    if (host_timing)
        std::fprintf(stderr, "prefill host first pass: %zu rows, %.3f ms\n", std::min(nt, first),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - embed_begin).count());
    for (size_t i = 0, k = 0, span = first; i < nt; ++k) {
        size_t end = i;
        for (const PfChunk& c : ch) end += c.tokens.size();
        span = std::min(per, 2 * span);
        std::vector<PfChunk> next = chunks_of(end, (int) ((k + 1) & 1), span);
        const bool terminal = last_logits && next.empty();
        prefill_pass(ch, staging, terminal, [&] { embed(end, next); });
        size_t completed = i;
        for (const PfChunk& c : ch) {
            completed += c.tokens.size();
#if FNX_35B
            if (q35_planning_) {
                if (on_prefill_chunk) on_prefill_chunk(0);
                continue;
            }
#endif
            // A callback can decode another lane and overwrite the head.
            // After the terminal pass the caller consumes it immediately.
            if (!terminal && on_prefill_chunk) on_prefill_chunk((int) completed);
        }
        i = end;
        ch = std::move(next);
    }
}

void Engine::prefill_pass(const std::vector<PfChunk>& chunks, bool staging, [[maybe_unused]] bool last_logits,
                         const std::function<void()>& between) {
    bool draft = mtp_ != nullptr;
#if FNX_35B
    draft = draft && !q35_planning_;
#endif
    const auto t_pass = std::chrono::steady_clock::now();
    const int nk = (int) chunks.size();
    int rows = 0;
    std::vector<int> pos0((size_t) nk);
    for (int j = 0; j < nk; ++j) pos0[(size_t) j] = pos_ + rows, rows += (int) chunks[(size_t) j].tokens.size();
    if (pos_ + rows > max_ctx_) throw Refused("prefill: context full");
    ensure_pages(pos_ + rows);
    // the next pass's rows on a thread of their own from here: enqueueing this pass keeps this one busy for ~70% of the
    // pass (3.8 of 5.5 s for 16,384 rows), and FNX_NGRAM=disk's reads (~1.7 s for those rows on this box's NVMe) after it
    // went unhidden: a cold 62,793-token read 23.1 s against 17.1 s with every row cached. It writes only the other
    // half's buffers and reads what this pass leaves alone (the tokens, history_ until the pass ends)
    std::future<void> next_rows = std::async(std::launch::async, between);
    const float eps = m_.eps;
    // each chunk's (position, tag) and each group's: a tag per group, so the recurrent history's parity steps per group
    for (int j = 0; j < nk; ++j) {
        const int Cj = (int) chunks[(size_t) j].tokens.size(), ngj = (Cj + MAXT - 1) / MAXT;
        int* ctl = pf_ctl_[chunks[(size_t) j].set];
        std::fill(ctl, ctl + (1 + (pf_c_ / MAXT)) * 2, 0);
        ctl[0] = pos0[(size_t) j];
        const unsigned tag0 = take_tags(ngj);
        ctl[1] = (int) tag0;
        for (int g = 0; g < ngj; ++g) {
            ctl[2 + 2 * g] = pos0[(size_t) j] + g * MAXT;
            ctl[3 + 2 * g] = (int) (tag0 + (unsigned) g);
        }
    }
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ckc(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c], *pf_[c]);
        }
    };
    // the chunk that runs: its rows, groups and buffers
    int C = 0, ng = 0, set = 0;
    auto use = [&](int j) {
        C = (int) chunks[(size_t) j].tokens.size(), ng = (C + MAXT - 1) / MAXT, set = chunks[(size_t) j].set;
        for (Pf* p : pf_) p->R = p->Rk[j], p->bo_f = p->bofk[j], p->inj_f = p->injfk[j], p->ctl = p->ctlk[j], p->bo_a = p->boak[j],
                          p->inj_a = p->injak[j];
    };
#if FNX_35B
    // Compare absolute rows across prompt schedules, including the first
    // sparse row (2051), without dumping every residual in the prompt.
    constexpr int trace_pos[] = {0, 255, 256, 257, 258, 2047, 2048, 2050, 2051, 2052, 3691};
    auto trace = [&](const std::string& name, int l, int start, const float* x, int n, int card = 0) {
        if (!dump) return;
        for (int pos : trace_pos)
            if (pos >= start && pos < start + C)
                dump_dev(name + "@" + std::to_string(pos), l, x + (size_t) (pos - start) * n, 1, n, card);
    };
#endif
    // with an ExpertCache: the pass's expert tables, each layer's experts not in a slot at stage[l & 1] (as many as
    // fit, in expert order; the rest in place), the others in their slots
    if (staging)
        each([&](int, CardBuf& b, const CardW& w, Pf& p) {
            const ExpertCache& ec = w.ec;
            ckc(cudaMemcpyAsync(p.slot_h, ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, b.st), "slots");
            ckc(cudaStreamSynchronize(b.st), "slots");
            p.staged = p.in_place = 0;
            for (int l = 0; l < NL; ++l) {
                const size_t gs = w.L[(size_t) l].gu_e_stride, ds = w.L[(size_t) l].down_e_stride;
                int n_ram = 0;
                for (int e = 0; e < NEXP; ++e) n_ram += p.slot_h[l * NEXP + e] < 0 ? 1 : 0;
                const int fit = std::min(n_ram, (int) (p.stage_bytes / (gs + ds)));
                char* gu_at = p.stage[l & 1];
                char* dn_at = gu_at + (size_t) fit * gs;
                std::vector<Pf::Copy>& cp = p.copies[l];
                cp.clear();
                auto add = [&](const char* src, char* dst, size_t n) {
                    if (!cp.empty() && cp.back().src + cp.back().n == src && cp.back().dst + cp.back().n == dst) cp.back().n += n;
                    else cp.push_back({src, dst, n});
                };
                int k = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const int s = p.slot_h[i];
                    if (s >= 0) {
                        const int q = ec.pool_of[l];
                        const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                        p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                    } else if (k < fit) {
                        p.ep_hgu[i] = gu_at + (size_t) k * gs, p.ep_hdn[i] = dn_at + (size_t) k * ds;
                        add(w.ec_host_gu[i], gu_at + (size_t) k * gs, gs);
                        add(w.ec_host_dn[i], dn_at + (size_t) k * ds, ds);
                        ++k;
                        p.staged += gs + ds;
                    } else {
                        p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                        p.in_place += gs + ds;
                    }
                }
            }
            ckc(cudaMemcpyAsync(p.ep_gu, p.ep_hgu, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
            ckc(cudaMemcpyAsync(p.ep_dn, p.ep_hdn, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
        });
    // layer l's experts into stage[l & 1] once the layer two before is done with it
    auto stage_in = [&](int l) {
        each([&](int, CardBuf&, const CardW&, Pf& p) {
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[l & 1], 0), "stage wait");
            for (const Pf::Copy& c : p.copies[l]) ckc(cudaMemcpyAsync(c.dst, c.src, c.n, cudaMemcpyDefault, p.cs), "stage copy");
            ckc(cudaEventRecord(p.ev_ready[l & 1], p.cs), "stage ready");
        });
    };
    for (int j = 0; j < nk; ++j) {
        use(j);
        each([&](int, CardBuf& b, const CardW&, Pf& p) {
            // the embedding rows into xf (free until the first hc read), then into every stream of R
            ckc(cudaMemcpyAsync(p.xf, pf_emb_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, b.st), "emb");
            ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
            k_pf_streams<<<grid_for((size_t) C * D), 256, 0, b.st>>>(p.xf, p.R, C);
        });
    }
    if (staging) stage_in(0);
    const auto t_up = std::chrono::steady_clock::now();
    // FNX_PF_OVERLAP: a half's sum goes round the ring on ring_st once its output is ready (and the routed experts' addend,
    // made here: the next chunk's experts reuse their buffers), while the pass's next chunk computes; `done` marks it
    // finished, and the chunk's next half waits for that alone. A layer runs every chunk's attention half, then every
    // chunk's FFN half, so there is a next chunk to compute meanwhile
    auto ring_async = [&](int c, CardBuf& b, Pf& p, float* x, const RingMoe* m, int j, cudaEvent_t done, int rows) {
        if (m) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, rows);
        ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
        ckc(cudaStreamWaitEvent(p.ring_st, p.ev_go[j], 0), "ring go");
        pf_ring(p, c, x, rows, nullptr, b.ring.err, p.ring_st);
        ckc(cudaEventRecord(done, p.ring_st), "ring done");
    };
    // with the overlap an attention chunk's merge (then wo and its sum) waits until the next chunk's hc read is issued,
    // its exchange crossing the links meanwhile; the layer's last chunk finishes after the layer's chunks
    auto finish_att = [&](int c, CardBuf& b, const CardW& w, Pf& p, int l) {
        const int j = p.att_pend, rows = p.att_pend_rows;
        if (j < 0) return;
        p.att_pend = -1;
        pf_attn_finish(p, c, rows, j & 1, b.st);
#if FNX_35B
        if (p.q35_mmq && rows < 64)
            q35_mmq_project(w.L[l].wo, p.att, w.nq * HD, nullptr, p.q35_mmq, p.boak[j], rows, b.st);
        else pf_q35(p, w.L[l].wo, p.att, rows, p.boak[j], b.st);
#else
        pf_dense(p, w.L[l].wo.s, N, w.nq * HD, p.att, rows, p.boak[j], N, b.st);
#endif
        if (l < NL - 1 || draft) ring_async(c, b, p, p.boak[j], nullptr, j, p.ev_ra[j], rows);   // the last layer's sum: unused
    };
    for (int l = 0; l < NL; ++l) {
        if (staging && l + 1 < NL - 1) stage_in(l + 1);   // the last layer runs no experts
        for (int j = 0; j < nk; ++j) {
            use(j);
            // ---- attention half: the last layer's FFN sum (pending in bo_f) first
            const bool pending = l > 0;
#if FNX_35B
            const auto arithmetic = q35_prompt_arithmetic(pos0[j], C, true);
            const int logical_rows = arithmetic.rows, row_offset = arithmetic.offset;
#else
            const int logical_rows = C;
#endif
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
#if FNX_35B
                auto mixer_collect = [&](const float* input, bool attention) {
                    const int columns = attention ? w.nq * HD : w.nv() * HS;
                    if (!p.q35_gather_halves) {
                        for (int g = 0; g < ng; ++g) {
                            const int r0 = g * MAXT, rows = std::min(MAXT, C - r0);
                            q35_mixer_collect(rows, logical_rows, row_offset + r0, b, w, L,
                                              input + size_t(r0) * columns, p.bo_a + size_t(r0) * N,
                                              (const unsigned*) (p.ctl + 3 + 2 * g));
                        }
                        return;
                    }
                    const DW& proj = attention ? L.wo : L.ssm_out;
                    q35_activation_halves(input, p.q35_gather_halves, attention ? nullptr : w.q35_rec_from,
                                          columns, w.q0 * HD, C, s);
                    pf_q35_gather(p, c, C, b.ring.err, s);
                    q35_pack_recurrent_halves(p.q35_gather_halves, p.q35_gather_pack, C, s);
                    q35_project_cpu_order(proj, p.q35_gather_pack, p.q35_gather_stripe, C, logical_rows, row_offset, s);
                    q35_expand_projection(p.q35_gather_stripe, p.bo_a, w.q35_rec_row0, proj.n_out, C, s);
                };
#endif
                if (pending && p.overlap) ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                bool apply = pending;
                if (l == PLE_LAYER) {
                    ckc(cudaMemcpyAsync(p.ple_emb, pf_ple_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, s), "ple");
                    hc_write(p.R, p.bo_f, p.inj_f, C, s);
                    apply = false;
#if FNX_35B
                    if (env_flag("FNX_Q35_PLE_CPU_ORDER")) {
                        q35_pack_cpu_order(p.ple_emb, p.q35_rec_q8k, N, C, s);
                        q35_project_cpu_order(w.ple_key, p.q35_rec_q8k, p.ple_key, C, logical_rows, row_offset, s);
                        q35_project_cpu_order(w.ple_value, p.q35_rec_q8k, p.ple_val, C, logical_rows, row_offset, s);
                    } else if (p.q35_mmq && C < 64) {
                        q35_mmq_project(w.ple_key, p.ple_emb, N, nullptr, p.q35_mmq, p.ple_key, C, s);
                        q35_mmq_project(w.ple_value, p.ple_emb, N, nullptr, p.q35_mmq, p.ple_val, C, s);
                    } else {
                        pf_q35(p, w.ple_key, p.ple_emb, C, p.ple_key, s);
                        pf_q35(p, w.ple_value, p.ple_emb, C, p.ple_val, s);
                    }
#else
                    pf_dense(p, w.ple_key.s, w.ple_key.n_out, w.ple_key.n_in, p.ple_emb, C, p.ple_key, w.ple_key.n_out, s);
                    pf_dense(p, w.ple_value.s, w.ple_value.n_out, w.ple_value.n_in, p.ple_emb, C, p.ple_val, w.ple_value.n_out, s);
#endif
                    // per group (the conv history runs row by row); ple_tmp holds a group's gated and normed rows
                    for (int g = 0; g < ng; ++g) {
                        const int r0 = g * MAXT, Tg = std::min(MAXT, C - r0);
                        ple_post(p.R + (size_t) r0 * D, p.ple_key + (size_t) r0 * D, p.ple_val + (size_t) r0 * N, w.ple_norm_key,
                                 w.ple_norm_query, w.ple_norm_conv, w.ple_conv, b.ple_hist, b.ple_hsnap, Tg, eps, s, p.ple_tmp);
                    }
                }
                pf_hc_read(p, p.R, apply ? p.bo_f : nullptr, p.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, p.mixed,
                            p.inj_a, C, s, logical_rows);
#if FNX_35B
                if (dump && c == 0) trace("attn_in", l, pos0[j], p.mixed, N);
#endif
                if (!is_attn(l)) {
                    const int nv = w.nv(), ch = w.conv_ch(), rs_qkvz = ch + nv * HS;
#if FNX_35B
                    // Pinned Volta uses int8 MMQ for dense batches below
                    // 64 rows, while long chunks use the FP16 path.
                    if (w.q35_qkvz_cpu_order) {
                        q35_pack_cpu_order(p.mixed, p.q35_rec_q8k, N, C, s);
                        q35_project_cpu_order(L.qkvz, p.q35_rec_q8k, p.qkvz, C, logical_rows, row_offset, s);
                    } else if (w.q35_qkvz_q8k)
                        q35_qkvz_q8k(L.qkvz, p.mixed, p.q35_rec_q8k, p.qkvz, C, s);
                    else if (p.q35_mmq && C < 64) q35_mmq_project(L.qkvz, p.mixed, N, nullptr, p.q35_mmq, p.qkvz, C, s);
                    else pf_q35_xh(p, L.qkvz, C, p.qkvz, rs_qkvz, s);
#else
                    pf_dense_xh(p, L.qkvz.s, rs_qkvz, N, C, p.qkvz, rs_qkvz, s);   // xh: the hc read's f16 of mixed
#endif
#if FNX_35B
                    if (env_flag("FNX_Q35_AB_BF16")) q35_ab_bf16(L.ab, p.mixed, p.ab, 2 * nv, C, s, logical_rows >= 2);
                    else
#endif
                    pf_sgemm(p, L.ab, 2 * nv, N, p.mixed, C, p.ab, 2 * nv);
#if FNX_35B
                    if (dump && l == 0) {
                        trace("gdn_qkvz" + std::to_string(c), l, pos0[j], p.qkvz, rs_qkvz, c);
                        trace("gdn_ab" + std::to_string(c), l, pos0[j], p.ab, 2 * nv, c);
                    }
#endif
                    gdn_prompt(p.qkvz, p.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], p.ctl, ng, w.nk, nv, w.vmap, C, eps,
                                p.gdn_xc, p.gdn_sq, p.y32, p.gdn_ch, s);
#if FNX_35B
                    if (dump && l == 0) trace("gdn_out" + std::to_string(c), l, pos0[j], p.y32, nv * HS, c);
                    if (w.q35_rec_from) {
                        mixer_collect(p.y32, false);
                    } else if (p.q35_rec_q8k) {
                        q35_recurrent_q8k(L.ssm_out, p.y32, nv * HS, p.q35_rec_q8k, p.bo_a, C, s);
                    } else if (p.q35_mmq && C < 64) {
                        q35_mmq_project(L.ssm_out, p.y32, nv * HS, w.ssm_pack32, p.q35_mmq, p.bo_a, C, s);
                    } else {
                        k_q35_packed_f16<<<grid_for((size_t) C * w.ssm_pack_cols), 256, 0, s>>>(
                                p.y32, nv * HS, w.ssm_pack32, w.ssm_pack_cols, C, p.xh);
                        ckc(cudaGetLastError(), "35b recurrent prefill activation packing");
                        pf_q35_xh(p, L.ssm_out, C, p.bo_a, N, s);
                    }
                    if (dump && l == 0) trace("gdn_local" + std::to_string(c), l, pos0[j], p.bo_a, N, c);
#else
                    pf_dense(p, L.ssm_out.s, N, nv * HS, p.y32, C, p.bo_a, N, s);
#endif
                } else {
#if FNX_35B
                    if (b.q35_angles) {
                        q35_attn_project_cpu_order(L, p.mixed, p.q35_rec_q8k, p.yidx, p.qg, p.k, p.v,
                                                   C, logical_rows, row_offset, s);
                        q35_attention_cpu_order(L, p.yidx, p.qg, p.k, p.v, b.qsa_ring[l], b.qsa_pooled[l],
                                                b.kc[l], b.vc[l], b.pg, p.ctl, eps, rope_of(b.mrope), b.q35_angles,
                                                w.q0, w.nq, C, logical_rows, row_offset, max_ctx_,
                                                p.q35_attn_scores, p.q35_attn_mask, nullptr, p.q35_attn_tiles, p.att, s);
                        mixer_collect(p.att, true);
                        return;
                    }
#endif
                    finish_att(c, b, w, p, l);   // the previous chunk's, before qg is this chunk's
                    // mixed to f16 again (finish_att's wo used xh), then k and v from that
#if FNX_35B
                    if (p.q35_mmq && C < 64) {
                        q35_mmq_project(L.wq, p.mixed, N, nullptr, p.q35_mmq, p.qg, C, s);
                        q35_mmq_project(L.wk, p.mixed, N, nullptr, p.q35_mmq, p.k, C, s);
                        q35_mmq_project(L.wv, p.mixed, N, nullptr, p.q35_mmq, p.v, C, s);
                    } else {
                        pf_q35(p, L.wq, p.mixed, C, p.qg, s);
                        pf_q35_xh(p, L.wk, C, p.k, NKVH * HD, s);
                        pf_q35_xh(p, L.wv, C, p.v, NKVH * HD, s);
                    }
#else
                    pf_dense(p, L.wq.s, NQH * 2 * HD, N, p.mixed, C, p.qg, NQH * 2 * HD, s);
                    pf_dense_xh(p, L.wk.s, NKVH * HD, N, C, p.k, NKVH * HD, s);
                    pf_dense_xh(p, L.wv.s, NKVH * HD, N, C, p.v, NKVH * HD, s);
#endif
                    attn_prep(p.qg, p.k, L.q_norm, L.k_norm, NQH, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
                    kv_append(p.k, p.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, C, p.ctl, s);
                    // the indexer: bf16 -> f16 on Volta FP16 Tensor Cores (mixed already in p.xh? reload cleanly)
                    k_f32_f16<<<grid_for((size_t) C * N), 256, 0, s>>>(p.mixed, (size_t) C * N, p.xh);
                    k_bf16_f16<<<grid_for(((size_t) 512 * N) >> 3), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.wh);
                    k_bf16_f16<<<grid_for(((size_t) 128 * N) >> 3), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.wh + (size_t) 512 * N);
                    pf_gemm(p, p.wh, qsa_rows(), N, p.xh, C, p.yidx, qsa_rows(), s);
                    qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.qsa_ring[l], b.qsa_pooled[l], b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope), s);
                    // groups of rows (each with the position and tag of its first MAXT group) for QSA's block selection:
                    // qsa_pf_rows (FNX_PF_QSA_ROWS), or attn_rows() when the decode attention takes the groups too
                    const int AR = p.attn_dec ? attn_rows() : p.qsa_pf_rows;
                    for (int g = 0; g * AR < C; ++g) {
                        const int r0 = g * AR, Tg = std::min(AR, C - r0);
                        const int* gctl = p.ctl + 2 + 2 * (r0 / MAXT);
                        qsa_select(p.qidx + (size_t) r0 * 512, b.qsa_pooled[l], b.pg, p.scores, p.cells + (size_t) r0 * qsa_maxsel(),
                                    p.ncells + r0, max_ctx_ / 4, gctl, Tg, b.att_ring.card, s);
#if FNX_35B
                        if (dump && l == 3) {
                            for (int pos : trace_pos) {
                                const int r = pos - pos0[j], pools = (pos + 1) / 4;
                                if (r < r0 || r >= r0 + Tg || pools <= QSA_TOP_K / 4) continue;
                                const auto suffix = "@" + std::to_string(pos);
                                ckc(cudaStreamSynchronize(s), "trace QSA selection");
                                int count;
                                ckc(cudaMemcpy(&count, p.ncells + r, sizeof(count), cudaMemcpyDeviceToHost), "trace QSA count");
                                if (count < 0 || count > qsa_maxsel()) throw std::runtime_error("trace QSA: invalid count");
                                std::vector<int> local(count);
                                if (count)
                                    ckc(cudaMemcpy(local.data(), p.cells + (size_t) r * qsa_maxsel(), count * sizeof(int),
                                                   cudaMemcpyDeviceToHost), "trace QSA cells");
                                std::vector<float> cells(count + 1, (float) count);
                                std::copy(local.begin(), local.end(), cells.begin() + 1);
                                dump("qsa_cells" + std::to_string(c) + suffix, l, 1, count + 1, cells);
                                if (c == 0) dump_dev("qsa_scores" + suffix, l, p.scores + (size_t) (r - r0) * (max_ctx_ / 4), 1, pools);
                            }
                        }
#endif
                        if (!p.attn_dec) continue;
                        attn(p.qg + (size_t) r0 * NQH * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD, b.att_ring,
                             (const unsigned*) (gctl + 1), 128 + l, gctl, Tg, b.att_part, s, p.cells + (size_t) r0 * qsa_maxsel(),
                             p.ncells + r0);
                    }
                    if (!p.attn_dec && p.overlap) {
                        pf_attn_start(p, b, b.kc[l], b.vc[l], c, C, j & 1, s);   // merged by finish_att
                        p.att_pend = j, p.att_pend_rows = C;
                    } else {
                        if (!p.attn_dec) pf_attention(p, b, b.kc[l], b.vc[l], c, C, s);
#if FNX_35B
                        if (p.q35_mmq && C < 64)
                            q35_mmq_project(L.wo, p.att, w.nq * HD, nullptr, p.q35_mmq, p.bo_a, C, s);
                        else pf_q35(p, L.wo, p.att, C, p.bo_a, s);
#else
                        pf_dense(p, L.wo.s, N, w.nq * HD, p.att, C, p.bo_a, N, s);
#endif
                    }
                }
            });
            if (l == NL - 1 && !draft) continue;   // the last layer's FFN half changes no state
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                if (p.ring_sm) ring_sum(p.ring, p.bo_a, C, (const unsigned*) (p.ctl + 1), 2 * l, b.st);
                else if (p.overlap) {
                    bool local_attention = p.attn_dec;
#if FNX_35B
                    local_attention = local_attention || b.q35_angles;
#endif
                    if (!is_attn(l) || local_attention) ring_async(c, b, p, p.bo_a, nullptr, j, p.ev_ra[j], C);   // else finish_att's
                } else pf_ring(p, c, p.bo_a, C, nullptr, b.ring.err, b.st);
            });
        }
        if (is_attn(l)) each([&](int c, CardBuf& b, const CardW& w, Pf& p) { finish_att(c, b, w, p, l); });   // the last chunk
        if (l == NL - 1 && !draft) continue;
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_ra[j], 0), "attention sum");
            });
            if (!FNX_35B && l == NL - 1) {
                // the draft layer's source: R with the last attention write folded in, as a window's FFN-half read leaves it
                each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    pf_hc_read(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f, C, b.st);
                });
                continue;
            }
            // ---- FFN half
#if FNX_35B
            const auto arithmetic = q35_prompt_arithmetic(pos0[j], C, true);
            const int logical_rows = arithmetic.rows;
#else
            const int logical_rows = C;
#endif
            each([&]([[maybe_unused]] int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                DW gu_e = L.gu_e, down_e = L.down_e;
#if FNX_35B
                if (dump && l == 0 && c == 0) trace("gdn_sum", l, pos0[j], p.bo_a, N);
#endif
                if (staging) {
                    gu_e.ep = p.ep_gu + (size_t) l * NEXP, down_e.ep = p.ep_dn + (size_t) l * NEXP;
                    if (j == 0) ckc(cudaStreamWaitEvent(s, p.ev_ready[l & 1], 0), "stage in");
                }
                pf_hc_read(p, p.R, p.bo_a, p.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, p.mixed, p.inj_f,
                            C, s, logical_rows);
#if FNX_35B
                if (dump && c == 0) trace("ffn_in", l, pos0[j], p.mixed, N);
                if (b.q35_ffn_q8k) {
                    if (staging) throw std::runtime_error("35b: CPU-order FFN requires directly resident experts");
                    q35_route_cpu_order(L.router, p.mixed, p.logits, p.topi, p.topw, C, logical_rows > 1, s);
                    if (dump && c == 0) trace("router", l, pos0[j], p.logits, NEXP + 1);
                    int* plan = q35_prompt_counts(b, arithmetic.batch, l);
                    const int* counts = plan;
                    if (!plan || q35_planning_) {
                        ckc(cudaMemsetAsync(p.cnt, 0, NEXP * sizeof(int), s), "expert counts");
                        k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                        ckc(cudaGetLastError(), "CPU-order expert counts");
                        counts = p.cnt;
                        if (q35_planning_)
                            ckc(cudaMemcpyAsync(plan, p.cnt, NEXP * sizeof(int), cudaMemcpyDeviceToDevice, s),
                                "save expert counts for the logical batch");
                    }
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    if (p.q35_gather_halves) {
                        q35_ffn_gate_cpu_order(L, p.mixed, p.topi, counts, C, logical_rows, arithmetic.offset,
                                               w.ff0, w.ff1, p.q35_gather_pack, p.q35_gather_halves, p.q35_gather_shared, s);
                        pf_q35_gather(p, c, C, b.ring.err, s);
                        q35_ffn_down_cpu_order(L, p.q35_gather_halves, p.q35_gather_shared, p.topi, p.topw, counts, p.logits,
                                               C, logical_rows, arithmetic.offset, w.q35_rec_row0, p.q35_gather_pack, p.bo_f, s);
                        return;
                    }
                    for (int g = 0; g < ng; ++g) {
                        const int r0 = g * MAXT, rows = std::min(MAXT, C - r0);
                        q35_ffn_collect(rows, logical_rows, arithmetic.offset + r0, b, w, L,
                                        p.mixed + size_t(r0) * N, p.topi + r0 * TOPK,
                                        p.topw + r0 * TOPK, counts, p.logits + r0 * (NEXP + 1), p.bo_f + size_t(r0) * N,
                                        (const unsigned*) (p.ctl + 3 + 2 * g));
                    }
                    return;
                }
#endif
                if (p.moe_q8) quantize_q8_1(p.mixed, p.xq, N, C, s);   // else xh holds the hc read's f16 of mixed
#if FNX_35B
                if (!p.q35_hc_blas) {
                    if (L.router_f16) {
                        pf_gemm(p, reinterpret_cast<const __half*>(L.router_f16), NEXP + 1, N, p.xh, C, p.logits, NEXP + 1, s);
                    } else {
                        k_f32_f16<<<grid_for((size_t) (NEXP + 1) * N), 256, 0, s>>>(L.router, (size_t) (NEXP + 1) * N, p.wh);
                        pf_gemm(p, p.wh, NEXP + 1, N, p.xh, C, p.logits, NEXP + 1, s);
                    }
                } else {
                    pf_sgemm(p, L.router, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
                }
#else
                pf_sgemm(p, L.router, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
#endif
                k_pf_top10<<<(C + 7) / 8, 256, 0, s>>>(p.logits, C, p.topi, p.topw);
#if FNX_35B
                if (dump && c == 0) trace("router", l, pos0[j], p.logits, NEXP + 1);
                if (p.q35_mmq) {
                    if (staging) throw std::runtime_error("35b: prompt MMQ requires directly resident experts");
                    q35_mmq_ffn(gu_e, down_e, L.gu_e_stride, L.down_e_stride, p.topi, p.mixed,
                                p.q35_mmq, p.gu, p.part, w.ff_pack_at, C, s);
                    if (C < 64) {
                        q35_mmq_ffn(L.sh_gu, L.sh_down, 0, 0, nullptr, p.mixed, p.q35_mmq, p.shg,
                                    p.part + (size_t) P * N, w.ff_pack_at, C, s);
                    } else {
                        pf_q35_xh(p, L.sh_gu, C, p.shg, 2 * ffs, s);
                        q35_ff_half(p.shg, reinterpret_cast<uint16_t*>(p.xh), ffs, w.ff_pack_cols, w.ff_pack_at, C, s);
                        pf_q35_xh(p, L.sh_down, C, p.part + (size_t) P * N, N, s);
                    }
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    return;
                }
#endif
                ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                if (p.moe_q8) {
                    moe_gate_up_big(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, p.xq, p.gu, s);
#if FNX_35B
                    q35_ff_q8_1(p.gu, p.ff_xq, ffs, w.ff_pack_cols, w.ff_pack_at, P, s);
                    q35_down_q8_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.ff_xq, p.part, s);
#else
                    moe_down_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
#endif
                } else {
                    moe_gate_up_mma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, reinterpret_cast<const uint16_t*>(p.xh), p.gu, s);
#if FNX_35B
                    q35_ff_half(p.gu, p.h16, ffs, w.ff_pack_cols, w.ff_pack_at, P, s);
                    const int dn_k0 = (w.ff_pack_at / 64) * 64;
                    const int dn_k1 = ((w.ff_pack_at + ffs + 63) / 64) * 64;
                    moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.h16, p.part, s, dn_k0, dn_k1);
#else
                    swiglu_h16(p.gu, ffs, P, p.h16, s);
                    moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.h16, p.part, s);
#endif
                }
                if (staging && j == nk - 1) ckc(cudaEventRecord(p.ev_done[l & 1], s), "stage done");
                // the shared expert: rows P + t of part
#if FNX_35B
                pf_q35_xh(p, L.sh_gu, C, p.shg, 2 * ffs, s);
                q35_ff_half(p.shg, reinterpret_cast<uint16_t*>(p.xh), ffs, w.ff_pack_cols, w.ff_pack_at, C, s);
                pf_q35_xh(p, L.sh_down, C, p.part + (size_t) P * N, N, s);
#else
                pf_dense_xh(p, L.sh_gu.s, 2 * ffs, N, C, p.shg, 2 * ffs, s);   // xh: still the f16 of mixed
                k_pf_swiglu<<<grid_for((size_t) C * ffs), 256, 0, s>>>(p.shg, ffs, C, p.shh);
                k_q8s_f16<<<grid_for((size_t) N * ffs), 256, 0, s>>>(L.sh_down.s.q, L.sh_down.s.d, (size_t) N * ffs, p.wh);
                pf_gemm(p, p.wh, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
#endif
                ckc(cudaGetLastError(), "ffn");
            });
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                RingMoe m;
                m.part = p.part;
                m.topw = p.topw;
                m.logits = p.logits;
#if FNX_35B
                if (b.q35_ffn_q8k) {
                    if (p.overlap) ring_async(c, b, p, p.bo_f, nullptr, j, p.ev_rf[j], C);
                    else pf_ring(p, c, p.bo_f, C, nullptr, b.ring.err, b.st);
                    return;
                }
#endif
                if (p.ring_sm) ring_sum(p.ring, p.bo_f, C, (const unsigned*) (p.ctl + 1), 2 * l + 1, b.st, m);
                else if (p.overlap) ring_async(c, b, p, p.bo_f, &m, j, p.ev_rf[j], C);
                else pf_ring(p, c, p.bo_f, C, &m, b.ring.err, b.st);
            });
        }
    }
#if FNX_35B
    if (last_logits) {
        use(nk - 1);
        each([&](int, CardBuf& b, const CardW& w, Pf& p) {
            const size_t r = C - 1;
            ckc(cudaMemcpyAsync(b.ctl, p.ctl, 2 * sizeof(int), cudaMemcpyDeviceToDevice, b.st), "prefill head control");
            ckc(cudaMemcpyAsync(b.R, p.R + r * D, D * sizeof(float), cudaMemcpyDeviceToDevice, b.st), "prefill head residual");
            ckc(cudaMemcpyAsync(b.bo_a, p.bo_a + r * N, N * sizeof(float), cudaMemcpyDeviceToDevice, b.st), "prefill head mixer");
            ckc(cudaMemcpyAsync(b.inj_a, p.inj_a + r * HC, HC * sizeof(float), cudaMemcpyDeviceToDevice, b.st), "prefill head inject");
            const auto* tag = reinterpret_cast<const unsigned*>(b.ctl + 1);
            ring_sum(b.ring, b.bo_a, 1, tag, 2 * NL - 2, b.st);
            // The reference selects its output row before the last FFN.
            ffn_half(1, 2 * NL - 1, b, w, w.L.back(), b.R, b.ctl);
            hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, 1, b.st, b.xq);
            q35_head_project(1, b, w);
        });
    }
#endif
    // Batched MTP prompt catch-up for both Flash-Next and unconstrained 35B;
    // keep draft8 only when CPU-order exact arithmetic or FNX_PF_DRAFT8=1 is active.
    const bool draft8 = (FNX_35B && cb_[0]->q35_angles) || env_flag("FNX_PF_DRAFT8");
    if (draft && !draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
#if FNX_35B
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j], 0), "draft final FFN sum");
                hc_write(p.R, p.bo_f, p.inj_f, C, b.st);
            });
#endif
            embed_token(chunks[(size_t) j].after, pos0[(size_t) j] + C, pf_after_[set]);
            prefill_draft(C, set);
        }
    const auto t_enq = std::chrono::steady_clock::now();
    // the next pass's rows (FNX_NGRAM=disk reads them, and a read can fail): its error waits until this pass has drained,
    // so no caller that survives it (the lab's worker) goes on beside a pass still running
    std::exception_ptr between_err;
    try {
        next_rows.get();
    } catch (...) {
        between_err = std::current_exception();
    }
    unsigned err = 0;
    // bounded: a copy-engine ring step waits on its flag without a timeout of its own
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    each([&](int, CardBuf& b, const CardW&, Pf&) {
        for (;;) {
            const cudaError_t q = cudaStreamQuery(b.st);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ckc(q, "prefill sync");
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("prefill: a pass did not finish in 120 s (a ring step's flag never came?)");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        unsigned e = 0;
        ckc(cudaMemcpy(&e, b.ring.err, 4, cudaMemcpyDeviceToHost), "err");
        err |= e;
    });
    if (between_err && err) {
        try {
            std::rethrow_exception(between_err);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + "; and in the same pass, prefill: ring error " + std::to_string(err));
        }
    }
    if (between_err) std::rethrow_exception(between_err);
    if (err) throw std::runtime_error("prefill: ring error " + std::to_string(err));
    const auto t_main = std::chrono::steady_clock::now();
    if (draft && draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
            const std::vector<int>& tokens = chunks[(size_t) j].tokens;
#if FNX_35B
            // The native sidecar reads the residual after the trunk's final
            // FFN, not the input to that FFN. Its producer may use the copy ring.
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j], 0), "draft final FFN sum");
                hc_write(p.R, p.bo_f, p.inj_f, C, b.st);
            });
#endif
            for (int r0 = 0; r0 < C; r0 += MAXT) {
                const int T = std::min(MAXT, C - r0);
                std::vector<const float*> src;
                for (Pf* p : pf_) src.push_back(p->R + (size_t) r0 * D);
                std::vector<int> next(tokens.begin() + r0 + 1, tokens.begin() + r0 + T);
                next.push_back(r0 + T < C ? tokens[(size_t) (r0 + T)] : chunks[(size_t) j].after);
                draft_rows(src, T, next, pos0[(size_t) j] + r0);
            }
        }
    use(0);
    for (const PfChunk& c : chunks) history_.insert(history_.end(), c.tokens.begin(), c.tokens.end());
    pos_ += rows;
    static const bool timing = env_flag("FNX_PF_TIMING");
    if (timing) {
        std::fprintf(stderr, "prefill pass at %d: %d chunks, %d rows in %.1f ms (embed + upload %.1f ms, enqueued in %.1f ms, draft layer %.1f ms)",
                     pos_ - rows, nk, rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_up - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_enq - t_pass).count(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_main).count());
        if (staging)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "; card %d experts %zu MiB copied in, %zu MiB read in place", c, pf_[c]->staged >> 20, pf_[c]->in_place >> 20);
        std::fprintf(stderr, "\n");
    }
}

}  // namespace fnx
