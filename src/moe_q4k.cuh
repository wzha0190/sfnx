// Expert gate|up for Q4_K weights (included by kernels.cu after moe.cuh). A lane takes whole 64-value groups of a row
// (32 bytes of nibbles: low = sub-block 2g, high = 2g+1, plus the block's 16-byte header), three 16-byte loads per
// group; ggml's dot reads the same data in 2- and 4-byte pieces. Same arithmetic as vec_dot_q4_K_q8_1: per sub-block
// d8 * (sc * dot(q, a)) and d8 * (m * sum(a)) on the quantized activations, then d * . - dmin * .
namespace {

constexpr int Q4K_THREADS = 256, Q4K_LPR = 8, Q4K_ROWS = Q4K_THREADS / Q4K_LPR;

// byte k (0..11) of the 12 scale bytes held in the header words y, z, w
__device__ __forceinline__ unsigned q4k_sbyte(const uint4& h, int k) {
    const unsigned word = k < 4 ? h.y : k < 8 ? h.z : h.w;
    return (word >> (8 * (k & 3))) & 0xFFu;
}
// 6-bit scale and min of sub-block j (get_scale_min_k4)
__device__ __forceinline__ void q4k_scale_min(const uint4& h, int j, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (q4k_sbyte(h, j) & 63);
        m = (float) (q4k_sbyte(h, j + 4) & 63);
    } else {
        sc = (float) ((q4k_sbyte(h, j + 4) & 0xF) | ((q4k_sbyte(h, j - 4) >> 6) << 4));
        m = (float) ((q4k_sbyte(h, j + 4) >> 4) | ((q4k_sbyte(h, j) >> 6) << 4));
    }
}

// rows of N columns: N / 64 groups, Q4K_GPL per lane
constexpr int Q4K_GPL = N / 64 / Q4K_LPR;
static_assert(N % (64 * Q4K_LPR) == 0, "groups per lane");

// 2026-11-18: use vector members directly. Treating local int4 arrays as
// scalar pointers forced stack loads/stores in nvcc's sm_70 gate/up code.
__device__ __forceinline__ int q4k_dot4(unsigned w0, unsigned w1, unsigned w2, unsigned w3, int4 x, int acc) {
    acc = __dp4a((int) w0, x.x, acc);
    acc = __dp4a((int) w1, x.y, acc);
    acc = __dp4a((int) w2, x.z, acc);
    return __dp4a((int) w3, x.w, acc);
}

// the lane's groups [I0, I1): their weights loaded together, then each token's dots in group order
template <int I0, int I1, bool CACHE_SUMS, bool TWIN, bool PRODUCER_SUMS>
__device__ __forceinline__ void q4k_groups(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                           float* tmp, const int16_t* sums, const int8_t* tq, const float* td) {
    constexpr int G = I1 - I0;
    uint4 hdr[G], q0[G], q1[G];
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int g = lane8 + (I0 + ii) * Q4K_LPR, b = g >> 2, jg = g & 3;
        const char* blk = wrow + (size_t) b * 144;
        hdr[ii] = __ldg(reinterpret_cast<const uint4*>(blk));
        q0[ii] = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
        q1[ii] = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));
    }
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int i = I0 + ii;
        const int g = lane8 + i * Q4K_LPR, b = g >> 2, jg = g & 3;
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr[ii].x & 0xffff)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr[ii].x >> 16)));
        float sc0, m0, sc1, m1;
        q4k_scale_min(hdr[ii], 2 * jg, sc0, m0);
        q4k_scale_min(hdr[ii], 2 * jg + 1, sc1, m1);
        const unsigned qw[8] = {q0[ii].x, q0[ii].y, q0[ii].z, q0[ii].w, q1[ii].x, q1[ii].y, q1[ii].z, q1[ii].w};
        // rolled over the job's tokens: unrolled, the body repeats per token and the kernel no longer fits the
        // instruction cache it is fetched into cold at every launch
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const size_t yoff = (size_t) ys[j] * y_stride + b * 8 + jg * 2;
            const block_q8_1* yb = y + yoff;
            int dl = 0, dh = 0, sl = 0, sh = 0;
            if constexpr (TWIN) {
                static_assert(CACHE_SUMS, "twin path uses the cached exact sums");
                const int4* av = reinterpret_cast<const int4*>(tq + yoff * 32);
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    const uint4 w = v ? q1[ii] : q0[ii];
                    constexpr unsigned mask = 0x0f0f0f0fu;
                    dl = q4k_dot4(w.x & mask, w.y & mask, w.z & mask, w.w & mask, av[v], dl);
                    dh = q4k_dot4((w.x >> 4) & mask, (w.y >> 4) & mask, (w.z >> 4) & mask, (w.w >> 4) & mask,
                                  av[2 + v], dh);
                }
            } else {
                const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
                const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const unsigned q = qw[w];
                    const int al = a0[w], ah = a1[w];
                    dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
                    dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
                    if constexpr (!CACHE_SUMS) {
                        sl = __dp4a(0x01010101, al, sl);
                        sh = __dp4a(0x01010101, ah, sh);
                    }
                }
            }
            if constexpr (CACHE_SUMS) {
                const size_t off = PRODUCER_SUMS ? yoff : j * (N / 32) + b * 8 + jg * 2;
                sl = sums[off];
                sh = sums[off + 1];
            }
            const float d8l = TWIN ? td[yoff] : __low2float(yb[0].ds);
            const float d8h = TWIN ? td[yoff + 1] : __low2float(yb[1].ds);
            tmp[j] += d * (d8l * (sc0 * (float) dl) + d8h * (sc1 * (float) dh)) - dmin * (d8l * (m0 * (float) sl) + d8h * (m1 * (float) sh));
        }
    }
}

// the lane's groups in two passes, the second's loads after the first's dots (a compiler barrier between): all five
// held at once took the registers of 3 blocks an SM. Each token's sum takes the groups in the same order
template <int TT, bool CACHE_SUMS = false, bool TWIN = false, bool PRODUCER_SUMS = false, bool SHORT_GROUPS = false>
__device__ __forceinline__ void q4k_row(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                        float* tmp, const int16_t* sums = nullptr, const int8_t* tq = nullptr,
                                        const float* td = nullptr) {
    // 2026-11-19: shorten the live ranges of the loaded weights on SM70.
    // This changes neither the group order nor the floating-point expression.
    if constexpr (SHORT_GROUPS && Q4K_GPL == 5) {
        q4k_groups<0, 2, CACHE_SUMS, TWIN, PRODUCER_SUMS>(wrow, lane8, n, y, ys, y_stride, tmp, sums, tq, td);
        asm volatile("" ::: "memory");
        q4k_groups<2, 4, CACHE_SUMS, TWIN, PRODUCER_SUMS>(wrow, lane8, n, y, ys, y_stride, tmp, sums, tq, td);
        asm volatile("" ::: "memory");
        q4k_groups<4, 5, CACHE_SUMS, TWIN, PRODUCER_SUMS>(wrow, lane8, n, y, ys, y_stride, tmp, sums, tq, td);
    } else {
        constexpr int SPLIT = (Q4K_GPL + 1) / 2;
        q4k_groups<0, SPLIT, CACHE_SUMS, TWIN, PRODUCER_SUMS>(wrow, lane8, n, y, ys, y_stride, tmp, sums, tq, td);
        asm volatile("" ::: "memory");
        q4k_groups<SPLIT, Q4K_GPL, CACHE_SUMS, TWIN, PRODUCER_SUMS>(wrow, lane8, n, y, ys, y_stride, tmp, sums, tq, td);
    }
}

// sd.rows: the launch's first sd_rows rows of blocks make the shared expert's swiglu and down, a q8s block or two each
// (one row of 14 blocks doing ~23 each took the launch 34 -> 61 us); first, so they start first (TT: the window's rows)
template <int TT, bool TWIN = false, bool PRODUCER_SUMS = false, bool SHORT_GROUPS = false>
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_q4k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                          const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd,
                                                          int sd_rows, const int8_t* __restrict__ tq, const float* __restrict__ td,
                                                          const int16_t* __restrict__ producer_sums) {
    static_assert(Q4K_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the gate|up launch");
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    // 2026-11-18 experiment: the min correction uses the same activation
    // sum for every weight row. Reuse the exact signed integer sum, not the
    // rounded half stored in q8_1's ds. [-4096, 4064] fits in int16_t.
    constexpr int YB = N / 32;
    __shared__ int16_t sums[TT * YB];
    if constexpr (!PRODUCER_SUMS) {
        for (int k = threadIdx.x; k < jb.n * YB; k += blockDim.x) {
            const auto& act = y[(size_t) jb.y[k / YB] * YB + k % YB];
            const int* a = reinterpret_cast<const int*>(act.qs);
            int sum = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) sum = __dp4a(0x01010101, a[u], sum);
            sums[k] = static_cast<int16_t>(sum);
        }
        __syncthreads();
    }
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
    float tmp[TT] = {};
    if (live)
        q4k_row<TT, true, TWIN, PRODUCER_SUMS, SHORT_GROUPS>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, YB, tmp,
                                             PRODUCER_SUMS ? producer_sums : sums, tq, td);
    job_store<Q4K_LPR, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// k_moe_gu_q4k for BigJobs: the job's pairs MAXT at a time through the row (re-reads of the row hit the caches)
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_q4k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        if (live) q4k_row<MAXT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, nb, y, jb.y + b0, N / 32, tmp);
        job_store<Q4K_LPR>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

void gu_q4k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                   cudaStream_t s, const ShexpDown& sd = ShexpDown{}, const int16_t* producer_sums = nullptr) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
    const int gx = (w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
    int8_t* tq = nullptr;
    float* td = nullptr;
#if FNX_ARCH == 70 && !FNX_27B && FNX_NCARD == 3
    static const bool twin = env_flag("FNX_RM400_Q4K_TWIN");
    if (twin && T <= 8) twin_of(y, N, tq, td);
#endif
    auto launch = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        if constexpr (FNX_ARCH == 70 && !FNX_27B && FNX_NCARD == 3) {
            if (producer_sums) {
                k_moe_gu_q4k<TT, false, true><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, nullptr, nullptr, producer_sums);
                return;
            }
        }
        if constexpr (FNX_ARCH == 70 && !FNX_27B && FNX_NCARD == 3 && TT <= 8) {
            if (tq) {
                k_moe_gu_q4k<TT, true><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, tq, td, nullptr);
                return;
            }
            if constexpr (TT >= 3) {
                static const bool short_groups = env_flag("FNX_RM400_Q4K_SHORT_GROUPS");
                if (short_groups) {
                    k_moe_gu_q4k<TT, false, false, true><<<grid, Q4K_THREADS, 0, s>>>(
                        w, jobs, njobs, y, out, sd, sd_rows, nullptr, nullptr, nullptr);
                    return;
                }
            }
        }
        k_moe_gu_q4k<TT><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, nullptr, nullptr, nullptr);
    };
#define FNX_Q4K_GUI(t) case t: launch(std::integral_constant<int, t>{}); break
    switch (T) {
        FNX_Q4K_GUI(1);  FNX_Q4K_GUI(2);  FNX_Q4K_GUI(3);  FNX_Q4K_GUI(4);
        FNX_Q4K_GUI(5);  FNX_Q4K_GUI(6);  FNX_Q4K_GUI(7);  FNX_Q4K_GUI(8);
        FNX_Q4K_GUI(9);  FNX_Q4K_GUI(10); FNX_Q4K_GUI(11); FNX_Q4K_GUI(12);
        FNX_Q4K_GUI(13); FNX_Q4K_GUI(14); FNX_Q4K_GUI(15); FNX_Q4K_GUI(16);
        default: throw std::runtime_error("moe gate|up q4_K: T out of range");
    }
#undef FNX_Q4K_GUI
}

}  // namespace
