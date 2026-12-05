// Standalone CUDA exactness probe for the CPU-order kernels (no model load, no engine). Compares,
// bit for bit, device results with the pinned ggml CPU values in a fixture from
// ref/q35_exact_fixture.py, and the device glibc expf/log1pf ports with the host libm over all
// 2^32 inputs. Build: nvcc -O3 -arch=sm_70 -fmad=false -std=c++17. Exit 0 only if all match.
#include "../src/q35_glibc_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace g = fnx::q35::glibc;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

struct Q8K { float d; int8_t qs[256]; int16_t bsums[16]; };
static_assert(sizeof(Q8K) == 292);

// ---------------------------------------------------------------- transcendental ports
__global__ void k_math(uint32_t base, uint32_t n, float* e, float* l) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = __uint_as_float(base + i);
    e[i] = g::expf<true>(x);
    l[i] = g::log1pf(x);
}

// ---------------------------------------------------------------- Q8_K quantization (quantize_row_q8_K)
__global__ void k_q8k(const float* x, Q8K* y, int blocks) {
    const int b = blockIdx.x;  // one thread per block keeps the CPU scan order for the extremum
    if (threadIdx.x) return;
    const float* v = x + (size_t) b * 256;
    float amax = 0.f, max = 0.f;
    for (int j = 0; j < 256; ++j) {
        const float a = fabsf(v[j]);
        if (a > amax) { amax = a; max = v[j]; }
    }
    Q8K& o = y[b];
    if (amax == 0.f) { memset(&o, 0, sizeof o); return; }
    const float iscale = __fdiv_rn(-127.f, max);
    for (int j = 0; j < 256; ++j) {
        const int q = __float2int_rn(__fmul_rn(iscale, v[j]));
        o.qs[j] = (int8_t) min(127, q);
    }
    for (int j = 0; j < 16; ++j) {
        int s = 0;
        for (int i = 0; i < 16; ++i) s += o.qs[16 * j + i];
        o.bsums[j] = (int16_t) s;
    }
    o.d = __fdiv_rn(1.f, iscale);
}

__device__ float hf(const uint8_t* p) { return __half2float(__ushort_as_half((uint16_t) (p[0] | p[1] << 8))); }

__device__ void k4_scales(const uint8_t* s, int sc[8], int mn[8]) {
    for (int gi = 0; gi < 8; ++gi) {
        sc[gi] = gi < 4 ? s[gi] & 63 : (s[gi + 4] & 15) | ((s[gi - 4] >> 6) << 4);
        mn[gi] = gi < 4 ? s[gi + 4] & 63 : (s[gi + 4] >> 4) | ((s[gi] >> 6) << 4);
    }
}

// ---------------------------------------------------------------- Q4_K, repacked CPU orders
// GEMV: one FMA per 256-value block; GEMM: one per 64-value sub-block pair. Scale and min terms
// accumulate separately and subtract at the end.
template <bool GEMM>
__global__ void k_q4k(const uint8_t* w, const Q8K* y, float* out, int cols, int blocks) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= cols) return;
    float acc = 0.f, accm = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = w + ((size_t) o * blocks + b) * 144;
        const Q8K& a = y[(size_t) r * blocks + b];
        int sc[8], mn[8];
        k4_scales(p + 4, sc, mn);
        const float d = __fmul_rn(hf(p), a.d), dm = __fmul_rn(hf(p + 2), a.d);
        int prod[4] = {}, offs[4] = {};
        for (int gi = 0; gi < 8; ++gi) {
            int s = 0;
            for (int i = 0; i < 32; ++i) s += ((p[16 + gi / 2 * 32 + i] >> (4 * (gi % 2))) & 15) * a.qs[32 * gi + i];
            prod[gi / 2] += sc[gi] * s;
            offs[gi / 2] += mn[gi] * (a.bsums[2 * gi] + a.bsums[2 * gi + 1]);
        }
        if (GEMM) {
            for (int j = 0; j < 4; ++j) {
                acc = __fmaf_rn((float) prod[j], d, acc);
                accm = __fmaf_rn((float) offs[j], dm, accm);
            }
        } else {
            acc = __fmaf_rn((float) (prod[0] + prod[1] + prod[2] + prod[3]), d, acc);
            accm = __fmaf_rn((float) (offs[0] + offs[1] + offs[2] + offs[3]), dm, accm);
        }
    }
    out[(size_t) r * cols + o] = __fsub_rn(acc, accm);
}

__device__ float hsum8(const float* a) {
    float x[4];
    for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(a[i + 4], a[i]);
    return __fadd_rn(__fadd_rn(x[0], x[2]), __fadd_rn(x[1], x[3]));
}

// ---------------------------------------------------------------- Q6_K, AVX2 vec_dot (eight int lanes)
__global__ void k_q6k(const uint8_t* w, const Q8K* y, float* out, int cols, int blocks) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= cols) return;
    float acc[8] = {};
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = w + ((size_t) o * blocks + b) * 210;
        const uint8_t *ql = p, *qh = p + 128;
        const int8_t* sc = (const int8_t*) (p + 192);
        const Q8K& a = y[(size_t) r * blocks + b];
        const float d = __fmul_rn(a.d, hf(p + 208));
        int lane[8];
        for (int l = 0; l < 8; ++l) lane[l] = -32 * (a.bsums[2 * l] * sc[2 * l] + a.bsums[2 * l + 1] * sc[2 * l + 1]);
        for (int j = 0; j < 2; ++j) {
            const uint8_t *l1 = ql + 64 * j, *l2 = ql + 64 * j + 32, *h = qh + 32 * j;
            const int8_t* q8 = a.qs + 128 * j;
            const int is = 8 * j;
            for (int t = 0; t < 32; ++t) {
                const int v0 = (l1[t] & 15) | ((h[t] & 3) << 4), v1 = (l2[t] & 15) | (((h[t] >> 2) & 3) << 4);
                const int v2 = (l1[t] >> 4) | (((h[t] >> 4) & 3) << 4), v3 = (l2[t] >> 4) | (((h[t] >> 6) & 3) << 4);
                const int s = t / 16;
                lane[t / 4] += sc[is + s] * v0 * q8[t] + sc[is + 2 + s] * v1 * q8[32 + t] +
                               sc[is + 4 + s] * v2 * q8[64 + t] + sc[is + 6 + s] * v3 * q8[96 + t];
            }
        }
        for (int l = 0; l < 8; ++l) acc[l] = __fmaf_rn(d, (float) lane[l], acc[l]);
    }
    out[(size_t) r * cols + o] = hsum8(acc);
}

// ---------------------------------------------------------------- BF16 and F32
__device__ uint16_t to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t) ((u >> 16) | 64);
    return (uint16_t) ((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}
__device__ float bfv(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

template <bool BF16, bool TINY>
__global__ void k_fdot(const void* wv, const float* x, float* out, int cols, int k) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= cols) return;
    const float* xr = x + (size_t) r * k;
    auto W = [&](int i) { return BF16 ? bfv(((const uint16_t*) wv)[(size_t) o * k + i]) : ((const float*) wv)[(size_t) o * k + i]; };
    auto X = [&](int i) { return BF16 ? bfv(to_bf16(xr[i])) : xr[i]; };
    float res;
    if (TINY) {
        float c[8] = {};
        for (int l = 0; l + 8 <= k; l += 8)
            for (int z = 0; z < 8; ++z) c[z] = __fmaf_rn(W(l + z), X(l + z), c[z]);
        res = hsum8(c);
    } else {
        float c[4][8] = {};
        const int np = k & ~31;
        for (int i = 0; i < np; i += 32)
            for (int a = 0; a < 4; ++a)
                for (int l = 0; l < 8; ++l) c[a][l] = __fmaf_rn(W(i + 8 * a + l), X(i + 8 * a + l), c[a][l]);
        if (BF16) {
            float s[8], q[4];
            for (int l = 0; l < 8; ++l) s[l] = __fadd_rn(__fadd_rn(c[0][l], c[2][l]), __fadd_rn(c[1][l], c[3][l]));
            for (int l = 0; l < 4; ++l) q[l] = __fadd_rn(s[l + 4], s[l]);
            double sum = (double) __fadd_rn(__fadd_rn(q[0], q[2]), __fadd_rn(q[1], q[3]));
            for (int i = np; i < k; ++i) sum += (double) __fmul_rn(W(i), X(i));
            res = (float) sum;
        } else {
            for (int l = 0; l < 8; ++l) { c[0][l] = __fadd_rn(c[0][l], c[2][l]); c[1][l] = __fadd_rn(c[1][l], c[3][l]); }
            for (int l = 0; l < 8; ++l) c[0][l] = __fadd_rn(c[0][l], c[1][l]);
            float t[4];
            for (int l = 0; l < 4; ++l) t[l] = __fadd_rn(c[0][l], c[0][l + 4]);
            res = __fadd_rn(__fadd_rn(t[0], t[1]), __fadd_rn(t[2], t[3]));
            for (int i = np; i < k; ++i) res = __fadd_rn(res, __fmul_rn(W(i), X(i)));
        }
    }
    out[(size_t) r * cols + o] = res;
}

// ---------------------------------------------------------------- GDN (q35_gdn_exact.cpp on device)
constexpr int GH = 128, GK = 16, GV = 32, GW = 4, GC = (2 * GK + GV) * GH, GZ = GV * GH, GA = 2 * GV;

__device__ float v_expf(float x) {
    const float r = 0x1.8p23f;
    const float z = __fmaf_rn(x, 0x1.715476p+0f, r);
    const float n = __fsub_rn(z, r);
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f, __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + __float_as_uint(1.0f));
    const bool c = fabsf(n) > 126.f;
    const float u = __fmul_rn(b, b);
    const float j = __fmaf_rn(__fmaf_rn(__fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                        __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                              u, __fmul_rn(0x1.ffffecp-1f, b));
    if (!c) return __fmaf_rn(j, k, k);
    const uint32_t gg = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = __uint_as_float(gg + 0x7f000000u), s2 = __uint_as_float(e - gg);
    if (fabsf(n) > 192.f) return __fmul_rn(s1, s1);
    return __fmul_rn(__fmaf_rn(s2, j, s2), s1);
}
__device__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, g::expf<true>(-x))); }
__device__ float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) __fmul_rn(x[i], x[i]);
    const float mean = (float) (sum / n);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}
__device__ float dot128(const float* x, const float* y) {
    float acc[4][8] = {};
    for (int i = 0; i < 128; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l) acc[a][l] = __fmaf_rn(x[i + 8 * a + l], y[i + 8 * a + l], acc[a][l]);
    for (int l = 0; l < 8; ++l) { acc[0][l] = __fadd_rn(acc[0][l], acc[2][l]); acc[1][l] = __fadd_rn(acc[1][l], acc[3][l]); }
    for (int l = 0; l < 8; ++l) acc[0][l] = __fadd_rn(acc[0][l], acc[1][l]);
    float t0[4];
    for (int l = 0; l < 4; ++l) t0[l] = __fadd_rn(acc[0][l], acc[0][l + 4]);
    return __fadd_rn(__fadd_rn(t0[0], t0[1]), __fadd_rn(t0[2], t0[3]));
}

// conv + SiLU per channel, then per (row, key head) L2 norm
__global__ void k_gdn_conv(const float* qkvz, const float* conv, float* mixed, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GC) return;
    for (int t = 0; t < rows; ++t) {
        float s = 0.f;
        for (int i = 0; i < GW; ++i) {
            const int src = t + i - (GW - 1);
            const float p = src < 0 ? 0.f : qkvz[(size_t) src * (GC + GZ) + c];
            s = __fadd_rn(s, __fmul_rn(p, conv[c * GW + i]));
        }
        mixed[(size_t) t * GC + c] = __fdiv_rn(s, __fadd_rn(1.f, v_expf(__fsub_rn(0.f, s))));
    }
}
__global__ void k_gdn_l2(float* mixed, int rows, float eps) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * 2 * GK) return;
    float* x = mixed + (size_t) (id / (2 * GK)) * GC + (id % (2 * GK)) * GH;
    const float s = rms_scale(x, GH, __fdiv_rn(eps, (float) GH)), l2 = __fdiv_rn(1.0f, __fsqrt_rn((float) GH));
    for (int i = 0; i < GH; ++i) x[i] = __fmul_rn(__fmul_rn(x[i], s), l2);
}
// one block of 128 threads per value head, sequential over rows; thread j owns state row j
__global__ void k_gdn_scan(const float* mixed, const float* ab, const float* dt, const float* a, float* S, float* y, int rows) {
    const int h = blockIdx.x, j = threadIdx.x, kh = h % GK;
    float* M = S + (size_t) h * GH * GH;
    __shared__ float kq[2][GH];
    const float qscale = __fdiv_rn(1.0f, __fsqrt_rn((float) GH));
    for (int t = 0; t < rows; ++t) {
        const float* row = mixed + (size_t) t * GC;
        kq[0][j] = row[GK * GH + kh * GH + j];
        kq[1][j] = row[kh * GH + j];
        __syncthreads();
        const float* r = ab + (size_t) t * GA;
        const float x = __fadd_rn(r[GV + h], dt[h]);
        const float sp = x > 20.f ? x : g::log1pf(g::expf<true>(x));
        const float decay = g::expf<true>(__fmul_rn(sp, a[h])), beta = sigm(r[h]);
        float* m = M + (size_t) j * GH;
        for (int i = 0; i < GH; ++i) m[i] = __fmul_rn(m[i], decay);
        const float v = row[2 * GK * GH + h * GH + j];
        const float delta = __fmul_rn(__fsub_rn(v, dot128(m, kq[0])), beta);
        for (int i = 0; i < GH; ++i) m[i] = __fmaf_rn(kq[0][i], delta, m[i]);
        y[(size_t) t * GZ + h * GH + j] = __fmul_rn(dot128(m, kq[1]), qscale);
        __syncthreads();
    }
}
__global__ void k_gdn_norm(const float* y, const float* qkvz, const float* gamma, float* out, int rows, float eps) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * GV) return;
    const int t = id / GV, h = id % GV;
    const float* o = y + (size_t) t * GZ + h * GH;
    const float* z = qkvz + (size_t) t * (GC + GZ) + GC + h * GH;
    const float s = rms_scale(o, GH, eps);
    for (int i = 0; i < GH; ++i)
        out[(size_t) t * GZ + h * GH + i] = __fmul_rn(__fmul_rn(__fmul_rn(o[i], s), gamma[i]), sigm(z[i]));
}

// ---------------------------------------------------------------- host
struct Fixture {
    std::map<std::string, std::vector<uint8_t>> a;
    template <class T> const T* get(const std::string& n, size_t& count) const {
        const auto& v = a.at(n); count = v.size() / sizeof(T); return reinterpret_cast<const T*>(v.data());
    }
};

static Fixture load(const std::string& stem) {
    Fixture f;
    std::ifstream man(stem + ".txt"), bin(stem + ".bin", std::ios::binary);
    if (!man || !bin) throw std::runtime_error("cannot open fixture");
    std::string line;
    while (std::getline(man, line)) {
        std::istringstream s(line);
        std::string name, kind; size_t count, off;
        s >> name >> kind >> count >> off;
        const size_t bytes = count * (kind == "u8" ? 1 : 4);
        std::vector<uint8_t> v(bytes);
        bin.seekg((std::streamoff) off);
        bin.read(reinterpret_cast<char*>(v.data()), (std::streamsize) bytes);
        if (!bin) throw std::runtime_error("short fixture: " + name);
        f.a[name] = std::move(v);
    }
    return f;
}

template <class T> T* up(const void* p, size_t bytes) { T* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice)); return d; }

static int compare(const char* name, const float* dev, const float* want, size_t n) {
    std::vector<float> got(n);
    CK(cudaMemcpy(got.data(), dev, n * 4, cudaMemcpyDeviceToHost));
    size_t same = 0; double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        same += std::memcmp(&got[i], &want[i], 4) == 0;
        worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
    }
    std::printf("%-12s bit-equal %zu / %zu (max |diff| %.3g)\n", name, same, n, worst);
    return same != n;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: q35_exact_probe FIXTURE_STEM\n"); return 2; }
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 0) throw std::runtime_error("SM70 required");
    std::string stem = argv[1];
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".bin") == 0) stem.resize(stem.size() - 4);
    const Fixture f = load(stem);
    int fail = 0;
    size_t n;

    // exhaustive transcendental ports, in 2^28 chunks
    {
        const uint32_t chunk = 1u << 28;
        float *de, *dl; CK(cudaMalloc(&de, chunk * 4ull)); CK(cudaMalloc(&dl, chunk * 4ull));
        std::vector<float> he(chunk), hl(chunk);
        uint64_t bad_e = 0, bad_l = 0;
        for (uint64_t base = 0; base <= 0xffffffffull; base += chunk) {
            k_math<<<chunk / 256, 256>>>((uint32_t) base, chunk, de, dl);
            CK(cudaGetLastError());
            CK(cudaMemcpy(he.data(), de, chunk * 4ull, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hl.data(), dl, chunk * 4ull, cudaMemcpyDeviceToHost));
            const unsigned nth = 16; std::vector<std::thread> th; std::vector<uint64_t> be(nth), bl(nth);
            for (unsigned t = 0; t < nth; ++t)
                th.emplace_back([&, t] {
                    for (uint64_t i = t; i < chunk; i += nth) {
                        const float x = g::u2f((uint32_t) (base + i)), e = ::expf(x), l = ::log1pf(x);
                        if (!(std::isnan(e) && std::isnan(he[i])) && std::memcmp(&e, &he[i], 4)) ++be[t];
                        if (!(std::isnan(l) && std::isnan(hl[i])) && std::memcmp(&l, &hl[i], 4)) ++bl[t];
                    }
                });
            for (auto& t : th) t.join();
            for (unsigned t = 0; t < nth; ++t) { bad_e += be[t]; bad_l += bl[t]; }
        }
        std::printf("device expf mismatches %llu, log1pf mismatches %llu (2^32 inputs each)\n",
                    (unsigned long long) bad_e, (unsigned long long) bad_l);
        fail |= bad_e || bad_l;
        CK(cudaFree(de)); CK(cudaFree(dl));
    }

    // Q8_K activation and Q4_K GEMV / GEMM
    {
        const float* x = f.get<float>("q4k_x", n); const int rows = 4, k = (int) (n / rows), blocks = k / 256;
        float* dx = up<float>(x, n * 4);
        Q8K* dq; CK(cudaMalloc(&dq, sizeof(Q8K) * rows * blocks));
        k_q8k<<<rows * blocks, 32>>>(dx, dq, rows * blocks);
        std::vector<uint8_t> q(sizeof(Q8K) * rows * blocks);
        CK(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
        const uint8_t* want = f.get<uint8_t>("q4k_q8k", n);
        const bool qok = n == q.size() && !std::memcmp(q.data(), want, n);
        std::printf("%-12s %s\n", "q8k bytes", qok ? "bit-equal" : "DIFFER");
        fail |= !qok;
        const uint8_t* w = f.get<uint8_t>("q4k_w", n); const int cols = (int) (n / (blocks * 144));
        uint8_t* dw = up<uint8_t>(w, n);
        float* dout; CK(cudaMalloc(&dout, 4ull * rows * cols));
        k_q4k<false><<<dim3((cols + 127) / 128, 1), 128>>>(dw, dq, dout, cols, blocks);
        fail |= compare("q4k gemv", dout, f.get<float>("q4k_gemv", n), (size_t) cols);
        k_q4k<true><<<dim3((cols + 127) / 128, rows), 128>>>(dw, dq, dout, cols, blocks);
        fail |= compare("q4k gemm", dout, f.get<float>("q4k_gemm", n), (size_t) rows * cols);
    }
    // Q6_K
    {
        const float* x = f.get<float>("q6k_x", n); const int rows = 2, k = (int) (n / rows), blocks = k / 256;
        float* dx = up<float>(x, n * 4);
        Q8K* dq; CK(cudaMalloc(&dq, sizeof(Q8K) * rows * blocks));
        k_q8k<<<rows * blocks, 32>>>(dx, dq, rows * blocks);
        const uint8_t* w = f.get<uint8_t>("q6k_w", n); const int cols = (int) (n / (blocks * 210));
        uint8_t* dw = up<uint8_t>(w, n);
        float* dout; CK(cudaMalloc(&dout, 4ull * rows * cols));
        k_q6k<<<dim3((cols + 127) / 128, rows), 128>>>(dw, dq, dout, cols, blocks);
        fail |= compare("q6k vec_dot", dout, f.get<float>("q6k_out", n), (size_t) rows * cols);
    }
    // BF16 and F32
    for (int bf = 1; bf >= 0; --bf) {
        const std::string p = bf ? "bf16_" : "f32_";
        const float* x = f.get<float>(p + "x", n); const int rows = 4, k = (int) (n / rows);
        float* dx = up<float>(x, n * 4);
        const uint8_t* w = f.get<uint8_t>(p + "w", n); const int cols = (int) (n / (k * (bf ? 2 : 4)));
        uint8_t* dw = up<uint8_t>(w, n);
        float* dout; CK(cudaMalloc(&dout, 4ull * rows * cols));
        if (bf) k_fdot<true, false><<<dim3((cols + 127) / 128, 1), 128>>>(dw, dx, dout, cols, k);
        else k_fdot<false, false><<<dim3((cols + 127) / 128, 1), 128>>>(dw, dx, dout, cols, k);
        fail |= compare((p + "1 row").c_str(), dout, f.get<float>(p + "w1", n), (size_t) cols);
        if (bf) k_fdot<true, true><<<dim3((cols + 127) / 128, rows), 128>>>(dw, dx, dout, cols, k);
        else k_fdot<false, true><<<dim3((cols + 127) / 128, rows), 128>>>(dw, dx, dout, cols, k);
        fail |= compare((p + "4 rows").c_str(), dout, f.get<float>(p + "w4", n), (size_t) rows * cols);
    }
    // GDN
    {
        const float* q = f.get<float>("gdn_qkvz", n); const int rows = (int) (n / (GC + GZ));
        float* dqkvz = up<float>(q, n * 4);
        const float* ab = f.get<float>("gdn_ab", n); float* dab = up<float>(ab, n * 4);
        const float* cv = f.get<float>("gdn_ssm_conv1d", n); float* dcv = up<float>(cv, n * 4);
        const float* dt = f.get<float>("gdn_ssm_dt", n); float* ddt = up<float>(dt, n * 4);
        const float* sa = f.get<float>("gdn_ssm_a", n); float* dsa = up<float>(sa, n * 4);
        const float* gm = f.get<float>("gdn_ssm_norm", n); float* dgm = up<float>(gm, n * 4);
        const float eps = *f.get<float>("gdn_eps", n);
        float *mixed, *S, *y, *out;
        CK(cudaMalloc(&mixed, 4ull * rows * GC)); CK(cudaMalloc(&S, 4ull * GV * GH * GH));
        CK(cudaMemset(S, 0, 4ull * GV * GH * GH));
        CK(cudaMalloc(&y, 4ull * rows * GZ)); CK(cudaMalloc(&out, 4ull * rows * GZ));
        k_gdn_conv<<<(GC + 127) / 128, 128>>>(dqkvz, dcv, mixed, rows);
        k_gdn_l2<<<(rows * 2 * GK + 127) / 128, 128>>>(mixed, rows, eps);
        k_gdn_scan<<<GV, GH>>>(mixed, dab, ddt, dsa, S, y, rows);
        k_gdn_norm<<<(rows * GV + 127) / 128, 128>>>(y, dqkvz, dgm, out, rows, eps);
        CK(cudaGetLastError());
        fail |= compare("gdn output", out, f.get<float>("gdn_out", n), (size_t) rows * GZ);
        fail |= compare("gdn state", S, f.get<float>("gdn_state", n), (size_t) GV * GH * GH);
    }
    CK(cudaDeviceSynchronize());
    std::printf("%s\n", fail ? "EXACTNESS PROBE FAILED" : "all CPU-order kernels bit-exact on this device");
    return fail;
}
