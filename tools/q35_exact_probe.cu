// Standalone CUDA exactness probe for the CPU-order kernels (no model load, no engine). Compares,
// bit for bit, device results with the pinned ggml CPU values in a fixture from
// ref/q35_exact_fixture.py, and the device glibc expf/log1pf ports with the host libm over all
// 2^32 inputs. Build: nvcc -O3 -arch=sm_70 -fmad=false -std=c++17. Exit 0 only if all match.
#include "../src/q35_cpu_attention.cuh"
#include "../src/q35_cpu_gdn.cuh"
#include "../src/q35_cpu_hc.cuh"
#include "../src/q35_cpu_order.cuh"
#include "../src/q35_cpu_ple.cuh"
#include "../src/q35_cpu_qsa.cuh"
#include "../src/q35_glibc_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace g = fnx::q35::glibc;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

using Q8K = fnx::q35::Q8KBlock;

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
        o.codes[j] = (int8_t) min(127, q);
    }
    for (int j = 0; j < 16; ++j) {
        int s = 0;
        for (int i = 0; i < 16; ++i) s += o.codes[16 * j + i];
        o.sums[j] = (int16_t) s;
    }
    o.scale = __fdiv_rn(1.f, iscale);
}

__device__ float hsum8(const float* a) {
    float x[4];
    for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(a[i + 4], a[i]);
    return __fadd_rn(__fadd_rn(x[0], x[2]), __fadd_rn(x[1], x[3]));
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

static int check_attention(const Fixture& f) {
    namespace q35 = fnx::q35;
    size_t n;
    const float* meta = f.get<float>("attn_params", n);
    const float eps = meta[0], base = meta[1], scale = meta[2];
    const float decay = std::pow(base, -2.f / q35::attn_rot);
    const float* q_norm = f.get<float>("attn_q_norm", n);
    auto* dq_norm = up<float>(q_norm, n * sizeof(float));
    const float* k_norm = f.get<float>("attn_k_norm", n);
    auto* dk_norm = up<float>(k_norm, n * sizeof(float));
    int fail = 0;
    for (const std::string label : {"online", "split", "tiled"}) {
        const std::string p = "attn_" + label + "_";
        const float* qg = f.get<float>(p + "q", n);
        const int rows = n / (2 * q35::attn_heads * q35::attn_dim);
        float* dqg = up<float>(qg, n * sizeof(float)), *dq, *dout;
        CK(cudaMalloc(&dq, n * sizeof(float) / 2));
        CK(cudaMalloc(&dout, n * sizeof(float) / 2));
        const float* k = f.get<float>(p + "k", n);
        const int kv = n / (q35::attn_kv_heads * q35::attn_dim);
        float* dk_raw = up<float>(k, n * sizeof(float));
        const float* v = f.get<float>(p + "v", n);
        float* dv_raw = up<float>(v, n * sizeof(float));
        __half* dk, *dv;
        CK(cudaMalloc(&dk, n * sizeof(__half)));
        CK(cudaMalloc(&dv, n * sizeof(__half)));
        std::vector<float> angles(size_t(kv) * q35::attn_rot);
        for (int pos = 0; pos < kv; ++pos) {
            float theta = float(pos);
            for (int j = 0; j < q35::attn_rot; j += 2) {
                angles[pos * q35::attn_rot + j] = std::cos(theta);
                angles[pos * q35::attn_rot + j + 1] = std::sin(theta);
                theta *= decay;
            }
        }
        float* dr = up<float>(angles.data(), angles.size() * sizeof(float));
        q35::prepare_cpu_attention<true><<<rows * q35::attn_heads, q35::attn_dim>>>(
            dqg, nullptr, dq_norm, dr, eps, kv - rows, dq, nullptr, nullptr);
        q35::prepare_cpu_attention<false><<<kv * q35::attn_kv_heads, q35::attn_dim>>>(
            dk_raw, dv_raw, dk_norm, dr, eps, 0, nullptr, dk, dv);
        q35::run_cpu_attention<<<dim3(rows, q35::attn_heads), q35::attn_dim>>>(
            dq, dk, dv, dqg, rows, kv, (kv + 255) / 256 * 256, 2, scale, nullptr, dout);
        CK(cudaGetLastError());
        const float* want = f.get<float>(p + "out", n);
        fail |= compare(("attention " + label).c_str(), dout, want, n);
        void* buffers[] = {dqg, dq, dout, dk_raw, dv_raw, dr};
        for (void* dev : buffers) CK(cudaFree(dev));
        CK(cudaFree(dk));
        CK(cudaFree(dv));
    }
    CK(cudaFree(dq_norm));
    CK(cudaFree(dk_norm));
    return fail;
}

static int check_hc(const Fixture& f) {
    namespace q35 = fnx::q35;
    size_t n;
    const float eps = *f.get<float>("gdn_eps", n);
    const float* residual = f.get<float>("hc_streams", n);
    float* stream = up<float>(residual, n * sizeof(float)), *norm;
    CK(cudaMalloc(&norm, n * sizeof(float)));
    const float* branch = f.get<float>("hc_branch", n);
    auto* db = up<float>(branch, n * sizeof(float));
    const float* inject = f.get<float>("hc_inject", n);
    auto* di = up<float>(inject, n * sizeof(float));
    q35::hc_scatter_cpu_order<<<dim3(4, q35::streams), 256>>>(stream, db, di);
    const float* scatter_want = f.get<float>("hc_scattered", n);
    int fail = compare("HC scatter", stream, scatter_want, n);
    float *lo, *mixed;
    CK(cudaMalloc(&lo, 4 * q35::hc_rank * sizeof(float)));
    CK(cudaMalloc(&mixed, 4 * q35::width * sizeof(float)));
    for (const std::string label : {"vec", "tiny", "head"}) {
        const std::string p = "hc_" + label + "_";
        const bool head = label == "head", tiny = label == "tiny";
        const int rows = tiny ? 4 : 1, outputs = q35::hc_rank + (head ? 0 : q35::streams);
        const float* gamma = f.get<float>(p + "norm", n);
        auto* dg = up<float>(gamma, n * sizeof(float));
        const uint16_t* down = f.get<uint16_t>(p + "down", n);
        auto* dd = up<uint16_t>(down, n * sizeof(uint16_t));
        const uint16_t* up_w = f.get<uint16_t>(p + "up", n);
        auto* du = up<uint16_t>(up_w, n * sizeof(uint16_t));
        q35::hc_norm_cpu_order<<<dim3(rows, q35::streams), 256>>>(stream, dg, eps, norm);
        const dim3 grid_down((outputs + 7) / 8, rows), grid_up(q35::width / 8, rows);
        if (tiny) {
            q35::hc_down_cpu_order<true><<<grid_down, 256>>>(dd, norm, lo, di, outputs);
            q35::hc_up_cpu_order<true><<<grid_up, 256>>>(du, norm, lo, mixed, head);
        } else {
            q35::hc_down_cpu_order<false><<<grid_down, 256>>>(dd, norm, lo, di, outputs);
            q35::hc_up_cpu_order<false><<<grid_up, 256>>>(du, norm, lo, mixed, head);
        }
        CK(cudaGetLastError());
        const float* want = f.get<float>(p + "mixed", n);
        fail |= compare(("HC " + label).c_str(), mixed, want, n);
        if (!head) {
            const float* want_inj = f.get<float>(p + "inj", n);
            fail |= compare(("HC inject " + label).c_str(), di, want_inj, n);
        }
        CK(cudaFree(dg));
        CK(cudaFree(dd));
        CK(cudaFree(du));
    }
    for (auto* p : {stream, norm, db, di, lo, mixed}) CK(cudaFree(p));
    return fail;
}

static int check_ple(const Fixture& f) {
    namespace q35 = fnx::q35;
    size_t n;
    const float eps = *f.get<float>("gdn_eps", n);
    const auto floats = [&](const char* name) {
        const float* src = f.get<float>(name, n);
        return up<float>(src, n * sizeof(float));
    };
    const auto bytes = [&](const char* name) {
        const uint8_t* src = f.get<uint8_t>(name, n);
        return up<uint8_t>(src, n);
    };
    constexpr int rows = 4, blocks = q35::width / 256;
    auto* R = floats("hc_scattered");
    auto* embedding = floats("ple_embedding");
    auto* wk = bytes("ple_key");
    auto* wv = bytes("ple_value");
    auto* hist = floats("ple_history");
    auto* kn = floats("ple_norm_key");
    auto* qn = floats("ple_norm_query");
    auto* cn = floats("ple_norm_conv");
    auto* conv = floats("ple_conv1d");
    Q8K* q;
    float *key, *value, *gated, *normalized, *snapshots;
    CK(cudaMalloc(&q, rows * blocks * sizeof(Q8K)));
    CK(cudaMalloc(&key, rows * q35::hc_width * sizeof(float)));
    CK(cudaMalloc(&value, rows * q35::width * sizeof(float)));
    CK(cudaMalloc(&gated, rows * q35::hc_width * sizeof(float)));
    CK(cudaMalloc(&normalized, rows * q35::hc_width * sizeof(float)));
    CK(cudaMalloc(&snapshots, (rows - 1) * 9 * q35::hc_width * sizeof(float)));
    k_q8k<<<rows * blocks, 32>>>(embedding, q, rows * blocks);
    q35::project_cpu_order<true><<<dim3(q35::hc_width / 16, rows), 128>>>(wk, q, key, blocks, q35::hc_width, rows, 0);
    q35::project_cpu_order<true><<<dim3(q35::width / 16, rows), 128>>>(wv, q, value, blocks, q35::width, rows, 0);
    q35::ple_gate_cpu_order<<<dim3(rows, q35::streams), 256>>>(R, key, value, kn, qn, cn, eps, gated, normalized);
    q35::ple_conv_cpu_order<rows><<<q35::hc_width / 256, 256>>>(R, gated, normalized, conv, hist, snapshots, rows);
    CK(cudaGetLastError());
    const float* want = f.get<float>("ple_out", n);
    int fail = compare("PLE output", R, want, n);
    const float* tail = f.get<float>("ple_tail", n);
    fail |= compare("PLE state", hist, tail, n);
    void* buffers[] = {R, embedding, wk, wv, hist, kn, qn, cn, conv, q, key, value, gated, normalized, snapshots};
    for (void* p : buffers) CK(cudaFree(p));
    return fail;
}

static int check_qsa(const Fixture& f) {
    namespace q35 = fnx::q35;
    size_t n;
    if (f.a.find("qsa_q") == f.a.end()) return 0;
    const float* q = f.get<float>("qsa_q", n);
    const int rows = n / (q35::idx_dim * q35::idx_heads);
    auto* dq = up<float>(q, n * sizeof(float));
    const __half* k = f.get<__half>("qsa_key", n);
    const int padded = n / q35::idx_dim;
    auto* dk = up<__half>(k, n * sizeof(__half));
    const uint8_t* want_mask = f.get<uint8_t>("qsa_mask", n);
    const int kv = n / rows, first = kv - rows;
    const size_t bits = n;
    uint8_t* mask;
    float* scores;
    CK(cudaMalloc(&mask, bits));
    CK(cudaMemset(mask, 0, bits));
    CK(cudaMalloc(&scores, size_t(rows) * padded * sizeof(float)));
    q35::qsa_scores_cpu_order<<<dim3((padded + 7) / 8, rows), 256>>>(dq, dk, scores, first, padded);
    q35::qsa_mask_cpu_order<<<(rows + 31) / 32, 32>>>(scores, mask, first, kv, padded);
    CK(cudaGetLastError());
    const float* want = f.get<float>("qsa_scores", n);
    int fail = compare("QSA scores", scores, want, n);
    std::vector<uint8_t> got(bits);
    CK(cudaMemcpy(got.data(), mask, bits, cudaMemcpyDeviceToHost));
    const size_t equal = std::inner_product(got.begin(), got.end(), want_mask, size_t(0), std::plus<>(), std::equal_to<>());
    std::printf("QSA mask     bit-equal %zu / %zu\n", equal, bits);
    fail |= equal != bits;
    void* buffers[] = {dq, dk, scores, mask};
    for (void* p : buffers) CK(cudaFree(p));
    return fail;
}

int main(int argc, char** argv) {
    const bool kernels_only = argc == 3 && std::string(argv[2]) == "--kernels-only";
    if (argc != 2 && !kernels_only) {
        std::fprintf(stderr, "usage: q35_exact_probe FIXTURE_STEM [--kernels-only]\n");
        return 2;
    }
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 0) throw std::runtime_error("SM70 required");
    std::string stem = argv[1];
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".bin") == 0) stem.resize(stem.size() - 4);
    const Fixture f = load(stem);
    int fail = check_attention(f);
    fail |= check_hc(f);
    fail |= check_ple(f);
    fail |= check_qsa(f);
    size_t n;

    // exhaustive transcendental ports, in 2^28 chunks
    if (!kernels_only) {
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
        fnx::q35::project_cpu_order<true><<<dim3((cols + 15) / 16, 1), 128>>>(dw, dq, dout, blocks, cols, 1, 0);
        fail |= compare("q4k gemv", dout, f.get<float>("q4k_gemv", n), (size_t) cols);
        fnx::q35::project_cpu_order<true><<<dim3((cols + 15) / 16, rows), 128>>>(dw, dq, dout, blocks, cols, rows, 0);
        fail |= compare("q4k gemm", dout, f.get<float>("q4k_gemm", n), (size_t) rows * cols);
    }
    // Q6_K
    for (const bool tiled : {false, true}) {
        const char* input = tiled ? "q6k_tiled_x" : "q6k_x";
        const char* result = tiled ? "q6k_tiled_out" : "q6k_out";
        const float* x = f.get<float>(input, n);
        const int rows = tiled ? 8 : 2, k = (int) (n / rows), blocks = k / 256;
        float* dx = up<float>(x, n * 4);
        Q8K* dq; CK(cudaMalloc(&dq, sizeof(Q8K) * rows * blocks));
        k_q8k<<<rows * blocks, 32>>>(dx, dq, rows * blocks);
        const uint8_t* w = f.get<uint8_t>("q6k_w", n); const int cols = (int) (n / (blocks * 210));
        uint8_t* dw = up<uint8_t>(w, n);
        float* dout; CK(cudaMalloc(&dout, 4ull * rows * cols));
        const dim3 grid((cols + 15) / 16, rows);
        if (tiled) fnx::q35::project_cpu_order<false, true><<<grid, 128>>>(dw, dq, dout, blocks, cols, rows, 0);
        else       fnx::q35::project_cpu_order<false><<<grid, 128>>>(dw, dq, dout, blocks, cols, rows, 0);
        fail |= compare(tiled ? "q6k tiled" : "q6k vec_dot", dout, f.get<float>(result, n), (size_t) rows * cols);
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

        // The engine stores alpha before beta and the state transposed within each head.
        std::vector<float> native_ab(size_t(rows) * 2 * GV);
        for (int r = 0; r < rows; ++r) {
            const float* src = ab + size_t(r) * 2 * GV;
            float* dst = native_ab.data() + size_t(r) * 2 * GV;
            std::copy_n(src + GV, GV, dst);
            std::copy_n(src, GV, dst + GV);
        }
        CK(cudaMemcpy(dab, native_ab.data(), native_ab.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(S, 0, 4ull * GV * GH * GH));
        float* hist;
        CK(cudaMalloc(&hist, 6 * GC * sizeof(float)));
        CK(cudaMemset(hist, 0, 6 * GC * sizeof(float)));
        const int ctl[4] = {};
        int map[GV];
        for (int h = 0; h < GV; ++h) map[h] = h % GK;
        auto* dctl = up<int>(ctl, sizeof ctl);
        const auto* dmap = up<int>(map, sizeof map);
        namespace q35 = fnx::q35;
        q35::gdn_conv_cpu_order<<<dim3(rows, 2 * GK + GV), GH>>>(
            dqkvz, hist, dcv, dctl, GK, GV, rows, eps, mixed, {});
        q35::gdn_scan_cpu_order<<<dim3(GV, GH / 32), 32>>>(mixed, dab, ddt, dsa, S, dmap, GK, GV, rows, out, {});
        q35::gdn_gate_cpu_order<<<dim3(rows, GV), GH>>>(dqkvz, dgm, GK, GV, rows, eps, out, {});
        CK(cudaGetLastError());
        fail |= compare("native GDN output", out, f.get<float>("gdn_out", n), size_t(rows) * GZ);
        const float* want = f.get<float>("gdn_state", n);
        std::vector<float> transposed(n);
        for (int h = 0; h < GV; ++h)
            for (int j = 0; j < GH; ++j)
                for (int i = 0; i < GH; ++i)
                    transposed[(h * GH + i) * GH + j] = want[(h * GH + j) * GH + i];
        fail |= compare("native GDN state", S, transposed.data(), n);

        constexpr int window = 16, kept = 7;
        const size_t state_bytes = n * sizeof(float), hist_bytes = 3 * GC * sizeof(float);
        float *snap, *hsnap;
        CK(cudaMalloc(&snap, (window - 1) * state_bytes));
        CK(cudaMalloc(&hsnap, (window - 1) * hist_bytes));
        CK(cudaMemset(S, 0, state_bytes));
        CK(cudaMemset(hist, 0, 2 * hist_bytes));
        q35::GdnCpuSegments decode{};
        decode.snap = snap;
        decode.hsnap = hsnap;
        decode.decode = true;
        auto run_window = [&](int first, int count, int parity) {
            CK(cudaMemcpy(dctl + 1, &parity, sizeof parity, cudaMemcpyHostToDevice));
            auto* in = dqkvz + size_t(first) * (GC + GZ);
            auto* m = mixed + size_t(first) * GC;
            auto* o = out + size_t(first) * GZ;
            q35::gdn_conv_cpu_order<<<dim3(count, 2 * GK + GV), GH>>>(
                in, hist, dcv, dctl, GK, GV, count, eps, m, decode);
            q35::gdn_history_cpu_order<<<(GC + 255) / 256, 256>>>(
                in, hist, dctl, GC, GC + GZ, count, decode);
            q35::gdn_scan_cpu_order<<<dim3(GV, GH / 32), 32>>>(
                m, dab + size_t(first) * 2 * GV, ddt, dsa, S, dmap, GK, GV, count, o, decode);
            q35::gdn_gate_cpu_order<<<dim3(count, GV), GH>>>(in, dgm, GK, GV, count, eps, o, decode);
            CK(cudaGetLastError());
        };
        run_window(0, window, 0);
        CK(cudaMemcpy(S, snap + (kept - 1) * (state_bytes / 4), state_bytes, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(hist + 3 * GC, hsnap + (kept - 1) * 3 * GC, hist_bytes, cudaMemcpyDeviceToDevice));
        int parity = 1;
        for (int r = kept; r < rows; r += window) {
            run_window(r, std::min(window, rows - r), parity);
            parity ^= 1;
        }
        fail |= compare("native GDN rollback output", out, f.get<float>("gdn_out", n), size_t(rows) * GZ);
        fail |= compare("native GDN rollback state", S, transposed.data(), transposed.size());
    }
    CK(cudaDeviceSynchronize());
    std::printf("%s\n", fail ? "EXACTNESS PROBE FAILED" : "all CPU-order kernels bit-exact on this device");
    return fail;
}
