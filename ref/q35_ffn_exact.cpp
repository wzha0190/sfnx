// Scalar replica of the pinned CPU MoE FFN (q35_cpu_gdn.cpp: q35_cpu_ffn with repacked Q4_K).
// Built with -ffp-contract=off. Weight types: 12 = Q4_K, 14 = Q6_K, 0 = F32 (ggml_type values).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" float q35_dot_q6k(int n, const uint8_t* x, const void* y);
extern "C" float q35_tiled_q6k(int n, const uint8_t* x, const void* y);
extern "C" float q35_vec_dot_f32(int n, const float* x, const float* y);
extern "C" float q35_tinyblas_f32(int k, const float* a, const float* b);
extern "C" void q35_bf16_round(const float* x, uint16_t* y, int n);
extern "C" float q35_vec_dot_bf16(int n, const uint16_t* x, const uint16_t* y);
extern "C" float q35_tinyblas_bf16(int n, const uint16_t* x, const uint16_t* y);

namespace {
constexpr int N = 2048, F = 512, E = 256, K = 8;
struct Q8K { float d; int8_t qs[256]; int16_t bsums[16]; };

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float flt(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

float v_expf(float x) {
    const float r = 0x1.8p23f, z = std::fma(x, 0x1.715476p+0f, r), n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = bits(z) << 23;
    const float k = flt(e + bits(1.0f)), u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, 0x1.ffffecp-1f * b);
    if (!(std::fabs(n) > 126.f)) return std::fma(j, k, k);
    const uint32_t g = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = flt(g + 0x7f000000u), s2 = flt(e - g);
    if (std::fabs(n) > 192.f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}
float v_silu(float x) { return x / (1.f + v_expf(0.f - x)); }

float half(const uint8_t* p) {
    const uint16_t h = uint16_t(p[0] | p[1] << 8);
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return m ? std::ldexp((float) m, -24) * (s ? -1.f : 1.f) : flt(s);
    if (e == 31) return flt(s | 0x7f800000u | (m << 13));
    return flt(s | ((e + 112) << 23) | (m << 13));
}

void quantize(const float* x, Q8K* y, int n) {
    for (int b = 0; b < n / 256; ++b) {
        const float* v = x + 256 * b;
        float amax = 0, max = 0;
        for (int j = 0; j < 256; ++j)
            if (std::fabs(v[j]) > amax) { amax = std::fabs(v[j]); max = v[j]; }
        Q8K& o = y[b];
        if (!amax) { std::memset(&o, 0, sizeof o); continue; }
        const float iscale = -127.f / max;
        for (int j = 0; j < 256; ++j) o.qs[j] = (int8_t) std::min(127, (int) std::nearbyint(iscale * v[j]));
        for (int j = 0; j < 16; ++j) { int s = 0; for (int i = 0; i < 16; ++i) s += o.qs[16 * j + i]; o.bsums[j] = (int16_t) s; }
        o.d = 1 / iscale;
    }
}

// repacked Q4_K: GEMV one FMA per block, GEMM one per 64-value sub-block pair
float q4k(const uint8_t* w, const Q8K* y, int blocks, bool gemm) {
    float acc = 0.f, accm = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = w + (size_t) b * 144;
        const uint8_t* s = p + 4;
        int sc[8], mn[8];
        for (int g = 0; g < 8; ++g) {
            sc[g] = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            mn[g] = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        }
        const float d = half(p) * y[b].d, dm = half(p + 2) * y[b].d;
        int prod[4] = {}, offs[4] = {};
        for (int g = 0; g < 8; ++g) {
            int t = 0;
            for (int i = 0; i < 32; ++i) t += ((p[16 + g / 2 * 32 + i] >> (4 * (g % 2))) & 15) * y[b].qs[32 * g + i];
            prod[g / 2] += sc[g] * t;
            offs[g / 2] += mn[g] * (y[b].bsums[2 * g] + y[b].bsums[2 * g + 1]);
        }
        if (gemm)
            for (int j = 0; j < 4; ++j) { acc = std::fma((float) prod[j], d, acc); accm = std::fma((float) offs[j], dm, accm); }
        else {
            acc = std::fma((float) (prod[0] + prod[1] + prod[2] + prod[3]), d, acc);
            accm = std::fma((float) (offs[0] + offs[1] + offs[2] + offs[3]), dm, accm);
        }
    }
    return acc - accm;
}

// one quantized matrix [out][k] times activation rows by the CPU path for its type and width
void qmm(int type, const uint8_t* w, int out, int k, const float* x, int rows, float* y,
         bool grouped, bool tiled_expert = false) {
    const int blocks = k / 256;
    const size_t rb = (size_t) blocks * (type == 12 ? 144 : 210);
    std::vector<Q8K> q((size_t) rows * blocks);
    for (int r = 0; r < rows; ++r) quantize(x + (size_t) r * k, &q[(size_t) r * blocks], k);
    const int full = grouped ? rows - rows % 4 : 0;
    const auto q6 = (rows >= 8 || tiled_expert) ? q35_tiled_q6k : q35_dot_q6k;
    #pragma omp parallel for if(rows >= 8) schedule(static)
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < out; ++o)
            y[(size_t) r * out + o] = type == 12 ? q4k(w + o * rb, &q[(size_t) r * blocks], blocks, r < full)
                                                 : q6(k, w + o * rb, &q[(size_t) r * blocks]);
}
}  // namespace

extern "C" void q35_cpu_q4k_exact(int cols, int outputs, int rows, const void* weights,
                                  const float* input, float* output) {
    qmm(12, static_cast<const uint8_t*>(weights), outputs, cols, input, rows, output, true);
}

extern "C" float q35_cpu_silu_exact(float x) {
    return v_silu(x);
}

extern "C" int q35_cpu_project(int cols, int outputs, int rows, int type, const void* weights,
                               const float* input, float* output, bool repack) {
    if (rows < 1 || rows > 512 || outputs < 1 || cols < 1) return -1;
    if (type == 12 || type == 14) {
        if (cols % 256 || (type == 12 && (!repack || outputs % 8))) return -2;
        qmm(type, static_cast<const uint8_t*>(weights), outputs, cols, input, rows, output, true);
    } else if (type == 30) {  // BF16
        const auto* w = static_cast<const uint16_t*>(weights);
        std::vector<uint16_t> x(size_t(rows) * cols);
        q35_bf16_round(input, x.data(), rows * cols);
        auto dot = rows >= 2 && outputs >= 2 && cols % 8 == 0 ? q35_tinyblas_bf16 : q35_vec_dot_bf16;
        #pragma omp parallel for if(rows >= 8) schedule(static)
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < outputs; ++o)
                output[size_t(r) * outputs + o] = dot(cols, w + size_t(o) * cols, x.data() + size_t(r) * cols);
    } else if (type == 0) {  // F32
        const auto* w = static_cast<const float*>(weights);
        auto dot = rows >= 2 && outputs >= 2 && cols % 8 == 0 ? q35_tinyblas_f32 : q35_vec_dot_f32;
        #pragma omp parallel for if(rows >= 8) schedule(static)
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < outputs; ++o)
                output[size_t(r) * outputs + o] = dot(cols, w + size_t(o) * cols, input + size_t(r) * cols);
    } else {
        return -2;
    }
    return 0;
}

static int ffn_exact(int rows, const float* x, const void* const* weights, const int* types,
                     float* routed, float* shared, bool independent_q6) {
    if (rows < 1 || rows > 512) return -1;
    const float* router = (const float*) weights[0];
    std::vector<float> probs(E);
    std::vector<int> selected(size_t(rows) * K);
    std::vector<float> selected_weights(size_t(rows) * K);
    int counts[E] = {};
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + (size_t) t * N;
        for (int e = 0; e < E; ++e)
            probs[e] = rows == 1 ? q35_vec_dot_f32(N, router + (size_t) e * N, xr) : q35_tinyblas_f32(N, router + (size_t) e * N, xr);
        float max = -INFINITY;
        for (int e = 0; e < E; ++e) max = std::max(max, probs[e]);
        double sum = 0;
        for (int i = 0; i < E; i += 8) {
            float v[8];
            for (int l = 0; l < 8; ++l) v[l] = probs[i + l] = v_expf(probs[i + l] - max);
            float r[4];
            for (int l = 0; l < 4; ++l) r[l] = v[l + 4] + v[l];
            sum += (double) ((r[0] + r[2]) + (r[1] + r[3]));
        }
        const float inv = (float) (1.0 / sum);
        for (auto& p : probs) p = p * inv;
        std::vector<int32_t> ids(E);
        for (int e = 0; e < E; ++e) ids[e] = e;
        std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
        double ds = 0;
        for (int k = 0; k < K; ++k) ds += (double) probs[ids[k]];
        const float denom = std::max((float) ds, 6.103515625e-5f);
        for (int k = 0; k < K; ++k) {
            const int e = ids[k];
            selected[t * K + k] = e;
            selected_weights[t * K + k] = probs[e] / denom;
            ++counts[e];
        }
    }
    #pragma omp parallel for if(rows >= 8) schedule(dynamic, 4)
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + size_t(t) * N;
        float act[F], g[F], u[F], down[N], acc[N];
        for (int k = 0; k < K; ++k) {
            const int e = selected[t * K + k];
            const size_t gu_bytes = (size_t) F * (N / 256) * (types[1] == 12 ? 144 : 210);
            const size_t dn_bytes = (size_t) N * (F / 256) * (types[3] == 12 ? 144 : 210);
            // Offline approximation for a stream that does not know future
            // routes: at 256 rows there are 8 picks per expert on average.
            const bool tiled = independent_q6 ? rows >= E : counts[e] >= 8;
            qmm(types[1], (const uint8_t*) weights[1] + e * gu_bytes, F, N, xr, 1, g, false, tiled);
            qmm(types[2], (const uint8_t*) weights[2] + e * gu_bytes, F, N, xr, 1, u, false, tiled);
            for (int i = 0; i < F; ++i) act[i] = v_silu(g[i]) * u[i];
            qmm(types[3], (const uint8_t*) weights[3] + e * dn_bytes, N, F, act, 1, down, false, tiled);
            const float wgt = selected_weights[t * K + k];
            for (int i = 0; i < N; ++i) {
                const float v = down[i] * wgt;
                acc[i] = k == 0 ? v : acc[i] + v;
            }
        }
        std::memcpy(routed + (size_t) t * N, acc, sizeof acc);
    }
    // shared expert: dense, so the grouped GEMM applies to full groups of four rows
    std::vector<float> sg((size_t) rows * F), su((size_t) rows * F), sa((size_t) rows * F), so((size_t) rows * N);
    qmm(types[4], (const uint8_t*) weights[4], F, N, x, rows, sg.data(), true);
    qmm(types[5], (const uint8_t*) weights[5], F, N, x, rows, su.data(), true);
    for (size_t i = 0; i < sa.size(); ++i) sa[i] = v_silu(sg[i]) * su[i];
    qmm(types[6], (const uint8_t*) weights[6], N, F, sa.data(), rows, so.data(), true);
    for (int t = 0; t < rows; ++t) {
        const float gt = q35_vec_dot_f32(N, (const float*) weights[7], x + (size_t) t * N);
        const float sgm = 1.0f / (1.0f + std::exp(-gt));
        for (int i = 0; i < N; ++i) shared[(size_t) t * N + i] = so[(size_t) t * N + i] * sgm;
    }
    return 0;
}

extern "C" int q35_ffn_exact(int rows, const float* x, const void* const* weights, const int* types,
                             float* routed, float* shared) {
    return ffn_exact(rows, x, weights, types, routed, shared, false);
}

extern "C" int q35_ffn_independent_q6(int rows, const float* x, const void* const* weights, const int* types,
                                      float* routed, float* shared) {
    return ffn_exact(rows, x, weights, types, routed, shared, true);
}
