// Operation-by-operation replica of the pinned ggml CPU GDN graph in q35_cpu_gdn.cpp, written
// as plain scalar code so the same order can move to CUDA. Built with -ffp-contract=off: every
// fused multiply-add is explicit, matching the -march=native AVX2/FMA build that made the
// frozen references. Exports the same symbol as the ggml graph so the comparison harness can
// load either library. CPU only; transcendental calls are the host libm's here.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr int H = 128, K = 16, V = 32, W = 4;
constexpr int C = (2 * K + V) * H, Z = V * H, A = 2 * V;

float bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ggml_v_expf (AVX2/FMA), one lane.
float v_expf(float x) {
    const float r = 0x1.8p23f;
    const float z = std::fma(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = bits(z) << 23;
    const float k = bits(e + bits(1.0f));
    const bool c = std::fabs(n) > 126.f;
    const float u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                             u, 0x1.ffffecp-1f * b);
    if (!c) return std::fma(j, k, k);
    const uint32_t g = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = bits(g + 0x7f000000u);
    const float s2 = bits(e - g);
    if (std::fabs(n) > 192.f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}

float v_silu(float x) { return x / (1.f + v_expf(0.f - x)); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// ggml_vec_dot_f32, AVX2: four 8-lane FMA accumulators, then the REDUCE tree and two hadds.
float dot128(const float* x, const float* y) {
    float acc[4][8] = {};
    for (int i = 0; i < 128; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l)
                acc[a][l] = std::fma(x[i + 8 * a + l], y[i + 8 * a + l], acc[a][l]);
    for (int l = 0; l < 8; ++l) {
        acc[0][l] = acc[0][l] + acc[2][l];
        acc[1][l] = acc[1][l] + acc[3][l];
    }
    for (int l = 0; l < 8; ++l) acc[0][l] = acc[0][l] + acc[1][l];
    float t0[4];
    for (int l = 0; l < 4; ++l) t0[l] = acc[0][l] + acc[0][l + 4];
    return (t0[0] + t0[1]) + (t0[2] + t0[3]);
}

// ggml_compute_forward_rms_norm_f32: float squares summed in double, sequentially.
float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    return 1.0f / std::sqrt(mean + eps);
}
}  // namespace

extern "C" int q35_cpu_gdn(int rows, float eps, const float* qkvz, const float* ab,
                           const float* conv, const float* dt, const float* a, const float* gamma,
                           const float* history, const float* prior, float* result, float* state) {
    if (rows < 1 || rows > 512 || !(eps > 0)) return -1;
    std::vector<float> mixed((size_t) rows * C);
    #pragma omp parallel for if(rows >= 8) schedule(static)
    for (int c = 0; c < C; ++c) {
        float p[512 + W - 1];
        for (int i = 0; i < W - 1; ++i) p[i] = history ? history[i * C + c] : 0.f;
        for (int t = 0; t < rows; ++t) p[W - 1 + t] = qkvz[(size_t) t * (C + Z) + c];
        for (int t = 0; t < rows; ++t) {
            float s = 0.f;
            // ggml_compute_forward_ssm_conv_f32: "sumf += s * c", not contracted in the pinned build
            for (int i = 0; i < W; ++i) s = s + p[t + i] * conv[c * W + i];
            mixed[(size_t) t * C + c] = v_silu(s);
        }
    }
    const float l2_eps = eps / H, l2_scale = 1.0f / std::sqrt((float) H);
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < 2 * K; ++h) {
            float* x = &mixed[(size_t) t * C + h * H];
            const float s = rms_scale(x, H, l2_eps);
            for (int i = 0; i < H; ++i) x[i] = (x[i] * s) * l2_scale;
        }
    std::vector<float> S(V * H * H);
    if (prior) std::memcpy(S.data(), prior, S.size() * 4);
    std::vector<float> y((size_t) rows * Z);
    const float qscale = 1.0f / std::sqrt((float) H);
    #pragma omp parallel for if(rows >= 8) schedule(static)
    for (int h = 0; h < V; ++h) {
        float* M = &S[(size_t) h * H * H];
        const int kh = h % K;
        for (int t = 0; t < rows; ++t) {
            const float* row = &mixed[(size_t) t * C];
            const float *q = row + kh * H, *k = row + K * H + kh * H, *v = row + 2 * K * H + h * H;
            const float* r = ab + (size_t) t * A;
            const float g = softplus(r[V + h] + dt[h]) * a[h];
            const float beta = sigmoid(r[h]);
            const float decay = std::exp(g);
            for (int i = 0; i < H * H; ++i) M[i] = M[i] * decay;
            float delta[H];
            for (int j = 0; j < H; ++j) delta[j] = (v[j] - dot128(&M[j * H], k)) * beta;
            for (int j = 0; j < H; ++j)
                for (int i = 0; i < H; ++i) M[j * H + i] = std::fma(k[i], delta[j], M[j * H + i]);
            float* out = &y[(size_t) t * Z + h * H];
            for (int j = 0; j < H; ++j) out[j] = dot128(&M[j * H], q) * qscale;
        }
    }
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < V; ++h) {
            const float* o = &y[(size_t) t * Z + h * H];
            const float* z = qkvz + (size_t) t * (C + Z) + C + h * H;
            const float s = rms_scale(o, H, eps);
            for (int i = 0; i < H; ++i)
                result[(size_t) t * Z + h * H + i] = ((o[i] * s) * gamma[i]) * sigmoid(z[i]);
        }
    if (state) std::memcpy(state, S.data(), S.size() * 4);
    return 0;
}
