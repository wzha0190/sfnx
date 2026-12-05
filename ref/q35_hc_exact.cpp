// Scalar replica of the pinned CPU hyper-connection read (q35_cpu_gdn.cpp: q35_cpu_hc), including
// the width-dependent BF16 matmul path. Built with -ffp-contract=off. Q35_HC_FMA=1 contracts the gated sum.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" float q35_vec_dot_bf16(int n, const uint16_t* x, const uint16_t* y);
extern "C" float q35_tinyblas_bf16(int k, const uint16_t* a, const uint16_t* b);
extern "C" void q35_bf16_round(const float* x, uint16_t* y, int n);

namespace {
constexpr int H = 2048, S = 4, D = H * S, R = 256;

float v_expf(float x) {
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    auto flt = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    const float r = 0x1.8p23f, z = std::fma(x, 0x1.715476p+0f, r), n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = bits(z) << 23;
    const float k = flt(e + bits(1.0f));
    const float u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, 0x1.ffffecp-1f * b);
    if (!(std::fabs(n) > 126.f)) return std::fma(j, k, k);
    const uint32_t g = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = flt(g + 0x7f000000u), s2 = flt(e - g);
    if (std::fabs(n) > 192.f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}

float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    return 1.0f / std::sqrt(mean + eps);
}

// BF16 weight rows [out][k] times BF16-rounded activation rows, by the CPU's width rule
void bf16_mm(const uint16_t* w, int out, int k, const float* x, int rows, float* y, int ldy) {
    std::vector<uint16_t> xb((size_t) rows * k);
    for (int r = 0; r < rows; ++r) q35_bf16_round(x + (size_t) r * k, &xb[(size_t) r * k], k);
    #pragma omp parallel for if(rows >= 8) schedule(static)
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < out; ++o)
            y[(size_t) r * ldy + o] = rows == 1 ? q35_vec_dot_bf16(k, w + (size_t) o * k, &xb[0])
                                                : q35_tinyblas_bf16(k, w + (size_t) o * k, &xb[(size_t) r * k]);
}
}  // namespace

extern "C" int q35_hc_exact(int rows, float eps, const float* residual, const float* gamma,
                            const uint16_t* down, const uint16_t* up, bool head, float* mixed, float* inject) {
    const bool fma_sum = std::getenv("Q35_HC_FMA") && std::atoi(std::getenv("Q35_HC_FMA"));
    const int nd = R + (head ? 0 : S);
    std::vector<float> x((size_t) rows * D), di((size_t) rows * nd), lo((size_t) rows * R), gate((size_t) rows * D);
    for (int t = 0; t < rows; ++t)
        for (int s = 0; s < S; ++s) {
            const float* in = residual + (size_t) t * D + s * H;
            const float sc = rms_scale(in, H, eps);
            for (int i = 0; i < H; ++i) x[(size_t) t * D + s * H + i] = (in[i] * sc) * gamma[s * H + i];
        }
    bf16_mm(down, nd, D, x.data(), rows, di.data(), nd);
    for (auto& v : di) v = v * (1.0f / S);
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < R; ++i) {
            const float v = di[(size_t) t * nd + i];
            lo[(size_t) t * R + i] = v / (1.f + v_expf(0.f - v));
        }
    bf16_mm(up, D, R, lo.data(), rows, gate.data(), D);
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < H; ++i) {
            float sum = 0.f;
            if (head) {
                // head: y = x * sigmoid(gate); sum the four stream views in order, then scale
                float acc = x[(size_t) t * D + i] * (1.0f / (1.0f + std::exp(-gate[(size_t) t * D + i])));
                for (int s = 1; s < S; ++s)
                    acc = acc + x[(size_t) t * D + s * H + i] * (1.0f / (1.0f + std::exp(-gate[(size_t) t * D + s * H + i])));
                mixed[(size_t) t * H + i] = acc * (1.0f / S);
                continue;
            }
            for (int s = 0; s < S; ++s) {
                const float xv = x[(size_t) t * D + s * H + i];
                const float wv = 1.0f / (1.0f + std::exp(-gate[(size_t) t * D + s * H + i]));
                sum = fma_sum ? std::fma(xv, wv, sum) : sum + xv * wv;
            }
            mixed[(size_t) t * H + i] = (1.0f / S) * sum;
        }
    if (!head)
        for (int t = 0; t < rows; ++t) std::memcpy(inject + t * S, &di[(size_t) t * nd + R], S * sizeof(float));
    return 0;
}
