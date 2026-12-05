// Scalar replica of the pinned CPU dense attention (q35_cpu_gdn.cpp: q35_cpu_attn) for the
// single-chunk Flash Attention path (fewer than 64 query rows, fewer than 512 KV rows).
// Built with -ffp-contract=off -mf16c.
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int D = 256, NQ = 16, NK = 2, ROT = 64;

uint16_t f16(float x) { return _cvtss_sh(x, 0); }
float f32(uint16_t h) { return _cvtsh_ss(h); }

float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    return 1.0f / std::sqrt(mean + eps);
}

// ggml_vec_dot_f16_f32 (AVX2/F16C): K is F16, Q stays F32 (the F16 vec_dot_type is F32 at this
// llama.cpp pin). Four 8-lane FMA accumulators, (a0 + a1) + (a2 + a3), then (r0 + r2) + (r1 + r3).
float dot_f16_f32(const uint16_t* x, const float* y, int n) {
    float c[4][8] = {};
    for (int i = 0; i < n; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l) c[a][l] = std::fma(f32(x[i + 8 * a + l]), y[i + 8 * a + l], c[a][l]);
    float acc[8], r[4];
    for (int l = 0; l < 8; ++l) acc[l] = (c[0][l] + c[1][l]) + (c[2][l] + c[3][l]);
    for (int l = 0; l < 4; ++l) r[l] = acc[l] + acc[l + 4];
    return (r[0] + r[2]) + (r[1] + r[3]);
}

void norm_rope(float* x, const float* w, float eps, int pos, float theta_scale) {
    const float s = rms_scale(x, D, eps);
    for (int i = 0; i < D; ++i) x[i] = (x[i] * s) * w[i];
    static const int variant = std::getenv("Q35_ROPE_VARIANT") ? std::atoi(std::getenv("Q35_ROPE_VARIANT")) : 0;
    float theta = (float) pos;
    for (int p = 0; p < ROT / 2; ++p) {
        const float c = std::cos(theta), sn = std::sin(theta);
        // 0: NEOX pairs in the first 64 dims; 1: NEOX pairs in the last 64; 2: adjacent pairs, first 64
        const int a = variant == 1 ? D - ROT + p : variant == 2 ? 2 * p : p;
        const int b = variant == 2 ? 2 * p + 1 : a + ROT / 2;
        const float x0 = x[a], x1 = x[b];
        // rotate_pairs is contracted in the pinned build (checked against ggml_rope_multi)
        x[a] = std::fma(x0, c, -(x1 * sn));
        x[b] = std::fma(x0, sn, x1 * c);
        theta *= theta_scale;
    }
}
}  // namespace

extern "C" int q35_attn_exact(int rows, int kv_rows, float eps, float base, float scale, const float* qg,
                              const float* k, const float* v, const float* q_norm, const float* k_norm, float* output) {
    if (rows < 1 || rows >= 64 || kv_rows < rows || kv_rows >= 512) return -1;
    const float theta_scale = std::pow(base, -2.0f / ROT);
    const int start = kv_rows - rows;
    std::vector<uint16_t> kh((size_t) kv_rows * NK * D), vh((size_t) kv_rows * NK * D);
    std::vector<float> tmp(D);
    for (int j = 0; j < kv_rows; ++j)
        for (int h = 0; h < NK; ++h) {
            std::memcpy(tmp.data(), k + ((size_t) j * NK + h) * D, D * 4);
            norm_rope(tmp.data(), k_norm, eps, j, theta_scale);
            for (int i = 0; i < D; ++i) {
                kh[((size_t) j * NK + h) * D + i] = f16(tmp[i]);
                vh[((size_t) j * NK + h) * D + i] = f16(v[((size_t) j * NK + h) * D + i]);
            }
        }
    std::vector<float> qh(D);
    std::vector<float> acc(D);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < NQ; ++h) {
            const float* src = qg + ((size_t) r * NQ + h) * 2 * D;
            std::memcpy(tmp.data(), src, D * 4);
            norm_rope(tmp.data(), q_norm, eps, start + r, theta_scale);
            std::memcpy(qh.data(), tmp.data(), D * 4);
            const int kvh = h / (NQ / NK);
            float S = 0.f, M = -INFINITY;
            std::fill(acc.begin(), acc.end(), 0.f);
            for (int j = 0; j <= start + r; ++j) {
                float s = dot_f16_f32(&kh[((size_t) j * NK + kvh) * D], qh.data(), D);
                s = s * scale;
                s += 0.0f;
                const float Mold = M;
                float ms = 1.0f, vs = 1.0f;
                if (s > M) {
                    M = s;
                    ms = std::exp(Mold - M);
                    for (auto& a : acc) a = a * ms;
                } else {
                    vs = std::exp(s - M);
                }
                const uint16_t* vv = &vh[((size_t) j * NK + kvh) * D];
                for (int i = 0; i < D; ++i) acc[i] = std::fma(f32(vv[i]), vs, acc[i]);
                S = std::fma(S, ms, vs);  // contracted in the pinned build
            }
            const float inv = S == 0.0f ? 0.0f : 1.0f / S;
            for (int i = 0; i < D; ++i) {
                const float gate = src[D + i];
                output[((size_t) r * NQ + h) * D + i] = (acc[i] * inv) * (1.0f / (1.0f + std::exp(-gate)));
            }
        }
    return 0;
}
