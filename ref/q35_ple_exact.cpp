// Order-matched CPU replicas of PLE (including its 9-sample tail) and HC scatter.
// Build with -ffp-contract=off; the pinned identity HC scatter rounds its product before the add.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void q35_cpu_q4k_exact(int cols, int outputs, int rows, const void* weights,
                                  const float* input, float* output);
extern "C" float q35_cpu_silu_exact(float x);
extern "C" void q35_bf16_round(const float* x, uint16_t* y, int n);
extern "C" float q35_vec_dot_bf16(int n, const uint16_t* x, const uint16_t* y);

namespace {
constexpr int H = 2048, S = 4, D = H * S, K = 4, DILATION = 3, HIST = (K - 1) * DILATION;

void norm(const float* x, const float* weight, float eps, float* out) {
    double sum = 0;
    for (int i = 0; i < H; ++i) sum += double(x[i] * x[i]);
    const float scale = 1.0f / std::sqrt(float(sum / H) + eps);
    for (int i = 0; i < H; ++i) out[i] = (x[i] * scale) * weight[i];
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
}  // namespace

extern "C" int q35_cpu_ple(int rows, float eps, const float* residual, const float* embedding,
                           const void* kw, const void* vw, const void* conv,
                           const float* kg, const float* qg, const float* cg,
                           const float* initial, float* output, float* tail) {
    if (rows < 1 || rows > 512 || !(eps > 0)) return -1;
    const auto* kernel = static_cast<const uint16_t*>(conv);
    const int history_width = rows + HIST;
    std::vector<float> key(size_t(rows) * D), value(size_t(rows) * H), history(size_t(history_width) * D);
    q35_cpu_q4k_exact(H, D, rows, kw, embedding, key.data());
    q35_cpu_q4k_exact(H, H, rows, vw, embedding, value.data());

    if (initial)
        for (int c = 0; c < D; ++c)
            std::copy_n(initial + c * HIST, HIST, history.data() + c * history_width);

    float query[H], gated[H], normalized[H];
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < S; ++s) {
            const int offset = r * D + s * H;
            float* k = key.data() + offset;
            const float* x = residual + offset;
            const float* v = value.data() + r * H;
            norm(k, kg + s * H, eps, k);
            norm(x, qg + s * H, eps, query);
            double sum = 0;
            for (int i = 0; i < H; ++i) sum += double(k[i] * query[i]);
            const float score = float(sum) * (1.0f / std::sqrt(float(H)));
            const float sign = float((score > 0.0f) - (score < 0.0f));
            const float gate = sigmoid(sign * std::sqrt(std::max(std::fabs(score), 1e-6f)));
            for (int i = 0; i < H; ++i) gated[i] = v[i] * gate;
            norm(gated, cg + s * H, eps, normalized);

            for (int i = 0; i < H; ++i) {
                const int channel = s * H + i;
                float* samples = history.data() + channel * history_width + r;
                samples[HIST] = normalized[i];
                float window[K];
                for (int j = 0; j < K; ++j) window[j] = samples[j * DILATION];
                uint16_t rounded[K];
                q35_bf16_round(window, rounded, K);
                // Width 4 falls back to the scalar tail of the CPU BF16 dot.
                const float convolved = q35_vec_dot_bf16(K, kernel + channel * K, rounded);
                output[offset + i] = x[i] + (gated[i] + q35_cpu_silu_exact(convolved));
            }
        }
    }
    if (tail)
        for (int c = 0; c < D; ++c)
            std::copy_n(history.data() + c * history_width + rows, HIST, tail + c * HIST);
    return 0;
}

extern "C" int q35_cpu_scatter(int rows, const float* residual, const float* branch,
                               const float* inject, float* output) {
    if (rows < 1 || rows > 512) return -1;
    for (int r = 0; r < rows; ++r)
        for (int s = 0; s < S; ++s) {
            const int offset = r * D + s * H;
            const float scale = 2.0f * sigmoid(inject[r * S + s]);
            for (int i = 0; i < H; ++i)
                output[offset + i] = branch[r * H + i] * scale + residual[offset + i];
        }
    return 0;
}
