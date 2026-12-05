// Scalar replicas of the pinned x86 AVX2 float paths: ggml_vec_dot_bf16 / ggml_vec_dot_f32 (one
// activation row) and llamafile tinyBLAS<8, __m256> (two or more rows). Built with -ffp-contract=off.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
float bf(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }

// ggml_compute_fp32_to_bf16: round to nearest even, quiet NaN
uint16_t to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return uint16_t((u >> 16) | 64);
    return uint16_t((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}

// tinyBLAS hsum(__m256): (x0+x4)+(x2+x6) + ((x1+x5)+(x3+x7))
float hsum8(const float* a) {
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = a[i + 4] + a[i];
    return (r[0] + r[2]) + (r[1] + r[3]);
}
}  // namespace

extern "C" void q35_bf16_round(const float* x, uint16_t* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = to_bf16(x[i]);
}

// ggml_vec_dot_bf16, AVX2 branch: four 8-lane accumulators, step 32; GCC contracts mul+add to FMA
extern "C" float q35_vec_dot_bf16(int n, const uint16_t* x, const uint16_t* y) {
    float c[4][8] = {};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l)
                c[a][l] = std::fma(bf(x[i + 8 * a + l]), bf(y[i + 8 * a + l]), c[a][l]);
    float s[8];
    for (int l = 0; l < 8; ++l) s[l] = (c[0][l] + c[2][l]) + (c[1][l] + c[3][l]);
    float g[4];
    for (int l = 0; l < 4; ++l) g[l] = s[l + 4] + s[l];
    double sumf = (double) ((g[0] + g[2]) + (g[1] + g[3]));
    for (; i < n; ++i) sumf += (double) (bf(x[i]) * bf(y[i]));
    return (float) sumf;
}

// ggml_vec_dot_f32, AVX2: four 8-lane FMA accumulators, GGML_F32x8_REDUCE, scalar leftovers
extern "C" float q35_vec_dot_f32(int n, const float* x, const float* y) {
    float c[4][8] = {};
    const int np = n & ~31;
    for (int i = 0; i < np; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l) c[a][l] = std::fma(x[i + 8 * a + l], y[i + 8 * a + l], c[a][l]);
    for (int l = 0; l < 8; ++l) { c[0][l] = c[0][l] + c[2][l]; c[1][l] = c[1][l] + c[3][l]; }
    for (int l = 0; l < 8; ++l) c[0][l] = c[0][l] + c[1][l];
    float t[4];
    for (int l = 0; l < 4; ++l) t[l] = c[0][l] + c[0][l + 4];
    float sumf = (t[0] + t[1]) + (t[2] + t[3]);
    for (int i = np; i < n; ++i) sumf += x[i] * y[i];
    return sumf;
}

// tinyBLAS<8, __m256> output (i, j): one 8-lane FMA accumulator over k, then hsum
extern "C" float q35_tinyblas_bf16(int k, const uint16_t* a, const uint16_t* b) {
    float c[8] = {};
    for (int l = 0; l + 8 <= k; l += 8)
        for (int z = 0; z < 8; ++z) c[z] = std::fma(bf(a[l + z]), bf(b[l + z]), c[z]);
    return hsum8(c);
}

extern "C" float q35_tinyblas_f32(int k, const float* a, const float* b) {
    float c[8] = {};
    for (int l = 0; l + 8 <= k; l += 8)
        for (int z = 0; z < 8; ++z) c[z] = std::fma(a[l + z], b[l + z], c[z]);
    return hsum8(c);
}
