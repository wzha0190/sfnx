// Scalar replicas of the pinned AVX2 ggml_vec_dot_q4_K_q8_K and ggml_vec_dot_q6_K_q8_K.
// Integer lane sums are exact in any order; only the eight float lanes, their FMA order across
// blocks and the final horizontal sum have to follow the AVX2 code. Built with -ffp-contract=off.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../src/q35_quant.hpp"

namespace {
constexpr int QK = 256;
struct Q8K { float d; int8_t qs[QK]; int16_t bsums[QK / 16]; };
static_assert(sizeof(Q8K) == 292);

float half(const uint8_t* p) {
    const uint16_t h = uint16_t(p[0] | p[1] << 8);
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = s;
        else { int k = -1; uint32_t mm = m; do { ++k; mm <<= 1; } while (!(mm & 1024)); u = s | (uint32_t(127 - 15 - k) << 23) | ((mm & 1023) << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}

// hsum_float_8: ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))
float hsum8(const float* a) {
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = a[i + 4] + a[i];
    const float x = r[0] + r[2], y = r[1] + r[3];
    return x + y;
}

void k4_scales(const uint8_t* s, int sc[8], int mn[8]) {
    for (int g = 0; g < 8; ++g) {
        sc[g] = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        mn[g] = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    }
}
}  // namespace

extern "C" float q35_dot_q4k(int n, const uint8_t* x, const Q8K* y) {
    float acc[8] = {}, accm[4] = {};
    for (int i = 0; i < n / QK; ++i) {
        const uint8_t* b = x + (size_t) i * 144;
        const float d = y[i].d * half(b), dmin = -y[i].d * half(b + 2);
        int sc[8], mn[8];
        k4_scales(b + 4, sc, mn);
        int q8s[8];
        for (int k = 0; k < 8; ++k) q8s[k] = y[i].bsums[2 * k] + y[i].bsums[2 * k + 1];
        for (int m = 0; m < 4; ++m)
            accm[m] = std::fma(dmin, float(mn[2 * m] * q8s[2 * m] + mn[2 * m + 1] * q8s[2 * m + 1]), accm[m]);
        int lane[8] = {};
        const uint8_t* q4 = b + 16;
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 8; ++l)
                for (int t = 4 * l; t < 4 * l + 4; ++t) {
                    lane[l] += sc[2 * j] * (q4[32 * j + t] & 15) * y[i].qs[64 * j + t];
                    lane[l] += sc[2 * j + 1] * (q4[32 * j + t] >> 4) * y[i].qs[64 * j + 32 + t];
                }
        for (int l = 0; l < 8; ++l) acc[l] = std::fma(d, float(lane[l]), acc[l]);
    }
    const float m = (accm[0] + accm[2]) + (accm[1] + accm[3]);
    return hsum8(acc) + m;
}

extern "C" float q35_dot_q6k(int n, const uint8_t* x, const Q8K* y) {
    float acc[8] = {};
    for (int i = 0; i < n / QK; ++i) {
        const uint8_t* b = x + (size_t) i * 210;
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const float d = y[i].d * half(b + 208);
        int lane[8] = {};
        for (int l = 0; l < 8; ++l)
            lane[l] -= 32 * (y[i].bsums[2 * l] * sc[2 * l] + y[i].bsums[2 * l + 1] * sc[2 * l + 1]);
        int is = 0;
        for (int j = 0; j < 2; ++j) {
            const uint8_t *l1 = ql + 64 * j, *l2 = ql + 64 * j + 32, *h = qh + 32 * j;
            const int8_t* q8 = y[i].qs + 128 * j;
            for (int t = 0; t < 32; ++t) {
                const int v0 = (l1[t] & 15) | ((h[t] & 3) << 4);
                const int v1 = (l2[t] & 15) | (((h[t] >> 2) & 3) << 4);
                const int v2 = (l1[t] >> 4) | (((h[t] >> 4) & 3) << 4);
                const int v3 = (l2[t] >> 4) | (((h[t] >> 6) & 3) << 4);
                const int s = t / 16;  // get_scale_shuffle: bytes 0-15 use scale is, 16-31 use is + 1
                lane[t / 4] += sc[is + 0 + s] * v0 * q8[t] + sc[is + 2 + s] * v1 * q8[32 + t] +
                               sc[is + 4 + s] * v2 * q8[64 + t] + sc[is + 6 + s] * v3 * q8[96 + t];
            }
            is += 8;
        }
        for (int l = 0; l < 8; ++l) acc[l] = std::fma(d, float(lane[l]), acc[l]);
    }
    return hsum8(acc);
}

// ggml-cpu/tiled AVX2 epilogue: reduce all integer lanes in a K block before
// multiplying by the weight scale, then FMA the activation scale into the output.
extern "C" float q35_tiled_q6k(int n, const uint8_t* x, const Q8K* y) {
    float acc = 0;
    for (int b = 0; b < n / QK; ++b) {
        const uint8_t* block = x + size_t(b) * 210;
        int sum = 0;
        for (int i = 0; i < QK; ++i) {
            const auto q = fnx::q35::q6_k_components(block, i);
            sum += q.scale * q.code * y[b].qs[i];
        }
        acc = std::fma(half(block + 208) * float(sum), y[b].d, acc);
    }
    return acc;
}
