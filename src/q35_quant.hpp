// Decode one value of an original GGUF K block, with FP32 products before the
// caller's optional FP16 conversion. Shared by the reference check and CUDA prefill.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define Q35_QUANT_HD __host__ __device__
#else
#define Q35_QUANT_HD
#endif

namespace fnx::q35 {

Q35_QUANT_HD constexpr uint16_t le16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }

struct Q8KBlock {
    float scale;
    int8_t codes[256];
    int16_t sums[16];
};
static_assert(sizeof(Q8KBlock) == 292);

// The Q8_K scale is based on the signed extremum, not just its magnitude.
// Keep the original column for ties when merging results from different cards.
struct Q8KExtremum {
    float value;
    int column;
};

// Integer terms are independent of the activation scale and sum exactly
// across sparse owners of a block. Apply its original scales after the merge.
struct Q8KDotTerms {
    int product = 0;
    int offset = 0;

    Q35_QUANT_HD constexpr Q8KDotTerms& operator+=(Q8KDotTerms other) {
        product += other.product;
        offset += other.offset;
        return *this;
    }
};

Q35_QUANT_HD constexpr Q8KExtremum merge_q8k_extremum(Q8KExtremum a, Q8KExtremum b) {
    const float am = a.value < 0 ? -a.value : a.value, bm = b.value < 0 ? -b.value : b.value;
    return bm > am || (bm == am && b.column < a.column) ? b : a;
}

struct KValue { int scale, code, min; };

Q35_QUANT_HD constexpr KValue q4_k_components(const uint8_t* p, int i) {
    const auto* s = p + 4;
    const int g = i / 32;
    const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const int q = (p[16 + g / 2 * 32 + i % 32] >> (4 * (g % 2))) & 15;
    return {sc, q, mn};
}

Q35_QUANT_HD constexpr KValue q6_k_components(const uint8_t* p, int i) {
    const int lane = i % 32, quarter = (i / 32) % 4, group = i / 128;
    const unsigned lo = (p[group * 64 + (quarter % 2) * 32 + lane] >> (quarter / 2 * 4)) & 15;
    const unsigned hi = (p[128 + group * 32 + lane] >> (quarter * 2)) & 3;
    const int q = int(lo | hi << 4) - 32, sc = int(int8_t(p[192 + i / 16]));
    return {sc, q, 0};
}

Q35_QUANT_HD constexpr Q8KDotTerms q8k_terms(KValue v, int act) {
    return {v.scale * v.code * act, v.min * act};
}

template <class Half>
Q35_QUANT_HD inline float q4_k_value(const uint8_t* p, int i, Half half) {
    const auto v = q4_k_components(p, i);
    return half(le16(p)) * v.scale * v.code - half(le16(p + 2)) * v.min;
}

template <class Half>
Q35_QUANT_HD inline float q6_k_value(const uint8_t* p, int i, Half half) {
    const auto v = q6_k_components(p, i);
    return half(le16(p + 208)) * v.scale * v.code;
}

}  // namespace fnx::q35

#undef Q35_QUANT_HD
