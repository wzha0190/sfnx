// Native Q4_K token and Q5_0 n-gram rows. No requantization.
#pragma once

#include <cstdint>
#include <cstring>

namespace fnx::q35 {

template <class Half>
inline void q5_0_row(const uint8_t* src, float* dst, int n, Half half) {
    for (int b = 0; b < n / 32; ++b, src += 22, dst += 32) {
        uint16_t dh;
        uint32_t hi;
        std::memcpy(&dh, src, sizeof dh);
        std::memcpy(&hi, src + 2, sizeof hi);
        const float d = half(dh);
        for (int i = 0; i < 16; ++i) {
            dst[i] = d * (int((src[6 + i] & 15u) | ((hi >> i & 1u) << 4)) - 16);
            dst[i + 16] = d * (int((src[6 + i] >> 4) | ((hi >> (i + 16) & 1u) << 4)) - 16);
        }
    }
}

template <class Half>
inline void q4_k_row(const uint8_t* src, float* dst, int n, Half half) {
    for (int b = 0; b < n / 256; ++b, src += 144, dst += 256) {
        uint16_t dh, mh;
        std::memcpy(&dh, src, sizeof dh);
        std::memcpy(&mh, src + 2, sizeof mh);
        const float d = half(dh), m = half(mh);
        const uint8_t* s = src + 4;
        for (int g = 0; g < 8; ++g) {
            const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            const float gd = d * sc, gm = m * mn;
            const uint8_t* q = src + 16 + (g / 2) * 32;
            for (int i = 0; i < 32; ++i)
                dst[g * 32 + i] = gd * ((q[i] >> (4 * (g % 2))) & 15) - gm;
        }
    }
}

}  // namespace fnx::q35
