// glibc 2.39 expf and log1pf, as the pinned CPU reference evaluates them on RM400, for host and
// CUDA code. Sources: sysdeps/ieee754/flt-32/e_expf.c with e_exp2f_data.c (the x86_64 FMA ifunc
// build contracts the polynomial) and s_log1pf.c (fdlibm). Every contraction is explicit; build
// with -ffp-contract=off / -fmad=false. Exhaustively compared with the host libm (q35_glibc_check).
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define Q35_MATH_HD __host__ __device__
#else
#define Q35_MATH_HD
#endif

namespace fnx::q35::glibc {

Q35_MATH_HD inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
Q35_MATH_HD inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
Q35_MATH_HD inline uint64_t d2u(double f) { uint64_t u; std::memcpy(&u, &f, 8); return u; }
Q35_MATH_HD inline double u2d(uint64_t u) { double f; std::memcpy(&f, &u, 8); return f; }

#ifdef __CUDA_ARCH__
#define Q35_FMA(a, b, c) __fma_rn(a, b, c)
#else
#define Q35_FMA(a, b, c) __builtin_fma(a, b, c)
#endif

// Runtime indexing a function-local constexpr array in nvcc puts 256
// bytes on each thread's stack. Keep the immutable lookup in device memory.
#if defined(__CUDA_ARCH__)
static __device__ const uint64_t exp2_data[32] = {
#else
inline constexpr uint64_t exp2_data[32] = {
#endif
        0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
        0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
        0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
        0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
        0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
        0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
        0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

template <bool Contract = true>
Q35_MATH_HD inline float expf(float x) {
    constexpr double shift = 0x1.8p+52, invln2n = 0x1.71547652b82fep+0 * 32;
    constexpr double c0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32, c1 = 0x1.ebfce50fac4f3p-3 / 32 / 32,
                     c2 = 0x1.62e42ff0c52d6p-1 / 32;
    const uint32_t abstop = (f2u(x) >> 20) & 0x7ff;
    if (abstop >= (f2u(88.0f) >> 20)) {
        if (f2u(x) == f2u(-__builtin_inff())) return 0.0f;
        if (abstop >= (f2u(__builtin_inff()) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return __builtin_inff();
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = x;
    double z = invln2n * xd;
    double kd = z + shift;
    const uint64_t ki = d2u(kd);
    kd -= shift;
    // The FMA ifunc build contracts z - kd with the product above: r = fma(InvLn2N, x, -kd).
    const double r = Contract ? Q35_FMA(invln2n, xd, -kd) : z - kd;
    uint64_t t = exp2_data[ki % 32];
    t += ki << (52 - 5);
    const double s = u2d(t);
    double y;
    if constexpr (Contract) {
        z = Q35_FMA(c0, r, c1);
        const double r2 = r * r;
        y = Q35_FMA(c2, r, 1.0);
        y = Q35_FMA(z, r2, y);
    } else {
        z = c0 * r + c1;
        const double r2 = r * r;
        y = c2 * r + 1.0;
        y = z * r2 + y;
    }
    y = y * s;
    return (float) y;
}

Q35_MATH_HD inline float log1pf(float x) {
    constexpr float ln2_hi = 6.9313812256e-01f, ln2_lo = 9.0580006145e-06f;
    constexpr float Lp1 = 6.6666668653e-01f, Lp2 = 4.0000000596e-01f, Lp3 = 2.8571429849e-01f,
                    Lp4 = 2.2222198546e-01f, Lp5 = 1.8183572590e-01f, Lp6 = 1.5313838422e-01f,
                    Lp7 = 1.4798198640e-01f;
    float hfsq, f = 0, c = 0, s, z, R, u;
    int32_t k = 1, hu = 0;
    const int32_t hx = (int32_t) f2u(x), ax = hx & 0x7fffffff;
    if (hx < 0x3ed413d7) {
        if (ax >= 0x3f800000) {
            if (x == -1.0f) return -__builtin_inff();
            return __builtin_nanf("");
        }
        if (ax < 0x31000000) {
            if (ax < 0x24800000) return x;
            return x - x * x * 0.5f;
        }
        if (hx > 0 || hx <= (int32_t) 0xbe95f61f) { k = 0; f = x; hu = 1; }
    }
    if (hx >= 0x7f800000) return x + x;
    if (k != 0) {
        if (hx < 0x5a000000) {
            u = 1.0f + x;
            hu = (int32_t) f2u(u);
            k = (hu >> 23) - 127;
            c = (k > 0) ? 1.0f - (u - x) : x - (u - 1.0f);
            c /= u;
        } else {
            u = x;
            hu = (int32_t) f2u(u);
            k = (hu >> 23) - 127;
            c = 0;
        }
        hu &= 0x007fffff;
        if (hu < 0x3504f7) {
            u = u2f((uint32_t) hu | 0x3f800000);
        } else {
            k += 1;
            u = u2f((uint32_t) hu | 0x3f000000);
            hu = (0x00800000 - hu) >> 2;
        }
        f = u - 1.0f;
    }
    hfsq = 0.5f * f * f;
    if (hu == 0) {
        if (f == 0.0f) {
            if (k == 0) return 0.0f;
            c += k * ln2_lo;
            return k * ln2_hi + c;
        }
        R = hfsq * (1.0f - 0.66666666666666666f * f);
        if (k == 0) return f - R;
        return k * ln2_hi - ((R - (k * ln2_lo + c)) - f);
    }
    s = f / (2.0f + f);
    z = s * s;
    R = z * (Lp1 + z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))));
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    return k * ln2_hi - ((hfsq - (s * (hfsq + R) + (k * ln2_lo + c))) - f);
}

}  // namespace fnx::q35::glibc

#undef Q35_FMA
#undef Q35_MATH_HD
