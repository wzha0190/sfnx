// Exhaustive host check: q35_glibc_math.hpp against this host's libm over every 32-bit float.
// NaN outputs compare as NaN; everything else bit for bit. CPU only.
#include "../src/q35_glibc_math.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

namespace g = fnx::q35::glibc;

int main() {
    const unsigned nth = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::atomic<uint64_t> bad_fma{0}, bad_plain{0}, bad_log{0};
    std::atomic<uint32_t> first_fma{0}, first_log{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nth; ++t)
        pool.emplace_back([&, t] {
            uint64_t bf = 0, bp = 0, bl = 0;
            for (uint64_t i = t; i <= 0xffffffffull; i += nth) {
                const float x = g::u2f((uint32_t) i);
                const float e = ::expf(x), l = ::log1pf(x);
                const float a = g::expf<true>(x), b = g::expf<false>(x), c = g::log1pf(x);
                auto same = [](float p, float q) { return (std::isnan(p) && std::isnan(q)) || g::f2u(p) == g::f2u(q); };
                if (!same(a, e)) { if (!bf++) first_fma = (uint32_t) i; }
                if (!same(b, e)) ++bp;
                if (!same(c, l)) { if (!bl++) first_log = (uint32_t) i; }
            }
            bad_fma += bf; bad_plain += bp; bad_log += bl;
        });
    for (auto& t : pool) t.join();
    std::printf("expf contracted mismatches %llu (first 0x%08x); plain %llu; log1pf mismatches %llu (first 0x%08x)\n",
                (unsigned long long) bad_fma.load(), first_fma.load(), (unsigned long long) bad_plain.load(),
                (unsigned long long) bad_log.load(), first_log.load());
    return bad_fma || bad_log;
}
