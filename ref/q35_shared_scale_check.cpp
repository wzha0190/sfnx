// Run only inside an exclusive window. Validate peer-read Q8_K fields
// against original-column blocks; this program does not load the model.
#include "q35_shared_scale.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using fnx::q35::Q8KExtremum;
constexpr int K = 256, C = 3;
struct Block {
    float scale;
    int8_t code[K];
    int16_t sum[K / 16];
};
static_assert(sizeof(Block) == 292);

void ck(cudaError_t r) {
    if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    return p;
}

template<class T>
void upload(T* dev, const std::vector<T>& data) {
    ck(cudaMemcpy(dev, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template<class T>
void read(std::ifstream& stream, T* data, size_t n) {
    if (!stream.read(reinterpret_cast<char*>(data), n * sizeof(T)))
        throw std::runtime_error("truncated Q8_K fixture");
}

struct Card {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    float* x = nullptr;
    uint8_t* local = nullptr;
    uint8_t* peers = nullptr;
    Q8KExtremum* extrema = nullptr;
    Q8KExtremum* merged = nullptr;
    Block* q = nullptr;
    uint8_t* weight = nullptr;
    float* y = nullptr;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: q35_shared_scale_check FIXTURE");
    std::ifstream f(argv[1], std::ios::binary);
    char magic[4];
    uint32_t rows = 0, width = 0;
    read(f, magic, sizeof magic);
    read(f, &rows, 1);
    read(f, &width, 1);
    const bool complete = !std::memcmp(magic, "Q8SP", sizeof magic);
    if ((!complete && std::memcmp(magic, "Q8SX", sizeof magic)) || rows < 1 || rows > 512 || width != 4096)
        throw std::runtime_error("unexpected Q8_K fixture");
    const int nb = int(width / K), count = int(rows * nb);
    std::vector<uint8_t> owner(width);
    std::vector<float> input(rows * width);
    std::vector<Block> expected(count);
    read(f, owner.data(), owner.size());
    read(f, input.data(), input.size());
    read(f, expected.data(), expected.size());
    uint32_t cols = 0;
    std::vector<uint8_t> w;
    std::vector<float> ref;
    if (complete) {
        read(f, &cols, 1);
        if (cols != 2048) throw std::runtime_error("unexpected output projection width");
        w.resize(cols * nb * 144);
        ref.resize(cols * rows);
        read(f, w.data(), w.size());
        read(f, ref.data(), ref.size());
    }
    if (f.peek() != EOF) throw std::runtime_error("unexpected trailing bytes");
    for (auto v : owner) if (v >= C) throw std::runtime_error("invalid ownership");
    if (complete)
        for (uint32_t i = 0; i < width; ++i)
            if (owner[i] != owner[i / K * K]) throw std::runtime_error("fixture splits a complete block");

    int n_gpu = 0;
    ck(cudaGetDeviceCount(&n_gpu));
    if (n_gpu != C) throw std::runtime_error("exactly three visible cards required");
    std::array<Card, C> cards;
    for (int c = 0; c < C; ++c) {
        ck(cudaSetDevice(c));
        cudaDeviceProp p{};
        ck(cudaGetDeviceProperties(&p, c));
        if (p.major != 7 || p.minor != 0) throw std::runtime_error("SM70 required");
        for (int other = 0; other < C; ++other) {
            if (other == c) continue;
            int peer = 0;
            ck(cudaDeviceCanAccessPeer(&peer, c, other));
            if (!peer) throw std::runtime_error("peer link unavailable");
            ck(cudaDeviceEnablePeerAccess(other, 0));
        }
        auto& a = cards[c];
        ck(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
        ck(cudaEventCreateWithFlags(&a.ready, cudaEventDisableTiming));
        a.x = alloc<float>(input.size());
        a.local = alloc<uint8_t>(width);
        a.peers = alloc<uint8_t>(nb);
        a.extrema = alloc<Q8KExtremum>(count);
        a.merged = alloc<Q8KExtremum>(count);
        a.q = alloc<Block>(count);
        std::vector<uint8_t> mask(width), sources(nb);
        for (uint32_t i = 0; i < width; ++i) {
            mask[i] = owner[i] == c;
            if (owner[i] == (c + 1) % C) sources[i / K] |= 1;
            if (owner[i] == (c + 2) % C) sources[i / K] |= 2;
        }
        // The kernel must not read unowned values, even if a peer's value
        // in another host fixture column is large.
        upload(a.x, input);
        upload(a.local, mask);
        upload(a.peers, sources);
        if (complete) {
            // Use the same original-row blocks as the full CPU dot. Zeros
            // mask inactive blocks here; deployment would pack just its own.
            a.weight = alloc<uint8_t>(w.size());
            a.y = alloc<float>(ref.size());
            upload(a.weight, w);
        }
    }

    auto run = [&](int n, int reps, bool peer) {
        const auto start = std::chrono::steady_clock::now();
        for (int attempt = 0; attempt < reps; ++attempt) {
            for (int c = 0; c < C; ++c) {
                auto& a = cards[c];
                ck(cudaSetDevice(c));
                ck(q35_collect_q8k_extrema(a.x, a.local, a.extrema, n, nb, a.stream));
                if (peer) ck(cudaEventRecord(a.ready, a.stream));
            }
            for (int c = 0; c < C; ++c) {
                auto& a = cards[c];
                ck(cudaSetDevice(c));
                if (peer) {
                    auto& b = cards[(c + 1) % C];
                    auto& d = cards[(c + 2) % C];
                    ck(cudaStreamWaitEvent(a.stream, b.ready, 0));
                    ck(cudaStreamWaitEvent(a.stream, d.ready, 0));
                    ck(q35_combine_q8k_extrema(a.extrema, b.extrema, d.extrema, a.peers, a.merged, n, nb, a.stream));
                }
                ck(q35_quantize_q8k_masked(a.x, a.local, peer ? a.merged : a.extrema, a.q, n, nb, a.stream));
            }
            // Prevent overwriting a source while a peer reads it on the
            // next iteration, and measure end-to-end completion.
            for (int c = 0; c < C; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaStreamSynchronize(cards[c].stream));
            }
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
    };

    run(count, 1, !complete);
    std::vector<Block> local(count);
    for (int c = 0; c < C; ++c) {
        ck(cudaSetDevice(c));
        ck(cudaMemcpy(local.data(), cards[c].q, local.size() * sizeof(Block), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i) {
            const auto& b = local[i];
            const auto& want = expected[i];
            const bool has_block = owner[(i % nb) * K] == c;
            const float zero = 0.f;
            const float* ref_scale = complete && !has_block ? &zero : &want.scale;
            if (std::memcmp(&b.scale, ref_scale, sizeof(float)))
                throw std::runtime_error("Q8_K F32 scale bytes differ");
            for (int s = 0; s < K / 16; ++s) {
                int sum = 0;
                for (int j = s * 16; j < (s + 1) * 16; ++j) {
                    int code = owner[(i % nb) * K + j] == c ? want.code[j] : 0;
                    sum += code;
                    if (b.code[j] != code) throw std::runtime_error("Q8_K code bytes differ");
                }
                if (b.sum[s] != sum) throw std::runtime_error("Q8_K masked sums differ");
            }
        }
    }
    std::printf("exact canonical Q8_K scales, owned codes, and masked sums: %u rows, %d cards\n", rows, C);
    if (complete) {
        std::vector<double> combined(ref.size());
        std::vector<float> branch(ref.size());
        for (int c = 0; c < C; ++c) {
            ck(cudaSetDevice(c));
            auto& a = cards[c];
            ck(q35_project_q8k_native(a.weight, a.q, a.y, nb, cols, rows, true, a.stream));
            ck(cudaStreamSynchronize(a.stream));
            ck(cudaMemcpy(branch.data(), a.y, branch.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < branch.size(); ++i) combined[i] += branch[i];
        }
        double diff = 0, norm = 0, max = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = combined[i] - ref[i];
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite block projection");
            diff += d * d;
            norm += double(ref[i]) * ref[i];
            max = std::max(max, std::abs(d));
        }
        const double relative = std::sqrt(diff / norm);
        std::printf("Q4_K projection on original complete blocks: relative L2 %.9g, max abs %.9g\n", relative, max);
        if (relative > 2e-6 || max > 2e-5)
            throw std::runtime_error("block projection differs from pinned CPU dot beyond the diagnostic limit");
    }
    // Dispatch/control overhead is included in both series; not API speed.
    if (!complete) {
        run(nb, 8, false);
        run(nb, 8, true);
        const double a1 = run(nb, 200, false), b1 = run(nb, 200, true), a2 = run(nb, 200, false);
        std::printf("single-row host-wall us, local %.3f peer %.3f local-repeat %.3f (200 each)\n", a1, b1, a2);
    }
    for (int c = 0; c < C; ++c) {
        ck(cudaSetDevice(c));
        auto& a = cards[c];
        ck(cudaStreamDestroy(a.stream));
        ck(cudaEventDestroy(a.ready));
        ck(cudaFree(a.x));
        ck(cudaFree(a.local));
        ck(cudaFree(a.peers));
        ck(cudaFree(a.extrema));
        ck(cudaFree(a.merged));
        ck(cudaFree(a.q));
        if (a.weight) ck(cudaFree(a.weight));
        if (a.y) ck(cudaFree(a.y));
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "q35_shared_scale_check: %s\n", e.what());
    return 1;
}
