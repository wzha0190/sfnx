// CPU geometry/reduction checks; optionally validate publisher GGUF headers without loading weights.
#include "../src/q35_gguf.hpp"
#include "../src/model.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace fnx;
using namespace fnx::q35;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void split_test(const Split& s) {
    int nq[3] = {6, 5, 5};
    int ff_sizes[3] = {160, 160, 192};
    int kv_masks[3] = {1, 3, 2};
    std::array<int, query_heads> seen_q{};
    std::array<int, value_heads> seen_v{};
    std::array<int, ff> seen_ff{};
    std::array<int, key_heads> key_copies{};
    for (int c = 0; c < cards; ++c) {
        const auto q = s.query(c), kv = s.kv(c), k = s.key(c), f = s.ff_slice(c);
        check(q.size() == nq[c] && f.size() == ff_sizes[c], "unexpected card width");
        int kv_mask = 0;
        for (int h = kv.lo; h < kv.hi; ++h) kv_mask |= 1 << h;
        check(kv_mask == kv_masks[c], "unexpected KV dependencies");
        for (int h = q.lo; h < q.hi; ++h) {
            ++seen_q[h];
            check(s.query_owner(h) == c && kv.has(h / 8), "query missing KV group");
        }
        std::array<int, key_heads> writers{};
        int prev = -1;
        for (int h = 0; h < s.values(c).size(); ++h) {
            const int v = s.value_id(c, h), key = v % key_heads;
            check(v > prev && v < value_heads && s.value_owner(v) == c && k.has(key), "bad local V to K mapping");
            prev = v;
            ++seen_v[v];
            writers[key] += s.writes_key(c, h);
        }
        check(s.value_id(c, s.values(c).size()) == -1, "capacity used as live value heads");
        for (int h = 0; h < key_heads; ++h) {
            check(writers[h] == k.has(h), "wrong number of local key-history writers");
            key_copies[h] += k.has(h);
        }
        for (int i = f.lo; i < f.hi; ++i) ++seen_ff[i];
    }
    for (int n : seen_q) check(n == 1, "query overlap or gap");
    for (int n : seen_v) check(n == 1, "value overlap or gap");
    for (int n : seen_ff) check(n == 1, "FF overlap or gap");
    for (int k = 0; k < key_heads; ++k)
        check(key_copies[k] == 1 + (k == 5 && s.v[1] == 11), "unexpected replicated key");

    // Load the original K-block extents, mask unowned activations, and sum partials. Integer-valued
    // operands make even a single overlapped or skipped channel visible without floating tolerance.
    for (int block : {32, 256}) {
        int padded_channels = 0;
        for (int out = 0; out < 9; ++out) {
            const auto x = [](int i) { return 1 + i % 13; };
            const auto w = [out](int i) { return 1 + (i * 37 + out * 3) % 19; };
            int reduced = 0, ref = 0;
            for (int i = 0; i < ff; ++i) ref += x(i) * w(i);
            for (int c = 0; c < cards; ++c) {
                const auto live = s.ff_slice(c), blocks = s.ff_blocks(c, block);
                const int cap = blocks.size() * block, at = s.ff_at(c, block);
                check(at >= 0 && at + live.size() <= cap, "live FF past padded storage");
                if (!out) padded_channels += cap;
                for (int j = 0; j < cap; ++j) {
                    const int i = blocks.lo * block + j;
                    check(live.has(i) == (j >= at && j < at + live.size()), "bad FF input offset");
                    reduced += (live.has(i) ? x(i) : 0) * w(i);
                }
            }
            check(reduced == ref, "FF reduction did not reproduce the full row");
        }
        check(padded_channels == (block == 32 ? ff : 1024), "unexpected copied blocks");
    }
}

void rows_test() {
    std::array<int, (2 * key_heads + 2 * value_heads) * rec_dim> seen{};
    std::array<int, 2 * value_heads> ba{};
    for (int k = 0; k < key_heads; ++k)
        for (int i = 0; i < rec_dim; ++i) {
            ++seen.at(q_row(k) + i);
            ++seen.at(k_row(k) + i);
        }
    for (int v = 0; v < value_heads; ++v) {
        ++ba.at(beta_row(v));
        ++ba.at(alpha_row(v));
        for (int i = 0; i < rec_dim; ++i) {
            ++seen.at(v_row(v) + i);
            ++seen.at(z_row(v) + i);
        }
    }
    for (int n : seen) check(n == 1, "QKVZ row overlap or gap");
    for (int n : ba) check(n == 1, "beta/alpha row overlap or gap");
    check(k_row(0) == 2048 && v_row(0) == 4096 && z_row(0) == 8192 && alpha_row(0) == 32, "incorrect fused layout");
    check(balanced.values(0).size() == 11 && balanced.values(1).size() == 11 && balanced.values(2).size() == 10,
          "incorrect balanced value widths");
    check(whole_keys.values(0).size() == 12 && whole_keys.values(1).size() == 10 && whole_keys.values(2).size() == 10,
          "incorrect whole-key value widths");
    constexpr Split invalid{{0, 6, 12, 16}, {0, 11, 22, 32}, {0, 160, 321, 512}};
    static_assert(!auditable(invalid));
}

void ring_test() {
    // Simulate each hop and verify every wait consumes a written slot for the same global head.
    // A five-head owner leaves slot 5 untouched even though the grid and peer buffers have six slots.
    int in[3][2][Q_CARD_CAP] = {};
    constexpr int sentinel = -1;
    for (auto& card : in)
        for (auto& hop : card)
            for (int& slot : hop) slot = sentinel;
    const auto part = [](int from, int h) { return (from + 1) * (h + 1); };
    for (int step = 0; step < 2; ++step)
        for (int c = 0; c < cards; ++c) {
            const int owner = (c + 2 * cards - 1 - step) % cards;
            for (int slot = 0; slot < Q_CARD_CAP; ++slot) {
                if (slot >= qhead_count(owner)) continue;
                const int h = qhead_first(owner) + slot;
                const int prior = step ? in[c][step - 1][slot] : 0;
                check(prior != sentinel && qhead_owner(h) == owner, "ring waited on the wrong slot");
                in[(c + 1) % cards][step][slot] = prior + part(c, h);
            }
        }
    for (int c = 0; c < cards; ++c) {
        check(qhead_first(c) == balanced.query(c).lo && qhead_count(c) == balanced.query(c).size(),
              "kernel and loader query splits disagree");
        for (int slot = 0; slot < Q_CARD_CAP; ++slot) {
            const int h = qhead_first(c) + slot;
            if (slot < qhead_count(c)) {
                check(in[c][1][slot] + part(c, h) == 6 * (h + 1), "ring missed a contributor");
            } else {
                check(in[c][1][slot] == sentinel, "ring wrote padding for a short owner");
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1 && argc != 4) throw std::runtime_error("usage: q35_test [TRUNK_HEADER MTP_HEADER PROJECTOR_HEADER]");
        rows_test();
        split_test(balanced);
        split_test(whole_keys);
        ring_test();
        if (argc == 4) {
            const q35::Model roles[] = {q35::Model::trunk, q35::Model::mtp, q35::Model::projector};
            for (int i = 0; i < 3; ++i) {
                const Gguf g(argv[i + 1], Gguf::Read::HEADER);
                check(select(g) == roles[i], "unexpected GGUF identity");
                for (const auto& kv : g.tensors()) check(kv.second.data == nullptr, "header exposed a payload pointer");
                if (i != 2) check_q4(g, roles[i]);
                std::printf("%s: %zu tensor descriptors checked\n", argv[i + 1], g.tensors().size());
            }
        }
        std::puts("35B CPU checks passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
