// CPU geometry/reduction checks; optionally validate publisher GGUF headers without loading weights.
#include "../src/q35_gguf.hpp"
#include "../src/q35_load.hpp"
#include "../src/model.hpp"
#include "../src/q35_quant.hpp"
#include "../src/q35_rows.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace fnx;
using namespace fnx::q35;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void q8k_boundary_test() {
    // Both of the 256-column FFN blocks cross shards. Compare the
    // permutable reduction with a reference scan in original column order.
    std::array<float, ff> data{};
    data[159] = 4;
    data[160] = -4;
    data[319] = -7;
    data[320] = 7;
    for (int start = 0; start < ff; start += 256) {
        Q8KExtremum ideal{0, std::numeric_limits<int>::max()};
        Q8KExtremum parts[cards] = {ideal, ideal, ideal};
        for (int j = start; j < start + 256; ++j) {
            const Q8KExtremum cur{data[j], j};
            if (std::abs(cur.value) > std::abs(ideal.value)) ideal = cur;
            for (int c = 0; c < cards; ++c)
                if (balanced.ff_slice(c).has(j)) parts[c] = merge_q8k_extremum(parts[c], cur);
        }
        for (int c = 0; c < cards; ++c) {
            const auto winner = merge_q8k_extremum(parts[(c + 2) % cards],
                merge_q8k_extremum(parts[c], parts[(c + 1) % cards]));
            check(winner.column == ideal.column && winner.value == ideal.value, "bad Q8_K shared signed scale");
        }
    }
}

void q8k_dot_test() {
    for (bool q6 : {false, true}) {
        std::array<uint8_t, 210> raw{};
        for (int i = 0; i < (int) raw.size(); ++i) raw[i] = (uint8_t) (i * 73 + 11);
        // Exact unit scales isolate the packed integer contribution.
        const auto half = [](uint16_t) { return 1.f; };
        Q8KDotTerms whole, part[2];
        int scalar = 0;
        for (int j = 0; j < 256; ++j) {
            const int code = j % 255 - 127;
            auto term = q8k_terms(q6 ? q6_k_components(raw.data(), j) : q4_k_components(raw.data(), j), code);
            part[j >= 160] += term;
            whole += term;
            scalar += code * (int) (q6 ? q6_k_value(raw.data(), j, half) : q4_k_value(raw.data(), j, half));
        }
        part[1] += part[0];
        check(whole.product == part[1].product && whole.offset == part[1].offset, "Q8_K masked terms changed on merge");
        check(whole.product - whole.offset == scalar, "Q8_K integer terms disagree with scalar decoder");
    }
}

void q8k_whole_layout_test() {
    const int expected[3] = {12, 12, 8};
    for (int c = 0; c < cards; ++c) {
        const auto plan = card_plan(whole_k_blocks, c);
        check(whole_k_blocks.values(c).size() == expected[c], "wrong whole-K head shape");
        check(plan.recurrent_out.padded() == expected[c] * rec_dim, "whole K layout still pads recurrent columns");
        for (int i = 0; i < plan.recurrent_out.padded(); ++i)
            check(plan.recurrent_out.local_at[i] == i, "hole in complete recurrent K block");
    }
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

void quant_rows_test() {
    // Two distinct blocks apiece, with every 5th-bit position exercised and scales/minima > 15.
    const auto half = [](uint16_t bits) {
        if (bits == 0x3c00) return 1.0f;
        if (bits == 0x3800) return 0.5f;
        throw std::runtime_error("unexpected scale in row fixture");
    };
    uint8_t q5[44] = {};
    float got5[64];
    for (int b = 0; b < 2; ++b) {
        uint8_t* p = &q5[b * 22];
        p[1] = b ? 0x38 : 0x3c;
        for (int i = 0; i < 32; ++i) {
            const unsigned v = (i * 13 + b * 17) % 32;
            p[2 + i / 8] |= (v >> 4) << (i % 8);
            p[6 + i % 16] |= (v & 15) << (i >= 16 ? 4 : 0);
        }
    }
    q5_0_row(q5, got5, 64, half);
    for (int b = 0; b < 2; ++b)
        for (int i = 0; i < 32; ++i)
            check(got5[b * 32 + i] == ((i * 13 + b * 17) % 32 - 16) * (b ? .5f : 1.f), "Q5_0 dequant");

    uint8_t q4[288] = {};
    float got4[512];
    for (int b = 0; b < 2; ++b) {
        auto* p = &q4[b * 144];
        p[1] = b ? 0x38 : 0x3c;
        p[3] = 0x38;
        for (int g = 0; g < 8; ++g) {
            const int sc = 7 + g * 7 + b, mn = 49 - g * 5 - b;
            if (g < 4) {
                p[4 + g] |= sc;
                p[8 + g] |= mn;
            } else {
                p[g] |= (sc >> 4) << 6;
                p[4 + g] |= (mn >> 4) << 6;
                p[8 + g] = (sc & 15) | ((mn & 15) << 4);
            }
            for (int i = 0; i < 32; ++i)
                p[16 + g / 2 * 32 + i] |= ((i + g * 3 + b) % 16) << (g % 2 * 4);
        }
    }
    q4_k_row(q4, got4, 512, half);
    for (int b = 0; b < 2; ++b)
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 32; ++i) {
                const float expected = (b ? .5f : 1.f) * (7 + g * 7 + b) * ((i + g * 3 + b) % 16) -
                                       .5f * (49 - g * 5 - b);
                check(got4[b * 256 + g * 32 + i] == expected, "Q4_K dequant");
            }
}

void pack_test(const Split& split) {
    // Two output rows per tensor so a wrong GGUF row stride cannot pass by reading row zero.
    for (auto type : {T_Q4_K, T_Q6_K}) {
        const TypeInfo ti = type_info(type);
        Tensor t;
        t.type = type;
        t.ne[0] = value_heads * rec_dim;
        t.ne[1] = 2;
        std::vector<uint8_t> raw(t.row_bytes() * t.nrows());
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t) (i * 109u + i / 127u);
        t.data = raw.data();
        std::vector<int> ownership(t.ne[0]);
        for (int c = 0; c < cards; ++c) {
            const CardPlan plan = card_plan(split, c);
            const PackedColumns& p = plan.recurrent_out;
            const auto packed_activations = activation_blocks32(p);
            const int nk = split.key(c).size(), nv = split.values(c).size();
            const int conv_ch = (2 * nk + nv) * rec_dim;
            check((int) plan.recurrent.qkvz.size() == conv_ch + nv * rec_dim &&
                  (int) plan.recurrent.conv.size() == conv_ch && (int) p.local_at.size() == nv * rec_dim,
                  "fused projection width");
            for (int j = 0; j < nv; ++j) {
                const int h = split.value_id(c, j);
                check(plan.recurrent.alpha_beta[j] == alpha_row(h) && plan.recurrent.alpha_beta[nv + j] == beta_row(h),
                      "fused alpha/beta gather");
                check(plan.recurrent.conv[(2 * nk + j) * rec_dim] == v_row(h) &&
                      plan.recurrent.qkvz[conv_ch + j * rec_dim] == z_row(h), "fused V/Z gather");
                for (int k = 0; k < rec_dim; ++k) {
                    const int at = p.local_at[j * rec_dim + k];
                    check(packed_activations.at(at / 32) == (j * rec_dim + k) / 32, "GDN activation block mapping");
                    const int col = 256 * p.source_blocks.at(at / 256) + at % 256;
                    check(col == h * rec_dim + k, "down projection gathered the wrong V channel");
                    ++ownership.at(col);
                }
            }
            check(std::count(packed_activations.begin(), packed_activations.end(), -1) == (p.padded() - nv * rec_dim) / 32,
                  "GDN activation pad lanes");
            std::vector<uint8_t> dest(p.source_blocks.size() * ti.bytes);
            pack_row(t, p, 1, dest.data());
            for (size_t b = 0; b < p.source_blocks.size(); ++b) {
                const size_t off = t.row_bytes() + p.source_blocks[b] * ti.bytes;
                check(std::memcmp(dest.data() + b * ti.bytes, raw.data() + off, ti.bytes) == 0, "changed quant block bytes");
            }
            check(plan.expert_out.padded() == split.ff_blocks(c, 256).size() * 256, "expert padded width");
        }
        for (int n : ownership) check(n == 1, "recurrent down overlap or gap");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool full = argc == 3 && std::string(argv[1]) == "--full";
        if (argc != 1 && argc != 4 && !full)
            throw std::runtime_error("usage: q35_test [TRUNK_HEADER MTP_HEADER PROJECTOR_HEADER] or --full MODEL.gguf");
        rows_test();
        split_test(balanced);
        split_test(whole_keys);
        ring_test();
        quant_rows_test();
        q8k_boundary_test();
        q8k_dot_test();
        q8k_whole_layout_test();
        pack_test(balanced);
        pack_test(whole_keys);
        pack_test(whole_k_blocks);
        if (full) {
            const Gguf g(argv[2]);
            const auto selected = select(g);
            if (selected != q35::Model::projector) check_q4(g, selected);
            for (const auto& kv : g.tensors()) check(kv.second.data && kv.second.nbytes, "full tensor has no mapped extent");
            std::printf("%s: %zu complete tensor extents checked\n", argv[2], g.tensors().size());
        } else if (argc == 4) {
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
