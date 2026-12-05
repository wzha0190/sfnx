// Qwen4-35B-A3B geometry and three-card shard ownership, independent of CUDA.
#pragma once

namespace fnx::q35 {

inline constexpr int cards = 3, layers = 40, width = 2048, context = 1048576, vocab = 248320;
inline constexpr int streams = 4, hc_width = streams * width, hc_rank = 256;
inline constexpr int experts = 256, top_experts = 8, ff = 512, shared_ff = 512;
inline constexpr int query_heads = 16, kv_heads = 2, att_dim = 256, rope_dim = 64;
inline constexpr int cpu_attention_chunks = 8;
inline constexpr int key_heads = 16, value_heads = 32, rec_dim = 128, conv_kernel = 4;
inline constexpr int idx_heads = 4, idx_dim = 128, idx_top = 2048, idx_pool = 4;
inline constexpr int ple_layer = 1, ple_orders = 3, ple_heads_per_order = 8;
inline constexpr int ple_heads = (ple_orders - 1) * ple_heads_per_order, ple_dim = 128;
inline constexpr int ple_rows = 160003584, ple_eos = 248044, image_pad = 248056, tokenizer_eos = 248046;
static_assert(ple_heads * ple_dim == width);

constexpr bool attention(int layer) { return layer % 4 == 3; }

struct Slice {
    int lo, hi;
    constexpr int size() const { return hi - lo; }
    constexpr bool has(int i) const { return i >= lo && i < hi; }
};

struct Split {
    int q[cards + 1], v[cards + 1], f[cards + 1];

    constexpr Slice query(int c) const { return {q[c], q[c + 1]}; }
    constexpr Slice ff_slice(int c) const { return {f[c], f[c + 1]}; }
    constexpr Slice values(int c) const { return {v[c], v[c + 1]}; } // key-major ordinals, not GGUF head IDs
    static constexpr int queries_per_kv = query_heads / kv_heads;
    static constexpr int values_per_key = value_heads / key_heads;
    constexpr Slice kv(int c) const { return {q[c] / queries_per_kv, (q[c + 1] - 1) / queries_per_kv + 1}; }
    constexpr Slice key(int c) const { return {v[c] / values_per_key, (v[c + 1] - 1) / values_per_key + 1}; }
    static constexpr int value_ordinal(int h) { return (h % key_heads) * values_per_key + h / key_heads; }

    constexpr int query_owner(int h) const { return q[1] > h ? 0 : q[2] > h ? 1 : 2; }
    constexpr int value_owner(int h) const {
        const int i = value_ordinal(h);
        return v[1] > i ? 0 : v[2] > i ? 1 : 2;
    }
    // GGUF value head order is tiled (h = replica * key_heads + key). Local order is ascending GGUF ID.
    constexpr int value_id(int c, int local) const {
        for (int h = 0; h < value_heads; ++h)
            if (value_owner(h) == c && local-- == 0) return h;
        return -1;
    }
    // Both cards on a boundary need local Q/K history. Exactly one local value head writes each local copy.
    constexpr bool writes_key(int c, int local) const {
        const int h = value_id(c, local);
        return h >= 0 && (h < key_heads || value_owner(h % key_heads) != c);
    }

    // Input activation placement for exact block-preserving down projections. Only the owned entries are
    // nonzero; the loader copies original blocks. Padded widths must not drive gate/up or route ownership.
    constexpr Slice ff_blocks(int c, int block) const { return {f[c] / block, (f[c + 1] - 1) / block + 1}; }
    constexpr int ff_at(int c, int block) const { return f[c] - block * ff_blocks(c, block).lo; }
};

// Put the widest FF on the card with the fewest recurrent heads. Neither layout is a performance claim.
inline constexpr Split balanced{{0, 6, 11, 16}, {0, 11, 22, 32}, {0, 160, 320, 512}};
inline constexpr Split whole_keys{{0, 6, 11, 16}, {0, 12, 22, 32}, {0, 160, 320, 512}};
// Diagnostic layout only: original output blocks cover two adjacent GGUF V heads.
inline constexpr Split whole_k_blocks{{0, 6, 11, 16}, {0, 12, 24, 32}, {0, 160, 320, 512}};
// Padded storage limits across both layouts. Compute and ownership use the live per-card sizes.
inline constexpr int query_capacity = 6, key_capacity = 6, value_capacity = 12, ff_capacity = 192;
inline constexpr int ff_k_padded_capacity = 512;

constexpr bool auditable(const Split& s) {
    if (s.q[0] || s.v[0] || s.f[0] || s.q[cards] != query_heads || s.v[cards] != value_heads || s.f[cards] != ff)
        return false;
    for (int c = 0; c < cards; ++c) {
        const Slice q = s.query(c), v = s.values(c), f = s.ff_slice(c);
        if (q.size() < 1 || q.size() > query_capacity || v.size() < 1 || v.size() > value_capacity ||
            f.size() < 1 || f.size() > ff_capacity || f.lo % 32 || f.hi % 32 ||
            s.key(c).size() > key_capacity || s.ff_blocks(c, 256).size() * 256 > ff_k_padded_capacity)
            return false;
        for (int k = 0; k < key_heads; ++k) {
            int owners = 0, writers = 0;
            for (int h = k; h < value_heads; h += key_heads)
                if (s.value_owner(h) == c) {
                    ++owners;
                    writers += h == k || s.value_owner(k) != c;
                }
            if (s.key(c).has(k) != (owners > 0) || writers != (owners > 0)) return false;
        }
    }
    return true;
}
constexpr int split_recurrent_k_blocks(const Split& s) {
    static_assert(rec_dim == 128);
    int count = 0;
    for (int v = 0; v < value_heads; v += 2) count += s.value_owner(v) != s.value_owner(v + 1);
    return count;
}

static_assert(auditable(balanced) && auditable(whole_keys) && auditable(whole_k_blocks));
static_assert(split_recurrent_k_blocks(balanced) == 3 && split_recurrent_k_blocks(whole_keys) == 2 &&
              split_recurrent_k_blocks(whole_k_blocks) == 0);

// Fused GGUF recurrent projection rows: Q | K | V | Z and beta | alpha.
constexpr int q_row(int k) { return k * rec_dim; }
constexpr int k_row(int k) { return key_heads * rec_dim + q_row(k); }
constexpr int v_row(int h) { return 2 * key_heads * rec_dim + h * rec_dim; }
constexpr int z_row(int h) { return v_row(h) + value_heads * rec_dim; }
constexpr int beta_row(int h) { return h; }
constexpr int alpha_row(int h) { return h + value_heads; }

}  // namespace fnx::q35
