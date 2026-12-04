// Shard packing for the 35B export. Original quantized blocks are copied, never re-encoded.
#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "q35_gguf.hpp"

namespace fnx::q35 {

struct RecurrentRows {
    std::vector<int> conv, qkvz, alpha_beta, vmap;
};

inline RecurrentRows recurrent_rows(const Split& split, int card) {
    RecurrentRows r;
    const Slice k = split.key(card);
    const int nv = split.values(card).size();
    const auto append = [](auto& rows, int start) {
        for (int i = 0; i < rec_dim; ++i) rows.push_back(start + i);
    };
    for (int h = k.lo; h < k.hi; ++h) append(r.conv, q_row(h));
    for (int h = k.lo; h < k.hi; ++h) append(r.conv, k_row(h));
    for (int i = 0; i < nv; ++i) append(r.conv, v_row(split.value_id(card, i)));
    r.qkvz = r.conv;
    for (int i = 0; i < nv; ++i) {
        const int v = split.value_id(card, i);
        append(r.qkvz, z_row(v));
        r.alpha_beta.push_back(alpha_row(v));  // kernel consumes alpha first, unlike the file
        r.vmap.push_back((v % key_heads - k.lo) | (split.writes_key(card, i) ? 1 << 8 : 0));
    }
    for (int i = 0; i < nv; ++i) r.alpha_beta.push_back(beta_row(split.value_id(card, i)));
    return r;
}

struct PackedColumns {
    int block_width, source_width;
    std::vector<int> source_blocks; // source GGUF block for each packed block
    std::vector<int> local_at;      // packed coordinate of each live input; all other coordinates must be zero
    int padded() const { return (int) source_blocks.size() * block_width; }
};

inline PackedColumns packed_columns(int source_width, int block_width, const std::vector<int>& columns) {
    if (block_width < 1 || source_width < block_width || source_width % block_width || columns.empty() ||
        columns.front() < 0 || columns.back() >= source_width || !std::is_sorted(columns.begin(), columns.end()) ||
        std::adjacent_find(columns.begin(), columns.end()) != columns.end())
        throw std::runtime_error("35b: invalid down-projection column list");
    PackedColumns p{block_width, source_width, {}, {}};
    for (int col : columns) {
        const int b = col / block_width;
        if (p.source_blocks.empty() || b != p.source_blocks.back()) p.source_blocks.push_back(b);
        p.local_at.push_back(p.padded() - block_width + col % block_width);
    }
    return p;
}

inline PackedColumns recurrent_down(const Split& split, int card, int block_width) {
    std::vector<int> cols;
    for (int i = 0; i < split.values(card).size(); ++i) {
        const int v = split.value_id(card, i);
        for (int j = 0; j < rec_dim; ++j) cols.push_back(v * rec_dim + j);
    }
    return packed_columns(value_heads * rec_dim, block_width, cols);
}

inline PackedColumns expert_down(const Split& split, int card, int block_width) {
    std::vector<int> cols;
    const Slice f = split.ff_slice(card);
    for (int c = f.lo; c < f.hi; ++c) cols.push_back(c);
    return packed_columns(ff, block_width, cols);
}

// The existing GDN emits consecutive Q8_1 blocks. This maps each padded Q8_1 block
// to one live block or blank (-1), with no new activation rounding.
inline std::vector<int> activation_blocks32(const PackedColumns& p) {
    if (p.padded() % 32 || p.local_at.size() % 32) throw std::runtime_error("35b: unaligned activation extent");
    std::vector<int> from(p.padded() / 32, -1);
    for (size_t i = 0; i < p.local_at.size(); i += 32) {
        const int at = p.local_at[i];
        if (at < 0 || at >= p.padded() || at % 32 || from[at / 32] >= 0)
            throw std::runtime_error("35b: unaligned activation mapping");
        for (int j = 0; j < 32; ++j)
            if (p.local_at[i + j] != at + j) throw std::runtime_error("35b: activation block is split");
        from[at / 32] = (int) i / 32;
    }
    return from;
}

// View a tensor as flat GGUF rows (including the expert axis); output contains exactly its selected blocks.
inline void pack_row(const Tensor& t, const PackedColumns& p, int64_t row, uint8_t* dst) {
    const TypeInfo ti = type_info(t.type);
    if (!t.data || p.source_width != t.ne[0] || p.block_width != ti.block || row < 0 || row >= t.nrows())
        throw std::runtime_error("35b: invalid source row for " + t.name);
    const uint8_t* src = t.data + (size_t) row * t.row_bytes();
    for (int b : p.source_blocks) {
        std::memcpy(dst, src + (size_t) b * ti.bytes, ti.bytes);
        dst += ti.bytes;
    }
}

struct CardPlan {
    RecurrentRows recurrent;
    PackedColumns recurrent_out, expert_out;
    Slice queries, ff_channels;
};

inline CardPlan card_plan(const Split& split, int card) {
    if (!auditable(split) || card < 0 || card >= cards) throw std::runtime_error("35b: invalid card plan");
    return {recurrent_rows(split, card), recurrent_down(split, card, 256), expert_down(split, card, 256),
            split.query(card), split.ff_slice(card)};
}

} // namespace fnx::q35
