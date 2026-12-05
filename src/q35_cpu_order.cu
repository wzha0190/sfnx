// Strict floating-point build for CPU-order Qwen4-35B projection diagnostics.
#include "kernels.hpp"
#include "q35_cpu_ffn.cuh"
#include "q35_cpu_gdn.cuh"
#include "q35_cpu_hc.cuh"
#include "q35_cpu_order.cuh"
#include "q35_cpu_paged.cuh"
#include "q35_cpu_ple.cuh"
#include "q35_cpu_router.cuh"

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fnx {

namespace {
void check_launch(const char* operation) {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
}

void q35_project_cpu_order(const DW& w, const void* packed, float* output, int rows, int logical_rows,
                           int row_offset, void* stream) {
    if (logical_rows < 1 || row_offset < 0 || (logical_rows > 1 && rows > logical_rows - row_offset))
        throw std::runtime_error("35b: invalid logical width for CPU-order projection");
    if (!w.p || !packed || !output || rows < 1 || w.n_in < 256 || w.n_in % 256 || w.n_out < 1)
        throw std::runtime_error("35b: invalid CPU-order K-block projection");
    const auto* weights = static_cast<const uint8_t*>(w.p);
    const auto* input = static_cast<const q35::Q8KBlock*>(packed);
    const int blocks = w.n_in / 256;
    const dim3 grid((w.n_out + 15) / 16, rows);
    const auto s = static_cast<cudaStream_t>(stream);
    if (w.type == T_Q4_K) {
        q35::project_cpu_order<true><<<grid, 128, 0, s>>>(weights, input, output, blocks, w.n_out,
                                                        logical_rows, row_offset);
    } else if (w.type == T_Q6_K && logical_rows >= 8) {
        q35::project_cpu_order<false, true><<<grid, 128, 0, s>>>(weights, input, output, blocks, w.n_out,
                                                               logical_rows, row_offset);
    } else if (w.type == T_Q6_K) {
        q35::project_cpu_order<false><<<grid, 128, 0, s>>>(weights, input, output, blocks, w.n_out,
                                                         logical_rows, row_offset);
    } else {
        throw std::runtime_error("35b: CPU-order projection requires original Q4_K or Q6_K weights");
    }
    check_launch("35b: CPU-order projection");
}

void q35_hc_scatter_cpu_order(float* residual, const float* branch, const float* inject, int rows, void* stream) {
    q35::hc_scatter_cpu_order<<<dim3(rows, q35::streams), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, branch, inject);
    check_launch("35b: CPU-order HC scatter");
}

void q35_hc_read_cpu_order(float* residual, const float* branch, const float* prev_inject, const float* norm,
                           const Q8S& down, const Q8S& up, float* inject, float* mixed, float* scratch,
                           float eps, int rows, bool tiny, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (branch) q35_hc_scatter_cpu_order(residual, branch, prev_inject, rows, stream);
    q35::hc_norm_cpu_order<<<dim3(rows, q35::streams), 256, 0, s>>>(residual, norm, eps, scratch);
    check_launch("35b: CPU-order HC norm");
    auto* lo = scratch + size_t(rows) * q35::hc_width;
    const int count = q35::hc_rank + (inject ? q35::streams : 0);
    const dim3 grid_down((count + 7) / 8, rows), grid_up(q35::width / 8, rows);
    if (tiny) {
        q35::hc_down_cpu_order<true><<<grid_down, 256, 0, s>>>(down.bf16, scratch, lo, inject, count);
    } else {
        q35::hc_down_cpu_order<false><<<grid_down, 256, 0, s>>>(down.bf16, scratch, lo, inject, count);
    }
    check_launch("35b: CPU-order HC down");
    if (env_flag("FNX_Q35_PARALLEL_HC")) {
        auto* gates = lo + size_t(rows) * q35::hc_rank;
        if (tiny)
            q35::hc_up_gates<true><<<dim3(q35::hc_width / 32, (rows + 3) / 4), 256, 0, s>>>(up.bf16, lo, gates, rows);
        else
            q35::hc_up_gates<false><<<dim3(q35::hc_width / 8, rows), 256, 0, s>>>(up.bf16, lo, gates, rows);
        check_launch("35b: parallel CPU-order HC up");
        q35::hc_mix_gates<<<dim3(q35::width / 256, rows), 256, 0, s>>>(scratch, gates, mixed, !inject);
    } else if (tiny) {
        q35::hc_up_cpu_order<true><<<grid_up, 256, 0, s>>>(up.bf16, scratch, lo, mixed, !inject);
    } else {
        q35::hc_up_cpu_order<false><<<grid_up, 256, 0, s>>>(up.bf16, scratch, lo, mixed, !inject);
    }
    check_launch("35b: CPU-order HC up");
}

void q35_ab_cpu_order(const float* weight, const float* x, float* out, int cols, int rows, bool tiny, void* stream) {
    const dim3 grid((cols + 7) / 8, rows);
    const auto s = static_cast<cudaStream_t>(stream);
    if (tiny) q35::ab_cpu_order<true><<<grid, 256, 0, s>>>(weight, x, out, cols);
    else      q35::ab_cpu_order<false><<<grid, 256, 0, s>>>(weight, x, out, cols);
    check_launch("35b: CPU-order beta/alpha");
}

static void launch_cpu_gdn(const float* qkvz, const float* ab, float* history, const float* conv,
                           const float* dt, const float* a, const float* gamma, float* state, const int* ctl,
                           int nk, int nv, const int* vmap, int rows, int segments, float eps, float* mixed,
                           float* out, q35::GdnCpuSegments batch, cudaStream_t stream) {
    constexpr int H = q35::cpu_gdn_head;
    const int ch = (2 * nk + nv) * H;
    q35::gdn_conv_cpu_order<<<dim3(rows, 2 * nk + nv, segments), H, 0, stream>>>(
        qkvz, history, conv, ctl, nk, nv, rows, eps, mixed, batch);
    check_launch("35b: CPU-order GDN convolution");
    if (batch.decode) {
        q35::gdn_history_cpu_order<<<dim3((ch + 255) / 256, 1, segments), 256, 0, stream>>>(
            qkvz, history, ctl, ch, ch + nv * H, rows, batch);
        check_launch("35b: CPU-order GDN history");
    }
    q35::gdn_scan_cpu_order<<<dim3(nv, H / 32, segments), 32, 0, stream>>>(
        mixed, ab, dt, a, state, vmap, nk, nv, rows, out, batch);
    check_launch("35b: CPU-order GDN recurrence");
    q35::gdn_gate_cpu_order<<<dim3(rows, nv, segments), H, 0, stream>>>(qkvz, gamma, nk, nv, rows, eps, out, batch);
    check_launch("35b: CPU-order GDN gate");
}

void q35_gdn_prompt_cpu_order(const float* qkvz, const float* ab, float* history, const float* conv,
                              const float* dt, const float* a, const float* gamma, float* state, const int* ctl,
                              int nk, int nv, const int* vmap, int rows, float eps, float* mixed, float* out,
                              void* stream) {
    launch_cpu_gdn(qkvz, ab, history, conv, dt, a, gamma, state, ctl, nk, nv, vmap, rows, 1, eps,
                   mixed, out, {}, static_cast<cudaStream_t>(stream));
}

void q35_gdn_decode_cpu_order(const float* qkvz, const float* ab, float* history, const float* conv,
                              const float* dt, const float* a, const float* gamma, float* state, const int* ctl,
                              int nk, int nv, const int* vmap, int rows, int segments, float eps, float* mixed,
                              float* out, const GdnLanes& lanes, float* snap, float* hsnap, void* stream) {
    if (!out || lanes.first_snapshot || lanes.compact_snapshot ||
        (rows > 1 && (!snap || !hsnap))) {
        throw std::runtime_error("35b: CPU-order GDN decode needs F32 output and full rollback states");
    }
    const q35::GdnCpuSegments batch{lanes.S, lanes.hist, lanes.ctl, lanes.row0, snap, hsnap, true};
    launch_cpu_gdn(qkvz, ab, history, conv, dt, a, gamma, state, ctl, nk, nv, vmap, rows, segments, eps,
                   mixed, out, batch, static_cast<cudaStream_t>(stream));
}

void q35_ple_post_cpu_order(float* residual, const float* key, const float* value, const float* kn,
                            const float* qn, const float* cn, const float* conv, float* history, float* snapshots,
                            int rows, float eps, float* scratch, void* stream) {
    if (rows < 1 || rows > MAXT)
        throw std::runtime_error("35b: CPU-order PLE needs a native window");
    const auto s = static_cast<cudaStream_t>(stream);
    auto* norm = scratch + size_t(rows) * q35::hc_width;
    q35::ple_gate_cpu_order<<<dim3(rows, q35::streams), 256, 0, s>>>(residual, key, value, kn, qn, cn, eps, scratch, norm);
    check_launch("35b: CPU-order PLE gate");
    q35::ple_conv_cpu_order<MAXT><<<q35::hc_width / 256, 256, 0, s>>>(
        residual, scratch, norm, conv, history, snapshots, rows);
    check_launch("35b: CPU-order PLE convolution");
}

void q35_route_cpu_order(const float* w, const float* x, float* logits, int* ids, float* top_weights,
                         int rows, bool tiny, void* stream) {
    constexpr int warps = 8;
    const dim3 grid((q35::experts + warps) / warps, rows);
    const auto s = static_cast<cudaStream_t>(stream);
    if (tiny) q35::router_logits_cpu_order<true><<<grid, warps * 32, 0, s>>>(w, x, logits);
    else q35::router_logits_cpu_order<false><<<grid, warps * 32, 0, s>>>(w, x, logits);
    check_launch("35b: CPU-order router logits");
    q35::route_cpu_order<<<rows, q35::experts, 0, s>>>(logits, ids, top_weights);
    check_launch("35b: CPU-order expert picks");
}

void q35_ffn_gate_cpu_order(const LayerW& l, const float* mixed, const int* ids, const int* counts,
                            int rows, int logical_rows, int row_offset, int first, int last, void* packed,
                            float* halves, float* shared, void* stream) {
    const int channels = last - first;
    if (channels <= 0 || l.gu_e.n_out != 2 * channels || l.gu_e.n_in != N || l.sh_gu.n_out != 2 * q35::ff ||
        (l.gu_e.type != T_Q4_K && l.gu_e.type != T_Q6_K))
        throw std::runtime_error("35b: CPU-order FFN requires complete gate/up dots");
    const auto s = static_cast<cudaStream_t>(stream);
    q35_pack_cpu_order(mixed, packed, N, rows, stream);
    auto err = cudaMemsetAsync(halves, 0, size_t(rows) * 2 * N * sizeof(float), s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    const dim3 grid((channels + 15) / 16, rows * TOPK);
    const auto* weight = static_cast<const uint8_t*>(l.gu_e.p);
    const auto* activation = static_cast<const q35::Q8KBlock*>(packed);
    if (l.gu_e.type == T_Q4_K)
        q35::ffn_gate_cpu_order<true><<<grid, 128, 0, s>>>(weight, l.gu_e_stride, activation, ids, counts,
                                                          halves, rows, first, channels);
    else
        q35::ffn_gate_cpu_order<false><<<grid, 128, 0, s>>>(weight, l.gu_e_stride, activation, ids, counts,
                                                           halves, rows, first, channels);
    check_launch("35b: CPU-order expert gate/up");
    q35_project_cpu_order(l.sh_gu, packed, shared, rows, logical_rows, row_offset, stream);
    q35::ffn_shared_act_cpu_order<<<(rows * q35::ff + 255) / 256, 256, 0, s>>>(
        shared, shared + size_t(rows) * 2 * q35::ff, rows);
    check_launch("35b: CPU-order shared activation");
}

void q35_ffn_down_cpu_order(const LayerW& l, const float* halves, const float* shared,
                            const int* ids, const float* top_weights, const int* counts, const float* logits,
                            int rows, int logical_rows, int row_offset, int first, void* packed,
                            float* out, void* stream) {
    const int columns = l.down_e.n_out;
    if (first < 0 || columns <= 0 || first + columns > N || columns != l.sh_down.n_out ||
        l.down_e.n_in != q35::ff || l.sh_down.n_in != q35::ff ||
        (l.down_e.type != T_Q4_K && l.down_e.type != T_Q6_K) ||
        (l.sh_down.type != T_Q4_K && l.sh_down.type != T_Q6_K))
        throw std::runtime_error("35b: CPU-order FFN requires complete down dots");
    auto* activation = static_cast<q35::Q8KBlock*>(packed);
    q35_pack_recurrent_halves(halves, activation, rows, stream);
    q35_pack_cpu_order(shared + size_t(rows) * 2 * q35::ff, activation + size_t(rows) * (2 * N / 256),
                       q35::ff, rows, stream);
    const auto s = static_cast<cudaStream_t>(stream);
    auto err = cudaMemsetAsync(out, 0, size_t(rows) * N * sizeof(float), s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    const dim3 grid((columns + 15) / 16, rows);
    const auto* weight = static_cast<const uint8_t*>(l.down_e.p);
    const auto* sw = static_cast<const uint8_t*>(l.sh_down.p);
    auto launch = [&](auto routed, auto shared_q4) {
        q35::ffn_down_cpu_order<decltype(routed)::value, decltype(shared_q4)::value><<<grid, 128, 0, s>>>(
            weight, l.down_e_stride, sw, activation, ids, top_weights, counts, logits, out,
            rows, logical_rows, row_offset, first, columns);
    };
    if (l.down_e.type == T_Q4_K) {
        if (l.sh_down.type == T_Q4_K) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (l.sh_down.type == T_Q4_K) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    check_launch("35b: CPU-order expert down and combine");
}

void q35_rope_table(float* angles, int positions, float base) {
    const float step = std::pow(base, -2.f / NROT);
    for (int i = 0; i < positions; ++i) {
        float theta = float(i);
        for (int d = 0; d < NROT; d += 2) {
            angles[size_t(i) * NROT + d] = std::cos(theta);
            angles[size_t(i) * NROT + d + 1] = std::sin(theta);
            theta *= step;
        }
    }
}

void q35_index_project(const LayerW& l, const float* mixed, float* index, int rows, int logical_rows, void* stream) {
    constexpr int warps = 8;
    const dim3 grid((q35::idx_dim * (q35::idx_heads + 1) + warps - 1) / warps, rows);
    const auto s = static_cast<cudaStream_t>(stream);
    if (logical_rows > 1)
        q35::qsa_project_cpu_order<true><<<grid, warps * 32, 0, s>>>(l.idx_wq, l.idx_wk, mixed, index);
    else
        q35::qsa_project_cpu_order<false><<<grid, warps * 32, 0, s>>>(l.idx_wq, l.idx_wk, mixed, index);
    check_launch("35b: CPU-order QSA projections");
}

void q35_attention_cpu_order(const LayerW& l, float* index, float* qg, const float* k, const float* v,
                             uint16_t* ring, uint16_t* pooled, uint16_t* kc, uint16_t* vc, const KvPages& pg,
                             const int* ctl, float eps, Rope rope, const float* angles, int first_head, int heads,
                             int rows, int logical_rows, int row_offset, int ctx, float* scores,
                             uint8_t* mask, float* parts, float* tiled, float* out, void* stream) {
    if (pg.q8 || pg.rows != KVP_POS || rope.scaled || !angles || rows < 1 || rows > 512 ||
        logical_rows < 1 || row_offset < 0 || (logical_rows > 1 && rows + row_offset > logical_rows) || first_head < 0 ||
        heads < 1 || first_head + heads > NQH)
        throw std::runtime_error("35b: CPU-order attention needs local F16 pages and unscaled rotary");
    const auto s = static_cast<cudaStream_t>(stream);
    q35::qsa_append_cpu_order<<<dim3(rows, q35::idx_heads + 2), q35::idx_dim, 0, s>>>(
        index, l.idx_qn, l.idx_kn, eps, angles, rope, ctl, reinterpret_cast<__half*>(ring), qsa_ring_rows(),
        reinterpret_cast<__half*>(pooled), pg);
    check_launch("35b: CPU-order QSA append");
    const int stride = q35_score_stride(ctx);
    q35::qsa_pages_scores<<<dim3((stride + 7) / 8, rows), 256, 0, s>>>(
        index, reinterpret_cast<const __half*>(pooled), pg, ctl, stride, scores);
    check_launch("35b: CPU-order QSA scores");
    const auto err = cudaMemsetAsync(mask, 0, size_t(rows) * ctx, s);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    if (ctx <= 8192)
        q35::qsa_pages_mask<true><<<rows, 256, size_t(stride) * sizeof(float), s>>>(
            scores, ctl, logical_rows, row_offset, stride, ctx, mask);
    else
        q35::qsa_pages_mask<false><<<rows, 256, 0, s>>>(scores, ctl, logical_rows, row_offset, stride, ctx, mask);
    check_launch("35b: CPU-order QSA mask");
    auto* keys = reinterpret_cast<__half*>(kc);
    auto* values = reinterpret_cast<__half*>(vc);
    q35::attn_append_cpu_order<<<dim3(rows, heads + NKVH), HD, 0, s>>>(
        qg, k, v, l.q_norm, l.k_norm, eps, angles, rope, ctl, keys, values, pg, heads);
    check_launch("35b: CPU-order attention append");
    if (parts && logical_rows == 1) {
        q35::attn_pages_parts<<<dim3(rows, heads, q35::cpu_attention_chunks), HD, 0, s>>>(
            qg, keys, values, pg, ctl, first_head, heads, mask, ctx, parts);
        check_launch("35b: CPU-order parallel KV chunks");
        q35::attn_pages_merge<<<dim3(rows, heads), HD, 0, s>>>(qg, ctl, parts, heads, out);
        check_launch("35b: CPU-order KV merge");
        return;
    }
    if (tiled && logical_rows >= q35::attn_tile) {
        const int chunks = (ctx + q35::attn_tile - 1) / q35::attn_tile;
        float* scales = tiled + size_t(rows) * heads * ctx;
        float* normalizers = scales + size_t(rows) * heads * chunks;
        q35::attn_pages_tile_scores<<<dim3(chunks, rows, heads), q35::attn_tile, 0, s>>>(
            qg, keys, pg, ctl, first_head, heads, mask, ctx, tiled);
        check_launch("35b: CPU-order parallel attention tiles");
        q35::attn_pages_tile_weights<<<dim3(rows, heads), q35::attn_tile, 0, s>>>(
            tiled, ctl, heads, mask, ctx, tiled, scales, normalizers);
        check_launch("35b: CPU-order attention tile weights");
        q35::attn_pages_tile_values<<<dim3(rows, heads), HD, 0, s>>>(
            qg, values, pg, ctl, first_head, heads, ctx, tiled, scales, normalizers, out);
        check_launch("35b: CPU-order attention tile values");
        return;
    }
    q35::attn_pages_cpu_order<<<dim3(rows, heads), HD, 0, s>>>(qg, keys, values, pg, ctl, first_head, heads,
                                                            rows, logical_rows, mask, ctx, out);
    check_launch("35b: CPU-order attention");
}

}  // namespace fnx
