// CPU-only probe of the pinned GGML GDN graph. No loader or CUDA dependency.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <memory>

// Version-pinned CPU backend hook; this diagnostic is not part of serving.
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
using buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

static bool cpu_weight(ggml_tensor* w, const void* data, buffer& repacked, bool use_repack) {
    if (!use_repack || w->type != GGML_TYPE_Q4_K) {
        w->data = const_cast<void*>(data);
        return true;
    }
    auto* buft = ggml_backend_cpu_repack_buffer_type();
    if (!buft) return false;
    repacked.reset(ggml_backend_buft_alloc_buffer_n(buft, &w, 1));
    if (!repacked) return false;
    ggml_backend_tensor_set(w, data, 0, ggml_nbytes(w));
    return true;
}

extern "C" int q35_cpu_attn(int rows, int kv_rows, float eps, float base, float scale, const float* qg,
                           const float* k, const float* v, const float* q_norm, const float* k_norm,
                           float* output) {
    constexpr int D = 256, NQ = 16, NK = 2, KV_PAD = 256, ROT = 64;
    if (rows < 1 || kv_rows < rows || kv_rows > 512 || !(eps > 0 && base > 0 && scale > 0)) return -1;
    const int nv = ((kv_rows + KV_PAD - 1) / KV_PAD) * KV_PAD;
    const int start = kv_rows - rows;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(24 << 20) + size_t(rows) * (16 * D * NQ + nv) * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    auto tensor = [&](ggml_type type, int x, int y, int z, const void* data) {
        auto* t = ggml_new_tensor_3d(ctx, type, x, y, z);
        if (data) std::memcpy(t->data, data, ggml_nbytes(t));
        return t;
    };
    auto* x = tensor(GGML_TYPE_F32, 2 * D, NQ, rows, qg);
    auto* kp = tensor(GGML_TYPE_F32, D, NK, nv, nullptr);
    auto* vp = tensor(GGML_TYPE_F32, D, NK, nv, nullptr);
    std::memset(kp->data, 0, ggml_nbytes(kp));
    std::memset(vp->data, 0, ggml_nbytes(vp));
    std::memcpy(kp->data, k, size_t(kv_rows) * D * NK * sizeof(float));
    std::memcpy(vp->data, v, size_t(kv_rows) * D * NK * sizeof(float));
    auto viewg = [&](int off) {
        return ggml_view_3d(ctx, x, D, NQ, rows, x->nb[1], x->nb[2], off * sizeof(float));
    };
    auto norm = [&](ggml_tensor* a, const float* w) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, a, eps), tensor(GGML_TYPE_F32, D, 1, 1, w));
    };
    auto rope = [&](ggml_tensor* a, int n, int offset) {
        // For all-text batches the four MRoPE axes use the same positions.
        auto* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n * 4);
        auto* p = static_cast<int32_t*>(pos->data);
        for (int i = 0; i < 4 * n; ++i) p[i] = offset + i % n;
        int sections[4] = {11, 11, 10, 0};
        return ggml_rope_multi(ctx, a, pos, nullptr, ROT, sections, GGML_ROPE_TYPE_IMROPE,
                               0, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    auto* q = ggml_permute(ctx, rope(norm(viewg(0), q_norm), rows, start), 0, 2, 1, 3);
    auto* kr = ggml_cast(ctx, rope(norm(kp, k_norm), nv, 0), GGML_TYPE_F16);
    auto* kv = ggml_permute(ctx, kr, 0, 2, 1, 3);
    auto* vv = ggml_permute(ctx, ggml_cast(ctx, vp, GGML_TYPE_F16), 0, 2, 1, 3);
    auto* mask = tensor(GGML_TYPE_F16, nv, rows, 1, nullptr);
    auto* m = static_cast<ggml_fp16_t*>(mask->data);
    const auto neg_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < nv; ++j) m[i * nv + j] = j > start + i ? neg_inf : 0;
    auto* a = ggml_flash_attn_ext(ctx, q, kv, vv, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(a, kv_rows);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    auto* ax = ggml_reshape_3d(ctx, a, D, NQ, rows);
    auto* out = ggml_mul(ctx, ax, ggml_sigmoid(ctx, ggml_cont(ctx, viewg(D))));
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(output, out->data, ggml_nbytes(out));
    return 0;
}

extern "C" int q35_cpu_ple(int rows, float eps, const float* residual, const float* embedding,
                           const void* kw, const void* vw, const void* conv,
                           const float* kg, const float* qg, const float* cg,
                           const float* initial, float* output, float* tail) {
    constexpr int H = 2048, S = 4, D = H * S, K = 4, L = 3, HIST = (K - 1) * L;
    if (rows < 1 || rows > 512 || !(eps > 0)) return -1;
    // The im2col buffer alone takes K * D floats per row in the materialized graph.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(32 << 20) + size_t(rows) * D * 22 * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    auto tensor = [&](ggml_type type, int x, int y, int z, const void* data) {
        auto* t = ggml_new_tensor_3d(ctx, type, x, y, z);
        if (data) std::memcpy(t->data, data, ggml_nbytes(t));
        return t;
    };
    auto* x = tensor(GGML_TYPE_F32, H, S, rows, residual);
    auto* emb = tensor(GGML_TYPE_F32, H, rows, 1, embedding);
    ggml_set_no_alloc(ctx, true);
    auto* wk = tensor(GGML_TYPE_Q4_K, H, D, 1, nullptr);
    auto* wv = tensor(GGML_TYPE_Q4_K, H, H, 1, nullptr);
    ggml_set_no_alloc(ctx, false);
    buffer kbuf(nullptr, ggml_backend_buffer_free), vbuf(nullptr, ggml_backend_buffer_free);
    if (!cpu_weight(wk, kw, kbuf, true) || !cpu_weight(wv, vw, vbuf, true)) return -3;
    auto norm = [&](ggml_tensor* a, const float* gamma) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, a, H, S, rows), eps),
                        tensor(GGML_TYPE_F32, H, S, 1, gamma));
    };
    auto* k = norm(ggml_mul_mat(ctx, wk, emb), kg);
    auto* v = ggml_mul_mat(ctx, wv, emb);
    auto* q = norm(x, qg);
    auto* s = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, k, q)), 1.0f / sqrtf(H));
    auto* mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
    auto* gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
    auto* v3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, v, H, 1, rows), H, S, rows, 1);
    auto* gated = ggml_mul(ctx, v3, gate);
    auto* normalized = ggml_reshape_2d(ctx, norm(gated, cg), D, rows);
    auto* history = tensor(GGML_TYPE_F32, HIST, D, 1, nullptr);
    if (initial) std::memcpy(history->data, initial, ggml_nbytes(history));
    else std::memset(history->data, 0, ggml_nbytes(history));
    auto* pad = ggml_concat(ctx, history, ggml_transpose(ctx, normalized), 0);
    auto* padded = ggml_reshape_3d(ctx, pad, HIST + rows, 1, D);
    auto* ks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    auto* im = ggml_im2col(ctx, ks, padded, 1, 0, 0, 0, L, 0, false, GGML_TYPE_F32);
    auto* unfolded = ggml_reshape_4d(ctx, im, K, rows, D, 1);
    auto* w = tensor(GGML_TYPE_BF16, K, 1, D, conv);
    auto* c = ggml_mul_mat(ctx, w, unfolded);
    c = ggml_silu(ctx, ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, c, 2, 1, 0, 3)), H, S, rows));
    auto* y = ggml_add(ctx, x, ggml_add(ctx, gated, c));
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(output, y->data, ggml_nbytes(y));
    if (tail) {
        auto* samples = static_cast<const float*>(pad->data);
        for (int c = 0; c < D; ++c)
            std::memcpy(tail + c * HIST, samples + c * (HIST + rows) + rows, HIST * sizeof(float));
    }
    return 0;
}

extern "C" int q35_cpu_project(int cols, int outputs, int rows, int type, const void* weights,
                               const float* input, float* output, bool repack) {
    if (cols < 1 || cols > 8192 || outputs < 1 || outputs > 248320 || rows < 1 || rows > 512) return -1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(16 << 20) + size_t(rows) * (cols + outputs) * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    ggml_set_no_alloc(ctx, true);
    auto* w = ggml_new_tensor_2d(ctx, static_cast<ggml_type>(type), cols, outputs);
    buffer keep(nullptr, ggml_backend_buffer_free);
    if (!cpu_weight(w, weights, keep, repack)) return -3;
    ggml_set_no_alloc(ctx, false);
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    std::memcpy(x->data, input, ggml_nbytes(x));
    auto* y = ggml_mul_mat(ctx, w, x);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(output, y->data, ggml_nbytes(y));
    return 0;
}

extern "C" int q35_cpu_scatter(int rows, const float* residual, const float* branch,
                               const float* inject, float* output) {
    constexpr int H = 2048, S = 4;
    if (rows < 1 || rows > 512) return -1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(16 << 20) + size_t(rows) * H * S * 4 * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    auto* r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, S, rows);
    auto* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, rows);
    auto* i = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, rows);
    std::memcpy(r->data, residual, ggml_nbytes(r));
    std::memcpy(b->data, branch, ggml_nbytes(b));
    std::memcpy(i->data, inject, ggml_nbytes(i));
    auto* y = ggml_dsv4_hc_post(ctx, b, r, ggml_scale(ctx, ggml_sigmoid(ctx, i), 2.0f), nullptr);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(output, y->data, ggml_nbytes(y));
    return 0;
}

extern "C" int q35_cpu_ffn(int rows, const float* mixed, const void* const* weights, const int* types,
                           float* routed, float* shared, bool repack) {
    constexpr int N = 2048, F = 512, E = 256, K = 8;
    if (rows < 1 || rows > 512) return -1;
    // Account for both K-wide down/weighted tensors and the K-1 ordered sums.
    constexpr size_t row_floats = (3 * K + 2) * N + (3 * K + 3) * F + 4 * E;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(16 << 20) + size_t(rows) * row_floats * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    buffer keep[] = {{nullptr, ggml_backend_buffer_free}, {nullptr, ggml_backend_buffer_free},
                     {nullptr, ggml_backend_buffer_free}, {nullptr, ggml_backend_buffer_free},
                     {nullptr, ggml_backend_buffer_free}, {nullptr, ggml_backend_buffer_free},
                     {nullptr, ggml_backend_buffer_free}, {nullptr, ggml_backend_buffer_free}};
    auto wt = [&](int i, int x, int y, int e = 1) {
        ggml_set_no_alloc(ctx, true);
        auto* w = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(types[i]), x, y, e);
        ggml_set_no_alloc(ctx, false);
        return w;
    };
    auto* router_w = wt(0, N, E);
    auto* gate_w = wt(1, N, F, E);
    auto* up_w = wt(2, N, F, E);
    auto* down_w = wt(3, F, N, E);
    auto* sg_w = wt(4, N, F);
    auto* su_w = wt(5, N, F);
    auto* so_w = wt(6, F, N);
    auto* sr_w = wt(7, N, 1);
    ggml_tensor* ws[] = {router_w, gate_w, up_w, down_w, sg_w, su_w, so_w, sr_w};
    for (int i = 0; i < 8; ++i)
        if (!cpu_weight(ws[i], weights[i], keep[i], repack)) return -3;
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, rows);
    std::memcpy(x->data, mixed, ggml_nbytes(x));
    auto* probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, router_w, x));
    auto* ids = ggml_argsort_top_k(ctx, probs, K);
    auto* picks = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, rows), ids), K, rows);
    auto* denom = ggml_clamp(ctx, ggml_sum_rows(ctx, picks), 6.103515625e-5f, INFINITY);
    auto* weight = ggml_reshape_3d(ctx, ggml_div(ctx, picks, denom), 1, K, rows);
    auto* xe = ggml_reshape_3d(ctx, x, N, 1, rows);
    auto* gate = ggml_mul_mat_id(ctx, gate_w, xe, ids);
    auto* up = ggml_mul_mat_id(ctx, up_w, xe, ids);
    auto* act = ggml_swiglu_split(ctx, gate, up);
    auto* down = ggml_mul_mat_id(ctx, down_w, act, ids);
    auto* expert = ggml_mul(ctx, down, weight);
    auto* sum = ggml_view_2d(ctx, expert, N, rows, expert->nb[2], 0);
    for (int i = 1; i < K; ++i)
        sum = ggml_add(ctx, sum, ggml_view_2d(ctx, expert, N, rows, expert->nb[2], i * expert->nb[1]));
    auto* sg = ggml_mul_mat(ctx, sg_w, x);
    auto* su = ggml_mul_mat(ctx, su_w, x);
    auto* so = ggml_mul_mat(ctx, so_w, ggml_swiglu_split(ctx, sg, su));
    so = ggml_mul(ctx, so, ggml_sigmoid(ctx, ggml_mul_mat(ctx, sr_w, x)));
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    ggml_build_forward_expand(graph, so);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(routed, sum->data, ggml_nbytes(sum));
    std::memcpy(shared, so->data, ggml_nbytes(so));
    return 0;
}

extern "C" int q35_cpu_hc(int rows, float eps, const float* residual, const float* gamma,
                          const void* down, const void* up, bool head, float* mixed, float* inject) {
    constexpr int H = 2048, S = 4, D = H * S, R = 256;
    if (rows < 1 || rows > 512 || !(eps > 0) || (!head && !inject)) return -1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(16 << 20) + size_t(rows) * (8 * D + 4 * R) * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    auto* input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, S, rows);
    auto* w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);
    auto* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, D, R + (head ? 0 : S));
    auto* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, R, D);
    std::memcpy(input->data, residual, ggml_nbytes(input));
    std::memcpy(w_norm->data, gamma, ggml_nbytes(w_norm));
    std::memcpy(w_down->data, down, ggml_nbytes(w_down));
    std::memcpy(w_up->data, up, ggml_nbytes(w_up));
    auto* x = ggml_mul(ctx, ggml_rms_norm(ctx, input, eps), w_norm);
    auto* di = ggml_scale(ctx, ggml_mul_mat(ctx, w_down, ggml_reshape_2d(ctx, x, D, rows)), 1.0f / S);
    auto* lo = head ? di : ggml_view_2d(ctx, di, R, rows, di->nb[1], 0);
    auto* gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo)), H, S, rows);
    ggml_tensor* out = nullptr;
    if (head) {
        auto* y = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
        out = ggml_cont(ctx, ggml_view_2d(ctx, y, H, rows, y->nb[2], 0));
        for (int s = 1; s < S; ++s)
            out = ggml_add(ctx, out, ggml_view_2d(ctx, y, H, rows, y->nb[2], s * y->nb[1]));
        out = ggml_scale(ctx, out, 1.0f / S);
    } else {
        out = ggml_dsv4_hc_pre_gated(ctx, x, gate, 1.0f / S);
    }
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(mixed, out->data, ggml_nbytes(out));
    if (!head) {
        auto* in = static_cast<const float*>(di->data);
        for (int i = 0; i < rows; ++i) std::memcpy(inject + i * S, in + i * (R + S) + R, S * sizeof(float));
    }
    return 0;
}

extern "C" int q35_cpu_gdn(int rows, float eps, const float* qkvz, const float* ab,
                           const float* conv, const float* dt, const float* a, const float* gamma,
                           const float* history, const float* prior, float* result, float* state) {
    constexpr int H = 128, K = 16, V = 32, W = 4;
    constexpr int C = (2 * K + V) * H, Z = V * H, A = 2 * V;
    if (rows < 1 || rows > 512 || !(eps > 0)) return -1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(
        ggml_init({size_t(16 << 20) + size_t(rows) * (7 * C + 6 * Z) * sizeof(float), nullptr, false}), ggml_free);
    if (!mem) return -2;
    auto* ctx = mem.get();
    auto matrix = [&](int64_t first, int64_t second, const float* data) {
        auto* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, first, second);
        if (data) std::memcpy(t->data, data, ggml_nbytes(t));
        return t;
    };
    auto* padded = matrix(rows + W - 1, C, nullptr);
    auto* p = static_cast<float*>(padded->data);
    auto* zp = matrix(Z, rows, nullptr);
    auto* z = static_cast<float*>(zp->data);
    for (int c = 0; c < C; ++c) {
        for (int i = 0; i < W - 1; ++i)
            p[c * (rows + W - 1) + i] = history ? history[i * C + c] : 0;
        for (int i = 0; i < rows; ++i)
            p[c * (rows + W - 1) + W - 1 + i] = qkvz[i * (C + Z) + c];
    }
    for (int i = 0; i < rows; ++i)
        std::memcpy(z + i * Z, qkvz + i * (C + Z) + C, Z * sizeof(float));
    auto* mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, padded, matrix(W, C, conv)));
    auto view = [&](int heads, int offset) {
        return ggml_view_4d(ctx, mixed, H, heads, rows, 1,
                            H * sizeof(float), C * sizeof(float), rows * C * sizeof(float),
                            offset * sizeof(float));
    };
    auto l2 = [&](ggml_tensor* x) {
        return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / H), 1.0f / sqrtf(H));
    };
    auto* q = l2(view(K, 0));
    auto* k = l2(view(K, K * H));
    auto* v = view(V, 2 * K * H);
    auto* b0 = matrix(A, rows, ab);
    auto* beta = ggml_view_4d(ctx, b0, 1, V, rows, 1, sizeof(float), A * sizeof(float),
                             rows * A * sizeof(float), 0);
    auto* alpha = ggml_view_2d(ctx, b0, V, rows, A * sizeof(float), V * sizeof(float));
    auto* g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, matrix(V, 1, dt))), matrix(V, 1, a));
    g = ggml_reshape_4d(ctx, g, 1, V, rows, 1);

    auto* s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, H, V, 1);
    if (prior) std::memcpy(s->data, prior, ggml_nbytes(s));
    else std::memset(s->data, 0, ggml_nbytes(s));
    auto* packed = ggml_gated_delta_net_ext(ctx, q, k, v, g, ggml_sigmoid(ctx, beta), s,
                                         nullptr, nullptr, nullptr, nullptr, false);
    auto* y = ggml_view_3d(ctx, packed, H, V, rows, H * sizeof(float), Z * sizeof(float), 0);
    auto* y_norm = ggml_mul(ctx, ggml_rms_norm(ctx, y, eps), matrix(H, 1, gamma));
    auto* gate = ggml_sigmoid(ctx, ggml_reshape_3d(ctx, zp, H, V, rows));
    auto* out = ggml_mul(ctx, y_norm, gate);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto rc = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    std::memcpy(result, out->data, ggml_nbytes(out));
    if (state) std::memcpy(state, static_cast<float*>(packed->data) + rows * Z, ggml_nbytes(s));
    return 0;
}
