// Scalar replica of the pinned CPU dense attention (q35_cpu_gdn.cpp: q35_cpu_attn) and its three
// Flash Attention paths in ggml-cpu ops.cpp: one row at a time with online softmax (fewer than 64
// query rows), split-KV with one chunk per thread then a merge (one query row, 512 or more KV
// columns), and 64x64 tiles (64 or more query rows). nv is the padded KV width the graph sees and
// nth its thread count; only split-KV depends on nth. Build with -ffp-contract=off -mfma -mf16c; the
// fma calls mark where GCC contracts ops.cpp, which is C++ built with its default contraction.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr int D = 256, NQ = 16, NK = 2, ROT = 64;
constexpr int KV_TILE = 64;

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float flt(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// ggml_v_expf (AVX2/FMA)
float v_expf(float x) {
    const float r = 0x1.8p23f, z = std::fma(x, 0x1.715476p+0f, r), n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = bits(z) << 23;
    const float k = flt(e + bits(1.0f)), u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, 0x1.ffffecp-1f * b);
    if (!(std::fabs(n) > 126.f)) return std::fma(j, k, k);
    const uint32_t g = n <= 0.f ? 0x82000000u : 0u;
    const float s1 = flt(g + 0x7f000000u), s2 = flt(e - g);
    if (std::fabs(n) > 192.f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}

uint16_t f16(float x) { return _cvtss_sh(x, 0); }
float f32(uint16_t h) { return _cvtsh_ss(h); }

float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    return 1.0f / std::sqrt(mean + eps);
}

// ggml_vec_dot_f16_f32 (AVX2/F16C): K is F16, Q stays F32 (the F16 vec_dot_type is F32 at this
// llama.cpp pin). Four 8-lane FMA accumulators, (a0 + a1) + (a2 + a3), then (r0 + r2) + (r1 + r3).
float dot_f16_f32(const uint16_t* x, const float* y, int n) {
    float c[4][8] = {};
    for (int i = 0; i < n; i += 32)
        for (int a = 0; a < 4; ++a)
            for (int l = 0; l < 8; ++l) c[a][l] = std::fma(f32(x[i + 8 * a + l]), y[i + 8 * a + l], c[a][l]);
    float acc[8], r[4];
    for (int l = 0; l < 8; ++l) acc[l] = (c[0][l] + c[1][l]) + (c[2][l] + c[3][l]);
    for (int l = 0; l < 4; ++l) r[l] = acc[l] + acc[l + 4];
    return (r[0] + r[2]) + (r[1] + r[3]);
}

void norm_rope(float* x, const float* w, int width, float eps, int pos, float theta_scale) {
    const float s = rms_scale(x, width, eps);
    for (int i = 0; i < width; ++i) x[i] = (x[i] * s) * w[i];
    float theta = (float) pos;
    for (int p = 0; p < ROT / 2; ++p) {
        const float c = std::cos(theta), sn = std::sin(theta);
        const int a = p, b = p + ROT / 2;  // NEOX pairs in the first 64 dims (IMROPE, all-text positions)
        const float x0 = x[a], x1 = x[b];
        // rotate_pairs is contracted in the pinned build (checked against ggml_rope_multi)
        x[a] = std::fma(x0, c, -(x1 * sn));
        x[b] = std::fma(x0, sn, x1 * c);
        theta *= theta_scale;
    }
}

// ggml_compute_forward_flash_attn_ext_f16_one_chunk over KV columns [c0, c1) for one query row;
// masked columns (j > last) are skipped. Leaves acc, S and M unnormalised.
void one_chunk(const float* q, const uint16_t* kh, const uint16_t* vh, int kvh, int c0, int c1, int last,
               const uint8_t* visible, float scale, float* acc, float& S, float& M) {
    S = 0.f;
    M = -INFINITY;
    std::fill(acc, acc + D, 0.f);
    for (int j = c0; j < c1; ++j) {
        if (j > last || (visible && !visible[j])) continue;
        float s = dot_f16_f32(&kh[((size_t) j * NK + kvh) * D], q, D);
        s = s * scale;
        s += 0.0f;
        const float Mold = M;
        float ms = 1.0f, vs = 1.0f;
        if (s > M) {
            M = s;
            ms = std::exp(Mold - M);
            for (int i = 0; i < D; ++i) acc[i] = acc[i] * ms;
        } else {
            vs = std::exp(s - M);
        }
        const uint16_t* vv = &vh[((size_t) j * NK + kvh) * D];
        for (int i = 0; i < D; ++i) acc[i] = std::fma(f32(vv[i]), vs, acc[i]);
        S = std::fma(S, ms, vs);
    }
}

// ggml_flash_attn_ext_reduce_partials: chunk_size = ceil(nv / nth), merged in chunk order.
void split_kv(const float* q, const uint16_t* kh, const uint16_t* vh, int kvh, int nv, int nth, int last,
              const uint8_t* visible, float scale, float* out) {
    const int chunk = (nv + nth - 1) / nth;
    std::vector<float> part(D);
    float Mf = -INFINITY, Sf = 0.f;
    std::fill(out, out + D, 0.f);
    for (int c = 0; c < nth; ++c) {
        const int c0 = c * chunk;
        if (c0 >= nv) continue;
        float S, M;
        one_chunk(q, kh, vh, kvh, c0, std::min(c0 + chunk, nv), last, visible, scale, part.data(), S, M);
        if (S == 0.0f) continue;
        const float Mn = std::fmax(Mf, M), so = std::exp(Mf - Mn), sn = std::exp(M - Mn);
        for (int i = 0; i < D; ++i)
            out[i] = std::fma(out[i], so, part[i] * sn);
        Sf = std::fma(Sf, so, S * sn);
        Mf = Mn;
    }
    const float inv = Sf != 0.0f ? 1.0f / Sf : 1.0f;
    if (Sf != 0.0f) for (int i = 0; i < D; ++i) out[i] = out[i] * inv;
}

// ggml_compute_forward_flash_attn_ext_tiled for one query row. Grouping rows into 64-row tiles
// changes nothing per row: a KV tile skipped for every row of a tile would be all -inf for this one.
void tiled(const float* q, const float* key_tiles, const uint16_t* vh, int kvh, int nv, int last,
           const uint8_t* visible, float scale, float* acc) {
    constexpr int T = KV_TILE;
    float S = 0.f, M = -INFINITY, kq[T];
    std::fill(acc, acc + D, 0.f);
    for (int ic = 0; ic < nv; ic += T) {
        if (ic > last) continue;  // every column masked
        const float* keys = key_tiles + size_t(ic) * D;
        // Vectorize across distinct KQ results, keeping the CPU GEMM FMA chain for each.
        for (int t = 0; t < T; t += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (int d = 0; d < D; ++d)
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(keys + d * T + t), _mm256_set1_ps(q[d]), sum);
            _mm256_storeu_ps(kq + t, sum);
        }
        for (int t = 0; t < T; ++t) {
            const bool kept = ic + t <= last && (!visible || visible[ic + t]);
            kq[t] = kept ? kq[t] * scale + 0.0f : -INFINITY;
        }
        float mx = -INFINITY;
        for (int t = 0; t < T; ++t) mx = mx > kq[t] ? mx : kq[t];
        if (mx == -INFINITY) continue;
        const float Mn = std::fmax(M, mx);
        if (Mn > M) {
            const float ms = std::exp(M - Mn);
            for (int i = 0; i < D; ++i) acc[i] = acc[i] * ms;
            S *= ms;
        }
        M = Mn;
        double sum = 0;  // ggml_vec_soft_max_f32: v_expf, one 8-lane horizontal sum per step
        for (int g = 0; g < T; g += 8) {
            for (int l = 0; l < 8; ++l) kq[g + l] = v_expf(kq[g + l] - Mn);
            const float a0 = kq[g] + kq[g + 4], a1 = kq[g + 1] + kq[g + 5], a2 = kq[g + 2] + kq[g + 6],
                        a3 = kq[g + 3] + kq[g + 7];
            sum += (double) ((a0 + a2) + (a1 + a3));
        }
        S = (float) ((double) S + sum);
        for (int t = 0; t < T; ++t) {
            const uint16_t* value = vh + (size_t(ic + t) * NK + kvh) * D;
            const __m256 weight = _mm256_set1_ps(kq[t]);
            for (int i = 0; i < D; i += 8) {
                const __m128i half = _mm_loadu_si128(reinterpret_cast<const __m128i*>(value + i));
                const __m256 sum = _mm256_fmadd_ps(_mm256_cvtph_ps(half), weight, _mm256_loadu_ps(acc + i));
                _mm256_storeu_ps(acc + i, sum);
            }
        }
    }
    const float inv = S == 0.0f ? 0.0f : 1.0f / S;
    for (int i = 0; i < D; ++i) acc[i] = acc[i] * inv;
}
}  // namespace

extern "C" int q35_attn_exact_masked(int rows, int kv_rows, int nv, int nth, float eps, float base, float scale,
                                     const float* qg, const float* k, const float* v, const float* q_norm,
                                     const float* k_norm, float* output, const uint8_t* visible) {
    if (rows < 1 || kv_rows < rows || nv < kv_rows || nv % KV_TILE || nth < 1 ||
        !(eps > 0 && base > 0 && scale > 0)) return -1;
    const float theta_scale = std::pow(base, -2.0f / ROT);
    const int start = kv_rows - rows;
    std::vector<uint16_t> kh((size_t) nv * NK * D, 0), vh((size_t) nv * NK * D, 0);
    float tmp[D];
    for (int j = 0; j < kv_rows; ++j)
        for (int h = 0; h < NK; ++h) {
            std::memcpy(tmp, k + ((size_t) j * NK + h) * D, sizeof tmp);
            norm_rope(tmp, k_norm, D, eps, j, theta_scale);
            for (int i = 0; i < D; ++i) {
                kh[((size_t) j * NK + h) * D + i] = f16(tmp[i]);
                vh[((size_t) j * NK + h) * D + i] = f16(v[((size_t) j * NK + h) * D + i]);
            }
        }
    std::vector<float> key_tiles;
    if (rows >= KV_TILE) {
        key_tiles.resize(size_t(NK) * nv * D);
        for (int h = 0; h < NK; ++h)
            for (int j = 0; j < nv; ++j) {
                float* tile = key_tiles.data() + (size_t(h) * nv + (j / KV_TILE) * KV_TILE) * D;
                const uint16_t* key = kh.data() + (size_t(j) * NK + h) * D;
                for (int d = 0; d < D; ++d) tile[d * KV_TILE + j % KV_TILE] = f32(key[d]);
            }
    }
    #pragma omp parallel for if(rows >= KV_TILE) schedule(dynamic, 1)
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < NQ; ++h) {
            const float* src = qg + ((size_t) r * NQ + h) * 2 * D;
            float q[D], acc[D];
            std::memcpy(q, src, sizeof q);
            norm_rope(q, q_norm, D, eps, start + r, theta_scale);
            const int kvh = h / (NQ / NK), last = start + r;
            const uint8_t* mask = visible ? visible + size_t(r) * kv_rows : nullptr;
            if (rows == 1 && nv >= 512) {
                split_kv(q, kh.data(), vh.data(), kvh, nv, nth, last, mask, scale, acc);
            } else if (rows >= 64) {
                tiled(q, key_tiles.data() + size_t(kvh) * nv * D, vh.data(), kvh, nv, last, mask, scale, acc);
            } else {
                float S, M;
                one_chunk(q, kh.data(), vh.data(), kvh, 0, nv, last, mask, scale, acc, S, M);
                const float inv = S == 0.0f ? 0.0f : 1.0f / S;
                for (int i = 0; i < D; ++i) acc[i] = acc[i] * inv;
            }
            for (int i = 0; i < D; ++i) {
                const float gate = src[D + i];
                output[((size_t) r * NQ + h) * D + i] = acc[i] * (1.0f / (1.0f + std::exp(-gate)));
            }
        }
    return 0;
}

extern "C" int q35_attn_exact(int rows, int kv_rows, int nv, int nth, float eps, float base, float scale,
                              const float* qg, const float* k, const float* v, const float* q_norm,
                              const float* k_norm, float* output) {
    return q35_attn_exact_masked(rows, kv_rows, nv, nth, eps, base, scale, qg, k, v, q_norm, k_norm, output, nullptr);
}

extern "C" float q35_vec_dot_f32(int n, const float* x, const float* y);

namespace {
constexpr int IDX_WIDTH = 128, IDX_HEADS = 4, IDX_POOL = 4, IDX_BUDGET = 2048, IDX_PAD = 64;
}

extern "C" void q35_qsa_exact_pools(int count, float eps, float base, const float* raw_keys,
                                    const float* k_norm, float* keys) {
    const float theta_scale = std::pow(base, -2.0f / ROT);
    for (int p = 0; p < count; ++p) {
        float* pool = keys + size_t(p) * IDX_WIDTH;
        const float* members = raw_keys + size_t(p * IDX_POOL) * IDX_WIDTH;
        for (int d = 0; d < IDX_WIDTH; ++d) {
            float sum = f32(f16(members[d]));
            for (int i = 1; i < IDX_POOL; ++i) sum += f32(f16(members[i * IDX_WIDTH + d]));
            pool[d] = sum * (1.0f / IDX_POOL);
        }
        norm_rope(pool, k_norm, IDX_WIDTH, eps, p * IDX_POOL, theta_scale);
        for (int d = 0; d < IDX_WIDTH; ++d) pool[d] = f32(f16(pool[d]));
    }
}

// QSA selection for one contiguous, all-text sequence. Keep the -inf padded
// scores in the sort for tie behavior. The result is in KV-cell order.
extern "C" void q35_qsa_exact_select(int rows, int kv_rows, const float* query, const float* keys,
                                      uint8_t* visible) {
    const int start = kv_rows - rows, count = kv_rows / IDX_POOL;
    const int padded = (count + IDX_PAD) / IDX_PAD * IDX_PAD;
    const int top = std::min(padded, IDX_BUDGET / IDX_POOL);
    const float scale = 1.0f / std::sqrt(float(IDX_WIDTH));
    std::vector<float> scores(padded);
    std::vector<int> indices(padded);
    for (int r = 0; r < rows; ++r) {
        const int pos = start + r, complete = (pos + 1) / IDX_POOL;
        uint8_t* mask = visible + size_t(r) * kv_rows;
        std::fill_n(mask, kv_rows, uint8_t(0));
        std::fill(mask + complete * IDX_POOL, mask + pos + 1, uint8_t(1));
        if (complete <= top) {
            std::fill_n(mask, complete * IDX_POOL, uint8_t(1));
            continue;
        }
        const float* q = query + size_t(r) * IDX_HEADS * IDX_WIDTH;
        for (int p = 0; p < complete; ++p) {
            float score = 0.0f;
            const float* key = keys + size_t(p) * IDX_WIDTH;
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float dot = q35_vec_dot_f32(IDX_WIDTH, q + h * IDX_WIDTH, key);
                score = std::fma(std::fmax(dot, 0.0f), scale, score);
            }
            scores[p] = score;
        }
        std::fill(scores.begin() + complete, scores.end(), -INFINITY);
        for (int p = 0; p < padded; ++p) indices[p] = p;
        std::partial_sort(indices.begin(), indices.begin() + top, indices.end(),
                          [&](int a, int b) { return scores[a] > scores[b]; });
        for (int j = 0; j < top; ++j)
            std::fill_n(mask + indices[j] * IDX_POOL, IDX_POOL, uint8_t(1));
    }
}

extern "C" int q35_qsa_exact_mask(int rows, int kv_rows, float eps, float base, const float* q,
                                   const float* raw_keys, const float* q_norm, const float* k_norm,
                                   uint8_t* visible) {
    if (rows < 1 || kv_rows < rows || !(eps > 0 && base > 0)) return -1;
    const int count = kv_rows / IDX_POOL;
    const float theta_scale = std::pow(base, -2.0f / ROT);
    std::vector<float> keys(size_t(count) * IDX_WIDTH);
    q35_qsa_exact_pools(count, eps, base, raw_keys, k_norm, keys.data());
    std::vector<float> query(q, q + size_t(rows) * IDX_HEADS * IDX_WIDTH);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < IDX_HEADS; ++h)
            norm_rope(query.data() + (size_t(r) * IDX_HEADS + h) * IDX_WIDTH,
                      q_norm, IDX_WIDTH, eps, kv_rows - rows + r, theta_scale);
    q35_qsa_exact_select(rows, kv_rows, query.data(), keys.data(), visible);
    return 0;
}
