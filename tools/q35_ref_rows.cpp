// Compare real GGUF token and PLE row bytes against a compatible llama.cpp's CPU decoders.
#include "../src/q35_rows.hpp"
#include "../src/q35_shape.hpp"
#include "../src/q35_quant.hpp"
#include "ggml.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace fnx::q35;

static void compare(const char* file, ggml_type type, int n) {
    const auto* traits = ggml_get_type_traits(type);
    std::vector<uint8_t> row(ggml_row_size(type, n));
    std::ifstream in(file, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(row.data()), row.size()) || in.peek() != EOF)
        throw std::runtime_error(std::string(file) + ": expected exactly one row");
    std::vector<float> want(n), got(n);
    traits->to_float(row.data(), want.data(), n);
    if (type == GGML_TYPE_Q4_K) q4_k_row(row.data(), got.data(), n, ggml_fp16_to_fp32);
    if (type == GGML_TYPE_Q5_0) q5_0_row(row.data(), got.data(), n, ggml_fp16_to_fp32);
    if (type == GGML_TYPE_Q6_K)
        for (int i = 0; i < n; ++i) got[i] = q6_k_value(row.data() + i / 256 * 210, i % 256, ggml_fp16_to_fp32);
    for (int i = 0; i < n; ++i)
        if (std::memcmp(&want[i], &got[i], sizeof(float)))
            throw std::runtime_error(std::string(file) + ": mismatch at element " + std::to_string(i));
    if (type == GGML_TYPE_Q4_K) {
        for (int i = 0; i < n; ++i) {
            const float v = q4_k_value(row.data() + i / 256 * 144, i % 256, ggml_fp16_to_fp32);
            if (std::memcmp(&v, &want[i], sizeof(float))) throw std::runtime_error("Q4_K scalar dequant mismatch");
        }
    }
    std::printf("%s: %d values bit-identical to ggml CPU\n", traits->type_name, n);
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: q35_ref_rows Q4_K_TOKEN_ROW Q5_0_PLE_ROW Q6_K_EXPERT_DOWN_ROW");
        compare(argv[1], GGML_TYPE_Q4_K, width);
        compare(argv[2], GGML_TYPE_Q5_0, ple_dim);
        compare(argv[3], GGML_TYPE_Q6_K, ff);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
