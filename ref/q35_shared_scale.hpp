#pragma once

#include "../src/q35_quant.hpp"
#include <cuda_runtime_api.h>

extern "C" cudaError_t q35_collect_q8k_extrema(const float*, const uint8_t*, fnx::q35::Q8KExtremum*, int, int, cudaStream_t);
extern "C" cudaError_t q35_combine_q8k_extrema(const fnx::q35::Q8KExtremum*, const fnx::q35::Q8KExtremum*,
                                             const fnx::q35::Q8KExtremum*, const uint8_t*, fnx::q35::Q8KExtremum*,
                                             int, int, cudaStream_t);
extern "C" cudaError_t q35_quantize_q8k_masked(const float*, const uint8_t*, const fnx::q35::Q8KExtremum*,
                                             void*, int, int, cudaStream_t);
extern "C" cudaError_t q35_project_q8k_native(const uint8_t*, const void*, float*,
                                             int, int, int, bool, cudaStream_t);
