// Strict floating-point build for CPU-order Qwen4-35B projection diagnostics.
#include "kernels.hpp"
#include "q35_cpu_order.cuh"

#include <stdexcept>
#include <string>

namespace fnx {

void q35_project_cpu_order(const DW& w, const void* packed, float* output, int rows, int logical_rows,
                           int row_offset, void* stream) {
    if (logical_rows < 1 || row_offset < 0 || (logical_rows > 1 && rows > logical_rows - row_offset))
        throw std::runtime_error("35b: invalid logical width for CPU-order projection");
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
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("35b: CPU-order projection: ") + cudaGetErrorString(error));
}

}  // namespace fnx
