// Strict floating-point build for CPU-order Qwen4-35B projection diagnostics.
#include "kernels.hpp"
#include "q35_cpu_gdn.cuh"
#include "q35_cpu_hc.cuh"
#include "q35_cpu_order.cuh"

#include <stdexcept>
#include <string>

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
    q35::hc_scatter_cpu_order<<<dim3(rows, q35::hc_streams), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, branch, inject);
    check_launch("35b: CPU-order HC scatter");
}

void q35_hc_read_cpu_order(float* residual, const float* branch, const float* prev_inject, const float* norm,
                           const Q8S& down, const Q8S& up, float* inject, float* mixed, float* scratch,
                           float eps, int rows, bool tiny, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (branch) q35_hc_scatter_cpu_order(residual, branch, prev_inject, rows, stream);
    q35::hc_norm_cpu_order<<<dim3(rows, q35::hc_streams), 256, 0, s>>>(residual, norm, eps, scratch);
    check_launch("35b: CPU-order HC norm");
    auto* lo = scratch + size_t(rows) * q35::hc_size;
    const int count = q35::hc_rank + (inject ? q35::hc_streams : 0);
    const dim3 grid_down((count + 7) / 8, rows), grid_up(q35::hc_width / 8, rows);
    if (tiny) {
        q35::hc_down_cpu_order<true><<<grid_down, 256, 0, s>>>(down.bf16, scratch, lo, inject, count);
        check_launch("35b: CPU-order HC down");
        q35::hc_up_cpu_order<true><<<grid_up, 256, 0, s>>>(up.bf16, scratch, lo, mixed, !inject);
    } else {
        q35::hc_down_cpu_order<false><<<grid_down, 256, 0, s>>>(down.bf16, scratch, lo, inject, count);
        check_launch("35b: CPU-order HC down");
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

void q35_gdn_prompt_cpu_order(const float* qkvz, const float* ab, const float* history, const float* conv,
                              const float* dt, const float* a, const float* gamma, float* state, const int* ctl,
                              int nk, int nv, const int* vmap, int rows, float eps, float* mixed, float* out,
                              void* stream) {
    constexpr int H = q35::cpu_gdn_head;
    const auto s = static_cast<cudaStream_t>(stream);
    q35::gdn_conv_cpu_order<<<dim3(rows, 2 * nk + nv), H, 0, s>>>(qkvz, history, conv, ctl, nk, nv, eps, mixed);
    check_launch("35b: CPU-order GDN convolution");
    q35::gdn_scan_cpu_order<<<dim3(nv, H / 32), 32, 0, s>>>(mixed, ab, dt, a, state, vmap, nk, nv, rows, out);
    check_launch("35b: CPU-order GDN recurrence");
    q35::gdn_gate_cpu_order<<<dim3(rows, nv), H, 0, s>>>(qkvz, gamma, nk, nv, eps, out);
    check_launch("35b: CPU-order GDN gate");
}

}  // namespace fnx
