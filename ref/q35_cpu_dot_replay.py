"""CPU-only probes using the pinned ggml-cpu dot implementations."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import cast, gdn_first_layer
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from refio import tokens


class CpuDot:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.lib.ggml_cpu_init.argtypes = ()
        self.lib.ggml_cpu_init.restype = None
        self.lib.ggml_cpu_init()
        self.quants = {
            "Q8_K": self.lib.quantize_row_q8_K,
            "BF16": self.lib.ggml_cpu_fp32_to_bf16,
        }
        for quant in self.quants.values():
            quant.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
            quant.restype = None
        self.lib.ggml_row_size.argtypes = (ct.c_int, ct.c_int64)
        self.lib.ggml_row_size.restype = ct.c_size_t
        self.ops = {
            "Q4_K": ("Q8_K", self.lib.ggml_vec_dot_q4_K_q8_K),
            "Q6_K": ("Q8_K", self.lib.ggml_vec_dot_q6_K_q8_K),
            "BF16": ("BF16", self.lib.ggml_vec_dot_bf16),
        }
        for _, dot in self.ops.values():
            dot.argtypes = (ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int)
            dot.restype = None

    def q8k_rows(self, activation):
        rows = np.ascontiguousarray(activation, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] % 256:
            raise ValueError("Q8_K rows must contain whole original blocks")
        width = rows.shape[1]
        size = self.lib.ggml_row_size(GGMLQuantizationType.Q8_K.value, width)
        result = np.zeros((len(rows), size), dtype=np.uint8)
        quant = self.quants["Q8_K"]
        for i in range(len(rows)):
            quant(rows[i].ctypes.data, result[i].ctypes.data, width)
        return result.reshape(len(rows), width // 256, -1)

    def __call__(self, tensor, activation):
        if tensor.tensor_type.name not in self.ops:
            raise ValueError(f"unsupported GGUF matrix: {tensor.tensor_type}")
        fmt, fn = self.ops[tensor.tensor_type.name]
        x = np.ascontiguousarray(activation, dtype=np.float32)
        c = x.shape[-1]
        w = np.ascontiguousarray(tensor.data)
        if (x.ndim != 2 or w.ndim != 2 or (fmt == "Q8_K" and c % 256) or
                w.shape[1] * w.itemsize != self.lib.ggml_row_size(tensor.tensor_type.value, c)):
            raise ValueError("bad GGUF rows or dot shape")
        block = ct.create_string_buffer(self.lib.ggml_row_size(GGMLQuantizationType[fmt].value, c))
        quant = self.quants[fmt]
        y = np.empty((len(x), len(w)), dtype=np.float32)
        for i in range(len(x)):
            quant(x.ctypes.data + i * x.strides[0], block, c)
            wp, yp = w.ctypes.data, y.ctypes.data + i * y.strides[0]
            for j in range(len(w)):
                fn(c, yp + 4 * j, 0, wp + j * w.strides[0], 0, block, 0, 1)
        return y


def replay(model, ref, prompt, lib):
    capture = read_ref(ref, tokens(prompt), 512)
    reader = GGUFReader(model)
    t = {x.name: x for x in reader.tensors}

    def w(name):
        return dequantize(t[name].data, t[name].tensor_type)

    p = "blk.0."
    q = t[p + "attn_qkv_gate.weight"]
    o = t[p + "ssm_out.weight"]
    meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])
    props = {n: w(p + n) for n in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
    h = capture["hc_init"]
    x, inj = hc(h, w, p + "hc_attn", eps, "f32")
    xref, aref = capture["hc_mixed-0.attn"], capture["beta_alpha-0"]
    qref, yref, boref = (capture[f"{n}-0"] for n in ("linear_attn_qkvz", "final_output", "linear_attn_out"))
    router = w(p + "ffn_gate_inp.weight").astype("f8").T
    router_ref = capture["hc_mixed-0.ffn"].astype("f8") @ router
    dot = CpuDot(lib)
    y_math = lambda a, b: cast(b, "q8_K") @ dequantize(a.data, a.tensor_type).T

    def margin(bo):
        f, _ = hc(scatter(h, bo, inj), w, p + "hc_ffn", eps, "f32")
        return cutoff(router_ref, f.astype("f8") @ router)

    result = {"hc_ref": margin(boref), "exact_quantizer": {}}
    for name, f in (("cpu_dot", dot), ("numpy_dot", y_math)):
        qq = f(q, xref)
        yy = gdn_first_layer(qref, aref, props, eps)
        result["exact_quantizer"][name] = {
            "matched_qkvz": score(qref, qq),
            "matched_out": score(boref, f(o, yref)),
            "local_gdn": score(yref, yy),
            "matched_out_margin": margin(f(o, yref)),
            "replayed_gdn_margin": margin(f(o, yy)),
            "replayed_qkvz_margin": margin(f(o, gdn_first_layer(qq, aref, props, eps))),
            "end_to_end_margin": margin(f(o, gdn_first_layer(f(q, x), x @ w(p + "ssm_beta_alpha.weight").T, props, eps))),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "ref", "prompt", "lib"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.ref, a.prompt, a.lib), indent=2, allow_nan=False))
