"""Isolate the BF16 PLE convolution on the pinned CPU residual."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_cpu_dot_replay import CpuDot
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, ple, scatter
from refio import tokens


def replay(model, capture, prompt, lib):
    r = read_ref(capture, tokens(prompt), 512)
    gg = GGUFReader(model)
    tensors = {x.name: x for x in gg.tensors}
    ep = gg.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(ep.parts[ep.data[0]][0])

    def weight(name):
        w = tensors[name]
        return dequantize(w.data, w.tensor_type)

    base = r["l_last-0"].reshape(-1, 4, 2048)
    gated, conv = (r[f"ple_{k}-1"] for k in ("gated_value", "conv_out"))
    residual = base + (gated + conv).reshape(base.shape)
    proj = CpuDot(lib)
    out = {}
    router = weight("blk.1.ffn_gate_inp.weight").astype("f8").T
    rf = r["hc_mixed-1.ffn"].astype("f8") @ router
    for fmt in ("f32", "bf16"):
        z, vg, cv = ple(base, r["ple_embd"], weight, "blk.1.ple", eps, "q8_K",
                        projection=lambda name, x, _fmt: proj(tensors[name], x), conv_mode=fmt)
        ax, i = hc(z, weight, "blk.1.hc_attn", eps, "bf16")
        fx, _ = hc(scatter(z, r["linear_attn_out-1"], i), weight, "blk.1.hc_ffn", eps, "bf16")
        out[fmt] = {
            "gated": score(gated, vg),
            "conv": score(conv, cv),
            "residual": score(residual.reshape(-1, 8192), z.reshape(-1, 8192)),
            "attention_mix": score(r["hc_mixed-1.attn"], ax),
            "router_with_fixed_recurrent_output": cutoff(rf, fx.astype("f8") @ router),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "capture", "prompt", "lib"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.capture, a.prompt, a.lib), indent=2, allow_nan=False))
