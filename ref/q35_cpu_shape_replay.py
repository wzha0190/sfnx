"""Find shape-dependent projection arithmetic without changing contexts or inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_cpu_gdn_replay import CpuFfn, CpuGdn, CpuGraph, CpuHc
from q35_layer_cmp import score
from q35_margin_trace import cutoff
from refio import tokens


def replay(model, tap, fixture, library):
    r = read_ref(tap, tokens(fixture), 512)
    reader = GGUFReader(model)
    t = {x.name: x for x in reader.tensors}
    ep = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(ep.parts[ep.data[0]][0])
    dot, gdn, hc, ffn = (CpuGraph(library, repack=True), CpuGdn(library), CpuHc(library),
                         CpuFfn(library, repack=True))
    out = {"matmul": {}, "layer0": {}}
    rows = len(r["hc_init"])
    test = [0, 1, 7, 8, 15, 16, 31, rows - 1]
    # Diagnostic replicas carry the same input to the CPU kernel. They do
    # not fill a serving lane or choose expert IDs.
    def single(w, x, pad):
        return np.concatenate([dot(w, np.repeat(x[i:i + 1], pad, axis=0))[:1] for i in test])

    for layer in (0, 1, 2):
        p = f"blk.{layer}."
        for weight, operand, target in (
            ("attn_qkv_gate.weight", f"hc_mixed-{layer}.attn", "linear_attn_qkvz"),
            ("ssm_beta_alpha.weight", f"hc_mixed-{layer}.attn", "beta_alpha"),
            ("ssm_out.weight", f"final_output-{layer}", "linear_attn_out"),
        ):
            x = r[operand]
            w = t[p + weight]
            y = r[f"{target}-{layer}"][test]
            out["matmul"][p + weight] = {
                str(pad): score(y, single(w, x, pad)) for pad in (1, 7, 8, 16)
            }

    p = "blk.0."

    def w(name):
        value = t[p + name]
        return dequantize(value.data, value.tensor_type)

    def all_single(w, x):
        return np.concatenate([dot(w, a[None, :]) for a in x])

    h = r["hc_init"]
    x, i = hc(h, t, p + "hc_attn", eps)
    router = w("ffn_gate_inp.weight").astype("f8").T
    props = {n: w(n) for n in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
    fweights = {n: t[p + "ffn_" + n + ".weight"] for n in ffn.names}
    q, ab, refy = (r[f"{n}-0"] for n in ("linear_attn_qkvz", "beta_alpha", "final_output"))
    rq = t[p + "attn_qkv_gate.weight"]
    rab = t[p + "ssm_beta_alpha.weight"]
    ro = t[p + "ssm_out.weight"]
    q1, ab1 = all_single(rq, x), all_single(rab, x)
    actual_y = gdn(q1, ab1, props, eps)
    for name, y in {
        "single_qkvz_only": dot(ro, gdn(q1, ab, props, eps)),
        "single_beta_alpha_only": dot(ro, gdn(q, ab1, props, eps)),
        "single_out_only": all_single(ro, refy),
        "all_single_projection": all_single(ro, actual_y),
    }.items():
        res = dot.scatter(h, y, i)
        z, j = hc(res, t, p + "hc_ffn", eps)
        f, s = ffn(z, fweights)
        out["layer0"][name] = {
            "attention": score(r["linear_attn_out-0"], y),
            "ffn_mix": score(r["hc_mixed-0.ffn"], z),
            "router": cutoff(r["hc_mixed-0.ffn"].astype("f8") @ router, z.astype("f8") @ router),
            "residual": score(r["l_last-0"], dot.scatter(res, f + s, j).reshape(rows, -1)),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tap", "fixture", "library"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.tap, a.fixture, a.library), indent=2, allow_nan=False))
