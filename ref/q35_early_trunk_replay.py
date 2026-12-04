"""Carry matched-operation substitutions through the first recurrent blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import gdn_first_layer
from q35_layer_cmp import grouped, score
from q35_margin_trace import cutoff, hc, ple, scatter
from q35_mmq_replay import project
from q35_volta_ffn import ffn
from refio import tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("reference", type=Path)
    p.add_argument("native", type=Path)
    args = p.parse_args()
    ids = tokens(args.prompt)
    ref = read_ref(args.reference, ids, 512)
    native = grouped(args.native)
    x0 = ref["hc_init"]
    if not np.array_equal(x0, native["R0"]):
        raise ValueError("reference and native prompt residuals differ")
    reader = GGUFReader(args.model)
    t = {v.name: v for v in reader.tensors}
    meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])

    def w(name):
        v = t[name]
        return dequantize(v.data, v.tensor_type)

    result = {}
    for rec_mode, ffn_mode, ple_mode in (("q8_1", "q8_1", "q8_1"), ("mmq", "q8_1", "q8_1"),
                                         ("mmq", "mmq", "q8_1"), ("mmq", "mmq", "mmq")):
        residual = x0
        result[f"{rec_mode}/{ffn_mode}/{ple_mode}"] = stats = {}
        for layer in (0, 1, 2):
            prefix = f"blk.{layer}."
            if layer == 1:
                residual, gated, conv = ple(residual, ref["ple_embd"], w, prefix + "ple", eps, ple_mode,
                                            lambda name, x, mode: project(t[name], x, mode))
                stats["ple"] = {"gated": score(ref["ple_gated_value-1"], gated),
                                "conv": score(ref["ple_conv_out-1"], conv)}
            mixed, inj = hc(residual, w, prefix + "hc_attn", eps, "f32")
            props = {s: w(prefix + s) for s in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
            qkvz = project(t[prefix + "attn_qkv_gate.weight"], mixed, rec_mode)
            ab = mixed @ w(prefix + "ssm_beta_alpha.weight").T
            y = gdn_first_layer(qkvz, ab, props, eps)
            bo = project(t[prefix + "ssm_out.weight"], y, rec_mode)
            residual = scatter(residual, bo, inj)
            mixed, inj = hc(residual, w, prefix + "hc_ffn", eps, "f32")
            route_t = w(prefix + "ffn_gate_inp.weight").T
            route = mixed @ route_t
            indices = np.argsort(-route, axis=1, kind="stable")[:, :8]
            ffn_prefix = prefix + "ffn_"
            m = {name.removeprefix(ffn_prefix).removesuffix(".weight"): v for name, v in t.items()
                 if name.startswith(ffn_prefix)}
            routed, shared = ffn(mixed, m, ffn_mode, indices)
            ffn_out = routed + shared
            residual = scatter(residual, ffn_out, inj)
            stats[layer] = dict(
                margin=cutoff(ref[f"hc_mixed-{layer}.ffn"] @ route_t, route),
                native_ffn=score(native[f"ffn_out-{layer}"], ffn_out),
                volta_ffn=score(ref[f"ffn_out-{layer}"], ffn_out),
                volta_residual=score(ref[f"l_last-{layer}"], residual.reshape(-1, 8192)),
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
