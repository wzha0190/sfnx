"""Replay pinned Volta MMQ and native MMVQ on exactly the same activations."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize
from gguf.quants import Q4_K

from q35_control_layers import read_ref
from q35_gdn_precision import cast, gdn_first_layer
from q35_layer_cmp import grouped, score
from q35_margin_trace import cutoff, hc, ple, scatter
from refio import tokens


def project(t, x, mode):
    w = dequantize(t.data, t.tensor_type)
    if mode == "f16xf16":
        return cast(x, "f16") @ cast(w, "f16").T
    if mode != "mmq":
        return cast(x, mode) @ w.T
    a = x.reshape(-1, 32)
    peak = np.max(np.abs(a), axis=1, keepdims=True)
    inv = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=peak != 0)
    d = np.divide(np.float32(1), inv, out=np.zeros_like(inv), where=inv != 0)
    u = a * inv
    q = np.copysign(np.floor(np.abs(u) + np.float32(.5)), u)
    if t.tensor_type.name == "Q6_K":  # D4 keeps each scale as F32
        return (q * d).reshape(x.shape) @ w.T
    if t.tensor_type.name != "Q4_K":
        raise ValueError(t.tensor_type)
    # DS4 uses the half-rounded scale on the integer dot and a separately
    # rounded sum on the offset. Restore that offset after dequantized GEMM.
    dh = d.astype(np.float16).astype(np.float32)
    sq = q.sum(axis=1, keepdims=True)
    delta = (d * sq).astype(np.float16).astype(np.float32) - dh * sq
    raw = t.data.reshape(-1, 144)
    dmin = np.ascontiguousarray(raw[:, 2:4]).view("<f2").astype(np.float32)
    _, mn = Q4_K.get_scale_min(raw[:, 4:16])
    offsets = (dmin * mn).reshape(w.shape[0], -1)
    return (q * dh).reshape(x.shape) @ w.T - delta.reshape(len(x), -1) @ offsets.T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("evidence", type=Path)
    p.add_argument("--native", type=Path, help="also replay the candidate's captured recurrence input")
    args = p.parse_args()
    ids = tokens(args.prompt)
    ref = {width: read_ref(args.evidence / f"control-cuda-{width}.bin", ids, width) for width in (1, 512)}
    reader = GGUFReader(args.model)
    t = {t.name: t for t in reader.tensors}
    meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])
    r = ref[512]
    n = grouped(args.native) if args.native else None
    if n is not None and not np.array_equal(n["R0"], r["hc_init"]):
        raise ValueError("Volta and native prompt residuals differ")
    out = {}
    for layer in range(3):
        base = f"blk.{layer}."
        proj_t, out_t = (t[base + name] for name in ("attn_qkv_gate.weight", "ssm_out.weight"))
        x = r[f"hc_mixed-{layer}.attn"]
        y = r[f"final_output-{layer}"]
        ab = r[f"beta_alpha-{layer}"]
        params = {name: dequantize(t[base + name].data, t[base + name].tensor_type)
                  for name in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
        router_t = t[base + "ffn_gate_inp.weight"]
        router = dequantize(router_t.data, router_t.tensor_type).astype(np.float64)
        expected = r[f"linear_attn_out-{layer}"]
        incoming = r["hc_init"] if layer == 0 else r[f"l_last-{layer - 1}"]
        if layer == 1:
            incoming = incoming + r["ple_gated_value-1"] + r["ple_conv_out-1"]

        def w(name):
            return dequantize(t[name].data, t[name].tensor_type)

        _, inj = hc(incoming, w, base + "hc_attn", eps, "f32")
        if n is not None:
            if layer == 0:
                native_in = n["R0"]
            else:
                prev = layer - 1
                native_in = scatter(n[f"R_pending-{prev}"], n[f"ffn_out-{prev}"], n[f"inj_ffn-{prev}"] / 4)
            if layer == 1:
                native_in, _, _ = ple(native_in, r["ple_embd"], w, base + "ple", eps, "q8_1")
            _, native_inj = hc(native_in, w, base + "hc_attn", eps, "f32")
            native_x = n[f"hc_mixed-{layer}"]

        def margin(bo):
            f, _ = hc(scatter(incoming, bo, inj), w, base + "hc_ffn", eps, "f32")
            return cutoff(r[f"hc_mixed-{layer}.ffn"].astype(np.float64) @ router.T, f.astype(np.float64) @ router.T)

        stats = {}
        for mode in ("q8_1", "mmq", "f16", "f32"):
            q = project(proj_t, x, mode)
            state = gdn_first_layer(q, ab, params, eps)
            mix = project(out_t, y, mode)
            full = project(out_t, state, mode)
            stats[mode] = dict(
                qkvz=score(r[f"linear_attn_qkvz-{layer}"], q),
                gdn=score(y, state),
                output_on_matched_gdn=score(expected, mix),
                mixer=score(expected, full),
                matched_gdn_margin=margin(mix),
                replay_margin=margin(full),
            )
            if n is not None:
                native_q = project(proj_t, native_x, mode)
                native_ab_t = t[base + "ssm_beta_alpha.weight"]
                native_ab = native_x @ dequantize(native_ab_t.data, native_ab_t.tensor_type).T
                native_gdn = gdn_first_layer(native_q, native_ab, params, eps)
                bo = project(out_t, native_gdn, mode)
                f, _ = hc(scatter(native_in, bo, native_inj), w, base + "hc_ffn", eps, "f32")
                stats[mode]["from_native_input"] = dict(
                    mixer_vs_capture=score(n[f"mixer_out-{layer}"], bo),
                    mixer_vs_volta=score(expected, bo),
                    margin_on_native_residual=cutoff(r[f"hc_mixed-{layer}.ffn"].astype(np.float64) @ router.T,
                                                     f.astype(np.float64) @ router.T),
                )
        out[layer] = stats
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
