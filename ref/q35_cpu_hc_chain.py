"""Find the first quantizer discontinuity in a reference-matched CPU layer."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_gdn_precision import cast, cpu_rms_norm, gdn_first_layer, norm, sigmoid
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from refio import records


def replay(model, capture, lib):
    taps = defaultdict(list)
    for name, value in records(capture):
        taps[name].append(value)
    for name in ("hc_norm", "hc_gate", "hc_inject", "hc_mixed"):
        if len(taps[f"{name}-0"]) != 2:
            raise ValueError(f"expected separate attention and FFN {name} taps")
    reader = GGUFReader(model)
    t = {x.name: x for x in reader.tensors}
    eps_meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(eps_meta.parts[eps_meta.data[0]][0])
    p = "blk.0."

    def w(name):
        tensor = t[name]
        return dequantize(tensor.data, tensor.tensor_type)

    def tap(name):
        (value,) = taps[name]
        return value

    def quant_diff(ref, candidate, fmt):
        if fmt == "bf16":
            different = cast(ref, fmt) != cast(candidate, fmt)
        else:
            # Check code changes separately from a changed floating block scale.
            def codes(x):
                a = x.reshape(len(x), -1, 256)
                peak = np.take_along_axis(a, np.argmax(np.abs(a), axis=-1)[..., None], -1)
                inv = np.divide(np.float32(-127), peak, out=np.zeros_like(peak), where=peak != 0)
                return np.minimum(np.rint(a * inv), np.float32(127)).reshape(x.shape)

            different = codes(ref) != codes(candidate)
        return {"coordinates": int(different.sum()), "rows": np.flatnonzero(different.any(axis=1)).tolist()}

    def cpu_norm(x, gamma):
        return cpu_rms_norm(x, eps) * gamma.reshape(1, 4, 2048)

    h = tap("hc_init").reshape(-1, 4, 2048)
    x_norm, xf_norm = taps["hc_norm-0"]
    x_ref, xf_ref = taps["hc_mixed-0"]
    i_ref, _ = taps["hc_inject-0"]
    q_ref, ab_ref, y_ref, bo_ref = (tap(f"{key}-0") for key in
                                     ("linear_attn_qkvz", "beta_alpha", "final_output", "linear_attn_out"))
    z_ref = tap("hc_combine-0").reshape(h.shape)
    props = {k: w(p + k) for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
    rw = w(p + "ffn_gate_inp.weight").astype("f8").T
    dot = CpuDot(lib)
    qproj, oproj = (t[p + k] for k in ("attn_qkv_gate.weight", "ssm_out.weight"))
    abw = w(p + "ssm_beta_alpha.weight")

    addr = p + "hc_attn"
    nx = (norm(h, eps, rms=True) * w(addr + "_norm.weight").reshape(1, 4, 2048)).reshape(x_norm.shape)
    x, inject = hc(h, w, addr, eps, "bf16")
    result = {
        "attention_norm": score(x_norm, nx),
        "attention_norm_bf16_rounding": quant_diff(x_norm, nx, "bf16"),
        "attention_mix": score(x_ref, x),
        "attention_injection": score(i_ref, inject),
        "matched_scatter": score(z_ref.reshape(len(x), -1), scatter(h, bo_ref, i_ref).reshape(len(x), -1)),
        "reference_scatter_into_ffn": {},
        "chain": {},
    }
    replay_cpu_norm = cpu_norm(h, w(addr + "_norm.weight")).reshape(x_norm.shape)
    result["attention_cpu_norm"] = score(x_norm, replay_cpu_norm)
    result["attention_cpu_norm_bf16_rounding"] = quant_diff(x_norm, replay_cpu_norm, "bf16")

    def ffn_mix(z):
        return hc(z, w, p + "hc_ffn", eps, "bf16")[0]

    def bf16_cpu_mix(z, address):
        nz = cpu_norm(z, w(address + "_norm.weight")).reshape(len(z), 8192)
        lo = dot(t[address + "_down_inject.weight"], nz) / np.float32(4)
        lo, i = lo[:, :-4], lo[:, -4:]
        gate = dot(t[address + "_up.weight"], lo * sigmoid(lo))
        mixed = (nz * sigmoid(gate)).reshape(len(z), 4, 2048).mean(axis=1)
        return mixed, i, gate

    faddr = p + "hc_ffn"
    mix = ffn_mix(z_ref)
    nf = (norm(z_ref, eps, rms=True) * w(faddr + "_norm.weight").reshape(1, 4, 2048)).reshape(xf_norm.shape)
    replay_cpu_norm = cpu_norm(z_ref, w(faddr + "_norm.weight")).reshape(xf_norm.shape)
    x_dot, inject_dot, attn_gate_dot = bf16_cpu_mix(h, addr)
    f_dot, f_inject_dot, f_gate_dot = bf16_cpu_mix(z_ref, faddr)
    attn_gate_ref, f_gate_ref = taps["hc_gate-0"]
    result["cpu_hc_dot"] = {
        "attn_gate": score(attn_gate_ref, attn_gate_dot),
        "attn_inject": score(i_ref, inject_dot),
        "attn_mix": score(x_ref, x_dot),
        "ffn_gate": score(f_gate_ref, f_gate_dot),
        "ffn_inject": score(taps["hc_inject-0"][1], f_inject_dot),
        "ffn_mix": score(xf_ref, f_dot),
        "ffn_router": cutoff(xf_ref.astype("f8") @ rw, f_dot.astype("f8") @ rw),
    }
    result["reference_scatter_into_ffn"] = {
        "ffn_norm": score(xf_norm, nf),
        "ffn_norm_bf16_rounding": quant_diff(xf_norm, nf, "bf16"),
        "ffn_cpu_norm": score(xf_norm, replay_cpu_norm),
        "ffn_cpu_norm_bf16_rounding": quant_diff(xf_norm, replay_cpu_norm, "bf16"),
        "ffn_mix": score(xf_ref, mix),
        "router": cutoff(xf_ref.astype("f8") @ rw, mix.astype("f8") @ rw),
    }
    matched_q, replayed_q = dot(qproj, x_ref), dot(qproj, x)
    ab_tensor = t[p + "ssm_beta_alpha.weight"]
    ab_dot = dot(ab_tensor, x_dot)
    result["cpu_hc_dot"]["beta_alpha"] = score(ab_ref, ab_dot)
    y = gdn_first_layer(dot(qproj, x_dot), ab_dot, props, eps)
    f_chain, _, _ = bf16_cpu_mix(scatter(h, dot(oproj, y), inject_dot), faddr)
    result["cpu_hc_dot"]["chained_ffn_mix"] = score(xf_ref, f_chain)
    result["cpu_hc_dot"]["chained_ffn_router"] = cutoff(xf_ref.astype("f8") @ rw, f_chain.astype("f8") @ rw)
    for label, q, ab in (
        ("both_captured", q_ref, ab_ref),
        ("captured_mix_cpu_dot", matched_q, ab_ref),
        ("replayed_mix_cpu_dot", replayed_q, ab_ref),
        ("replayed_mix_and_f32_beta_alpha", replayed_q, x @ abw.T),
        ("replayed_mix_and_bf16_beta_alpha", replayed_q, cast(x, "bf16") @ abw.T),
        ("captured_mix_with_bf16_projections", matched_q, cast(x_ref, "bf16") @ abw.T),
    ):
        y = gdn_first_layer(q, ab, props, eps)
        bo = dot(oproj, y)
        mixed = ffn_mix(scatter(h, bo, inject))
        result["chain"][label] = {
            "mix_q8k_rounding": quant_diff(x_ref, x, "q8_K"),
            "qkvz": score(q_ref, q), "beta_alpha": score(ab_ref, ab),
            "gdn": score(y_ref, y), "gdn_q8k_rounding": quant_diff(y_ref, y, "q8_K"),
            "output": score(bo_ref, bo),
            "ffn_mix": score(xf_ref, mixed),
            "router": cutoff(xf_ref.astype("f8") @ rw, mixed.astype("f8") @ rw),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "capture", "lib"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.capture, a.lib), indent=2, allow_nan=False))
