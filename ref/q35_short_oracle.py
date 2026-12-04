"""CPU-only diagnostic replay with canonical Q8_K activations, not an acceptance gate."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import cast, gdn_first_layer, norm, sigmoid
from q35_head_replay import first_logits
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, ple, scatter
from q35_mmq_replay import project
from q35_qsa_replay import rotary
from q35_volta_ffn import ffn
from refio import tokens


def replay(model, reference, fixture, lgr):
    ids = tokens(fixture)
    if not 0 < len(ids) <= 512:
        raise ValueError("this oracle covers only dense attention below the sparse budget")
    r = read_ref(reference, ids, 512)
    g = GGUFReader(model)
    t = {w.name: w for w in g.tensors}

    def weight(name):
        return dequantize(t[name].data, t[name].tensor_type)

    def field(name, default=None):
        f = g.fields.get(f"qwen4exp.{name}")
        return np.float32(f.parts[f.data[0]][0]) if f else default

    mode = "q8_K"
    eps = field("attention.layer_norm_rms_epsilon")
    rope = field("rope.freq_base")
    if field("rope.scaling.factor", 1) != 1:
        raise ValueError("oracle assumes unscaled text positions")
    scale = field("attention.scale", 0) or np.float32(256 ** -.5)
    mask = np.arange(len(ids))[None, :] <= np.arange(len(ids))[:, None]
    residual = r["hc_init"]  # aligned, already checked against publisher token rows
    result = {"layers": {}}
    for layer in range(40):
        p = f"blk.{layer}."
        if layer == 1:
            residual, _, _ = ple(residual, r["ple_embd"], weight, p + "ple", eps, mode,
                                  lambda name, x, fmt: project(t[name], x, fmt))
        x, i = hc(residual, weight, p + "hc_attn", eps, "f32")
        if layer % 4 != 3:
            qkvz = project(t[p + "attn_qkv_gate.weight"], x, mode)
            ab = x @ weight(p + "ssm_beta_alpha.weight").T
            w = {name: weight(p + name) for name in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
            y = gdn_first_layer(qkvz, ab, w, eps)
            y = project(t[p + "ssm_out.weight"], y, mode)
        else:
            qg = project(t[p + "attn_q.weight"], x, mode).reshape(len(x), 16, 2, 256)
            q = rotary(norm(qg[:, :, 0], eps, rms=True) * weight(p + "attn_q_norm.weight"), rope, 64)
            k = project(t[p + "attn_k.weight"], x, mode).reshape(len(x), 2, 256)
            k = rotary(norm(k, eps, rms=True) * weight(p + "attn_k_norm.weight"), rope, 64)
            v = project(t[p + "attn_v.weight"], x, mode).reshape(len(x), 2, 256)
            k, v = (np.repeat(cast(a, "f16"), 8, axis=1) for a in (k, v))
            logits = np.einsum("thd,shd->ths", q, k) * scale
            logits = np.where(mask[:, None, :], logits, -np.inf)
            prob = np.exp(logits - logits.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            y = np.einsum("ths,shd->thd", prob, v) * sigmoid(qg[:, :, 1])
            y = project(t[p + "attn_output.weight"], y.reshape(len(y), -1), mode)
        residual = scatter(residual, y, i)
        x, i = hc(residual, weight, p + "hc_ffn", eps, "f32")
        ff = p + "ffn_"
        rw = weight(ff + "gate_inp.weight").astype("f8").T
        route = x.astype("f8") @ rw
        picked = np.argsort(-route, kind="stable", axis=1)[:, :8]
        w = {k.removeprefix(ff).removesuffix(".weight"): v for k, v in t.items() if k.startswith(ff)}
        f, s = ffn(x, w, mode, picked)
        residual = scatter(residual, f + s, i)
        stats = {}
        if (key := f"l_last-{layer}") in r:
            stats["residual"] = score(r[key], residual.reshape(-1, 8192))
        if (key := f"hc_mixed-{layer}.ffn") in r:
            stats["router"] = cutoff(r[key].astype("f8") @ rw, route)
        if stats:
            result["layers"][layer] = stats
    # The FFN input tap omits final HC. This mixer has no injection rows.
    x = (norm(residual, eps, rms=True) * weight("output_hc_norm.weight").reshape(1, 4, 2048)).reshape(-1, 8192)
    down = (x @ weight("output_hc_down.weight").T) * np.float32(.25)
    up = (down * sigmoid(down)) @ weight("output_hc_up.weight").T
    mixed = (x * sigmoid(up)).reshape(-1, 4, 2048).mean(axis=1)
    result["head_input"] = score(r["result_norm"], mixed)
    head = t["output.weight"]
    actual = np.concatenate([project(SimpleNamespace(data=head.data[i:i + 2048], tensor_type=head.tensor_type),
                                     mixed[-1:], mode) for i in range(0, len(head.data), 2048)], axis=1)
    expected = first_logits(lgr, ids)
    result["first_logits"] = {**score(expected, actual), "cpu_greedy": int(expected.argmax()), "oracle_greedy": int(actual.argmax())}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "fixture", "lgr"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.reference, a.fixture, a.lgr), indent=2, allow_nan=False))
