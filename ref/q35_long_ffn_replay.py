"""Compare expert kernels on captured long-prefill inputs without a GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from q35_prefill_trace import POSITIONS, load
from q35_recurrent_trace_replay import captured, ref_stages
from q35_volta_ffn import ffn
from refio import tokens


def replay(model, volta, native):
    g = GGUFReader(model)
    weights = {t.name: t for t in g.tensors}
    ids = tokens(volta)
    if len(ids) != 512:
        raise ValueError("expected the pinned Volta prefix capture")
    r = ref_stages(volta, (512,))
    # Include the sampled boundary and an even grid across the prefix,
    # chosen independently of the observed routing scores.
    pos = sorted(set(range(0, 512, 16)) | {p for p in POSITIONS if p < 512})
    both = [p for p in POSITIONS if p < 512]
    meta = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])

    def w(name):
        t = weights[name]
        return dequantize(t.data, t.tensor_type)

    token = weights["token_embd.weight"]
    x0 = dequantize(token.data[[ids[p] for p in pos]], token.tensor_type)
    resid = np.broadcast_to(x0[:, None], (len(pos), 4, 2048)).copy().reshape(-1, 8192)
    xx, inject = hc(resid, w, "blk.0.hc_attn", eps, "f32")
    if score(r["attn_in"][pos], xx)["relative_l2"] > 1.e-5:
        raise ValueError("could not reconstruct Volta layer-0 initial residual")
    after_gdn = scatter(resid, r["gdn_sum"][pos], inject)
    hx, inject = hc(after_gdn.reshape(-1, 8192), w, "blk.0.hc_ffn", eps, "f32")
    if score(r["ffn_in"][pos], hx)["relative_l2"] > 1.e-5:
        raise ValueError("could not reconstruct Volta layer-0 FFN input")
    prefix = "blk.0.ffn_"
    matrices = {k.removeprefix(prefix).removesuffix(".weight"): t for k, t in weights.items() if k.startswith(prefix)}
    route_weight = w(prefix + "gate_inp.weight").astype("f8")
    x = r["ffn_in"][pos]
    logits = x.astype("f8") @ route_weight.T
    indices = np.argsort(-logits, kind="stable", axis=1)[:, :8]

    expected = r["residual"][pos]
    result = {"positions": pos, "residual": {}}
    for routed, shared in (("mmq", "f16xf16"), ("q8_1", "f16xf16"), ("f16xf16", "f16xf16"), ("q8_K", "q8_K")):
        rr, ss = ffn(x, matrices, routed, indices, shared)
        residual = scatter(after_gdn.reshape(-1, 8192), rr + ss, inject).reshape(-1, 8192)
        result["residual"][f"{routed}/{shared}"] = score(expected, residual)
    tr = load(native)
    u = captured(tr, "ffn_in", None, both)
    ref_logits, native_logits = r["ffn_in"][both].astype("f8") @ route_weight.T, u.astype("f8") @ route_weight.T
    result["matched_router"] = dict(positions=both, **cutoff(ref_logits, native_logits))
    emb = dequantize(token.data[[ids[p] for p in both]], token.tensor_type)
    x = np.broadcast_to(emb[:, None], (len(both), 4, 2048)).copy().reshape(-1, 8192)
    result["hc_inputs"] = {}
    for mode in ("f32", "f16", "bf16"):
        mixed, inject = hc(x, w, "blk.0.hc_attn", eps, mode)
        for name, gdn in (("volta", r["gdn_sum"][both]), ("native", captured(tr, "gdn_sum", None, both))):
            after = scatter(x, gdn, inject)
            h, _ = hc(after.reshape(-1, 8192), w, "blk.0.hc_ffn", eps, mode)
            y, z = ((r["attn_in"][both], r["ffn_in"][both]) if name == "volta"
                    else (captured(tr, "attn_in", None, both), u))
            result["hc_inputs"][f"{name}/{mode}"] = {
                "attn": score(y, mixed), "ffn": score(z, h),
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("volta", type=Path)
    p.add_argument("native", type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.volta, a.native), indent=2, allow_nan=False))
