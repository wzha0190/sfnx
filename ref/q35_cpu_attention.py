"""Replay the pinned CPU's dense-under-budget QSA computation on fixed inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_gdn_precision import cast, cpu_rms_norm, sigmoid
from q35_layer_cmp import score
from q35_qsa_replay import rotary
from refio import records


def replay(model, capture, lib):
    taps = defaultdict(list)
    for name, value in records(capture):
        taps[name].append(value)
    g = GGUFReader(model)
    tensors = {t.name: t for t in g.tensors}

    def field(name, default=None):
        f = g.fields.get(f"qwen4exp.{name}")
        return f.parts[f.data[0]][0].item() if f else default

    if field("rope.scaling.factor", 1) != 1 or len(taps["tokens"][0]) > field("attention.indexer.top_k"):
        raise ValueError("probe requires unscaled RoPE and a prompt under the sparse budget")
    eps = np.float32(field("attention.layer_norm_rms_epsilon"))
    base = np.float32(field("rope.freq_base"))
    nq, nk, nr = (int(field(k)) for k in ("attention.head_count", "attention.head_count_kv", "rope.dimension_count"))
    x = taps["hc_mixed-3"][0]
    n = len(x)
    qg = taps["Qcur_full-3"][0].reshape(n, nq, 2, -1)
    hd = qg.shape[-1]
    scale = np.float32(field("attention.scale", 0) or hd ** -.5)
    p = "blk.3.attn_"
    dot = CpuDot(lib)

    def want(name, heads=nq):
        return taps[name + "-3"][-1].reshape(n, heads, hd)

    def project(name, act):
        return dot(tensors[p + name + ".weight"], act)

    def normalize(z, name):
        t = tensors[p + name + "_norm.weight"]
        return cpu_rms_norm(z, eps) * dequantize(t.data, t.tensor_type)

    q_ref, k_ref, v_ref = want("Qcur"), want("Kcur", nk), want("Vcur", nk)
    qg_replay = project("q", x).reshape(qg.shape)
    q_norm = normalize(qg[:, :, 0], "q")
    k_norm = normalize(project("k", x).reshape(k_ref.shape), "k")
    ar_q = rotary(q_norm.copy(), base, nr)
    ar_k = rotary(k_norm.copy(), base, nr)
    v_replay = project("v", x).reshape(v_ref.shape)
    mask = np.arange(n)[None, :] <= np.arange(n)[:, None]
    out = {
        "qg_projection": score(qg.reshape(n, -1), qg_replay.reshape(n, -1)),
        "v_projection": score(v_ref.reshape(n, -1), v_replay.reshape(n, -1)),
        "q_after_rope": score(q_ref.reshape(n, -1), ar_q.reshape(n, -1)),
        "k_after_rope": score(k_ref.reshape(n, -1), ar_k.reshape(n, -1)),
        "fixed_gated_projection": score(taps["attn_output-3"][0], project("output", want("attn_gated").reshape(n, -1))),
        "offline_gate": score(want("gate_sigmoid").reshape(n, -1), sigmoid(qg[:, :, 1]).reshape(n, -1)),
        "attention": {},
    }
    for q_format in ("f32", "f16"):
        for layout in ("qk_then_scale", "scaled_q"):
            q = cast(q_ref * scale if layout == "scaled_q" else q_ref, q_format)
            k, v = (np.repeat(cast(a, "f16"), nq // nk, axis=1) for a in (k_ref, v_ref))
            a = np.einsum("thd,shd->ths", q, k)
            if layout == "qk_then_scale":
                a *= scale
            a = np.where(mask[:, None, :], a, -np.inf)
            prob = np.exp(a - a.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            y = np.einsum("ths,shd->thd", prob, v)
            yg = y * want("gate_sigmoid")
            out["attention"][q_format + "/" + layout] = {
                "pregate": score(want("attn_pregate").reshape(n, -1), y.reshape(n, -1)),
                "post_projection": score(taps["attn_output-3"][0], project("output", yg.reshape(n, -1))),
                "gated_product": score(want("attn_gated").reshape(n, -1), yg.reshape(n, -1)),
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "capture", "lib"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.capture, a.lib), indent=2, allow_nan=False))
