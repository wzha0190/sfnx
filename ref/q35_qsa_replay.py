"""Replay layer 3 attention on its captured native input below the QSA budget."""

import argparse
import json

import numpy as np
from gguf import GGUFReader, dequantize

from q35_gdn_precision import cast, norm, sigmoid
from q35_layer_cmp import grouped, score


def rotary(x, base, nr):
    half = nr // 2
    freq = base ** (-np.arange(half, dtype=np.float32) / half)
    theta = np.arange(len(x), dtype=np.float32)[:, None, None] * freq
    a, b = x[..., :half].copy(), x[..., half:nr].copy()
    cos, sin = np.cos(theta), np.sin(theta)
    x[..., :half], x[..., half:nr] = a * cos - b * sin, a * sin + b * cos
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("native", help="width-1 native check dump using unscaled text RoPE")
    args = p.parse_args()
    reader = GGUFReader(args.model)
    weights = {t.name: t for t in reader.tensors}

    def w(name):
        t = weights[f"blk.3.attn_{name}.weight"]
        return dequantize(t.data, t.tensor_type)

    def get(key, default=None):
        field = reader.fields.get(f"qwen4exp.{key}")
        return field.parts[field.data[0]][0].item() if field else default

    if get("rope.scaling.factor", 1) != 1:
        raise ValueError("replay requires unscaled text RoPE")
    nq, nkv = int(get("attention.head_count")), int(get("attention.head_count_kv"))
    nr = int(get("rope.dimension_count"))
    eps, base = np.float32(get("attention.layer_norm_rms_epsilon")), np.float32(get("rope.freq_base"))
    hd = w("q_norm").size
    dump = grouped(args.native)
    x = dump["hc_mixed-3"]
    if not 0 < len(x) <= get("attention.indexer.top_k"):
        raise ValueError("this short-fixture replay does not model sparse selection")
    mode = "q8_1"
    xq = cast(x, mode)
    qg = (xq @ w("q").T).reshape(len(x), nq, 2, hd)
    q = rotary(norm(qg[:, :, 0], eps, rms=True) * w("q_norm"), base, nr)
    k = rotary(norm((xq @ w("k").T).reshape(len(x), nkv, hd), eps, rms=True) * w("k_norm"), base, nr)
    v = (xq @ w("v").T).reshape(len(x), nkv, hd)
    scale = np.float32(get("attention.scale", 0) or hd ** -.5)
    result = {}
    paths = {"reconstructed": (q, k, v, qg[:, :, 1])}
    if "qsa_qg-3" in dump:
        qg_tap = dump["qsa_qg-3"].reshape(len(x), nq, 2, hd)
        kt, vt = (dump[f"qsa_{key}-3"].reshape(len(x), nkv, hd) for key in ("k", "v"))
        paths["tapped"] = (qg_tap[:, :, 0], kt, vt, qg_tap[:, :, 1])
        result["projection"] = {name: score(a.reshape(len(x), -1), b.reshape(len(x), -1))
                                for name, a, b in zip(("q", "k", "v", "gate"),
                                                      paths["tapped"], paths["reconstructed"], strict=True)}
        gated = np.concatenate([dump[f"qsa_gated_card{i}-3"] for i in range(3)], axis=1)
    output_weight = w("output")
    for name, (q, k, v, gate) in paths.items():
        for mode in ("f16", "f32"):
            kr, vr = (np.repeat(cast(a, mode), nq // nkv, axis=1) for a in (k, v))
            logits = np.einsum("thd,shd->ths", q, kr) * scale
            mask = np.arange(len(x))[None, :] <= np.arange(len(x))[:, None]
            logits = np.where(mask[:, None, :], logits, -np.inf)
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            mixed = (np.einsum("ths,shd->thd", probs, vr) * sigmoid(gate)).reshape(len(x), nq * hd)
            output = cast(mixed, "q8_1") @ output_weight.T
            result[f"{name}_{mode}_cache"] = {"output": score(dump["mixer_out-3"], output)}
            if "tapped" in paths:
                result[f"{name}_{mode}_cache"]["gated"] = score(gated, mixed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
