"""Compare layer-0 projection arithmetic on the exact inputs from a prompt trace."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_layer_cmp import score
from q35_mmq_replay import project
from q35_prefill_trace import POSITIONS, load
from refio import records


def shard_rows(card):
    # q35_shape.hpp balanced: key-major cuts; local value head IDs are in GGUF order.
    cuts = (0, 11, 22, 32)
    values = np.array([h for h in range(32) if cuts[card] <= 2 * (h % 16) + h // 16 < cuts[card + 1]])
    keys = np.unique(values % 16)
    span = np.arange(128)
    v = (values[:, None] * 128 + span).ravel()
    k = (keys[:, None] * 128 + span).ravel()
    return np.concatenate((k, k + 2048, v + 4096, v + 8192)), np.concatenate((values + 32, values)), v


def captured(trace, stage, card, rows=POSITIONS):
    name = stage if card is None else f"{stage}{card}"
    return np.stack([trace[pos, 0, name] for pos in rows])


def compare(trace, tensors, cpu):
    x = captured(trace, "attn_in", None)
    qkvz = tensors["attn_qkv_gate.weight"]
    qw = dequantize(qkvz.data, qkvz.tensor_type)
    ow = dequantize(tensors["ssm_out.weight"].data, tensors["ssm_out.weight"].tensor_type)
    ab = tensors["ssm_beta_alpha.weight"]
    aw = dequantize(ab.data, ab.tensor_type)
    parts = {f: x.astype(f).astype(np.float32) @ qw.astype(f).astype(np.float32).T
             for f in ("float32", "float16")}
    parts["mmq"] = project(qkvz, x, "mmq")
    res = {}
    prefix = [p for p in POSITIONS if p < len(cpu["final_output-0"])]
    for c in range(3):
        q, a, v = shard_rows(c)
        pre = captured(trace, "gdn_qkvz", c)
        y = captured(trace, "gdn_out", c)
        out = captured(trace, "gdn_local", c)
        # The packed activation is zero outside the owned columns. Matmul here
        # is an oracle, not a reproduction of cuBLAS's partial sum order.
        w = ow[:, v]
        cpu_y = cpu["final_output-0"][prefix][:, v]
        res[c] = {
            "qkvz_matched": {k: score(pre, f[:, q]) for k, f in parts.items()},
            "ab_matched": score(captured(trace, "gdn_ab", c), x @ aw[a].T),
            "out_matched": {
                "f32": score(out, y @ w.T),
                "f16_inputs": score(out, y.astype("f2").astype("f4") @ w.astype("f2").astype("f4").T),
            },
            "qkvz_vs_cpu": score(cpu["linear_attn_qkvz-0"][prefix][:, q], captured(trace, "gdn_qkvz", c, prefix)),
            "gdn_vs_cpu": score(cpu_y, captured(trace, "gdn_out", c, prefix)),
        }
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cpu512", type=Path)
    p.add_argument("native_unsplit", type=Path)
    args = p.parse_args()
    names = ("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight")
    g = GGUFReader(args.model)
    weights = {t.name.removeprefix("blk.0."): t for t in g.tensors if t.name in {f"blk.0.{n}" for n in names}}
    cpu = {k: v.reshape(512, -1) for k, v in records(args.cpu512) if k in ("linear_attn_qkvz-0", "final_output-0")}
    trace = load(args.native_unsplit)
    print(json.dumps(compare(trace, weights, cpu), indent=2, allow_nan=False))
