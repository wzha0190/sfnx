"""Check whether CPU Q8_K activation scales commute with live FF sharding."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader

from q35_control_layers import read_ref
from q35_gdn_precision import cast, sigmoid
from q35_layer_cmp import score
from q35_mmq_replay import project
from refio import tokens


def replay(model, tap, prompt):
    r = read_ref(tap, tokens(prompt), 512)
    g = GGUFReader(model)
    t = {v.name: v for v in g.tensors}
    result = {}
    for l in range(3):
        p = f"blk.{l}.ffn_"
        x = r[f"hc_mixed-{l}.ffn"]
        router = project(t[p + "gate_inp.weight"], x, "f32")
        expert = np.argmax(router, axis=1)
        acts, weights = [], []
        # One real routed down activation per captured row; no offline ID override.
        for j, e in enumerate(expert):
            def row(suffix):
                w = t[p + suffix + "_exps.weight"]
                return SimpleNamespace(data=w.data[e], tensor_type=w.tensor_type)
            a = project(row("gate"), x[j:j + 1], "q8_K")
            b = project(row("up"), x[j:j + 1], "q8_K")
            acts.append(a * sigmoid(a) * b)
            weights.append(row("down"))
        act = np.concatenate(acts)
        direct = cast(act, "q8_K")
        local = np.zeros_like(act)
        splits = ((0, 160), (160, 320), (320, 512))
        for lo, hi in splits:
            padded = np.zeros_like(act)
            padded[:, lo:hi] = act[:, lo:hi]
            local += cast(padded, "q8_K")
        exact, without_global_scale = [], []
        for a, b, w in zip(direct, local, weights, strict=True):
            exact.append(project(w, a[None], "f32"))
            without_global_scale.append(project(w, b[None], "f32"))
        result[l] = {
            "active_coordinates_misquantized": int(np.count_nonzero(direct != local)),
            "by_row": np.count_nonzero(direct != local, axis=1).tolist(),
            "down_projection": score(np.concatenate(exact), np.concatenate(without_global_scale)),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "tap", "prompt"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.tap, a.prompt), indent=2, allow_nan=False))
