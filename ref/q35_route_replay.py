"""Attribute short-prompt FFN drift to changed routes versus expert arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_layer_cmp import grouped, score
from refio import tokens


def route(x, router):
    logits = x @ router.T
    ranked = np.argsort(-logits, axis=1, kind="stable")
    top = ranked[:, :8]
    values = np.take_along_axis(logits, top, axis=1)
    margin = values[:, -1] - np.take_along_axis(logits, ranked[:, 8:9], axis=1)[:, 0]
    return top, margin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    ids = tokens(args.prompt)
    reader = GGUFReader(args.model)
    t = {t.name: t for t in reader.tensors}
    ref = {width: read_ref(args.evidence / f"control-cuda-{width}.bin", ids, width) for width in (1, 512)}
    n = grouped(args.evidence / "control-native-1.bin")
    out = {}
    for layer in range(4):
        gate = t[f"blk.{layer}.ffn_gate_inp.weight"]
        router = dequantize(gate.data, gate.tensor_type)
        values = {f"cuda-{width}": (r[f"hc_mixed-{layer}.ffn"], r[f"ffn_out-{layer}"]) for width, r in ref.items()}
        values["native-1"] = (n[f"ffn_mixed-{layer}"], n[f"ffn_out-{layer}"])
        results = {k: route(xs, router) for k, (xs, _) in values.items()}
        for a, b in (("cuda-1", "native-1"), ("cuda-512", "cuda-1")):
            ref_ids, margins = results[a]
            other_ids, _ = results[b]
            changed = (np.sort(ref_ids, axis=1) != np.sort(other_ids, axis=1)).any(axis=1)
            y, z = values[a][1], values[b][1]
            out[f"{a}_vs_{b}.layer{layer}"] = dict(
                changed_rows=np.flatnonzero(changed).tolist(),
                unchanged=score(y[~changed], z[~changed]) if (~changed).any() else None,
                changed=score(y[changed], z[changed]) if changed.any() else None,
                changed_ref_margins=margins[changed].tolist(),
            )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
