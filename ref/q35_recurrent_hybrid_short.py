"""Perturb one recurrent operation inside the exact, CPU-only v1 short oracle."""

import argparse
import json
from pathlib import Path

from gguf import dequantize

from q35_cpu_decode import Decode, compare
from q35_cpu_dot_replay import CpuDot


class HybridDot:
    def __init__(self, original, dot, layer, op):
        self.original = original
        self.dot = dot
        self.target = f"blk.{layer}.{op}.weight"

    def __call__(self, tensor, x):
        if tensor.name != self.target:
            return self.original(tensor, x)
        if tensor.tensor_type.name == "BF16":
            return x @ dequantize(tensor.data, tensor.tensor_type).T
        return self.dot(tensor, x)

    def scatter(self, *args):
        return self.original.scatter(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "graph_library", "dot_library", "gate", "fixture", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--variant", required=True, choices=("control", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out"))
    ap.add_argument("--layer", default=0, type=int, choices=(0, 1, 2))
    ap.add_argument("--rows", default=2, type=int, choices=range(1, 17))
    a = ap.parse_args()
    engine = Decode(a.model, a.graph_library)
    if a.variant != "control":
        engine.dot = HybridDot(engine.dot, CpuDot(a.dot_library), a.layer, a.variant)
    rows = compare(engine, a.gate, a.fixture, 512, a.rows)
    with a.output.open("x") as f:
        json.dump({"prompt": a.fixture.stem, "layer": a.layer, "variant": a.variant, "rows": rows}, f,
                  indent=2, allow_nan=False)
