"""Measure final vocabulary arithmetic on a shared captured hidden row."""

import argparse
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader

from q35_accept import readings
from q35_layer_cmp import grouped, score
from q35_mmq_replay import project
from refio import tokens


def first_logits(path, ids):
    rows = readings(path)
    if next(rows) != struct.pack(f"<{len(ids)}i", *ids):
        raise ValueError(f"{path}: other prompt")
    return np.asarray(next(rows)[3], np.float32).reshape(1, -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("volta", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("reference_logits", type=Path)
    p.add_argument("native_logits", type=Path)
    args = p.parse_args()
    ids = tokens(args.prompt)
    if tokens(args.volta) != ids:
        raise ValueError("Volta layer dump has different prompt IDs")
    dump = grouped(args.volta)
    v = dump["result_norm"][-1:]
    n = grouped(args.native)["result_norm"][-1:]
    reader = GGUFReader(args.model)
    weights = next(t for t in reader.tensors if t.name == "output.weight")
    norms = np.concatenate((v, n))
    volta = first_logits(args.reference_logits, ids)
    native = first_logits(args.native_logits, ids)
    if not np.array_equal(dump["result_output"][-1:], volta):
        raise ValueError("Volta dump logits differ from the frozen output; do not score a different graph")
    result = {}
    for mode in ("mmq", "q8_1", "f16", "f32"):
        parts = []
        for row in range(0, len(weights.data), 2048):
            w = SimpleNamespace(data=weights.data[row:row + 2048], tensor_type=weights.tensor_type)
            parts.append(project(w, norms, mode))
        vr, nr = np.concatenate(parts, axis=1)
        result[mode] = dict(
            on_volta_input=score(volta, vr[None, :]),
            on_native_input=score(native, nr[None, :]),
            native_input_vs_volta=score(volta, nr[None, :]),
            ref_top=int(volta.argmax()),
            own_native_top=int(native.argmax()),
            volta_input_top=int(vr.argmax()),
            native_input_top=int(nr.argmax()),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
