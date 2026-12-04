"""Measure canonical Q8_K block-scale exchange on held recurrent and FFN inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_cpu_dot_replay import CpuDot
from q35_gdn_precision import cast, sigmoid
from q35_layer_cmp import score
from q35_recurrent_trace_replay import shard_rows
from refio import tokens


def quantize_shards(activation, owners):
    """Only exchange (signed value, original index) for intersected blocks."""
    rows, width = activation.shape
    if width % 256 or not np.array_equal(np.sort(np.concatenate(owners)), np.arange(width)):
        raise ValueError("shards must partition original Q8_K columns")
    local = np.zeros_like(activation)
    shared = np.zeros_like(activation)
    counts = []
    for start in range(0, width, 256):
        chunk = activation[:, start:start + 256]
        groups = [i[(i >= start) & (i < start + 256)] - start for i in owners]
        groups = [i for i in groups if len(i)]
        counts.append(len(groups))
        indices = np.stack([i[np.argmax(np.abs(chunk[:, i]), axis=1)] for i in groups], axis=1)
        values = np.take_along_axis(chunk, indices, 1)
        peak = np.max(np.abs(values), axis=1, keepdims=True)
        winner = np.argmin(np.where(np.abs(values) == peak, indices, 256), axis=1)
        pick = values[np.arange(rows), winner, None]

        def q(x, s):
            inv = np.divide(np.float32(-127), s, out=np.zeros_like(s), where=s != 0)
            step = np.divide(np.float32(1), inv, out=np.zeros_like(inv), where=inv != 0)
            return np.minimum(np.rint(x * inv), np.float32(127)) * step

        for j, i in enumerate(groups):
            local[:, start + i] = q(chunk[:, i], values[:, j:j + 1])
            shared[:, start + i] = q(chunk[:, i], pick)
    if not np.array_equal(shared, cast(activation, "q8_K")):
        raise RuntimeError("a merged block scale did not reproduce all canonical activations")
    return local, shared, counts


def replay(model, tap, fixture, library):
    reader = GGUFReader(model)
    t = {x.name: x for x in reader.tensors}
    r = read_ref(tap, tokens(fixture), 512)
    dot = CpuDot(library)
    recurrent = [shard_rows(c)[2] for c in range(3)]
    ff = [np.arange(a, b) for a, b in ((0, 160), (160, 320), (320, 512))]

    def check(a, w, partition):
        local, exact, counts = quantize_shards(a, partition)

        def sum_of_parts(x):
            return sum(x[:, i] @ w[:, i].T for i in partition)

        z = exact @ w.T
        return {"counts": counts,
                "shared_scale_projection": score(z, sum_of_parts(exact)),
                "shard_local_projection": score(z, sum_of_parts(local))}

    result = {"recurrent": {}, "shared_ffn": {}}
    for l in (0, 1, 2):
        p = f"blk.{l}."
        w = t[p + "ssm_out.weight"]
        result["recurrent"][l] = check(r[f"final_output-{l}"], dequantize(w.data, w.tensor_type), recurrent)
        p += "ffn_"
        x = r[f"hc_mixed-{l}.ffn"]
        g, u = (dot(t[p + kind + "_shexp.weight"], x) for kind in ("gate", "up"))
        w = t[p + "down_shexp.weight"]
        result["shared_ffn"][l] = check(g * sigmoid(g) * u, dequantize(w.data, w.tensor_type), ff)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tap", "fixture", "library"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.tap, a.fixture, a.library), indent=2, allow_nan=False))
