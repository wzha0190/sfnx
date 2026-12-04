"""Check exact pre-scale integer merges on real original K blocks."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader
from gguf.quants import Q4_K

from q35_control_layers import read_ref
from q35_cpu_dot_replay import CpuDot
from q35_gdn_precision import sigmoid
from q35_layer_cmp import score
from q35_recurrent_trace_replay import shard_rows
from refio import tokens


def coefficients(b, fmt):
    if fmt == "Q4_K":
        d = b[:, :2].copy().view("<f2").astype("f4")
        dmin = b[:, 2:4].copy().view("<f2").astype("f4")
        s, m = Q4_K.get_scale_min(b[:, 4:16])
        nibbles = b[:, 16:].reshape(-1, 4, 1, 32)
        q = ((nibbles >> np.array([0, 4], "u1").reshape(1, 1, 2, 1)) & 15).reshape(-1, 8, 32)
        return (s[..., None].astype("i4") * q).reshape(-1, 256), np.repeat(m, 32, axis=1).astype("i4"), d, dmin
    if fmt == "Q6_K":
        d = b[:, 208:210].copy().view("<f2").astype("f4")
        low = b[:, :128].reshape(-1, 2, 1, 2, 32)
        lo = (low >> np.array([0, 4], "u1").reshape(1, 1, 2, 1, 1)) & 15
        top = b[:, 128:192].reshape(-1, 2, 1, 32)
        hi = (top >> np.arange(4, dtype="u1").reshape(1, 1, 4, 1) * 2) & 3
        q = ((lo.reshape(-1, 2, 4, 32) | (hi << 4)).reshape(-1, 16, 16)).astype("i4") - 32
        s = b[:, 192:208].view("i1").astype("i4")
        return (s[..., None] * q).reshape(-1, 256), None, d, None
    raise ValueError(fmt)


def check(a, tensor, owner, dot):
    blocks = dot.q8k_rows(a)
    code = blocks[..., 4:260].view("i1").astype("i4")
    delta = blocks[..., :4].copy().view("<f4")[..., 0]
    w = tensor.data.reshape(len(tensor.data), blocks.shape[1], -1)
    out = np.zeros((len(a), len(w)), dtype="f4")
    for j in range(blocks.shape[1]):
        x = code[:, j]
        q, m, d, dm = coefficients(w[:, j].copy(), tensor.tensor_type.name)
        assigned = owner[j * 256:(j + 1) * 256]

        def merge(coef):
            orig = x @ coef.T
            split = sum(x[:, assigned == k] @ coef[:, assigned == k].T for k in np.unique(assigned))
            np.testing.assert_array_equal(orig, split)
            return split

        prod = merge(q)
        terms = prod.astype("f4") * (delta[:, j:j + 1] * d.T)
        if m is not None:
            terms -= merge(m).astype("f4") * (delta[:, j:j + 1] * dm.T)
        out += terms
    return {"exact_integer_terms": True, "output_vs_cpu_dot": score(dot(tensor, a), out)}


def replay(model, tap, fixture, library, projection):
    g = GGUFReader(model)
    t = {w.name: w for w in g.tensors}
    r = read_ref(tap, tokens(fixture), 512)
    dot = CpuDot(library)
    if projection == "shared":
        owner = np.repeat(np.arange(3), (160, 160, 192))
        result = {}
        for l in (0, 1, 2):
            p = f"blk.{l}.ffn_"
            x = r[f"hc_mixed-{l}.ffn"][::4]
            g, u = [dot(t[f"{p}{k}_shexp.weight"], x) for k in ("gate", "up")]
            w = t[p + "down_shexp.weight"]
            sample = SimpleNamespace(tensor_type=w.tensor_type, data=w.data[::8])
            result[f"layer{l}"] = check(g * sigmoid(g) * u, sample, owner, dot)
        return result
    owner = np.empty(4096, "i4")
    for c in range(3):
        owner[shard_rows(c)[2]] = c
    return {
        f"layer{l}": check(r[f"final_output-{l}"][::4], t[f"blk.{l}.ssm_out.weight"], owner, dot)
        for l in (0, 1, 2)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tap", "fixture", "library"):
        p.add_argument(name, type=Path)
    p.add_argument("--projection", choices=("recurrent", "shared"), default="recurrent")
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.tap, a.fixture, a.library, a.projection), indent=2, allow_nan=False))
