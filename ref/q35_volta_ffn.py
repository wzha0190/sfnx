"""Check projected expert precision on a fixed captured Volta FFN input."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import sigmoid
from q35_layer_cmp import score
from q35_mmq_replay import project
from refio import tokens


def ffn(rows, matrices, mode, indices, shared_mode=None, projection=project):
    def mat(name, expert=None):
        t = matrices[name]
        return t if expert is None else SimpleNamespace(data=t.data[expert], tensor_type=t.tensor_type)

    def expert(x, suffix, index=None):
        fmt = (shared_mode or mode) if index is None else mode
        gate = projection(mat("gate_" + suffix, index), x, fmt)
        up = projection(mat("up_" + suffix, index), x, fmt)
        return projection(mat("down_" + suffix, index), gate * sigmoid(gate) * up, fmt)

    route = mat("gate_inp")
    logits = rows @ dequantize(route.data, route.tensor_type).T
    picked = np.take_along_axis(logits, indices, 1)
    weight = np.exp(picked - picked.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    routed = np.empty((len(rows), 8, rows.shape[1]), dtype=np.float32)
    for idx in np.unique(indices):
        pos, slot = np.nonzero(indices == idx)
        routed[pos, slot] = expert(rows[pos], "exps", idx) * weight[pos, slot, None]
    gate = mat("gate_inp_shexp")
    weighted_shared = expert(rows, "shexp") * sigmoid(rows @ dequantize(gate.data, gate.tensor_type).reshape(-1, 1))
    return routed.sum(axis=1), weighted_shared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("volta", type=Path)
    p.add_argument("--width", type=int, choices=(1, 512), required=True)
    args = p.parse_args()
    ids = tokens(args.prompt)
    r = read_ref(args.volta, ids, args.width)
    reader = GGUFReader(args.model)
    t = {v.name: v for v in reader.tensors}
    out = {}
    for layer in (0, 1, 2):
        prefix = f"blk.{layer}.ffn_"
        m = {name.removeprefix(prefix).removesuffix(".weight"): v for name, v in t.items() if name.startswith(prefix)}
        x = r[f"hc_mixed-{layer}.ffn"]
        wt = m["gate_inp"]
        logits = x @ dequantize(wt.data, wt.tensor_type).T
        indices = np.argsort(-logits, axis=1, kind="stable")[:, :8]
        out[layer] = {}
        for mode in ("mmq", "q8_1", "f16"):
            routed, shared = ffn(x, m, mode, indices)
            out[layer][mode] = dict(
                routed=score(r[f"ffn_moe_out-{layer}"], routed),
                shared=score(r[f"ffn_shexp_gated-{layer}"], shared),
                combined=score(r[f"ffn_out-{layer}"], routed + shared),
            )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
