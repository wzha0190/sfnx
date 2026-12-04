"""Attribute short-prompt FFN drift to changed routes versus expert arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import cast, sigmoid
from q35_layer_cmp import grouped, score
from refio import tokens


def route(x, router):
    logits = x @ router.T
    ranked = np.argsort(-logits, axis=1, kind="stable")
    top = ranked[:, :8]
    values = np.take_along_axis(logits, top, axis=1)
    margin = values[:, -1] - np.take_along_axis(logits, ranked[:, 8:9], axis=1)[:, 0]
    return top, margin


def replay_experts(tensors, layer, x, indices, quant):
    def w(name, expert=None):
        t = tensors[f"blk.{layer}.ffn_{name}.weight"]
        return dequantize(t.data if expert is None else t.data[expert], t.tensor_type)

    def forward(x, name, expert=None):
        g = x @ w(f"gate_{name}", expert).T
        u = x @ w(f"up_{name}", expert).T
        return cast(g * sigmoid(g) * u, quant) @ w(f"down_{name}", expert).T

    weights = np.take_along_axis(x @ w("gate_inp").T, indices, axis=1)
    weights = np.exp(weights - weights[:, :1])
    weights /= weights.sum(axis=1, keepdims=True)
    h = cast(x, quant)
    shared_gate = (x @ w("gate_inp_shexp").reshape(-1)).reshape(-1, 1)
    y = forward(h, "shexp") * sigmoid(shared_gate)
    for expert in np.unique(indices):
        positions, slot = np.nonzero(indices == expert)
        y[positions] += forward(h[positions], "exps", expert) * weights[positions, slot, None]
    return y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("evidence", type=Path)
    p.add_argument("--expert-replay", action="store_true", help="also replay the short layer-3 rows that changed experts")
    p.add_argument("--native", type=Path, help="use a different captured native window on the same token IDs")
    p.add_argument("--volta-width", type=int, choices=(1, 512), default=1, help="reference mode for the native comparison")
    args = p.parse_args()
    ids = tokens(args.prompt)
    reader = GGUFReader(args.model)
    t = {t.name: t for t in reader.tensors}
    ref = {width: read_ref(args.evidence / f"control-cuda-{width}.bin", ids, width) for width in (1, 512)}
    n = grouped(args.native or (args.evidence / "control-native-1.bin"))
    if n["R0"].shape != ref[args.volta_width]["hc_init"].shape or not np.array_equal(n["R0"], ref[args.volta_width]["hc_init"]):
        raise ValueError("the native capture did not start from the same embeddings")
    out = {}
    for layer in range(4):
        gate = t[f"blk.{layer}.ffn_gate_inp.weight"]
        router = dequantize(gate.data, gate.tensor_type)
        values = {f"cuda-{width}": (r[f"hc_mixed-{layer}.ffn"], r[f"ffn_out-{layer}"]) for width, r in ref.items()}
        tag = "native" if args.native else "native-1"
        values[tag] = (n[f"ffn_mixed-{layer}"], n[f"ffn_out-{layer}"])
        results = {k: route(xs, router) for k, (xs, _) in values.items()}
        for a, b in ((f"cuda-{args.volta_width}", tag), ("cuda-512", "cuda-1")):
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
            if args.expert_replay and b == tag and changed.any():
                x, _ = values[b]
                replay = out[f"expert_replay_layer{layer}"] = {}
                ref_x, _ = values[a]
                for quant in ("q8_1", "f16", "f32"):
                    own = replay_experts(t, layer, x[changed], other_ids[changed], quant)
                    forced = replay_experts(t, layer, x[changed], ref_ids[changed], quant)
                    ref_own = replay_experts(t, layer, ref_x[changed], ref_ids[changed], quant)
                    native_pinned = replay_experts(t, layer, ref_x[changed], other_ids[changed], quant)
                    replay[quant] = {
                        "native_vs_replay": score(z[changed], own),
                        "volta_vs_native_replay": score(y[changed], own),
                        "volta_vs_forced_route_on_native_input": score(y[changed], forced),
                        "native_ids_on_fixed_volta_input": score(ref_own, native_pinned),
                    }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
