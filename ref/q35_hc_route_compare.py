"""Compare native prompt HC traces without rerunning production maintenance."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_margin_trace import cutoff
from q35_prefill_trace import POSITIONS, compare, load
from q35_recurrent_trace_replay import ref_stages


def report(model, baseline, trial, volta):
    a, b = [(load(d / "qsa-table.prefill.1.lgr.trace.bin"),
             load(d / "qsa-table.prefill-split.1.lgr.trace.bin")) for d in (baseline, trial)]
    aa, bb = compare(*a), compare(*b)
    rows = [p for p in POSITIONS if p < 512]
    v = ref_stages(volta, (512,))["ffn_in"][rows]
    reader = GGUFReader(model)
    tensor = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_inp.weight")
    w = dequantize(tensor.data, tensor.tensor_type).astype("f8").T
    ref = v.astype("f8") @ w

    def first(scores):
        return next((c["layer"] for c in scores["route_changes"]), None)

    return {
        "sampled_first_split_route_difference": {
            p: {"baseline": first(aa[p]), "hc": first(bb[p])} for p in POSITIONS
        },
        "sampled_gaps_volta512_layer0": {
            label: {
                tag: cutoff(ref, np.stack([t[p, 0, "ffn_in"] for p in rows]).astype("f8") @ w)
                for tag, t in zip(("unsplit", "split"), pair, strict=True)
            }
            for label, pair in (("baseline", a), ("hc", b))
        },
        "layer0_positions": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "baseline", "trial", "volta"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.model, a.baseline, a.trial, a.volta), indent=2, allow_nan=False))
