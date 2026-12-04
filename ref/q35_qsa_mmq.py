"""Measure first QSA projection arithmetic on fixed upstream inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import norm
from q35_layer_cmp import score
from q35_mmq_replay import project
from refio import tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    ids = tokens(args.prompt)
    t = {v.name: v for v in GGUFReader(args.model).tensors}

    def w(name):
        return t[f"blk.3.attn_{name}.weight"]

    k_norm = dequantize(w("k_norm").data, w("k_norm").tensor_type)
    out = {}
    for width in (1, 512):
        r = read_ref(args.evidence / f"control-cuda-{width}.bin", ids, width)
        x = r["hc_mixed-3.attn"]
        gate = r["attn_gated-3"]
        out[width] = {}
        for mode in ("mmq", "q8_1", "f16", "f32"):
            q = project(w("q"), x, mode)
            k = project(w("k"), x, mode).reshape(len(x), 2, 256)
            k = norm(k, np.float32(1.e-6), rms=True) * k_norm
            y = project(w("output"), gate, mode)
            out[width][mode] = dict(
                q_gate=score(r["Qcur_full-3"], q),
                k_normed=score(r["Kcur_normed-3"], k.reshape(len(x), -1)),
                output=score(r["attn_output-3"], y),
            )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
