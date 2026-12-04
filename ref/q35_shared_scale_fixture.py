"""Generate pinned Q8_K split-kernel byte fixtures; no CUDA linkage."""

import argparse
import struct
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_control_layers import read_ref
from q35_cpu_dot_replay import CpuDot
from q35_recurrent_trace_replay import shard_rows
from refio import tokens


def write_recurrent(model, tap, prompt, cpu, dest, complete_blocks=False):
    reader = GGUFReader(model)
    weight = next((t for t in reader.tensors if t.name == "blk.0.ssm_out.weight"), None)
    if weight is None or weight.tensor_type.name != "Q4_K":
        raise ValueError("wrong recurrent model")
    ref = read_ref(tap, tokens(prompt), 512)
    a = np.concatenate([ref[f"final_output-{l}"][::4] for l in range(3)])
    # Include signed ties and all-zero rows as well as real model values.
    tie = np.zeros((2, a.shape[1]), dtype="f4")
    owner = np.full(a.shape[1], 255, "u1")
    if complete_blocks:
        for h in range(32):
            ordinal = 2 * (h % 16) + h // 16
            c = (ordinal >= 12) + (ordinal >= 24)
            owner[h * 128:(h + 1) * 128] = c
    else:
        for c in range(3):
            owner[shard_rows(c)[2]] = c
    for start in range(0, len(owner), 256):
        which = owner[start:start + 256]
        if len(set(which.tolist())) > 1:
            j, k = [start + int(np.flatnonzero(which == c)[0]) for c in np.unique(which)]
            tie[0, j], tie[0, k] = ((4, -4) if j < k else (-4, 4))
            tie[0, start + 33] = .15625
    a = np.concatenate((a, tie))
    if (owner > 2).any() or not np.isfinite(a).all():
        raise ValueError("bad reference fixture")
    dot = CpuDot(cpu)
    words = dot.q8k_rows(a)
    with dest.open("xb") as f:
        f.write(struct.pack("<4sII", b"Q8SP" if complete_blocks else b"Q8SX", len(a), a.shape[1]))
        f.write(owner.tobytes())
        f.write(a.astype("<f4", copy=False).tobytes())
        f.write(words.tobytes())
        if complete_blocks:
            f.write(struct.pack("<I", len(weight.data)))
            f.write(weight.data.tobytes())
            f.write(dot(weight, a).astype("<f4", copy=False).tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "tap", "prompt", "cpu", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--complete-blocks", action="store_true")
    a = p.parse_args()
    write_recurrent(a.model, a.tap, a.prompt, a.cpu, a.dest, a.complete_blocks)
