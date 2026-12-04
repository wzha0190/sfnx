"""Bound a no-peer recurrent projection by assigning only canonical K blocks."""

import argparse
import itertools
import json
from pathlib import Path

from gguf import GGUFReader


def alternatives():
    """GGUF 128-value head IDs sit two per 256-value projection block."""
    ordinal = lambda h: 2 * (h % 16) + h // 16
    current = [sum(ordinal(h) >= cut for cut in (11, 22)) for h in range(32)]
    blocks = [(h, h + 1) for h in range(0, 32, 2)]
    mixed = [(j, (h, k)) for j, (h, k) in enumerate(blocks) if current[h] != current[k]]
    out = []
    for assigned in itertools.product(*(sorted({current[h], current[k]}) for _, (h, k) in mixed)):
        output = [current[h] for h, _ in blocks]
        for (j, _), c in zip(mixed, assigned, strict=True):
            output[j] = c
        destinations = [output[h // 2] for h in range(32)]
        moves = [(h, current[h], destinations[h]) for h in range(32) if current[h] != destinations[h]]
        for keep_state in (True, False):
            heads = [{h for h in range(32) if destinations[h] == i or (keep_state and current[h] == i)}
                     for i in range(3)]
            key = [set(h % 16 for h in s) for s in heads]
            out.append({"boundary_block_owners": dict(zip((i for i, _ in mixed), assigned, strict=True)),
                        "duplicate_old_state": keep_state, "changed_output_heads": moves,
                        "compute_v": list(map(len, heads)), "compute_qk": list(map(len, key)),
                        "down_blocks": [output.count(i) for i in range(3)]})
    return out


def bound(model):
    g = GGUFReader(model)
    t = {w.name: w for w in g.tensors}
    original = {"compute_v": [11, 11, 10], "compute_qk": [6, 6, 5], "down_blocks": [6, 7, 6]}
    results = alternatives()
    for row in [*results, original]:
        vrs, krs, dn = (row[k] for k in ("compute_v", "compute_qk", "down_blocks"))
        bytes_in = [0, 0, 0]
        bytes_out = [0, 0, 0]
        for l in range(40):
            if l % 4 == 3:
                continue
            p = f"blk.{l}."
            wg = t[p + "attn_qkv_gate.weight"]
            wo = t[p + "ssm_out.weight"]
            qkv_row_bytes, out_block_bytes = wg.data.nbytes // 12288, wo.data.nbytes // (2048 * 16)
            for c in range(3):
                bytes_in[c] += (2 * krs[c] + 2 * vrs[c]) * 128 * qkv_row_bytes
                bytes_out[c] += dn[c] * 2048 * out_block_bytes
        row["qkvz_weights_per_token"] = bytes_in
        row["down_weights_per_token"] = bytes_out
        row["max_card_recurrent_weight_bytes"] = max(a + b for a, b in zip(bytes_in, bytes_out, strict=True))
    return {"original": original,
            "alternatives": sorted(results, key=lambda a: (max(a["compute_v"]), a["max_card_recurrent_weight_bytes"]))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    print(json.dumps(bound(p.parse_args().model), indent=2))
