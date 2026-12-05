"""Compare the CPU-order QSA pools and selection with one layer of a pinned CPU tap."""
import argparse
import ctypes as ct
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from refio import records, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "exact_lib", "tap"):
        p.add_argument(name, type=Path)
    p.add_argument("--layer", type=int, default=3)
    a = p.parse_args()
    m = GGUFReader(a.model)
    eps, base = (m.fields[f"qwen4exp.{key}"].parts[m.fields[f"qwen4exp.{key}"].data[0]][0]
                 for key in ("attention.layer_norm_rms_epsilon", "rope.freq_base"))
    weight, = (w for w in m.tensors if w.name == f"blk.{a.layer}.indexer.k_norm.weight")
    norm = np.ascontiguousarray(weight.data, dtype="f4")
    lib = ct.CDLL(str(a.exact_lib))
    pools, select = lib.q35_qsa_exact_pools, lib.q35_qsa_exact_select
    pools.argtypes = (ct.c_int, ct.c_float, ct.c_float) + (ct.c_void_p,) * 3
    select.argtypes = (ct.c_int, ct.c_int) + (ct.c_void_p,) * 3
    pools.restype = select.restype = None

    captured = defaultdict(list)
    for name, tensor in records(a.tap):
        captured[name].append(tensor)
    raw, query, key, mask = (captured[f"indexer_{key}-{a.layer}"] for key in ("k_raw", "q", "k", "sel"))
    out = []
    offset = 0
    for raw_chunk, q, keys, sel in zip(raw, query, key, mask, strict=True):
        n = len(raw_chunk)
        offset += n
        count = offset // 4
        q = q.reshape(n, 512)
        want_keys = keys.reshape(-1, 128)[:count]
        raw_keys = np.concatenate(raw[:len(out) + 1]).reshape(offset, 128)
        got_keys = np.empty_like(want_keys)
        pools(count, eps, base, raw_keys.ctypes.data, norm.ctypes.data, got_keys.ctypes.data)
        bits = np.empty((n, offset), "u1")
        select(n, offset, q.ctypes.data, want_keys.ctypes.data, bits.ctypes.data)
        want = sel.reshape(n, -1)
        out.append({
            "rows": n,
            "kv": offset,
            "pool_values": int(want_keys.size),
            "pool_different": int(np.count_nonzero(want_keys.view("u4") != got_keys.view("u4"))),
            "mask_bits": int(bits.size),
            "mask_different": int(np.count_nonzero(bits != (want[:, :offset] == 0))),
            "unexpected_pad_bits": int(np.count_nonzero(want[:, offset:] != -np.inf)),
        })
    if offset != len(tokens(a.tap)):
        raise ValueError("captured QSA chunks did not cover the full prompt")
    print(json.dumps(out, indent=1))
    return int(any(row["pool_different"] or row["mask_different"] or row["unexpected_pad_bits"] for row in out))


if __name__ == "__main__":
    raise SystemExit(main())
