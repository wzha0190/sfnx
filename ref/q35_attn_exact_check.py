"""Bitwise check of all three attention paths against the pinned ggml attention graph."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_gdn_replay import CpuAttention


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "graph_lib", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    g = GGUFReader(a.model)
    t = {x.name: x for x in g.tensors}

    def field(name, default=None):
        f = g.fields.get(f"qwen4exp.{name}")
        return np.float32(f.parts[f.data[0]][0]) if f else default

    eps, base = field("attention.layer_norm_rms_epsilon"), field("rope.freq_base")
    scale = field("attention.scale", 0) or np.float32(256 ** -.5)
    qn = dequantize(t["blk.3.attn_q_norm.weight"].data, t["blk.3.attn_q_norm.weight"].tensor_type).astype("f4")
    kn = dequantize(t["blk.3.attn_k_norm.weight"].data, t["blk.3.attn_k_norm.weight"].tensor_type).astype("f4")
    ref = CpuAttention(a.graph_lib)
    ex = ct.CDLL(str(a.exact_lib))
    ex.q35_attn_exact.argtypes = (*(ct.c_int,) * 4, *(ct.c_float,) * 3, *(ct.c_void_p,) * 6)
    ex.q35_attn_exact.restype = ct.c_int
    rng = np.random.default_rng(5)
    out = {}
    # the graph wrapper pads KV to 256 columns and runs 2 threads
    for rows, kv in ((1, 1), (1, 37), (36, 36), (42, 42), (1, 300), (16, 58), (1, 511), (1, 257),
                     (64, 64), (100, 300), (130, 400), (512, 512)):
        qg = (rng.standard_normal((rows, 16 * 512)) * 1.5).astype("f4")
        k = (rng.standard_normal((kv, 512)) * 1.5).astype("f4")
        v = rng.standard_normal((kv, 512)).astype("f4")
        want = ref(qg, k, v, qn, kn, eps, base, scale)
        got = np.empty((rows, 4096), "f4")
        padded = (kv + 255) // 256 * 256
        rc = ex.q35_attn_exact(rows, kv, padded, 2, eps, base, scale, qg.ctypes.data, k.ctypes.data,
                               v.ctypes.data, qn.ctypes.data, kn.ctypes.data, got.ctypes.data)
        if rc:
            raise RuntimeError(f"attention replica returned {rc} at rows={rows}, kv={kv}")
        out[f"rows{rows}/kv{kv}"] = {
            "equal": int(np.count_nonzero(got.view("u4") == want.view("u4"))),
            "of": int(got.size),
            "max_abs": float(np.max(np.abs(got - want))),
        }
    print(json.dumps(out, indent=1))
    return 0 if all(case["equal"] == case["of"] for case in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
