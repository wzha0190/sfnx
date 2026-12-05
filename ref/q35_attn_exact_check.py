"""Bitwise check of the single-chunk attention replica against the pinned ggml attention graph."""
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
    ex.q35_attn_exact.argtypes = (ct.c_int, ct.c_int, *(ct.c_float,) * 3, *(ct.c_void_p,) * 6)
    ex.q35_attn_exact.restype = ct.c_int
    rng = np.random.default_rng(5)
    out = {}
    for rows, kv in ((1, 1), (1, 37), (36, 36), (42, 42), (1, 300), (16, 58)):
        qg = (rng.standard_normal((rows, 16 * 512)) * 1.5).astype("f4")
        k = (rng.standard_normal((kv, 512)) * 1.5).astype("f4")
        v = rng.standard_normal((kv, 512)).astype("f4")
        want = ref(qg, k, v, qn, kn, eps, base, scale)
        for mode in ("pinned",):
            got = np.empty((rows, 4096), "f4")
            rc = ex.q35_attn_exact(rows, kv, eps, base, scale, qg.ctypes.data, k.ctypes.data, v.ctypes.data,
                                   qn.ctypes.data, kn.ctypes.data, got.ctypes.data)
            out[f"rows{rows}/kv{kv}"] = dict(rc=rc, equal=int(np.count_nonzero(got.view("u4") == want.view("u4"))),
                                                     of=int(got.size), max_abs=float(np.max(np.abs(got - want))))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
