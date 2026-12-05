"""Bitwise check of the scalar K-quant dot replicas against the pinned AVX2 ggml_vec_dot functions."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_dot_replay import CpuDot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "ggml_cpu", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    dot = CpuDot(a.ggml_cpu)
    ex = ct.CDLL(str(a.exact_lib))
    fns = {"Q4_K": ex.q35_dot_q4k, "Q6_K": ex.q35_dot_q6k}
    for f in fns.values():
        f.argtypes = (ct.c_int, ct.c_void_p, ct.c_void_p)
        f.restype = ct.c_float
    ref = {"Q4_K": dot.lib.ggml_vec_dot_q4_K_q8_K, "Q6_K": dot.lib.ggml_vec_dot_q6_K_q8_K}
    tensors = {t.name: t for t in GGUFReader(a.model).tensors}
    rng = np.random.default_rng(0)
    report = {}
    for name, t in tensors.items():
        kind = t.tensor_type.name
        if kind not in fns or not (name.startswith("blk.0.") or name.startswith("blk.3.") or name == "output.weight"):
            continue
        w = np.ascontiguousarray(t.data)
        w = w.reshape(-1, w.shape[-1])
        n = w.shape[1] // (144 if kind == "Q4_K" else 210) * 256
        rows = rng.choice(len(w), size=min(64, len(w)), replace=False)
        x = rng.standard_normal((4, n)).astype("f4") * np.float32(3)
        q = dot.q8k_rows(x)
        equal = total = 0
        for r in rows:
            wr = np.ascontiguousarray(w[r])
            for i in range(len(x)):
                yi = np.ascontiguousarray(q[i])
                want = ct.c_float()
                ref[kind](n, ct.byref(want), 0, wr.ctypes.data, 0, yi.ctypes.data, 0, 1)
                got = fns[kind](n, wr.ctypes.data, yi.ctypes.data)
                equal += np.float32(want.value).tobytes() == np.float32(got).tobytes()
                total += 1
        report[name] = dict(type=kind, k=n, bit_equal=int(equal), total=int(total))
    print(json.dumps(report, indent=1))
    if any(v["bit_equal"] != v["total"] for v in report.values()):
        raise SystemExit("replica differs")


if __name__ == "__main__":
    main()
