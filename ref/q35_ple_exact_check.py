"""Compare CPU-order PLE output/history and HC scatter to pinned ggml."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_gdn_replay import CpuGraph, CpuPle


def check(want, got):
    return {
        "equal": int(np.count_nonzero(want.view("u4") == got.view("u4"))),
        "of": int(want.size),
        "max_abs": float(np.max(np.abs(want - got))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "graph_lib", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    model = GGUFReader(a.model)
    field = model.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = field.parts[field.data[0]][0]
    weights = {w.name: w for w in model.tensors}
    ref, exact = CpuPle(a.graph_lib), CpuPle(a.exact_lib)
    scatter_ref = CpuGraph(a.graph_lib)
    scatter_exact = exact.lib.q35_cpu_scatter
    scatter_exact.argtypes = (ct.c_int,) + (ct.c_void_p,) * 4
    scatter_exact.restype = ct.c_int
    rng = np.random.default_rng(33)
    results = {}
    for n in (1, 4, 7, 13, 42):
        stream = rng.standard_normal((n, 4, 2048), dtype="f4")
        emb = rng.standard_normal((n, 2048), dtype="f4")
        history = rng.standard_normal((8192, 9), dtype="f4")
        branch = rng.standard_normal((n, 2048), dtype="f4")
        inject = rng.standard_normal((n, 4), dtype="f4")
        for label, initial in (("cold", None), ("warm", history)):
            args = (stream, emb, weights, "blk.1.ple", eps)
            y_ref, tail_ref = ref(*args, history=initial, keep_history=True)
            y, tail = exact(*args, history=initial, keep_history=True)
            results[f"{n}/{label}"] = check(y_ref, y)
            results[f"{n}/{label}/tail"] = check(tail_ref, tail)
        y = np.empty_like(stream)
        rc = scatter_exact(n, *(x.ctypes.data for x in (stream, branch, inject, y)))
        if rc:
            raise RuntimeError(f"scatter replica returned {rc}")
        results[f"{n}/scatter"] = check(scatter_ref.scatter(stream, branch, inject), y)
    print(json.dumps(results, indent=1))
    return 0 if all(case["equal"] == case["of"] for case in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
