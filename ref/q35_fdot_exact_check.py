"""Bitwise check of the float/BF16 dot replicas against the pinned CPU graph at widths 1 and 4."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_gdn_replay import CpuGraph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "graph_lib", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    ex = ct.CDLL(str(a.exact_lib))
    for f in ("q35_vec_dot_bf16", "q35_tinyblas_bf16", "q35_vec_dot_f32", "q35_tinyblas_f32"):
        getattr(ex, f).argtypes = (ct.c_int, ct.c_void_p, ct.c_void_p)
        getattr(ex, f).restype = ct.c_float
    ex.q35_bf16_round.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int)
    graph = CpuGraph(a.graph_lib)
    t = {x.name: x for x in GGUFReader(a.model).tensors}
    rng = np.random.default_rng(1)
    report = {}
    for name in ("blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", "blk.0.ssm_beta_alpha.weight",
                 "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight", "output_hc_down.weight"):
        if name not in t:
            continue
        w = t[name]
        kind = w.tensor_type.name
        k = int(w.shape[0])  # GGUF ne0: values per row
        data = np.ascontiguousarray(w.data).view(np.uint8).reshape(-1, k * (2 if kind == "BF16" else 4)).view(
            "<u2" if kind == "BF16" else "<f4")
        cols = rng.choice(len(data), size=min(96, len(data)), replace=False)
        for width in (1, 4):
            x = (rng.standard_normal((width, k)) * 0.7).astype("f4")
            try:
                want = graph(w, x)
            except ValueError as e:
                report[f"{name}@{width}"] = dict(type=kind, error=str(e), shape=list(map(int, w.data.shape)))
                continue
            ok = 0
            for r in range(width):
                xr = np.ascontiguousarray(x[r])
                if kind == "BF16":
                    xb = np.empty(k, "<u2")
                    ex.q35_bf16_round(xr.ctypes.data, xb.ctypes.data, k)
                    fn = ex.q35_vec_dot_bf16 if width == 1 else ex.q35_tinyblas_bf16
                    arg = xb
                else:
                    fn = ex.q35_vec_dot_f32 if width == 1 else ex.q35_tinyblas_f32
                    arg = xr
                for c in cols:
                    wc = np.ascontiguousarray(data[c])
                    got = np.float32(fn(k, wc.ctypes.data, arg.ctypes.data))
                    ok += got.tobytes() == np.float32(want[r, c]).tobytes()
            report[f"{name}@{width}"] = dict(type=kind, k=int(k), bit_equal=int(ok), total=int(width * len(cols)))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
