"""Bitwise check of the MoE FFN replica against the pinned repacked ggml FFN graph."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_gdn_replay import CpuFfn
from q35_recurrent_trace_replay import ref_stages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "capture", "graph_lib", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    t = {x.name: x for x in GGUFReader(a.model).tensors}
    ref = CpuFfn(a.graph_lib, repack=True)
    ex = ct.CDLL(str(a.exact_lib))
    ex.q35_ffn_exact.argtypes = (ct.c_int, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int), ct.c_void_p, ct.c_void_p)
    x = ref_stages(a.capture, (512,))["ffn_in"]
    out = {}
    for layer in (0, 3, 17):
        pref = f"blk.{layer}.ffn_"
        mats = {n.removeprefix(pref).removesuffix(".weight"): w for n, w in t.items() if n.startswith(pref)}
        bufs = [np.ascontiguousarray(mats[k].data) for k in CpuFfn.names]
        ptr = (ct.c_void_p * 8)(*(b.ctypes.data for b in bufs))
        types = (ct.c_int * 8)(*(mats[k].tensor_type.value for k in CpuFfn.names))
        for rows in (1, 4, 7):
            xr = np.ascontiguousarray(x[100:100 + rows], dtype="f4")
            want_r, want_s = ref(xr, mats)
            r = np.empty_like(xr)
            s = np.empty_like(xr)
            ex.q35_ffn_exact(rows, xr.ctypes.data, ptr, types, r.ctypes.data, s.ctypes.data)
            out[f"layer{layer}@{rows}"] = dict(types=[mats[k].tensor_type.name for k in CpuFfn.names],
                                               routed=int(np.count_nonzero(r.view("u4") == want_r.view("u4"))),
                                               shared=int(np.count_nonzero(s.view("u4") == want_s.view("u4"))),
                                               of=int(r.size))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
