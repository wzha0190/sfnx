"""Bitwise check of the MoE FFN replica against the pinned repacked ggml FFN graph."""
import argparse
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
    exact = CpuFfn(a.exact_lib, repack=True, exact=True)
    x = ref_stages(a.capture, (512,))["ffn_in"]
    out = {}
    for layer in (0, 3, 17):
        pref = f"blk.{layer}.ffn_"
        mats = {n.removeprefix(pref).removesuffix(".weight"): w for n, w in t.items() if n.startswith(pref)}
        cases = [(str(rows), x[100:100 + rows]) for rows in (1, 4, 7, 8, 36, 42)]
        # All eight rows share the selected experts, exercising their tiled threshold.
        cases.append(("8/tiled-expert", np.repeat(x[100:101], 8, axis=0)))
        for case, xr in cases:
            want_r, want_s = ref(xr, mats)
            r, s = exact(xr, mats)
            out[f"layer{layer}@{case}"] = dict(types=[mats[k].tensor_type.name for k in CpuFfn.names],
                                               routed=int(np.count_nonzero(r.view("u4") == want_r.view("u4"))),
                                               shared=int(np.count_nonzero(s.view("u4") == want_s.view("u4"))),
                                               of=int(r.size))
    print(json.dumps(out, indent=1))
    return int(any(row["routed"] != row["of"] or row["shared"] != row["of"] for row in out.values()))


if __name__ == "__main__":
    raise SystemExit(main())
