"""Bitwise check of the HC replica against the pinned ggml HC graph on real residuals."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_gdn_replay import CpuHc
from q35_recurrent_trace_replay import ref_stages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "capture", "graph_lib", "exact_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    g = GGUFReader(a.model)
    t = {x.name: x for x in g.tensors}
    meta = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])
    ref = CpuHc(a.graph_lib)
    ex = ct.CDLL(str(a.exact_lib))
    ex.q35_hc_exact.argtypes = (ct.c_int, ct.c_float, *(ct.c_void_p,) * 4, ct.c_bool, ct.c_void_p, ct.c_void_p)
    rng = np.random.default_rng(3)
    # A non-trivial residual: the captured layer-0 attention input broadcast to four streams plus noise.
    x = ref_stages(a.capture, (512,))["attn_in"]
    out = {}
    for prefix, head in (("blk.0.hc_attn", False), ("blk.5.hc_ffn", False), ("output_hc", True)):
        down = t[prefix + ("_down" if head else "_down_inject") + ".weight"]
        up, norm = t[prefix + "_up.weight"], t[prefix + "_norm.weight"]
        for rows in (1, 4, 7):
            res = (np.repeat(x[:rows, None, :], 4, axis=1) + rng.standard_normal((rows, 4, 2048)).astype("f4") * 0.1).astype("f4")
            want_mix, want_inj = ref(res, t, prefix, eps, head=head)
            for mode in ("0", "1"):
                os.environ["Q35_HC_FMA"] = mode
                mix = np.empty((rows, 2048), "f4")
                inj = np.empty((rows, 4), "f4")
                gamma, wd, wu = (np.ascontiguousarray(w.data) for w in (norm, down, up))
                r = np.ascontiguousarray(res)
                ex.q35_hc_exact(rows, eps, r.ctypes.data, gamma.ctypes.data, wd.ctypes.data, wu.ctypes.data, head,
                                mix.ctypes.data, inj.ctypes.data)
                key = f"{prefix}@{rows}/fma{mode}"
                out[key] = dict(mixed=int(np.count_nonzero(mix.view("u4") == want_mix.view("u4"))), of=int(mix.size))
                if not head:
                    out[key]["inject"] = int(np.count_nonzero(inj.view("u4") == want_inj.view("u4")))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
