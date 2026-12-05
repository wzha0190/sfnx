"""Compare the scalar GDN replica with the pinned ggml CPU graph on frozen layer-0 inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_gdn_replay import CpuGdn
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
    w = {k: dequantize(t["blk.0." + k].data, t["blk.0." + k].tensor_type)
         for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
    r = ref_stages(a.capture, (512,))
    q, ab = r["qkvz"], r["ab"]
    out = {}
    for rows in (1, 7, 64, 512):
        ref, ref_state = CpuGdn(a.graph_lib)(q[:rows], ab[:rows], w, eps, keep_state=True)
        got, got_state = CpuGdn(a.exact_lib)(q[:rows], ab[:rows], w, eps, keep_state=True)
        out[rows] = dict(output_bit_equal=int(np.count_nonzero(ref.view("u4") == got.view("u4"))),
                         output_values=int(ref.size),
                         output_max_abs=float(np.max(np.abs(ref - got))),
                         state_bit_equal=int(np.count_nonzero(ref_state.view("u4") == got_state.view("u4"))),
                         state_values=int(ref_state.size),
                         frozen_capture_bit_equal=int(np.count_nonzero(ref.view("u4") == r["gdn_out"][:rows].view("u4"))))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
