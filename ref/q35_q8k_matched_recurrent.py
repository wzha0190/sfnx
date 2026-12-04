"""Test whether the CPU-compatible projection helps on captured native GDN output."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from q35_mmq_replay import project
from q35_prefill_trace import load
from q35_recurrent_trace_replay import shard_rows
from refio import records, tokens


def replay(model, cpu, native, fixture, library):
    g = GGUFReader(model)
    t = {x.name: x for x in g.tensors}
    ep = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(ep.parts[ep.data[0]][0])
    p = "blk.0."

    def w(k):
        wt = t[k]
        return dequantize(wt.data, wt.tensor_type)

    capture = {}
    for name, x in records(cpu):
        if name in ("linear_attn_out-0", "final_output-0"):
            capture[name] = x
        if name == "hc_mixed-0":
            capture["ffn_in"] = x  # the second HC callback is FFN
    ids = tokens(cpu)
    if tokens(fixture)[:len(ids)] != ids:
        raise ValueError("long reference prefix does not match the native fixture")
    tr = load(native)
    positions = sorted(i for i, l, stage in tr if l == 0 and stage == "gdn_sum" and i < len(ids))
    if not positions:
        raise ValueError("no common captured recurrent positions")
    emb = t["token_embd.weight"]
    raw = dequantize(emb.data[[ids[j] for j in positions]], emb.tensor_type)
    h = np.repeat(raw[:, None], 4, axis=1)
    y = np.zeros((len(positions), 4096), dtype="f4")
    for c in range(3):
        y[:, shard_rows(c)[2]] = np.stack([tr[i, 0, f"gdn_out{c}"] for i in positions])
    cpu_y = capture["final_output-0"][positions].reshape(y.shape)
    cpu_out = capture["linear_attn_out-0"][positions]
    native_out = np.stack([tr[i, 0, "gdn_sum"] for i in positions])
    _, i = hc(h, w, p + "hc_attn", eps, "bf16")
    weight = t[p + "ssm_out.weight"]
    router = w(p + "ffn_gate_inp.weight").astype("f8").T
    ref = capture["ffn_in"][positions].reshape(-1, 2048).astype("f8") @ router
    dot = CpuDot(library)
    results = {"positions": positions, "gdn_input_error": score(cpu_y, y), "projections": {}}
    comparators = {"q8_K": dot(weight, y), "fp16_operands": project(weight, y, "f16xf16"),
                   "mmq": project(weight, y, "mmq"), "captured_native": native_out,
                   "q8_K_fixed_cpu_input": dot(weight, cpu_y)}
    for name, bo in comparators.items():
        f, _ = hc(scatter(h, bo, i), w, p + "hc_ffn", eps, "bf16")
        results["projections"][name] = {"output_vs_cpu": score(cpu_out, bo),
                                        "rank_cutoff_on_fixed_residual": cutoff(ref, f.astype("f8") @ router)}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "cpu", "native", "fixture", "library"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.cpu, a.native, a.fixture, a.library), indent=2, allow_nan=False))
