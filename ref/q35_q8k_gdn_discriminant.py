"""Attribute the recurrent mix error that remains after the Q8_K output dot."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_cpu_gdn_replay import CpuGdn
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from q35_mmq_replay import project
from q35_prefill_trace import load
from q35_recurrent_trace_replay import ref_stages, shard_rows
from refio import tokens


def replay(model, fixture, cpu, volta, native, dot_library, gdn_library):
    ids = tokens(cpu)
    if len(ids) != 512 or ids != tokens(volta) or ids != tokens(fixture)[:512]:
        raise ValueError("unmatched 512-token prefix")
    a, v = (ref_stages(path, (512,)) for path in (cpu, volta))
    native = load(native)
    rows = sorted(i for i, l, stage in native if l == 0 and stage == "gdn_sum" and i < 512)
    if not rows:
        raise ValueError("no common native rows")
    g = GGUFReader(model)
    t = {x.name: x for x in g.tensors}
    meta = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])

    def w(name):
        wt = t[name]
        return dequantize(wt.data, wt.tensor_type)

    p = "blk.0."
    gdn_weights = {k: w(p + k) for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
    wq, wo = [t[p + k + ".weight"] for k in ("attn_qkv_gate", "ssm_out")]
    emb = t["token_embd.weight"]
    h = np.repeat(dequantize(emb.data[[ids[i] for i in rows]], emb.tensor_type)[:, None], 4, axis=1)
    _, inj = hc(h, w, p + "hc_attn", eps, "bf16")
    router = w(p + "ffn_gate_inp.weight").astype("f8").T
    ref = a["ffn_in"][rows].astype("f8") @ router
    dot, gdn = CpuDot(dot_library), CpuGdn(gdn_library)
    y = np.zeros((len(rows), 4096), dtype="f4")
    for c in range(3):
        y[:, shard_rows(c)[2]] = np.stack([native[i, 0, f"gdn_out{c}"] for i in rows])

    def measure(rec):
        bo = dot(wo, rec)
        f, _ = hc(scatter(h, bo, inj), w, p + "hc_ffn", eps, "bf16")
        return {"gdn_vs_cpu": score(a["gdn_out"][rows], rec),
                "mix_vs_cpu": score(a["gdn_sum"][rows], bo),
                "rank_cutoff_on_fixed_residual": cutoff(ref, f.astype("f8") @ router)}

    def run(q, ab, cuts=()):
        # Run the complete causal prefix, never a recurrence with holes.
        return measure(gdn(q, ab, gdn_weights, eps, cuts)[rows])

    x = a["attn_in"]
    q_fp16 = project(wq, x, "f16xf16")
    q_q8k = dot(wq, x)
    ab_f32 = x @ w(p + "ssm_beta_alpha.weight").T
    cpu_q, cpu_ab = a["qkvz"], a["ab"]
    return {
        "positions": rows,
        "qkvz_on_fixed_cpu_input": {"fp16": score(cpu_q, q_fp16), "q8k": score(cpu_q, q_q8k)},
        "beta_alpha_on_fixed_cpu_input": score(cpu_ab, ab_f32),
        "captured_cpu": measure(a["gdn_out"][rows]),
        "captured_volta": measure(v["gdn_out"][rows]),
        "captured_native": measure(y),
        "same_input_cpu_graph": {
            "pinned_inputs": run(cpu_q, cpu_ab),
            "pinned_inputs_cut257": run(cpu_q, cpu_ab, (257,)),
            "replace_qkvz_fp16": run(q_fp16, cpu_ab),
            "replace_qkvz_q8k": run(q_q8k, cpu_ab),
            "replace_beta_alpha_f32": run(cpu_q, ab_f32),
            "replace_both": run(q_fp16, ab_f32),
            "captured_volta_operands": run(v["qkvz"], v["ab"]),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "cpu", "volta", "native", "dot_library", "gdn_library"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.fixture, a.cpu, a.volta, a.native, a.dot_library, a.gdn_library),
                     indent=2, allow_nan=False))
