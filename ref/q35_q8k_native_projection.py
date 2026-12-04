"""Compare a guarded projection with CPU and Volta using the captured input."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_cpu_gdn_replay import CpuHc
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, scatter
from q35_mmq_replay import project
from q35_prefill_trace import load, ring_check
from q35_recurrent_trace_replay import ref_stages, shard_rows
from refio import tokens


def checked_layout(cuts):
    if cuts not in ((0, 11, 22, 32), (0, 12, 24, 32)):
        raise ValueError("unsupported traced layout")
    return [shard_rows(c, cuts) for c in range(3)]


def replay(model, prompt, cpu_path, volta_path, trace, dot_library, cuts, split=False, hc_library=None):
    ids = tokens(cpu_path)
    if len(ids) != 512 or ids != tokens(volta_path) or ids != tokens(prompt)[:len(ids)]:
        raise ValueError("mismatched prompt prefix")
    cpu, volta = (ref_stages(path, (512,)) for path in (cpu_path, volta_path))
    g = GGUFReader(model)
    t = {t.name: t for t in g.tensors}
    tq, ta, tw = [t[f"blk.0.{name}.weight"] for name in ("attn_qkv_gate", "ssm_beta_alpha", "ssm_out")]
    dot = CpuDot(dot_library)
    native = load(trace)
    pos = sorted(i for i, l, stage in native if i < len(ids) and l == 0 and stage == "gdn_sum")
    if not pos:
        raise ValueError("no sampled prefix rows")

    def held(tag):
        return np.stack([native[i, 0, tag] for i in pos])

    y = np.empty((len(pos), 4096), dtype="f4")
    x = held("attn_in")
    q8, f16 = dot(tq, x), project(tq, x, "f16xf16")
    wa = dequantize(ta.data, ta.tensor_type)
    beta_alpha_f32 = x @ wa.T
    beta_alpha_bf16 = dot(ta, x)
    cams = []
    for c, (q, a, v) in enumerate(checked_layout(cuts)):
        y[:, v] = held(f"gdn_out{c}")
        cams.append({"card": c,
                     "qkvz_vs_q8k": score(q8[:, q], held(f"gdn_qkvz{c}")),
                     "qkvz_vs_fp16": score(f16[:, q], held(f"gdn_qkvz{c}")),
                     "ab_vs_f32": score(beta_alpha_f32[:, a], held(f"gdn_ab{c}")),
                     "ab_vs_bf16": score(beta_alpha_bf16[:, a], held(f"gdn_ab{c}"))})
    mix = held("gdn_sum")
    ring = np.stack([ring_check(native, i, split) for i in pos])
    router = t["blk.0.ffn_gate_inp.weight"]
    w = dequantize(router.data, router.tensor_type).astype("f8").T
    native_gates = held("router")[:, :256]
    branches = {}
    for name, ref in (("cpu", cpu), ("volta", volta)):
        branches[name] = {
            "attn_in": score(ref["attn_in"][pos], x),
            "gdn_out": score(ref["gdn_out"][pos], y),
            "gdn_sum": score(ref["gdn_sum"][pos], mix),
            "ffn_in": score(ref["ffn_in"][pos], held("ffn_in")),
            "router": cutoff(ref["ffn_in"][pos].astype("f8") @ w, native_gates),
        }
    report = {"positions": pos, "per_card": cams, "vs_matched_q8k_mix": score(dot(tw, y), mix),
              "vs_f64_ring": score(ring, mix), "full_layer": branches}
    if hc_library is not None:
        meta = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
        eps = np.float32(meta.parts[meta.data[0]][0])

        def weight(name):
            a = t[name]
            return dequantize(a.data, a.tensor_type)

        op = CpuHc(hc_library)
        emb = t["token_embd.weight"]
        residual = np.repeat(dequantize(emb.data[[ids[i] for i in pos]], emb.tensor_type)[:, None], 4, axis=1)
        _, f32_inject = hc(residual, weight, "blk.0.hc_attn", eps, "f32")
        cpu_attn, cpu_inject = op(residual, t, "blk.0.hc_attn", eps)
        report["hc_attn_cpu_control"] = score(cpu["attn_in"][pos], cpu_attn)
        cpu_gates = cpu["ffn_in"][pos].astype("f8") @ w
        report["factorized_hc"] = {}
        for mix_name, bo in (("native", mix), ("cpu", cpu["gdn_sum"][pos])):
            for inj_name, inject in (("f32", f32_inject), ("bf16", cpu_inject)):
                r = scatter(residual, bo, inject)
                for hc_name, act in (("f32", hc(r, weight, "blk.0.hc_ffn", eps, "f32")[0]),
                                     ("bf16", op(r, t, "blk.0.hc_ffn", eps)[0])):
                    report["factorized_hc"][f"{mix_name}/{inj_name}/{hc_name}"] = {
                        "ffn_vs_cpu": score(cpu["ffn_in"][pos], act),
                        "ffn_vs_native": score(held("ffn_in"), act),
                        "router_vs_cpu": cutoff(cpu_gates, act.astype("f8") @ w),
                    }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt", "cpu_path", "volta_path", "trace", "dot_library"):
        p.add_argument(name, type=Path)
    p.add_argument("--complete-blocks", action="store_true")
    p.add_argument("--split", action="store_true")
    p.add_argument("--hc-library", type=Path)
    a = p.parse_args()
    cuts = (0, 12, 24, 32) if a.complete_blocks else (0, 11, 22, 32)
    print(json.dumps(replay(a.model, a.prompt, a.cpu_path, a.volta_path, a.trace, a.dot_library, cuts, a.split, a.hc_library),
                     indent=2, allow_nan=False))
