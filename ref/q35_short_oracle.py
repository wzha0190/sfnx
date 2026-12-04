"""CPU-only diagnostic replay with canonical Q8_K activations, not an acceptance gate."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader, dequantize

from full_lgrcmp import peak_and_lse
from q35_accept import measure, read_frozen
from q35_control_layers import read_ref
from q35_gdn_precision import cast, cpu_rms_norm, gdn_first_layer, norm, sigmoid
from q35_head_replay import first_logits
from q35_layer_cmp import score
from q35_margin_trace import cutoff, hc, ple, scatter
from q35_mmq_replay import project
from q35_qsa_replay import rotary
from q35_volta_ffn import ffn
from refio import tokens


def replay(model, reference, fixture, gate_dir, bf16_mode, cpu_library, gdn_library=None,
           hc_graph=False, ffn_graph=False, project_graph=False, repack=False, ple_graph=False, attn_graph=False):
    ids = tokens(fixture)
    if not 0 < len(ids) <= 512:
        raise ValueError("this oracle covers only dense attention below the sparse budget")
    r = read_ref(reference, ids, 512)
    g = GGUFReader(model)
    t = {w.name: w for w in g.tensors}

    def weight(name):
        return dequantize(t[name].data, t[name].tensor_type)

    def field(name, default=None):
        f = g.fields.get(f"qwen4exp.{name}")
        return np.float32(f.parts[f.data[0]][0]) if f else default

    dot = None
    hc_graph_op = None
    ffn_graph_op = None
    project_graph_op = None
    ple_graph_op = None
    attn_graph_op = None
    add = scatter
    rms = lambda x, e: norm(x, e, rms=True)
    gdn = lambda q, b, w, e: gdn_first_layer(q, b, w, e, rms)
    if cpu_library:
        from q35_cpu_dot_replay import CpuDot

        dot = CpuDot(cpu_library)
        rms = cpu_rms_norm
    if gdn_library:
        from q35_cpu_gdn_replay import CpuAttention, CpuFfn, CpuGdn, CpuGraph, CpuHc, CpuPle

        gdn = CpuGdn(gdn_library)
        if hc_graph:
            hc_graph_op = CpuHc(gdn_library)
        if ffn_graph:
            ffn_graph_op = CpuFfn(gdn_library, repack)
        if project_graph:
            project_graph_op = CpuGraph(gdn_library, repack)
            add = project_graph_op.scatter
        if ple_graph:
            ple_graph_op = CpuPle(gdn_library)
        if attn_graph:
            attn_graph_op = CpuAttention(gdn_library)

    def proj(tensor, x, fmt):
        if project_graph_op:
            return project_graph_op(tensor, x)
        if dot and tensor.tensor_type.name in dot.ops:
            return dot(tensor, x)
        return project(tensor, x, fmt)

    def bf_proj(name, x):
        if project_graph_op:
            return project_graph_op(t[name], x)
        return dot(t[name], x) if dot else cast(x, bf16_mode) @ weight(name).T

    def mix(z, tag):
        if hc_graph_op:
            return hc_graph_op(z, t, tag, eps)
        return hc(z, weight, tag, eps, bf16_mode, rms, bf_proj)

    def experts(z, weights, ids):
        return ffn_graph_op(z, weights) if ffn_graph_op else ffn(z, weights, mode, ids, projection=proj)

    mode = "q8_K"
    eps = field("attention.layer_norm_rms_epsilon")
    rope = field("rope.freq_base")
    if field("rope.scaling.factor", 1) != 1:
        raise ValueError("oracle assumes unscaled text positions")
    scale = field("attention.scale", 0) or np.float32(256 ** -.5)
    mask = np.arange(len(ids))[None, :] <= np.arange(len(ids))[:, None]
    residual = r["hc_init"]  # aligned, already checked against publisher token rows
    result = {"bf16_mode": bf16_mode, "pinned_cpu_dot": dot is not None,
              "pinned_cpu_gdn": gdn_library is not None, "pinned_cpu_hc": hc_graph_op is not None,
              "pinned_cpu_ffn": ffn_graph_op is not None, "pinned_cpu_project": project_graph_op is not None,
              "pinned_cpu_ple": ple_graph_op is not None, "pinned_cpu_attn": attn_graph_op is not None,
              "repack": repack, "layers": {}, "matched_inputs": {}}
    for layer in range(40):
        p = f"blk.{layer}."
        if layer == 1:
            if ple_graph_op:
                residual = ple_graph_op(residual, r["ple_embd"], t, p + "ple", eps)
            else:
                residual, _, _ = ple(residual, r["ple_embd"], weight, p + "ple", eps, mode,
                                      lambda name, x, fmt: proj(t[name], x, fmt), conv_mode=bf16_mode, rms=rms)
            expected = r["l_last-0"] + (r["ple_gated_value-1"] + r["ple_conv_out-1"])
            result["ple_output"] = score(expected, residual.reshape(-1, 8192))
        x, i = mix(residual, p + "hc_attn")
        if layer % 4 != 3:
            qkvz = proj(t[p + "attn_qkv_gate.weight"], x, mode)
            ab = bf_proj(p + "ssm_beta_alpha.weight", x)
            w = {name: weight(p + name) for name in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
            y = gdn(qkvz, ab, w, eps)
            y = proj(t[p + "ssm_out.weight"], y, mode)
            if layer < 3:
                q, b = (r[f"{name}-{layer}"] for name in ("linear_attn_qkvz", "beta_alpha"))
                result["matched_inputs"][layer] = {
                    "qkvz": score(q, proj(t[p + "attn_qkv_gate.weight"], r[f"hc_mixed-{layer}.attn"], mode)),
                    "gdn": score(r[f"final_output-{layer}"], gdn(q, b, w, eps)),
                    "projection": score(r[f"linear_attn_out-{layer}"], proj(t[p + "ssm_out.weight"], r[f"final_output-{layer}"], mode)),
                    "beta_alpha": score(b, bf_proj(p + "ssm_beta_alpha.weight", r[f"hc_mixed-{layer}.attn"])),
                    "replayed_mixer": score(r[f"linear_attn_out-{layer}"], y),
                }
        else:
            qg, k, v = [proj(t[p + f"attn_{kind}.weight"], x, mode) for kind in ("q", "k", "v")]
            qn, kn = (weight(p + f"attn_{kind}_norm.weight") for kind in ("q", "k"))
            if attn_graph_op:
                y = attn_graph_op(qg, k, v, qn, kn, eps, rope, scale)
            else:
                qg = qg.reshape(len(x), 16, 2, 256)
                q = rotary(rms(qg[:, :, 0], eps) * qn, rope, 64)
                k = rotary(rms(k.reshape(len(x), 2, 256), eps) * kn, rope, 64)
                k, v = (np.repeat(cast(a, "f16"), 8, axis=1) for a in (k, v.reshape(len(x), 2, 256)))
                logits = np.einsum("thd,shd->ths", q, k) * scale
                logits = np.where(mask[:, None, :], logits, -np.inf)
                prob = np.exp(logits - logits.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                y = np.einsum("ths,shd->thd", prob, v) * sigmoid(qg[:, :, 1])
            y = proj(t[p + "attn_output.weight"], y.reshape(len(y), -1), mode)
            if (key := f"attn_output-{layer}") in r:
                result["first_attention_output"] = score(r[key], y)
        residual = add(residual, y, i)
        if layer == 39 and project_graph_op:
            # The tapped all-output reference keeps every row; the frozen
            # v1 graph crops the last layer's FFN once attention is finished.
            residual = residual[-1:]
        x, i = mix(residual, p + "hc_ffn")
        ff = p + "ffn_"
        rw = weight(ff + "gate_inp.weight").astype("f8").T
        route = x.astype("f8") @ rw
        picked = np.argsort(-route, kind="stable", axis=1)[:, :8]
        w = {k.removeprefix(ff).removesuffix(".weight"): v for k, v in t.items() if k.startswith(ff)}
        f, s = experts(x, w, picked)
        if layer < 3:
            matched = r[f"hc_mixed-{layer}.ffn"]
            ref_logits = matched.astype("f8") @ rw
            ref_picks = np.argsort(-ref_logits, kind="stable", axis=1)[:, :8]
            rr, ss = experts(matched, w, ref_picks)
            result["matched_inputs"][layer].update({
                "routed_ffn": score(r[f"ffn_moe_out-{layer}"], rr),
                "shared_ffn": score(r[f"ffn_shexp_gated-{layer}"], ss),
            })
        residual = add(residual, f + s, i)
        stats = {}
        if (key := f"l_last-{layer}") in r:
            stats["residual"] = score(r[key][-len(residual):], residual.reshape(-1, 8192))
        if (key := f"hc_mixed-{layer}.ffn") in r:
            stats["router"] = cutoff(r[key].astype("f8") @ rw, route)
        if stats:
            result["layers"][layer] = stats
    # v1 emits only the final row; compare the same HC head matmul shape.
    last = residual[-1:].reshape(1, 4, 2048)
    if hc_graph_op:
        mixed, _ = hc_graph_op(last, t, "output_hc", eps, head=True)
    else:
        x = (rms(last, eps) * weight("output_hc_norm.weight").reshape(1, 4, 2048)).reshape(1, 8192)
        down = bf_proj("output_hc_down.weight", x) * np.float32(.25)
        up = bf_proj("output_hc_up.weight", down * sigmoid(down))
        mixed = (x * sigmoid(up)).reshape(1, 4, 2048).mean(axis=1)
    result["head_input"] = score(r["result_norm"][-1:], mixed)
    head = t["output.weight"]
    actual = proj(head, mixed, mode) if project_graph_op else np.concatenate([
        proj(SimpleNamespace(data=head.data[i:i + 2048], tensor_type=head.tensor_type), mixed, mode)
        for i in range(0, len(head.data), 2048)
    ], axis=1)
    expected = first_logits(gate_dir / f"{fixture.stem}.cpu.lgr", ids)
    bound = read_frozen(gate_dir)[fixture.stem][0]

    def record(scores):
        scores = scores.ravel().tolist()
        top, lse = peak_and_lse(scores)
        return 0, top, lse, scores

    delta = measure(record(expected), record(actual))
    result["first_logits"] = {**score(expected, actual), "cpu_greedy": int(expected.argmax()), "oracle_greedy": int(actual.argmax()),
                              "max_abs_and_bkl": delta, "v1_row0_bounds": bound}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "fixture", "gate_dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--bf16-mode", choices=("f32", "bf16"), required=True)
    p.add_argument("--cpu-library", type=Path, help="pinned CPU-only libggml-cpu")
    p.add_argument("--gdn-library", type=Path, help="CPU-only helper built from q35_cpu_gdn.cpp")
    p.add_argument("--hc-graph", action="store_true", help="use the pinned HC graphs from that helper")
    p.add_argument("--ffn-graph", action="store_true", help="use the pinned FFN graph from that helper")
    p.add_argument("--project-graph", action="store_true", help="use pinned CPU projection/scatter graphs")
    p.add_argument("--repack", action="store_true", help="use the pinned CPU extra buffer for Q4_K")
    p.add_argument("--ple-graph", action="store_true", help="replay the pinned PLE graph with Q4_K repacking")
    p.add_argument("--attn-graph", action="store_true", help="replay under-budget CPU Flash Attention with F16 K/V")
    a = p.parse_args()
    if a.cpu_library and a.bf16_mode != "bf16":
        p.error("the pinned CPU dot uses BF16 operands")
    if a.gdn_library and not a.cpu_library:
        p.error("test the pinned recurrence with the pinned CPU dots")
    if (a.hc_graph or a.ffn_graph or a.project_graph) and not a.gdn_library:
        p.error("the pinned HC, FFN and projection graphs require the CPU helper")
    if a.repack and not (a.ffn_graph and a.project_graph):
        p.error("test Q4_K repacking across both the FFN and the ordinary projections")
    if a.ple_graph and not a.repack:
        p.error("test pinned PLE only alongside pinned Q4_K repacking")
    if a.attn_graph and not a.ple_graph:
        p.error("test CPU attention after matching the preceding PLE stage")
    print(json.dumps(replay(a.model, a.reference, a.fixture, a.gate_dir, a.bf16_mode, a.cpu_library,
                            a.gdn_library, a.hc_graph, a.ffn_graph, a.project_graph, a.repack, a.ple_graph,
                            a.attn_graph),
                     indent=2, allow_nan=False))
