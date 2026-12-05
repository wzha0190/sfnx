"""CPU-generated fixtures for the CUDA exactness probe (tools/q35_exact_probe.cu). CPU only.

Writes FIXTURE.bin and FIXTURE.txt (one "name dtype count offset" line per array). Expected
values come from the pinned ggml CPU paths, not from the scalar replicas.
"""
import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_cpu_dot_replay import CpuDot
from q35_cpu_gdn_replay import CpuAttention, CpuGdn, CpuGraph, CpuHc, CpuPle
from q35_recurrent_trace_replay import ref_stages
from refio import load, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "capture", "ggml_cpu", "graph_lib", "gdn_lib", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--qsa-tap", type=Path, help="include the last logical QSA batch from the layer-3 CPU tap")
    a = p.parse_args()
    g = GGUFReader(a.model)
    t = {x.name: x for x in g.tensors}
    meta = g.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])
    dot, graph = CpuDot(a.ggml_cpu), CpuGraph(a.graph_lib, repack=True)
    rng = np.random.default_rng(7)
    arrays = {}

    def put(name, value):
        arrays[name] = np.ascontiguousarray(value)

    ref = ref_stages(a.capture, (512,))
    # Q4_K repacked: GEMV (1 row) and GEMM (4 rows), real recurrent output inputs
    w = t["blk.0.ssm_out.weight"]
    x = ref["gdn_out"][[0, 64, 257, 511]].astype("f4")
    put("q4k_w", np.asarray(w.data).view(np.uint8))
    put("q4k_x", x)
    put("q4k_q8k", dot.q8k_rows(x).reshape(len(x), -1))
    put("q4k_gemv", graph(w, x[:1]))
    put("q4k_gemm", graph(w, x))
    # Q6_K uses vec_dot at small widths and the tiled AVX2 path at widths >= 8.
    w6 = t["blk.0.attn_qkv_gate.weight"]
    assert w6.tensor_type.name == "Q6_K"
    x6 = ref["attn_in"][[3, 100]].astype("f4")
    put("q6k_w", np.asarray(w6.data).view(np.uint8))
    put("q6k_x", x6)
    put("q6k_out", dot(w6, x6))
    x6_tiled = ref["attn_in"][[3, 100, 128, 211, 277, 301, 409, 511]].astype("f4")
    put("q6k_tiled_x", x6_tiled)
    put("q6k_tiled_out", graph(w6, x6_tiled))
    # BF16 HC down/inject: one row (vec_dot_bf16) and four rows (tinyBLAS)
    wb = t["blk.0.hc_attn_down_inject.weight"]
    xb = (rng.standard_normal((4, 8192)) * 0.7).astype("f4")
    put("bf16_w", np.asarray(wb.data).view(np.uint8))
    put("bf16_x", xb)
    put("bf16_w1", graph(wb, xb[:1]))
    put("bf16_w4", graph(wb, xb))
    # F32 router
    wf = t["blk.0.ffn_gate_inp.weight"]
    xf = ref["ffn_in"][[5, 6, 7, 8]].astype("f4")
    put("f32_w", np.asarray(wf.data, dtype="f4"))
    put("f32_x", xf)
    put("f32_w1", graph(wf, xf[:1]))
    put("f32_w4", graph(wf, xf))
    # GDN recurrence, first 64 rows of the frozen capture
    rows = 64
    put("gdn_qkvz", ref["qkvz"][:rows].astype("f4"))
    put("gdn_ab", ref["ab"][:rows].astype("f4"))
    for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight"):
        put("gdn_" + k.split(".")[0], dequantize(t["blk.0." + k].data, t["blk.0." + k].tensor_type).astype("f4"))
    out, state = CpuGdn(a.gdn_lib)(ref["qkvz"][:rows], ref["ab"][:rows],
                                   {k: dequantize(t["blk.0." + k].data, t["blk.0." + k].tensor_type)
                                    for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")},
                                   eps, keep_state=True)
    put("gdn_out", out)
    put("gdn_state", state)
    put("gdn_eps", np.array([eps], "f4"))
    # Each dispatch path: online, two-way split-KV, and tiled prompt.
    attention = CpuAttention(a.graph_lib)
    meta = g.fields["qwen4exp.rope.freq_base"]
    base = np.float32(meta.parts[meta.data[0]][0])
    scale = np.float32(256 ** -0.5)
    q_norm = t["blk.3.attn_q_norm.weight"].data.astype("f4")
    k_norm = t["blk.3.attn_k_norm.weight"].data.astype("f4")
    put("attn_params", np.array([eps, base, scale], "f4"))
    put("attn_q_norm", q_norm)
    put("attn_k_norm", k_norm)
    for label, rows, kv in (("online", 36, 36), ("split", 1, 311), ("tiled", 83, 393)):
        prefix = f"attn_{label}_"
        q = rng.standard_normal((rows, 8192), dtype="f4")
        k = rng.standard_normal((kv, 512), dtype="f4")
        v = rng.standard_normal((kv, 512), dtype="f4")
        for name, data in (("q", q), ("k", k), ("v", v)):
            put(prefix + name, data)
        put(prefix + "out", attention(q, k, v, q_norm, k_norm, eps, base, scale))
    hc = CpuHc(a.graph_lib)
    streams = rng.standard_normal((4, 4, 2048), dtype="f4")
    branch = rng.standard_normal((4, 2048), dtype="f4")
    inject = rng.standard_normal((4, 4), dtype="f4")
    put("hc_streams", streams)
    put("hc_branch", branch)
    put("hc_inject", inject * 4)
    scattered = graph.scatter(streams, branch, inject)
    put("hc_scattered", scattered)
    for label, name, head, rows in (("vec", "blk.0.hc_attn", False, 1),
                                     ("tiny", "blk.0.hc_attn", False, 4),
                                     ("head", "output_hc", True, 1)):
        prefix = f"hc_{label}_"
        for key, suffix in (("norm", "_norm"), ("down", "_down" if head else "_down_inject"), ("up", "_up")):
            w = t[name + suffix + ".weight"].data
            put(prefix + key, w if key == "norm" else w.view("u1"))
        mix, raw = hc(scattered[:rows], t, name, eps, head)
        put(prefix + "mixed", mix)
        if raw is not None:
            put(prefix + "inj", raw * 4)
    ple_prefix = "blk.1.ple"
    embedding = rng.standard_normal((4, 2048), dtype="f4")
    history = rng.standard_normal((8192, 9), dtype="f4")
    put("ple_embedding", embedding)
    put("ple_history", history.T)
    for key in ("key", "value", "conv1d", "norm_key", "norm_query", "norm_conv"):
        w = t[f"{ple_prefix}_{key}.weight"]
        put("ple_" + key, dequantize(w.data, w.tensor_type) if key == "conv1d" else w.data)
    ple, tail = CpuPle(a.graph_lib)(scattered, embedding, t, ple_prefix, eps, history, keep_history=True)
    put("ple_out", ple)
    put("ple_tail", tail.T)
    if a.qsa_tap:
        sparse = load(a.qsa_tap)
        q = sparse["indexer_q-3"].reshape(-1, 512)
        kv = len(tokens(a.qsa_tap))
        put("qsa_q", q)
        put("qsa_key", sparse["indexer_k-3"].astype("f2").view("u1"))
        put("qsa_scores", sparse["indexer_score-3"])
        put("qsa_mask", (sparse["indexer_sel-3"].reshape(len(q), -1)[:, :kv] == 0).astype("u1"))
    offset = 0
    with (a.out.with_suffix(".bin")).open("xb") as blob, (a.out.with_suffix(".txt")).open("x") as manifest:
        for name, value in arrays.items():
            kind = {np.dtype("uint8"): "u8", np.dtype("float32"): "f32"}[value.dtype]
            blob.write(value.tobytes())
            manifest.write(f"{name} {kind} {value.size} {offset}\n")
            offset += value.nbytes


if __name__ == "__main__":
    main()
