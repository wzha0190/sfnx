"""Separate Q4_K accumulation order from Q8_K quantization on matched rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from q35_cpu_dot_replay import CpuDot
from q35_cpu_gdn_replay import CpuGraph
from q35_layer_cmp import score
from q35_recurrent_trace_replay import ref_stages, shard_rows


def terms(tensor, x, dot):
    weights = tensor.data.reshape(len(tensor.data), -1, 144)
    rows, blocks = len(x), x.shape[1] // 256
    q = dot.q8k_rows(x)
    d = q[:, :, :4].copy().view("<f4").reshape(rows, blocks)
    qa = q[:, :, 4:260].view(np.int8).reshape(rows, blocks, 8, 32).astype("i4")
    sums = q[:, :, 260:].copy().view("<i2").reshape(rows, blocks, 8, 2).sum(-1, dtype="i4")
    scales = weights[:, :, 4:16].astype("i4")
    mul = np.concatenate((scales[:, :, :4] & 63,
                          (scales[:, :, 8:] & 15) | ((scales[:, :, :4] >> 6) << 4)), axis=-1)
    offset = np.concatenate((scales[:, :, 4:8] & 63,
                             (scales[:, :, 8:] >> 4) | ((scales[:, :, 4:8] >> 6) << 4)), axis=-1)
    w = weights[:, :, 16:].reshape(len(weights), blocks, 4, 32)
    w = np.stack((w & 15, w >> 4), axis=-2).reshape(len(weights), blocks, 8, 32).astype("i4")
    prod = np.einsum("cbgi,rbgi->rcb", w * mul[..., None], qa)
    offs = np.einsum("cbg,rbg->rcb", offset, sums)
    half = weights[:, :, :4].copy().view("<f2").astype("f4")
    return prod, offs, d[:, None] * half[None, :, :, 0], d[:, None] * half[None, :, :, 1]


def sb_terms(tensor, x, dot):
    """Integer products per 64-value sub-block pair, the repacked GEMM's FMA granularity."""
    weights = tensor.data.reshape(len(tensor.data), -1, 144)
    rows, blocks = len(x), x.shape[1] // 256
    q = dot.q8k_rows(x)
    qa = q[:, :, 4:260].view(np.int8).reshape(rows, blocks, 8, 32).astype("i4")
    scales = weights[:, :, 4:16].astype("i4")
    mul = np.concatenate((scales[:, :, :4] & 63,
                          (scales[:, :, 8:] & 15) | ((scales[:, :, :4] >> 6) << 4)), axis=-1)
    w = weights[:, :, 16:].reshape(len(weights), blocks, 4, 32)
    w = np.stack((w & 15, w >> 4), axis=-2).reshape(len(weights), blocks, 8, 32).astype("i4")
    per_group = np.einsum("cbgi,rbgi->rcbg", w * mul[..., None], qa)
    offset = np.concatenate((scales[:, :, 4:8] & 63,
                             (scales[:, :, 8:] >> 4) | ((scales[:, :, 4:8] >> 6) << 4)), axis=-1)
    sums = q[:, :, 260:].copy().view("<i2").reshape(rows, blocks, 8, 2).sum(-1, dtype="i4")
    mins = np.einsum("cbg,rbg->rcbg", offset, sums)
    return (per_group.reshape(rows, len(weights), blocks, 4, 2).sum(-1),
            mins.reshape(rows, len(weights), blocks, 4, 2).sum(-1))


def reassociate_sb(terms, d, m, blocks):
    psb, osb = terms
    ps = np.zeros(psb.shape[:2], "f4")
    ms = np.zeros_like(ps)
    for i in blocks:
        for j in range(psb.shape[3]):
            ps = (psb[:, :, i, j].astype("f8") * d[:, :, i] + ps).astype("f4")
            ms = (osb[:, :, i, j].astype("f8") * m[:, :, i] + ms).astype("f4")
    return ps - ms


def reassociate(p, o, d, m, blocks):
    ps = np.zeros(p.shape[:2], "f4")
    ms = np.zeros_like(ps)
    for i in blocks:
        ps = (p[:, :, i].astype("f8") * d[:, :, i] + ps).astype("f4")
        ms = (o[:, :, i].astype("f8") * m[:, :, i] + ms).astype("f4")
    return ps - ms


def replay(model, trace, graph_lib, dot_lib):
    ref = ref_stages(trace, (512,))
    t = {w.name: w for w in GGUFReader(model).tensors}
    dot, graph = CpuDot(dot_lib), CpuGraph(graph_lib, repack=True)
    subset = [0, 4, 8, 16, 32, 64, 96, 128, 192, 224, 255, 256, 257, 258, 320, 511]
    cases = {"ssm_out": ("gdn_out", "gdn_sum"), "attn_qkv_gate": ("attn_in", "qkvz")}
    report = {}
    for name, (before, after) in cases.items():
        w = t[f"blk.0.{name}.weight"]
        if w.tensor_type.name != "Q4_K":
            continue
        x = ref[before][subset]
        expected = ref[after][subset]
        # A representative contiguous output stripe still invokes repack
        # dispatch and keeps the benchmark small on the production host.
        if len(w.data) > 2048:
            from types import SimpleNamespace

            w = SimpleNamespace(data=w.data[:2048], tensor_type=w.tensor_type, name=w.name)
            expected = expected[:, :2048]
        p, o, d, m = terms(w, x, dot)
        total = range(x.shape[1] // 256)
        full = reassociate(p, o, d, m, total)
        width = {}
        for n in (1, 4, 8, 16):
            replay = np.concatenate([graph(w, x[i:i+n]) for i in range(0, len(x), n)])
            width[n] = {"vs_frozen": score(expected, replay), "vs_ordered_fma": score(full, replay),
                        "exact_values_vs_ordered_fma": int(np.count_nonzero(full == replay))}
        grouped = reassociate_sb(sb_terms(w, x, dot), d, m, total)
        for n in width:
            replay = np.concatenate([graph(w, x[i:i+n]) for i in range(0, len(x), n)])
            width[n]["exact_values_vs_sb_fma"] = int(np.count_nonzero(grouped == replay))
        result = {"graph_widths": width, "ordered_fma": score(expected, full), "sb_fma": score(expected, grouped),
                  "ordinary_dot": score(expected, dot(w, x))}
        if name == "ssm_out":
            groups = [np.unique(shard_rows(c, (0, 12, 24, 32))[2] // 256) for c in range(3)]
            merged = sum(reassociate(p, o, d, m, b) for b in groups)
            result["local_then_ring"] = score(full, merged)
        report[name] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "trace", "graph_lib", "dot_lib"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.trace, a.graph_lib, a.dot_lib), indent=2, allow_nan=False))
