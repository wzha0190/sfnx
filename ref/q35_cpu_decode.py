"""Teacher-forced host oracle for short prompts; never grants native acceptance."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from full_lgrcmp import peak_and_lse
from q35_accept import measure, read_frozen, readings
from q35_cpu_gdn_replay import CpuAttention, CpuFfn, CpuGdn, CpuGraph, CpuHc, CpuPle
from refio import records, tokens


class Decode:
    def __init__(self, model, library):
        self.reader = GGUFReader(model)
        self.t = {t.name: t for t in self.reader.tensors}
        self.hc, self.ffn = CpuHc(library), CpuFfn(library, repack=True)
        self.gdn, self.ple = CpuGdn(library), CpuPle(library)
        self.dot, self.attn = CpuGraph(library, repack=True), CpuAttention(library)
        self.eps = self.field("attention.layer_norm_rms_epsilon")
        self.rope = self.field("rope.freq_base")
        self.scale = self.field("attention.scale", default=0) or 256 ** -.5
        if self.field("rope.scaling.factor", default=1) != 1:
            raise ValueError("short CPU decode requires unscaled native text RoPE")
        self.prepared = {}
        self.clear()

    def clear(self):
        self.ids = []
        self.ple_history = None
        self.recurrent = {}
        self.attention = {}

    def field(self, name, default=None, array=False):
        f = self.reader.fields.get("qwen4exp." + name)
        if f is None:
            if default is None:
                raise ValueError(f"required GGUF field {name} missing")
            return default
        value = tuple(f.parts[i][0].item() for i in f.data)
        return value if array else value[0]

    def w(self, name):
        if name not in self.prepared:
            t = self.t[name]
            self.prepared[name] = dequantize(t.data, t.tensor_type)
        return self.prepared[name]

    def inputs(self, ids):
        w = self.t["token_embd.weight"]
        x = dequantize(w.data[ids], w.tensor_type)
        residual = np.repeat(x[:, None, :], 4, axis=1)
        ple = self.t["per_layer_token_embd.weight"]
        offsets = self.field("ple.head_offsets", array=True)
        capacities = self.field("ple.head_vocab_sizes", array=True)
        mul = self.field("ple.layer_multipliers", array=True)
        eos = self.field("ple.eos_token_id")
        if (len(offsets), len(capacities), len(mul)) != (16, 16, 3):
            raise ValueError("unexpected PLE geometry")
        indexed = []
        start = len(self.ids)
        all_ids = self.ids + list(ids)
        for i, t in enumerate(ids, start):
            prev = all_ids[i - 1] if i else eos
            prev2 = all_ids[i - 2] if i > 1 and prev != eos else eos
            vals = [(a * m) & ((1 << 64) - 1) for a, m in zip((t, prev, prev2), mul, strict=True)]
            h2, h3 = vals[0] ^ vals[1], vals[0] ^ vals[1] ^ vals[2]
            indexed.extend(offset + (h2 if j < 8 else h3) % cap for j, (offset, cap) in
                           enumerate(zip(offsets, capacities, strict=True)))
        emb = dequantize(ple.data[indexed], ple.tensor_type).reshape(len(ids), 2048)
        return residual, emb

    def step(self, ids, emit):
        n = len(ids)
        if not 0 < n <= 512 or len(self.ids) + n > 512:
            raise ValueError("teacher probe supports only short sequences below QSA budget")
        residual, emb = self.inputs(ids)
        self.ids.extend(ids)
        for layer in range(40):
            p = f"blk.{layer}."
            if layer == 1:
                residual, self.ple_history = self.ple(residual, emb, self.t, p + "ple", self.eps,
                                                      history=self.ple_history, keep_history=True)
            x, inj = self.hc(residual, self.t, p + "hc_attn", self.eps)
            if layer % 4 != 3:
                q = self.dot(self.t[p + "attn_qkv_gate.weight"], x)
                ab = self.dot(self.t[p + "ssm_beta_alpha.weight"], x)
                props = {k: self.w(p + k) for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
                prior, history = self.recurrent.get(layer, (None, np.zeros((3, 8192), "f4")))
                y, final = self.gdn(q, ab, props, self.eps, prior=prior, history=history, keep_state=True)
                history = np.concatenate((history, q[:, :8192]))[-3:].copy()
                self.recurrent[layer] = final, history
                y = self.dot(self.t[p + "ssm_out.weight"], y)
            else:
                qg, k, v = (self.dot(self.t[p + f"attn_{a}.weight"], x) for a in ("q", "k", "v"))
                if layer in self.attention:
                    k0, v0 = self.attention[layer]
                    k = np.concatenate((k0, k))
                    v = np.concatenate((v0, v))
                self.attention[layer] = k, v
                y = self.attn(qg, k, v, self.w(p + "attn_q_norm.weight"), self.w(p + "attn_k_norm.weight"),
                              self.eps, self.rope, self.scale)
                y = self.dot(self.t[p + "attn_output.weight"], y)
            if layer == 39:
                if not emit:
                    # This attention is the last KV writer; discarded rows
                    # have no future state in the FFN or output head.
                    return None
                residual, y, inj = (z[-1:] for z in (residual, y, inj))
            residual = self.dot.scatter(residual, y, inj)
            x, inj = self.hc(residual, self.t, p + "hc_ffn", self.eps)
            pref = p + "ffn_"
            mats = {name.removeprefix(pref).removesuffix(".weight"): t for name, t in self.t.items()
                    if name.startswith(pref)}
            f, shared = self.ffn(x, mats)
            residual = self.dot.scatter(residual, f + shared, inj)
        x, _ = self.hc(residual, self.t, "output_hc", self.eps, head=True)
        return self.dot(self.t["output.weight"], x)[0]


def compare(engine, gate, fixture, width, limit, tap=None, matched_tag=None):
    ids = tokens(fixture)
    path = gate / f"{fixture.stem}.cpu.lgr"
    reference = readings(path)
    match = readings(gate / f"{fixture.stem}.{matched_tag}.lgr") if matched_tag else None
    packed = struct.pack(f"<{len(ids)}i", *ids)
    if next(reference) != packed or (match is not None and next(match) != packed):
        raise ValueError("token fixture differs from the frozen reference")
    if tap:
        if tokens(tap) != ids:
            raise ValueError("tap token mismatch")
        gathered = engine.inputs(ids)
        want = {"hc_init": [], "ple_embd": []}
        for n, v in records(tap):
            if n in want:
                want[n].append(v.ravel())
        for n, a in zip(("hc_init", "ple_embd"), gathered, strict=True):
            if not want[n] or not np.array_equal(np.concatenate(want[n]), a.ravel()):
                raise ValueError(f"{n} gather does not reproduce the captured values")
    envelope = read_frozen(gate)[fixture.stem]
    logits = None
    for i in range(0, len(ids), width):
        j = min(i + width, len(ids))
        logits = engine.step(ids[i:j], j == len(ids))
    rows = []
    for i, row in enumerate(reference):
        if i >= limit:
            break
        data = logits.tolist()
        top, lse = peak_and_lse(data)
        actual = (row[0], top, lse, data)
        error = measure(row, actual)
        bounds = envelope[i]["limit"]
        rows.append({"max_abs": error[0], "bkl": error[1], "greedy": top, "allowed": envelope[i]["top"],
                     "violates_pair": any(a > b for a, b in zip(error, bounds, strict=True)),
                     "violates_greedy": top not in envelope[i]["top"]})
        if match is not None:
            ma, kl = measure(next(match), actual)
            rows[-1]["matched_control"] = {"max_abs": ma, "bkl": kl}
        print(f"prompt width {width} teacher row {i}: max abs {error[0]:.9g} KL {error[1]:.9g}", flush=True)
        if i + 1 < limit:
            logits = engine.step([row[0]], True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "gate", "fixture", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--width", required=True, type=int, choices=(1, 512))
    p.add_argument("--limit", type=int, choices=range(1, 17), default=16)
    p.add_argument("--tap", type=Path)
    p.add_argument("--matched-control", choices=("cpu-incremental",))
    a = p.parse_args()
    e = Decode(a.model, a.library)
    r = compare(e, a.gate, a.fixture, a.width, a.limit, a.tap, a.matched_control)
    with a.out.open("x") as f:
        json.dump({"width": a.width, "prompt": a.fixture.stem, "rows": r}, f, indent=2, allow_nan=False)
