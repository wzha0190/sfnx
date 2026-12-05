"""Teacher-forced CPU-order oracle for frozen text prompts; does not grant native acceptance."""

import argparse
import ctypes as ct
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
    def __init__(self, model, library, exact_library=None, attention_only=False, independent_q6=False):
        self.reader = GGUFReader(model)
        self.t = {t.name: t for t in self.reader.tensors}
        exact = exact_library is not None and not attention_only
        ops = exact_library if exact else library
        self.hc = CpuHc(ops, exact=exact)
        self.ffn = CpuFfn(ops, repack=True, exact=exact, independent_q6=independent_q6)
        self.gdn, self.ple = CpuGdn(ops), CpuPle(ops)
        self.dot = CpuGraph(ops, repack=True)
        self.attn = ExactAttention(exact_library) if exact_library else CpuAttention(library)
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
        self.index_keys = {}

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
        if not 0 < n <= 512 or (not isinstance(self.attn, ExactAttention) and len(self.ids) + n > 512):
            raise ValueError("the ggml replay wrapper supports at most 512 tokens")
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
                args = (qg, k, v, self.w(p + "attn_q_norm.weight"), self.w(p + "attn_k_norm.weight"),
                        self.eps, self.rope, self.scale)
                if isinstance(self.attn, ExactAttention):
                    ip = p + "indexer."
                    keys = self.dot(self.t[ip + "k_proj.weight"], x)
                    if layer in self.index_keys:
                        keys = np.concatenate((self.index_keys[layer], keys))
                    self.index_keys[layer] = keys
                    mask = None
                    if len(k) >= 2052:  # First complete pool beyond the budget.
                        mask = self.attn.mask(self.dot(self.t[ip + "q_proj.weight"], x), keys,
                                              self.w(ip + "q_norm.weight"), self.w(ip + "k_norm.weight"),
                                              self.eps, self.rope)
                    y = self.attn(*args, mask=mask)
                else:
                    y = self.attn(*args)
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


class ExactAttention:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.run = self.lib.q35_attn_exact_masked
        self.run.argtypes = (ct.c_int,) * 4 + (ct.c_float,) * 3 + (ct.c_void_p,) * 7
        self.run.restype = ct.c_int
        self.select = self.lib.q35_qsa_exact_mask
        self.select.argtypes = (ct.c_int,) * 2 + (ct.c_float,) * 2 + (ct.c_void_p,) * 5
        self.select.restype = ct.c_int

    def mask(self, q, k, q_norm, k_norm, eps, base):
        result = np.empty((len(q), len(k)), "u1")
        rc = self.select(len(q), len(k), eps, base,
                         *(a.ctypes.data for a in (q, k, q_norm, k_norm, result)))
        if rc:
            raise RuntimeError(f"CPU-order QSA selection failed ({rc})")
        return result

    def __call__(self, q, k, v, q_norm, k_norm, eps, base, scale, mask):
        padded = (len(k) + 255) // 256 * 256
        result = np.empty((len(q), 4096), "f4")
        # Frozen CPU LGR capture used eight threads, also on the decode path.
        rc = self.run(len(q), len(k), padded, 8, eps, base, scale,
                      *(a.ctypes.data for a in (q, k, v, q_norm, k_norm, result)),
                      None if mask is None else mask.ctypes.data)
        if rc:
            raise RuntimeError(f"CPU-order attention failed ({rc})")
        return result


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
        frozen_bits = np.asarray(row[3], dtype="f4").view("u4")
        bit_differences = int(np.count_nonzero(logits.view("u4") != frozen_bits))
        rows.append({"max_abs": error[0], "bkl": error[1], "bit_differences": bit_differences,
                     "greedy": top, "allowed": envelope[i]["top"],
                     "violates_pair": any(a > b for a, b in zip(error, bounds, strict=True)),
                     "violates_greedy": top not in envelope[i]["top"]})
        if match is not None:
            ma, kl = measure(next(match), actual)
            rows[-1]["matched_control"] = {"max_abs": ma, "bkl": kl}
        print(f"prompt width {width} teacher row {i}: max abs {error[0]:.9g} KL {error[1]:.9g}; "
              f"{bit_differences} unequal float bit patterns", flush=True)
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
    p.add_argument("--exact-library", type=Path)
    p.add_argument("--attention-only", action="store_true",
                   help="use the replica only for attention and sparse selection")
    p.add_argument("--independent-q6", action="store_true",
                   help="diagnostic: select routed Q6_K order by prompt width alone")
    a = p.parse_args()
    if a.attention_only and not a.exact_library:
        p.error("--attention-only requires --exact-library")
    if a.independent_q6 and (not a.exact_library or a.attention_only):
        p.error("--independent-q6 requires all CPU-order replicas")
    e = Decode(a.model, a.library, a.exact_library, a.attention_only, a.independent_q6)
    r = compare(e, a.gate, a.fixture, a.width, a.limit, a.tap, a.matched_control)
    with a.out.open("x") as f:
        report = {"width": a.width, "prompt": a.fixture.stem, "rows": r}
        if a.independent_q6:
            report["routed_q6"] = "logical-width-only"
        json.dump(report, f, indent=2, allow_nan=False)
