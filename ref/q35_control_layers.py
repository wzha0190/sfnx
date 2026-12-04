"""Localize 35B control-text drift without changing the full-logit gate."""

import argparse
import json
from pathlib import Path

import numpy as np

from q35_layer_cmp import score
from refio import records, tokens


N, HC = 2048, 4
ROWS = {
    "hc_init": HC * N, "model.input_embed": N, "ple_embd": N,
    "ple_gate-1": HC, "ple_gated_value-1": HC * N, "ple_conv_out-1": HC * N,
    "result_norm": N,
}
for layer in (0, 1, 2):
    ROWS.update({f"{name}-{layer}": width for name, width in (
        ("hc_mixed", N), ("linear_attn_qkvz", 12288), ("beta_alpha", 64),
        ("final_output", 4096), ("linear_attn_out", N), ("ffn_moe_out", N),
        ("ffn_shexp_gated", N), ("ffn_out", N),
    )})
ROWS.update({f"l_last-{i}": HC * N for i in (0, 1, 2, 3, 39)})
QSA = {"hc_mixed-3": N, "Qcur_full-3": 8192, "Qcur_normed-3": 4096, "Kcur_normed-3": 512,
       "kqv_out-3": 4096, "attn_gated-3": 4096, "attn_output-3": N, "ffn_out-3": N}


def read_ref(path, ids, width):
    if tokens(path) != ids:
        raise ValueError(f"{path}: wrong control prompt")
    widths = ROWS | QSA
    out = {k: [] for k in widths}
    for name, value in records(path):
        if name in out:
            out[name].append(value.reshape(-1, widths[name]))
    if not any(out[k] for k in QSA):
        out = {k: out[k] for k in ROWS}
    result = {}
    for name, values in out.items():
        # The two HC mixes in one layer share the upstream callback name.
        sides = ("attn", "ffn") if name.startswith("hc_mixed-") else ("",)
        if len(values) != len(sides) * ((len(ids) + width - 1) // width):
            raise ValueError(f"{path}: unexpected count for {name}: {len(values)}")
        for s, suffix in enumerate(sides):
            value = np.concatenate(values[s::len(sides)])
            if len(value) != len(ids):
                raise ValueError(f"{path}: wrong row count for {name}: {value.shape}")
            result[f"{name}.{suffix}" if suffix else name] = value
    return result


def read_native(path, ids):
    from q35_layer_cmp import grouped

    raw = grouped(path)
    out = {"hc_init": raw["R0"], "result_norm": raw["result_norm"]}
    for layer in (0, 1, 2):
        out[f"hc_mixed-{layer}.attn"] = raw[f"hc_mixed-{layer}"]
        out[f"hc_mixed-{layer}.ffn"] = raw[f"ffn_mixed-{layer}"]
        out[f"linear_attn_out-{layer}"] = raw[f"mixer_out-{layer}"]
        out[f"ffn_out-{layer}"] = raw[f"ffn_out-{layer}"]
    out["hc_mixed-3.attn"], out["hc_mixed-3.ffn"] = raw["hc_mixed-3"], raw["ffn_mixed-3"]
    out["attn_output-3"], out["ffn_out-3"] = raw["mixer_out-3"], raw["ffn_out-3"]
    if "qsa_gated_card0-3" in raw:
        out["attn_gated-3"] = np.concatenate([raw[f"qsa_gated_card{i}-3"] for i in range(3)], axis=1)
    for layer in (0, 1, 2, 3, 39):
        wide = raw[f"R_pending-{layer}"].astype(np.float64).reshape(-1, HC, N)
        ffn = raw[f"ffn_out-{layer}"].astype(np.float64)
        inject = raw[f"inj_ffn-{layer}"].astype(np.float64)
        weight = 2 / (1 + np.exp(np.clip(-inject / HC, -700, 700)))
        out[f"l_last-{layer}"] = (wide + ffn[:, None, :] * weight[:, :, None]).reshape(-1, HC * N)
    if any(len(a) != len(ids) for a in out.values()):
        raise ValueError(f"{path}: native dump row count does not match the control prompt")
    return out


def compare(a, b):
    result = {}
    for name in a:
        if name not in b:
            continue
        u, v = a[name], b[name]
        metrics = score(u, v)
        u, v = u.astype(np.float64), v.astype(np.float64)
        norms = np.linalg.norm(u, axis=1)
        delta = np.linalg.norm(v - u, axis=1)
        row_dist = np.divide(delta, norms, out=np.zeros_like(delta), where=norms > 0)
        worst = int(np.argmax(row_dist))
        result[name] = {**metrics, "first": score(u[:1], v[:1]), "last": score(u[-1:], v[-1:]),
                        "worst_row": worst, "worst_row_relative_l2": float(row_dist[worst]),
                        "max_abs_row": int(np.unravel_index(np.argmax(np.abs(v - u)), u.shape)[0])}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("cpu", type=Path)
    p.add_argument("--cuda", type=Path)
    p.add_argument("--native", type=Path, help="single-row native check dump, using the same prompt")
    args = p.parse_args()
    ids = tokens(args.prompt)
    controls = {f"cpu-{w}": read_ref(args.cpu / f"control-cpu-{w}.bin", ids, w) for w in (512, 1)}
    if args.cuda:
        controls.update({f"cuda-{w}": read_ref(args.cuda / f"control-cuda-{w}.bin", ids, w) for w in (512, 1)})
    stats = {"cpu-512_vs_cpu-1": compare(controls["cpu-512"], controls["cpu-1"])}
    if args.cuda:
        for a, b in (("cpu-512", "cuda-512"), ("cpu-1", "cuda-1"), ("cuda-512", "cuda-1")):
            stats[f"{a}_vs_{b}"] = compare(controls[a], controls[b])
    if args.native:
        native = read_native(args.native, ids)
        for name, ref in controls.items():
            stats[f"{name}_vs_native-1"] = compare(ref, native)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
