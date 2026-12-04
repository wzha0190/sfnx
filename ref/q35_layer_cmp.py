"""Find the first divergent 35B trunk layer after a failed full-logit gate."""

import argparse
import json
import re

import numpy as np

from refio import records


def grouped(path):
    all_rows = {}
    for name, values in records(path):
        if name != "tokens":
            all_rows.setdefault(name, []).append(values.reshape(-1, values.shape[-1]))
    return {k: np.concatenate(v) for k, v in all_rows.items()}


def score(reference, candidate):
    if reference.shape != candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError(f"expected equal finite tensors: {reference.shape}, {candidate.shape}")
    delta = candidate.astype(np.float64) - reference
    norm = np.linalg.norm(reference.astype(np.float64))
    return dict(rows=int(len(reference)), width=int(reference.shape[-1]), max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta) / norm) if norm else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    args = ap.parse_args()
    ref, cand = grouped(args.reference), grouped(args.candidate)
    comparisons = {}
    for key in ("linear_attn_out-0", "ffn_out-0", "result_norm"):
        other = "mixer_out-0" if key.startswith("linear_attn") else key
        if key in ref and other in cand:
            comparisons[key] = score(ref[key], cand[other])
    for key in sorted((k for k in ref if re.fullmatch(r"l_last-\d+", k)), key=lambda s: int(s.split("-")[-1])):
        idx = key.split("-")[-1]
        ff = cand[f"ffn_out-{idx}"]
        wide = cand[f"R_pending-{idx}"]
        inj = cand[f"inj_ffn-{idx}"]
        weight = 2 / (1 + np.exp(-inj.astype(np.float64) / 4))
        combined = (wide.reshape(-1, 4, 2048) + ff[:, None, :] * weight[:, :, None]).reshape(-1, 8192)
        comparisons[key] = score(ref[key].reshape(-1, 8192), combined)
    if len(comparisons) < 40:
        raise ValueError(f"incomplete layer evidence: {len(comparisons)} matched tensors")
    print(json.dumps(comparisons, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
