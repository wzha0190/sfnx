"""Explain failures from the frozen v1 gate without changing its verdict."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from q35_accept import CASES, REFERENCE, aligned, files, measure, read_frozen

V1_SHA256 = "a281aae93ae92f261655c1e19c8908e26c14098b7a5aad8a285b0e48d5433216"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def explain(path, baseline):
    if digest(path / REFERENCE) != V1_SHA256 or digest(baseline / REFERENCE) != V1_SHA256:
        raise ValueError("not the pinned original v1 envelope")
    rows = read_frozen(path)
    base = read_frozen(baseline)
    if rows != base:
        raise ValueError("unmatched reference sets")
    out = {}
    for prompt, tags in CASES.items():
        row_fails, pairs = [], {}
        for i, (cpu, *cand) in enumerate(aligned(files(path, prompt, ("cpu", *tags)))):
            row = rows[prompt][i]
            counts = {"row": i, "invalid_greedy": [t for t, c in zip(tags, cand, strict=True) if c[1] not in row["top"]],
                      "mode_greedy_mismatch": len({x[1] for x in cand}) != 1, "pair_failures": []}
            for (a, av), (b, bv) in itertools.combinations(zip(("cpu", *tags), (cpu, *cand)), 2):
                label = f"{a}/{b}"
                maxima = pairs.setdefault(label, [0., 0.])
                val = measure(av, bv)
                for n, x in enumerate(val):
                    maxima[n] = max(maxima[n], x)
                if any(x > bound for x, bound in zip(val, row["limit"], strict=True)):
                    counts["pair_failures"].append(label)
            if counts["invalid_greedy"] or counts["mode_greedy_mismatch"] or counts["pair_failures"]:
                row_fails.append(counts)
        out[prompt] = {
            "total": sum(len(r["invalid_greedy"]) + r["mode_greedy_mismatch"] + len(r["pair_failures"]) for r in row_fails),
            "max_delta_and_kl": pairs,
            "same_artifact_as_baseline": {tag: digest(f) == digest(baseline / f.name)
                                         for tag, f in zip(tags, files(path, prompt, tags), strict=True)},
            "failures": row_fails,
        }
    return {"envelope_sha256": V1_SHA256, "total": sum(v["total"] for v in out.values()), "prompts": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(explain(args.candidate, args.baseline), indent=2, allow_nan=False))
