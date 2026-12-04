"""Quantify the portions of original v1 that prefill-only changes cannot fix."""

import argparse
import json
from pathlib import Path

from q35_accept import aligned, files, measure, read_frozen


def failures(directory, reference, prompt, tag):
    limits = reference[prompt]
    result = {"abs": [], "kl": [], "either": [], "greedy": [], "rows": []}
    for i, (a, b) in enumerate(aligned(files(directory, prompt, ("cpu", tag)))):
        ab, kl = measure(a, b)
        bound = limits[i]
        bad_abs, bad_kl = ab > bound["limit"][0], kl > bound["limit"][1]
        bad_top = b[1] not in bound["top"]
        for key, bad in (("abs", bad_abs), ("kl", bad_kl), ("either", bad_abs or bad_kl), ("greedy", bad_top)):
            if bad:
                result[key].append(i)
        result["rows"].append({"abs": ab, "kl": kl, "bounds": bound["limit"], "next": b[1], "allowed": bound["top"]})
    result["failures"] = len(result["either"]) + len(result["greedy"])
    return result


def compare(directory):
    ref = read_frozen(directory)
    out = {}
    for name, tags in (
        ("publisher-code", ("single.1", "cpu-incremental", "cuda-incremental")),
        ("control-text", ("window.1", "cpu-incremental", "cuda-incremental")),
    ):
        out[name] = {tag: failures(directory, ref, name, tag) for tag in tags}
    out["prefill_only_lower_bound"] = sum(out[name][tag]["failures"] for name, tag in (
        ("publisher-code", "single.1"), ("control-text", "window.1"),
    ))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="directory with the original gate, reference modes, and default decode logits")
    a = p.parse_args()
    print(json.dumps(compare(a.directory), indent=2, allow_nan=False))
