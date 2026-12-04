"""Policy v2: bound 35B candidates by llama.cpp's own spread across supported execution modes.

v1 (q35_accept.py) froze bounds from CPU-512 vs Volta-512 prefill only. On 2026-12-04 it
also rejected llama.cpp's own Volta single-row decoder, so v1 is not attainable by any
single-row decoder. v2 keeps v1's form (per row, full vocabulary, max |delta| and the larger
directional KL, no epsilon) but takes each row's limits and allowed greedy IDs from every pair
of reference-only modes. It is frozen from reference artifacts alone, before any candidate
output exists in the evidence directory, and v1 results stay on record.
"""
import argparse
import itertools
import json
from pathlib import Path

from q35_accept import CASES, STEPS, VOCAB, aligned, digest, files, measure

POLICY = "q35-v2-reference-mode-envelope"
REFERENCE = "q35-reference-envelope-v2.json"
# Reference modes, all llama.cpp at 74e7f446 with the CPU greedy teacher forced:
# cpu = CPU ubatch 512 (the teacher), cuda = Volta layer split ubatch 512,
# *-incremental = ubatch 1 (prompt through the single-row path), cuda-ub256 = Volta ubatch 256.
REF_MODES = {
    "publisher-code": ("cpu", "cuda", "cpu-incremental", "cuda-incremental"),
    "control-text": ("cpu", "cuda", "cpu-incremental", "cuda-incremental"),
    "qsa-table": ("cpu", "cuda", "cuda-ub256"),
}


def file_ids(directory):
    return {p.name: digest(p) for name, modes in REF_MODES.items() for p in files(directory, name, modes)}


def calibration(directory):
    result = {"policy": POLICY, "vocab": VOCAB, "steps": STEPS, "modes": REF_MODES,
              "sha256": file_ids(directory), "prompts": {}}
    for name, modes in REF_MODES.items():
        entries = []
        for rows in aligned(files(directory, name, modes)):
            cpu = rows[0]
            if cpu[0] != cpu[1]:
                raise ValueError(f"{name}: CPU continuation is not the pinned greedy teacher")
            limit = [0., 0.]
            for a, b in itertools.combinations(rows, 2):
                limit = [max(x, y) for x, y in zip(limit, measure(a, b))]
            entries.append({"top": sorted({r[1] for r in rows}), "limit": limit})
        result["prompts"][name] = entries
    return result


def calibrate(directory):
    if any(p.exists() for name, tags in CASES.items() for p in files(directory, name, tags)):
        raise ValueError("v2 calibration must be frozen before any candidate output exists")
    result = calibration(directory)
    with (directory / REFERENCE).open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"froze {sum(len(v) for v in result['prompts'].values())} v2 reference rows: {REFERENCE}")


def read_frozen(directory, recheck=False):
    with (directory / REFERENCE).open() as source:
        ref = json.load(source)
    if ((ref["policy"], ref["vocab"], ref["steps"]) != (POLICY, VOCAB, STEPS) or
            ref["modes"] != {k: list(v) for k, v in REF_MODES.items()} or ref["sha256"] != file_ids(directory)):
        raise ValueError("v2 reference envelope identity changed")
    if recheck and ref != json.loads(json.dumps(calibration(directory))):
        raise ValueError("frozen v2 tolerance does not match the reference-only calculation")
    return ref["prompts"]


def accept(directory):
    ref = read_frozen(directory)
    failures = []
    for name, tags in CASES.items():
        best = {}
        for step, (cpu, *candidates) in enumerate(aligned(files(directory, name, ("cpu", *tags)))):
            tops, bounds = ref[name][step]["top"], ref[name][step]["limit"]
            # Where the reference modes agree, membership forces every candidate mode to agree too.
            for tag, candidate in zip(tags, candidates, strict=True):
                if candidate[1] not in tops:
                    failures.append(f"{name} row {step} {tag}: unexpected greedy ID {candidate[1]}, expected {tops}")
            for (atag, a), (btag, b) in itertools.combinations(zip(("cpu", *tags), (cpu, *candidates)), 2):
                values = measure(a, b)
                label = f"{atag} vs {btag}"
                best[label] = [max(x, y) for x, y in zip(best.get(label, (0., 0.)), values)]
                if any(x > y for x, y in zip(values, bounds)):
                    failures.append(f"{name} row {step} {label}: {values} exceeds {bounds}")
        for label, (error, kl) in best.items():
            print(f"{name} {label}: max |delta| {error:.9g}; max bidirectional KL {kl:.9g}")
    if failures:
        raise ValueError(f"{len(failures)} v2 numerical gate failures:\n" + "\n".join(failures[:24]))
    print("v2 full-vocabulary numerical gate passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "check-reference", "accept"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.phase == "check-reference":
            read_frozen(args.directory, recheck=True)
        else:
            {"calibrate": calibrate, "accept": accept}[args.phase](args.directory)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"35B v2 comparison failed: {exc}\n")
