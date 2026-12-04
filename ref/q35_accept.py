"""Freeze the CPU/Volta reference envelope before accepting any 35B candidate."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from full_lgrcmp import header, peak_and_lse, row

VOCAB, STEPS = 248320, 16
CASES = {
    "publisher-code": ("single.1", "prefill.1", "prefill.5"),
    "control-text": ("window.1",),
    "qsa-table": ("prefill.1", "prefill-split.1", "prefill.5"),
}
POLICY = "q35-v1-per-row-backend-envelope"
REFERENCE = "q35-reference-envelope.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readings(path):
    with path.open("rb") as stream:
        prompt, steps = header(stream, VOCAB)
        if steps != STEPS:
            raise ValueError(f"{path}: expected {STEPS} teacher-forced rows")
        yield prompt
        for _ in range(steps):
            token, _, scores = row(stream, VOCAB)
            if not 0 <= token < VOCAB:
                raise ValueError(f"{path}: invalid continuation token")
            top, lse = peak_and_lse(scores)
            yield token, top, lse, scores
        if stream.read(1):
            raise ValueError(f"{path}: trailing data")


def measure(a, b):
    tok, _, lse_a, av = a
    btok, _, lse_b, bv = b
    if tok != btok:
        raise ValueError("teacher-forced continuation tokens differ")
    err = max(abs(x - y) for x, y in zip(av, bv))
    if err == 0:
        return [0., 0.]

    def kl(xs, ys, xl, yl):
        offset = yl - xl
        return max(0., math.fsum(math.exp(x - xl) * (x - y + offset) for x, y in zip(xs, ys)))

    return [err, max(kl(av, bv, lse_a, lse_b), kl(bv, av, lse_b, lse_a))]


def files(directory, name, tags):
    return [directory / f"{name}.{tag}.lgr" for tag in tags]


def aligned(paths):
    streams = [readings(path) for path in paths]
    prompts = [next(s) for s in streams]
    if any(p != prompts[0] for p in prompts[1:]):
        raise ValueError(f"{paths[0].name}: prompts differ")
    return zip(*streams, strict=True)


def file_ids(directory):
    return {p.name: digest(p) for name in CASES for p in files(directory, name, ("cpu", "cuda"))}


def calibration(directory):
    result = {"policy": POLICY, "vocab": VOCAB, "steps": STEPS, "sha256": file_ids(directory), "prompts": {}}
    for name in CASES:
        entries = []
        for cpu, cuda in aligned(files(directory, name, ("cpu", "cuda"))):
            if cpu[0] != cpu[1]:
                raise ValueError(f"{name}: CPU continuation is not the pinned greedy teacher")
            limits = measure(cpu, cuda)
            entries.append({"top": sorted({cpu[1], cuda[1]}), "limit": limits})
        result["prompts"][name] = entries
    return result


def calibrate(directory):
    if any(p.exists() for name, tags in CASES.items() for p in files(directory, name, tags)):
        raise ValueError("calibration must be frozen before any candidate output exists")
    result = calibration(directory)
    with (directory / REFERENCE).open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"froze {len(CASES) * STEPS} CPU/Volta control rows: {(directory / REFERENCE).name}")


def read_frozen(directory, recheck=False):
    with (directory / REFERENCE).open() as source:
        ref = json.load(source)
    if ((ref["policy"], ref["vocab"], ref["steps"]) != (POLICY, VOCAB, STEPS) or
            ref["sha256"] != file_ids(directory) or set(ref["prompts"]) != set(CASES)):
        raise ValueError("reference envelope identity changed")
    for limits in ref["prompts"].values():
        if len(limits) != STEPS or any(
            not 1 <= len(x["top"]) <= 2 or len(x["limit"]) != 2 or
            any(not 0 <= t < VOCAB for t in x["top"]) or any(not math.isfinite(v) or v < 0 for v in x["limit"])
            for x in limits
        ):
            raise ValueError("invalid frozen reference rows")
    if recheck and ref != calibration(directory):
        raise ValueError("frozen tolerance does not match the reference-only calculation")
    return ref["prompts"]


def accept(directory):
    ref = read_frozen(directory)
    failures = []
    for name, tags in CASES.items():
        best = {}
        # Compare with CPU, and compare every within-engine pair. CUDA itself never participates as a candidate.
        for step, (cpu, *candidates) in enumerate(aligned(files(directory, name, ("cpu", *tags)))):
            tops, bounds = ref[name][step]["top"], ref[name][step]["limit"]
            for tag, candidate in zip(tags, candidates, strict=True):
                if candidate[1] not in tops:
                    failures.append(f"{name} row {step} {tag}: unexpected greedy ID {candidate[1]}, expected {tops}")
            if len({c[1] for c in candidates}) != 1:
                failures.append(f"{name} row {step}: candidate modes disagree on greedy ID")
            pairs = itertools.combinations(zip(("cpu", *tags), (cpu, *candidates)), 2)
            for (atag, a), (btag, b) in pairs:
                values = measure(a, b)
                label = f"{atag} vs {btag}"
                best[label] = [max(x, y) for x, y in zip(best.get(label, (0., 0.)), values)]
                if any(x > y for x, y in zip(values, bounds)):
                    failures.append(f"{name} row {step} {label}: {values} exceeds {bounds}")
        for label, (error, kl) in best.items():
            print(f"{name} {label}: max |delta| {error:.9g}; max bidirectional KL {kl:.9g}")
    if failures:
        raise ValueError(f"{len(failures)} numerical gate failures:\n" + "\n".join(failures[:24]))
    print("full-vocabulary numerical gate passed")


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
        parser.exit(1, f"35B comparison failed: {exc}\n")
