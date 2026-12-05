"""Score any extra llama.cpp execution mode against the frozen v1 rows, as a diagnostic only."""
import argparse
import json
from pathlib import Path

from q35_accept import CASES, aligned, files, measure, read_frozen


def score(directory, tag):
    ref = read_frozen(directory)
    out = {}
    for name in CASES:
        path = directory / f"{name}.{tag}.lgr"
        if not path.is_file():
            continue
        rows, fails, greedy, worst = [], 0, 0, [0.0, 0.0]
        for i, (cpu, other) in enumerate(aligned([*files(directory, name, ("cpu",)), path])):
            values = measure(cpu, other)
            limit = ref[name][i]["limit"]
            bad = any(v > b for v, b in zip(values, limit, strict=True))
            wrong = other[1] not in ref[name][i]["top"]
            fails += bad
            greedy += wrong
            worst = [max(a, b) for a, b in zip(worst, values)]
            rows.append(dict(row=i, max_abs=values[0], bkl=values[1], bounds=limit, outside=bad, greedy_outside=wrong))
        out[name] = dict(rows_outside=fails, greedy_outside=greedy, max_abs=worst[0], max_bkl=worst[1], rows=rows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("tag")
    a = p.parse_args()
    print(json.dumps(score(a.directory, a.tag), indent=2, allow_nan=False))
