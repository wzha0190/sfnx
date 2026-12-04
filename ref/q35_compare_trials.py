"""Compare two 35B candidate trials without modifying the frozen acceptance gate."""

import argparse
import json
from pathlib import Path
from statistics import median

from q35_accept import CASES, aligned, files, measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("trial", type=Path)
    args = p.parse_args()
    all_stats = {}
    for name, tags in CASES.items():
        (cpu,) = files(args.prior, name, ("cpu",))
        for tag in tags:
            (a,) = files(args.prior, name, (tag,))
            (b,) = files(args.trial, name, (tag,))
            if not b.exists():
                continue
            results = [[], []]
            wins = [0, 0]
            greedy = [0, 0]
            changed = 0
            for control, prior, after in aligned([cpu, a, b]):
                ms = [measure(control, cand) for cand in (prior, after)]
                changed += prior[2:] != after[2:]
                for i, (cand, measures) in enumerate(zip((prior, after), ms, strict=True)):
                    greedy[i] += cand[1] == control[1]
                    results[i].append(measures)
                for metric in range(2):
                    wins[metric] += ms[1][metric] < ms[0][metric]
            all_stats[f"{name}.{tag}"] = dict(rows=len(results[0]), changed=changed, greedy=greedy,
                    rows_improved=tuple(wins),
                    max_abs=[max(row[0] for row in candidate) for candidate in results],
                    median_abs=[median(row[0] for row in candidate) for candidate in results],
                    max_bkl=[max(row[1] for row in candidate) for candidate in results],
                    median_bkl=[median(row[1] for row in candidate) for candidate in results])
    if not all_stats:
        raise ValueError("trials have no completed outputs in common")
    print(json.dumps(all_stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
