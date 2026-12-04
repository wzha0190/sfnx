"""Break down frozen-gate violations without changing the acceptance policy."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from q35_accept import CASES, aligned, files, measure, read_frozen


def examine(directory, cases, limits):
    report = {}
    for name, variants in cases.items():
        tags = ("cpu", *variants)
        pairs = list(combinations(range(len(tags)), 2))
        out = {f"{tags[a]} vs {tags[b]}": {"abs": [], "kl": [], "either": []} for a, b in pairs}
        greedy = {k: [] for k in variants}
        internal = []
        for i, entries in enumerate(aligned(files(directory, name, tags))):
            ref = limits[name][i]
            for tag, row in zip(variants, entries[1:], strict=True):
                if row[1] not in ref["top"]:
                    greedy[tag].append(i)
            if len({row[1] for row in entries[1:]}) != 1:
                internal.append(i)
            for a, b in pairs:
                counts = out[f"{tags[a]} vs {tags[b]}"]
                values = measure(entries[a], entries[b])
                failures = [x > y for x, y in zip(values, ref["limit"], strict=True)]
                for key, bad in zip(("abs", "kl", "either"), (*failures, any(failures)), strict=True):
                    if bad:
                        counts[key].append(i)
        report[name] = dict(pairs=out, greedy=greedy, internal_greedy=internal,
                            failures=sum(len(x["either"]) for x in out.values()) +
                            sum(map(len, greedy.values())) + len(internal))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cpu-incremental", action="store_true", help="score only existing upstream CPU incremental controls")
    a = p.parse_args()
    limits = read_frozen(a.directory, recheck=True)
    cases = ({name: ("cpu-incremental",) for name in CASES if files(a.directory, name, ("cpu-incremental",))[0].exists()}
             if a.cpu_incremental else CASES)
    print(json.dumps(examine(a.directory, cases, limits), indent=2))


if __name__ == "__main__":
    main()
