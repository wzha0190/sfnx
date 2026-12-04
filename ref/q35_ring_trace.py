"""Summarize matching three-V100 decode ring kernel arrivals from a CUPTI trace."""

import argparse
import csv
import json
from pathlib import Path
import statistics


def median(values):
    return round(statistics.median(values), 3)


def summarize(path, pattern, windows):
    from re import compile
    match = compile(pattern).search
    events = [[], [], []]
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            device = int(r["device"])
            if not 0 <= device < 3 or not match(r["name"]):
                continue
            start, end = int(r["start_ns"]), int(r["end_ns"])
            if start <= 0 or end <= start:
                raise ValueError("CUPTI has an invalid timestamp")
            events[device].append((start, end, r["name"]))
    # One decode window runs attention/recurrent then expert allreduce per layer.
    # The dedicated bench input must produce the requested width only; never
    # infer windows when any card's trace is truncated or contains mixed stages.
    per_window = 80
    required = per_window * windows
    if any(len(v) != required for v in events) or windows < 2:
        raise ValueError(f"expected exactly {required} ring kernels on each GPU, got {[len(v) for v in events]}")
    for v in events:
        v.sort()
    result = {}
    for name, parity in (("attention_or_recurrent", 0), ("expert", 1)):
        count, leads, durations = [0]*3, [[], [], []], [[], [], []]
        for i in range(per_window + parity, required, 2):
            rr = [e[i] for e in events]
            start = [v[0] for v in rr]
            earliest, latest = min(start), max(start)
            for c in range(3):
                count[c] += start[c] == earliest
                leads[c].append((latest-start[c])/1000)
                durations[c].append((rr[c][1]-start[c])/1000)
        n = len(leads[0])
        result[name] = dict(matched_calls=n, first_pct=[round(k/n*100, 2) for k in count],
                            lead_to_last_us=[median(x) for x in leads],
                            kernel_duration_us=[median(x) for x in durations])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("kernel_regex", help="exact allreduce kernel names from this device trace")
    p.add_argument("windows", type=int, help="captured windows, including the first discarded window")
    args = p.parse_args()
    print(json.dumps(summarize(args.trace, args.kernel_regex, args.windows), indent=2))
