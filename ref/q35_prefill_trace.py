"""Find the first schedule-sensitive stages; independently verify QSA's picked cells."""

import argparse
import json
from pathlib import Path

import numpy as np

from refio import records

POSITIONS = (0, 255, 256, 257, 258, 2047, 2048, 2050, 2051, 2052, 3691)
STAGES = ("attn_in", "ffn_in", "router")
POOL, BUDGET, CARDS, EXPERTS, USED = 4, 512, 3, 256, 8
RECURRENT = ("gdn_qkvz", "gdn_ab", "gdn_out", "gdn_local")


def load(path):
    result = {}
    for name, row in records(path):
        if row.shape[0] != 1 or not np.isfinite(row).all():
            raise ValueError(f"{path}: invalid row in {name}")
        stage, _, suffix = name.partition("@")
        pos, layer = map(int, suffix.split("-"))
        key = pos, layer, stage
        if key in result:
            raise ValueError(f"{path}: duplicate row {key}")
        result[key] = row[0]
    return result


def ranked(values):
    return np.argsort(-values, kind="stable")


def expert_cutoff(logits):
    order = ranked(logits[:EXPERTS])
    return set(map(int, order[:USED])), float(logits[order[USED - 1]] - logits[order[USED]])


def qsa_check(trace, pos):
    n, tail = divmod(pos + 1, POOL)
    scores = trace[pos, 3, "qsa_scores"]
    if len(scores) != n or np.any(scores < 0):
        raise ValueError(f"row {pos}: bad QSA scores")
    order = ranked(scores)
    chosen = sorted(map(int, order[:BUDGET]))
    expected = [b * POOL + member for b in chosen for member in range(POOL)]
    expected += list(range(n * POOL, n * POOL + tail))
    for card in range(CARDS):
        report = trace[pos, 3, f"qsa_cells{card}"]
        want = [p for p in expected if p // POOL % CARDS == card]
        count, *cells = report.tolist()
        actual = [(int(p) // POOL * CARDS + card) * POOL + int(p) % POOL for p in cells]
        if count != len(cells) or any(p < 0 or int(p) != p for p in cells) or actual != want:
            raise ValueError(f"row {pos}: card {card} selection does not match score oracle")
    margin = float(scores[order[BUDGET - 1]] - scores[order[BUDGET]])
    return set(chosen), margin


def ring_check(trace, pos, split):
    stop = 3692
    if split and pos < 257:
        start, count = 0, 257
    else:
        origin = 257 if split else 0
        start = origin + (pos - origin) // 512 * 512
        count = min(stop - start, 512)
    r = pos - start
    part = next(i for i in range(CARDS) if r < (i + 1) * count // CARDS)
    x = [trace[pos, 0, f"gdn_local{i}"] for i in range(CARDS)]
    merged = (x[part] + x[(part + 1) % CARDS]) + x[(part + 2) % CARDS]
    if not np.array_equal(merged, trace[pos, 0, "gdn_sum"]):
        raise ValueError(f"row {pos}: F32 ring does not match the observed shard addends")
    return sum(a.astype(np.float64) for a in x)


def compare(a, b):
    expected = {(pos, layer, stage) for pos in POSITIONS for layer in range(40)
                for stage in (STAGES if layer < 39 else STAGES[:1])}
    sparse = [pos for pos in POSITIONS if (pos + 1) // POOL > BUDGET]
    expected.update((pos, 3, stage) for pos in sparse
                    for stage in ("qsa_scores", *(f"qsa_cells{c}" for c in range(CARDS))))
    gdn = ["gdn_sum", *(f"{s}{c}" for s in RECURRENT for c in range(CARDS))]
    detailed = any(stage == "gdn_sum" for _, _, stage in a)
    if detailed:
        expected.update((pos, 0, stage) for pos in POSITIONS for stage in gdn)
    if a.keys() != expected or b.keys() != expected:
        raise ValueError("prompt trace does not cover the expected rows and stages")
    result = {}
    for pos in POSITIONS:
        changed = []
        cutoffs = []
        for layer in range(40):
            for stage in (STAGES if layer < 39 else STAGES[:1]):
                x, y = (t[pos, layer, stage].astype(np.float64) for t in (a, b))
                size = EXPERTS + 1 if stage == "router" else 2048
                if x.shape != (size,) or y.shape != (size,):
                    raise ValueError(f"wrong width at row {pos}, layer {layer}: {stage}")
                if not np.array_equal(x, y):
                    delta = float(np.linalg.norm(x - y))
                    changed.append(dict(layer=layer, stage=stage, max_abs=float(np.max(np.abs(x - y))),
                                        rel_l2=delta / max(float(np.linalg.norm(x)), 1e-30)))
                if stage == "router":
                    i, mi = expert_cutoff(x)
                    j, mj = expert_cutoff(y)
                    if i != j:
                        cutoffs.append(dict(layer=layer, removed=sorted(i - j), added=sorted(j - i),
                                            unsplit_margin=mi, split_margin=mj))
        result[pos] = {"deltas": changed, "route_changes": cutoffs}
        if detailed:
            result[pos]["layer0"] = {}
            for stage in gdn:
                x, y = (t[pos, 0, stage].astype(np.float64) for t in (a, b))
                if x.shape != y.shape:
                    raise ValueError(f"row {pos}: layer-0 shard size changed in {stage}")
                result[pos]["layer0"][stage] = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30))
            x, y = ring_check(a, pos, False), ring_check(b, pos, True)
            result[pos]["layer0"]["fixed_order_f64_sum"] = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30))
        if pos in sparse:
            i, mi = qsa_check(a, pos)
            j, mj = qsa_check(b, pos)
            result[pos]["qsa"] = dict(pools_changed=len(i - j), unsplit_margin=mi, split_margin=mj)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unsplit", type=Path)
    p.add_argument("split", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(load(args.unsplit), load(args.split)), indent=2, allow_nan=False))
