"""Compare all teacher-forced logits, streamed one row at a time.

Use FNX_LOGREF_FULL=1 on fnx_logref and fnx_run logits.
    full_lgrcmp.py VOCAB REF.lgr CANDIDATE.lgr
"""

import math
import struct
import sys


def exact(f, n):
    x = f.read(n)
    if len(x) != n:
        raise ValueError(f"{f.name}: truncated logit data")
    return x


def header(f, vocab):
    magic, k, n = struct.unpack("<4sIi", exact(f, 12))
    if magic != b"LGR2" or k != vocab or not 0 < n <= 1048576:
        raise ValueError(f"{f.name}: expected a full-vocabulary LGR with a nonempty prompt")
    prompt = exact(f, n * 4)
    (steps,) = struct.unpack("<i", exact(f, 4))
    if steps < 1:
        raise ValueError(f"{f.name}: no steps")
    return prompt, steps


def row(f, vocab):
    token, _ = struct.unpack("<if", exact(f, 8))
    raw = exact(f, vocab * 8)
    values = []
    for expected, (idx, value) in enumerate(struct.iter_unpack("<if", raw)):
        if idx != expected or not math.isfinite(value):
            raise ValueError(f"{f.name}: expected finite logits in token ID order")
        values.append(value)
    return token, raw, values


def peak_and_lse(values):
    idx = max(range(len(values)), key=values.__getitem__)
    peak = values[idx]
    return idx, peak + math.log(math.fsum(math.exp(v - peak) for v in values))


def compare(ref, cand, vocab):
    with open(ref, "rb") as r, open(cand, "rb") as c:
        prompt, steps = header(r, vocab)
        if (prompt, steps) != header(c, vocab):
            raise ValueError("reference and candidate prompt or step count differs")
        exact_rows, top1, max_abs, kl_sum, max_kl = 0, 0, 0.0, 0.0, 0.0
        for step in range(steps):
            tr, rb, rv = row(r, vocab)
            tc, cb, cv = row(c, vocab)
            if tr != tc or not 0 <= tr < vocab:
                raise ValueError(f"step {step}: different or invalid continuation tokens")
            exact_rows += int(rb == cb)
            ri, rl = peak_and_lse(rv)
            ci, cl = peak_and_lse(cv)
            top1 += int(ri == ci)
            max_abs = max(max_abs, max(abs(a - b) for a, b in zip(rv, cv)))
            kl = max(0.0, math.fsum(math.exp(a - rl) * ((a - rl) - (b - cl)) for a, b in zip(rv, cv)))
            kl_sum += kl
            max_kl = max(max_kl, kl)
        if r.read(1) or c.read(1):
            raise ValueError("trailing data after final logit row")
    print(f"{steps} steps × {vocab} logits: exact rows {exact_rows}/{steps}, top-1 {top1}/{steps}, "
          f"max |Δlogit| {max_abs:.6g}; KL mean {kl_sum / steps:.6g}, max {max_kl:.6g}")


if __name__ == "__main__":
    try:
        if len(sys.argv) != 4:
            raise ValueError(__doc__.strip())
        n_vocab = int(sys.argv[1])
        if not 2 <= n_vocab <= 1048576:
            raise ValueError("invalid vocabulary size")
        compare(sys.argv[2], sys.argv[3], n_vocab)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
