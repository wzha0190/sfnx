# RM400 verification

On 19 December 2026 the local health endpoint reported the model loaded,
vision enabled and API authentication configured. The installed files matched
the [14 December API record](https://github.com/wzha0190/sfnx/blob/8ac0aea29ecb8b4a92729985ba89db1f8f321235/experiments/rm400-2026-12-14/min5-1080-hot.json).

| Artifact | SHA-256 |
|---|---|
| Engine | `f089ed138363fe936b03f793f2f45295235388b196c818d5f493e93d65904525` |
| [Configuration](rm400.json) | `30796ed867df6f80634e72419f2820daff0bd99429a308d134e698e5d194b813` |
| [Source patch](https://github.com/wzha0190/sfnx/blob/8ac0aea29ecb8b4a92729985ba89db1f8f321235/experiments/rm400-2026-12-14/sfnx-rm400-sm70-min5-2026-12-14.patch) | `eabf53f5c9eefdf57238c74b1c5c41e4c5e03fd4dfe2b05257a81c68bda7094d` |

## Output checks

All three warm-up and three measured output hashes matched the
[previous 1,080 MHz build](previous-1080-hot.json) at seed `488400`.
Separate checks returned text, recognized a test image and produced six
nonempty concurrent replies. These checks do not establish forced-logit
equality, repeated vision-reference equality, cache isolation or sustained
thermal stability.

## Performance gate

The target is at least 0.5% improvement on the matched hot API metric with
no other headline regression. The staged A/B/B/A comparison improved decode
by 3.077%, 1.179% and 2.354%, but 16K prefill fell 0.165% and time to first
token increased 0.138%. A repeat stopped on an empty text reply. The
[deployed measurements](benchmarks.md) are separate from that comparison;
the full gate remains unconfirmed.

## The test inventory

[Test commands and lab procedures for the pinned source](https://github.com/wzha0190/sfnx/blob/980873394a532ca0f187aae034ed4819bb205921/docs/verification.md#the-test-inventory).
Run GPU tests only in an exclusive maintenance window.
