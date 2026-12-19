# RM400 benchmarks

## Direct API

14 December 2026 · Huihui Qwen3.8-Flash-Next abliterated v2 `UD-Q4_K_XL-V2` ·
three V100s at 1,080 MHz HBM2. One warm-up pass, then one recorded pass with seed
`488400`, 128 greedy output tokens per request and zero cache hits. First-token time
includes the prompt read. These rates measure one stream, not aggregate throughput.

| Prompt tokens | Decode (tok/s) | Prefill (tok/s) | First token (s) |
|---:|---:|---:|---:|
| 512 | **203.0** | 1,190.4 | 0.442 |
| 4,090 | **171.7** | 3,162.7 | 1.308 |
| 16,376 | **187.1** | 4,160.9 | 3.959 |

[Measured JSON](https://github.com/wzha0190/sfnx/blob/8ac0aea29ecb8b4a92729985ba89db1f8f321235/experiments/rm400-2026-12-14/min5-1080-hot.json) · [Previous build at the same clock](previous-1080-hot.json)

## Same machine, different builds

Decode in tokens per second. Each row is an RM400 measurement. The first row is an
earlier run on this machine, not a paired control. The last two isolate the software
change more closely because the HBM2 clock and prompt seed match.

| Engine | HBM2 | 512 | 4K | 16K |
|---|---:|---:|---:|---:|
| Original build `980873394a53` | 877 MHz | 169.0 | 149.1 | 165.0 |
| Previous RM400 build `ca5352b80842` | 877 MHz | 182.7 | 155.4 | 168.3 |
| Previous RM400 build `ca5352b80842` | 1,080 MHz | 195.7 | 167.4 | 181.7 |
| Deployed RM400 build `f089ed138363` | 1,080 MHz | 203.0 | 171.7 | 187.1 |

Compared with the previous build at 1,080 MHz, the recorded decode rates rose
3.7%, 2.6% and 3.0%. Prefill fell slightly at 4K and 16K. See [verification](verification.md)
for the separate repeated comparison.

## Engine lab

`decode 256 6 0 code1,prose2,edit1` used six speculative drafts and disabled lookup.
The API profile enables lookup. The lab bypasses HTTP.

| Workload | Sampling | Tokens/round | ms/round | Decode (tok/s) |
|---|---|---:|---:|---:|
| `edit1` | Greedy | 5.45 | 18.60 | 292.9 |
| `code1` | Greedy | 3.88 | 15.33 | 253.1 |
| `prose2` | Sampled, seeds 1–5 | 2.04 | 13.17 | 154.8 |

[Lab and kernel measurements](https://github.com/wzha0190/sfnx/blob/rm400-single-socket/experiments/rm400-2026-12-14/README.md). No six-lane throughput
or routed speed is inferred from these single-request measurements.
