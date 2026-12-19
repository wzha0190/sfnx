# sFNX on RM400

<img src="front/web/sphynx.svg" width="96" alt="sFNX">

This fork tunes [sFNX](https://github.com/johnfink8/sfnx) for **one AMD EPYC 7443 and three
Tesla V100 PCIe 32 GiB cards**. It serves Huihui Qwen3.8-Flash-Next abliterated v2
(`UD-Q4_K_XL-V2`) with six conversation lanes, a 262,144-token context limit and vision on GPU 2.

## Speed

One request at a time through the local HTTP API, 14 December 2026. Each prompt produced
128 greedy tokens with no cached input. These are the second-pass results after warm-up.

| Prompt tokens | Decode (tok/s) | Prefill (tok/s) | First token (s) |
|---:|---:|---:|---:|
| 512 | **203.0** | 1,190.4 | 0.442 |
| 4,090 | **171.7** | 3,162.7 | 1.308 |
| 16,376 | **187.1** | 4,160.9 | 3.959 |

The separate engine lab measured **292.9 tok/s on a code edit**, **253.1 on new code**
and **154.8 on sampled prose**. Draft acceptance varies with the workload.
See [benchmarks and raw data](docs/benchmarks.md) and [verification limits](docs/verification.md).

## Hardware

| Component | RM400 |
|---|---|
| Board and CPU | Tyan S8030, one 24-core EPYC 7443, NPS1 |
| Memory | 4 × 64 GiB DDR4-2400 |
| GPU 0 | Tesla V100 32 GiB, inference, 250 W, PCIe 3.0 x16 |
| GPU 1 | Tesla V100 32 GiB, inference, 250 W, PCIe 3.0 x16 |
| GPU 2 | Tesla V100 32 GiB, inference and vision, 250 W, PCIe 3.0 x16 |
| GPU software | NVIDIA 580.196.07, CUDA 12.9, SM70 |
| HBM2 | 1,080 MHz on all three cards during the recorded run; a host setting, not a build default |

## Reproducing the build

The deployed engine is the [RM400 patch](https://github.com/wzha0190/sfnx/blob/8ac0aea29ecb8b4a92729985ba89db1f8f321235/experiments/rm400-2026-12-14/sfnx-rm400-sm70-min5-2026-12-14.patch) on
[`980873394a53`](https://github.com/wzha0190/sfnx/tree/980873394a532ca0f187aae034ed4819bb205921).
The branch tip alone does not reproduce this binary. Start with that clean base and apply
the patch once. The following assumes a fresh clone of this fork with both branches fetched
and the [build dependencies](https://github.com/wzha0190/sfnx/blob/980873394a532ca0f187aae034ed4819bb205921/README.md#running-it) installed.

```bash
git switch --detach 980873394a532ca0f187aae034ed4819bb205921
git show 8ac0aea29ecb8b4a92729985ba89db1f8f321235:experiments/rm400-2026-12-14/sfnx-rm400-sm70-min5-2026-12-14.patch > ../rm400.patch
git apply --check ../rm400.patch
git apply ../rm400.patch
make -j24 ARCH=70 FNX_NCARD=3 bin/sfnx bin/sfnx-vision
```

The [runtime profile](docs/config.md) is separate from the source patch. Save the
[RM400 JSON](docs/rm400.json) before switching revisions. Model weights, tokenizer,
draft data, expert routing profile and credentials are external to the build.

## Documentation

- [How the cards divide each layer](docs/design.md) and [memory placement](docs/memory.md)
- [Serving settings](docs/config.md), [HTTP front end](front/README.md) and [access controls](SECURITY.md)
- [Single-socket measurements](docs/single-socket.md) and [December experiments](https://github.com/wzha0190/sfnx/blob/rm400-single-socket/experiments/rm400-2026-12-14/README.md)
