# Single-socket 3 × V100 minimal 5-change decode bundle & 1,080 MHz HBM2 (2026-12-14)

Clean rebase of the five exact-arithmetic decode optimizations directly onto the
production SM70 patch against upstream `980873394a532ca0f187aae034ed4819bb205921`
(touching only `dense.cuh`, `hc.cuh`, `moe.cuh`, and `kernels.cu`; `prefill.cu`
unmodified), measured on a single-socket EPYC 7443 + 3 × Tesla V100 PCIe 32 GB
at 1,080 MHz HBM2 (`NDIV 80`) with Huihui Qwen3.8-Flash-Next `UD-Q4_K_XL-V2`.

## Enabled decode flags

- `FNX_RM400_COMPACT_SNAPSHOTS=1`
- `FNX_RM400_Q4K_SHORT_GROUPS=1`
- `FNX_RM400_PF_HOST_PARALLEL=1`
- `FNX_RM400_CACHE_ALL_HIT=1`
- `FNX_RM400_HC_STRIPED_REDUCE=1`
- `FNX_RM400_Q5_DOWN_UNPACK_ONCE=1`
- `FNX_RM400_Q8S_AB_TILE2=1`
- `FNX_RM400_Q5_DOWN_FIXED_SHAPE=1`

## Measured hot API progression (`seed 488400`, 128 greedy tokens, 0 cached)

| Build / HBM2 clock | 512 Decode | 4K Decode | 16K Decode | 4K / 16K Prefill |
|---|---:|---:|---:|---:|
| Prior production @ 877 MHz stock | 182.7 tok/s | 155.4 tok/s | 168.3 tok/s | 3,002.5 / 3,943.9 tok/s |
| Prior production @ 1,080 MHz HBM2 | 195.7 tok/s | 167.4 tok/s | 181.7 tok/s | 3,164.9 / 4,162.4 tok/s |
| **Minimal 5-change @ 1,080 MHz HBM2** | **203.0 tok/s** | **171.7 tok/s** | **187.1 tok/s** | **3,162.7 / 4,160.9 tok/s** |

- **Output parity:** 6/6 warm-up and measured SHA-256 hashes byte-for-byte
  identical to the [preceding 1,080 MHz build](../../docs/previous-1080-hot.json).
  See [verification limits](../../docs/verification.md) for the repeated comparison.
- **CUPTI `T=5` profile @ 1,080 MHz:** `13.202 ms` untraced (`13.984 ms` traced;
  `k_hc` `2.790 ms`, `k_moe_gu_q4k` `2.023 ms`, `k_q8s*` `2.496 ms`,
  `k_moe_down` `1.560 ms`, `k_ring` `1.349 ms`, `k_router_route` `1.267 ms`).
- **Rejected prototype:** splitting `k_hc` out of its 1-block/SM cooperative
  `grid_sync` into 4 high-occupancy kernels regressed `T=5` from `13.202 ms` to
  `15.861 ms` (`55.3 µs` vs `28.8 µs/call`), confirming `k_hc`'s shared-memory
  and register-prefetch locality.

## Artifacts

- [`sfnx-rm400-sm70-min5-2026-12-14.patch`](sfnx-rm400-sm70-min5-2026-12-14.patch):
  exact upstream-relative patch (`ARCH=70 FNX_NCARD=3`).
- [`min5-1080-hot.json`](min5-1080-hot.json): live hot one-pass result.

## Follow-up diagnostics & live lab decode @ 1,080 MHz (minimal 5-change build)

- **Lab decode (`decode 256 6 0 code1,prose2,edit1`, zero lookup drafts):**
  - `edit1`: **292.9 tok/s** (5.45 tok/round, 18.60 ms/round; verify 15.29 ms, drafts 3.27 ms)
  - `code1`: **253.1 tok/s** (3.88 tok/round, 15.33 ms/round; verify 13.12 ms, drafts 2.18 ms)
  - `prose2` (served sampling, seeds 1–5): **154.8 tok/s** (2.04 tok/round, 13.17 ms/round)
- **Rejected `Q5_1` load-time SoA repacking microbenchmark (`35` experts × `2560` rows × `NB=7`, `T=5`):**
  - Current GGUF AoS (unpack-once + `NB=7`): `30.09 µs/layer` (`500.3 GB/s`)
  - Coalesced Volta SoA (same 24 B/block): `27.11 µs/layer` (`555.3 GB/s`, `1.11×`) — saves only `0.143 ms` across 48 layers (~1.1% end-to-end ceiling); rejected as below ROI for a loader + cache rewrite.
- **Rejected MTP 2-branch / 4-branch tree drafting diagnostic:**
  - `edit1`: top-1 **93.0%** (`213/229`), extra top-2 **+0.9%** (`2`), extra top-3/4 **+0.0%** (`0`)
  - `code1`: top-1 **87.0%** (`194/223`), extra top-2 **+1.8%** (`4`), extra top-3/4 **+2.7%** (`6`)
  - Extra top-2 hits cannot amortize additional verify rows and recurrent GDN state branching.
