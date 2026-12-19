# RM400 configuration

The [deployed JSON](rm400.json) matched the running service's configuration hash
on 19 December 2026. The generic examples in `serve/` are not the deployed profile.

## Model

The engine reads the four-part Huihui Qwen3.8-Flash-Next abliterated v2
`UD-Q4_K_XL-V2` GGUF via its first shard. The local model ID is
`qwen3.8-flash-next-huihui-v2-ud-q4-k-xl-v2`. The gateway alias is `qwen3.8-flash`.

## Engine settings

| Setting | Value |
|---|---|
| Build | `ARCH=70 FNX_NCARD=3` |
| Maximum context / batch | 262,144 tokens / 6 lanes |
| Conversation cache | 131,072 MiB (128 GiB) |
| Draft chain / lookup | `--spec 6 --lookup 15` |
| Draft experts / n-grams | `q4_0` / RAM |
| Prefill | 4,096 rows per chunk |
| Sampling defaults | Temperature 0.6, top-p 0.95, presence penalty 1.0 |
| Reasoning close retry | Enabled |
| Vision | `mmproj-F16.gguf`, CUDA device 2, maximum 1,024 tokens |

All eight `FNX_RM400_*` switches in the JSON are set to `1`. The first three
enable compact snapshots, short Q4_K groups and parallel host prompt preparation.
The remaining five control the expert-cache hit path, striped hyper-connection
reduction, Q5 unpacking, Q8 tiling and fixed-shape Q5 projection.

## Config files

The service runs from `/srv/sfnx` with `/etc/sfnx/sfnx.json`. Relative paths start
at the working directory. Check the absolute expert-profile, log and CUDA paths
before reusing the JSON. Supply `STRATA_API_KEY` separately. See [front end](../front/README.md).

## Boot requirement

RM400 uses NPS1, `iommu=pt`, full 32 GiB BAR1 per GPU and peer access in both
directions for all three pairs. The startup probe measured 10.2–10.3 GB/s per
directed link for 512 KiB stores. The HBM2 clock is configured outside sFNX.

[Full option definitions at the source base](https://github.com/wzha0190/sfnx/blob/980873394a532ca0f187aae034ed4819bb205921/docs/config.md)
