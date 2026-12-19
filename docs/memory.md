# RM400 memory placement

RM400 has 256 GiB of host RAM and three separate 32 GiB V100 memory pools.
The model is sharded across the cards. GPU 2 also hosts the vision encoder.

## The arena

Attention keys and values use an int8 page pool. When it needs more pages, the
arena borrows GPU slots otherwise used for experts. The routing profile ranks
experts so the least-used weights can stay in host RAM. The December loader
reported **1,015 of 24,576 routed experts** there, about **3 GiB**. Placement
can change with the model, routing profile and allocation sizes.

## Host memory

The n-gram table stays in RAM. The December loader locked 29.5 GB for token
and per-layer embeddings together. The conversation cache has a separate
**128 GiB** limit for parked state. This is a capacity setting, not a measurement
of resident memory or a per-lane allocation.

See the [runtime profile](config.md) for the exact paths and limits.
