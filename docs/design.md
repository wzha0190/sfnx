# How RM400 runs Flash-Next

## Splitting every layer

One request uses all three V100s concurrently. Each GPU handles a slice of every
expert's feed-forward width (224, 224 and 192 columns respectively), 16 recurrent
value heads and a third of the output vocabulary. Attention assigns blocks of four
positions to successive cards. Each card keeps its own router and hyper-connection mixes.

The GPUs exchange partial sums over a PCIe ring without NVLink. Decode uses peer
stores inside CUDA graphs. Prompt processing uses the copy engines.
See the [single-socket link measurements](single-socket.md).

## Decode

The draft layer proposes up to six tokens. Lookup can propose up to 15 from
previous text. The main model verifies a window and commits the accepted prefix;
compact snapshots let the engine roll back rejected work. A code edit yielded
5.45 tokens per round versus 2.04 on sampled prose in the [lab](benchmarks.md).

The five December changes target the expert-cache fast path, hyper-connection
reduction, Q8 tiling and two parts of the Q5 down projection. Splitting the fused
hyper-connection kernel increased the five-row window from 13.202 to 15.861 ms
and changed the top-1 fingerprint, so the deployed build keeps it fused.

## The prompt path

Host preparation runs in parallel. The engine reads chunks of 4,096 rows and
shares the GPU [memory arena](memory.md) across six lanes. GPU 2 also runs the
vision encoder. The [front end](../front/README.md) handles HTTP and streaming.
