# 6. Comparison with vllm-metal

The same load generator runs the same workloads against this server and vllm-metal, a production-grade
server for Apple Silicon. The aim isn't to win. It is to say where the gap comes from.

## What is held equal

| | Both servers |
|---|---|
| Model and weights | Qwen3-0.6B, the same pinned revision |
| Precision | bfloat16 |
| Most active requests | 16 |
| Longest request | The same for each workload |
| Prefix caching | Off |
| Output | Greedy, end token ignored, so lengths are exact |

Peak memory is reported but isn't held equal. This server reserves room for 16 requests of the longest
length. vLLM sizes its cache from a share of the machine's memory instead, so a larger number there
reflects a setting rather than waste.

## How to split the gap

One comparison can't say why a server is slower. Three together can:

1. **`single`, one request at a time.** There is nothing to schedule or batch, so a gap here is mostly
   the framework: MLX and its kernels against PyTorch's.
2. **`uniform`, 16 equal requests at once.** Any gap beyond the first comes from batching.
3. **`mixed` and `interruption`.** Any gap beyond the second comes from scheduling: who joins when,
   and what happens to everyone else while a prompt runs.

`python -m bench.step_times` adds the inside view. It times bare model steps with no server around
them. The difference between that and what a client sees is this server's own overhead.

Two limits frame the numbers. Memory bandwidth of 410 GB/s and 1.19 GB of weights mean one request
can't decode faster than about 345 tokens a second on this Mac, whatever the software.

## Check

The write-up explains the gap with evidence. It is waiting for the benchmark run.

## Results

Not measured yet. Run `python -m bench.run 6`.
