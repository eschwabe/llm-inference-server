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
length. vLLM sizes its cache from a share of the machine's memory instead.

## How to split the gap

One comparison can't say why a server is slower. Three together can:

1. **`single`, one request at a time.** There is nothing to schedule or batch, so a gap here is mostly
   the framework: MLX and its kernels against PyTorch's.
2. **`uniform`, 16 equal requests at once.** Any gap beyond the first comes from batching.
3. **`mixed` and `interruption`.** Any gap beyond the second comes from uneven requests: who joins
   when, what happens to everyone else while a prompt runs, and how the cache handles different
   lengths.

`python -m bench.step_times` adds the inside view. It times bare model steps with no server around
them. The difference between that and what a client sees is this server's own overhead.

Two limits frame the numbers. Memory bandwidth of 410 GB/s and 1.19 GB of weights mean one request
can't decode faster than about 345 tokens a second on this Mac, whatever the software.

## Check

The results below split the gap into its parts, and say which are measured and which are inferred.

## Results

Median of five runs, against vllm-metal 0.36.0. Tokens per second:

| Workload | This server | vllm-metal | Gap |
|---|---|---|---|
| `single` | 131 | 189 | 1.44x |
| `uniform` | 611 | 841 | 1.38x |
| `mixed` | 554 | 856 | 1.54x |
| `interruption` | 361 | 812 | 2.25x |

### One request: each decode step is slower

Reading the prompt takes about the same time on both, 0.067 s here and 0.065 s there for 512 tokens.
Nearly the whole gap is in decode: 7.2 ms a token here, 4.9 ms there.

This server's own overhead is small. A bare model step takes 7.0 ms with no server around it, so
HTTP, threads and scheduling add about 0.1 ms. The other 2.2 ms are inside the model step, so they
probably come from PyTorch's kernels and how it hands them to the GPU. Reading the weights needs
only 2.9 ms, so both servers spend time on something else too. These benchmarks don't show which
operations it is.

### 16 equal requests: batching doesn't widen the gap

This was the surprise. The gap got slightly smaller. The likely reason is that a bigger batch gives
the GPU more work per step, so the fixed cost of a step matters less. A decode step takes 16.9 ms here
and 13.0 ms there.

This server took 0.9 s longer in total. About 0.65 s of that is decode. The other 0.25 s is prefill:
it reads prompts one by one, while vllm-metal seems to read several in one step, since its first
tokens arrive close together.

On both servers, going from 8 to 16 requests about doubles the time of a step, though going from 1 to
8 adds only about 30%. So 16 at once gives this server only 10% more tokens a second than 8. The cause
isn't known.

### Uneven requests: the cache layout costs the most

In `interruption`, one 4,096-token prompt joins eight short requests. The slot cache is read as a
rectangle, so every row becomes as wide as the longest one. With nine rows of about 4,250 tokens, each
step reads 4.4 GB of cache, though the requests hold only about 0.7 GB between them. At 410 GB/s the
extra takes about 9 ms.

That is close to what was measured. A bare step for eight requests of 512 tokens takes 9.0 ms, so
about 18 ms is expected, and the median gap here is 19.9 ms. vllm-metal is designed to read only the
pages in use, and its median gap is 7.6 ms.

The same thing should happen in `mixed`, more mildly, because lengths differ less, but its share
wasn't measured. There, 13% of the rows computed also belonged to nobody, and reading one prompt at
a time adds to the gap as well.

### Memory

| Workload | This server | vllm-metal |
|---|---|---|
| `single` | 3.2 GB | 4.4 GB |
| `mixed` | 4.9 GB | 4.5 GB |
| `interruption` | 10.7 GB | 4.4 GB |

This server's peak follows the longest request allowed, times 16. vllm-metal's barely changes.

### What would close the gap

Three things, going by the measurements above: reading only the cache in use, which needs a GPU kernel
that reads pages where they lie; reading several prompts in one step; and faster model steps. For
uneven requests the first should help most.
