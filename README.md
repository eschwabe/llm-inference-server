# LLM inference server

A small server that runs Qwen3-0.6B on a Mac, with the engine written in plain PyTorch. It exists to
answer one question: why do latency, throughput and memory trade off the way they do when a model
serves many people at once?

## Set up

You need [uv](https://docs.astral.sh/uv/) and about 1.5 GB for the model.

```
uv sync
uv run python -m scripts.download_model
uv run python -m scripts.save_reference
uv run pytest
```

## Milestones

| | Milestone | Done when |
|---|---|---|
| 1 | Forward pass | Logits match `transformers` within 0.001 |
| 2 | KV cache | Cached and uncached generation give the same 256 tokens |
| 3 | Streaming server and load generator | The load generator runs unchanged against vllm-metal |
| 4 | Static batching | Batched output matches single-request output |
| 5 | Continuous batching | 1,000 random arrivals, finishes and cancellations leak no slots |
| 6 | Comparison and write-up | The speed gap to vllm-metal is explained with evidence |
| Stretch | Chunked prefill | A long prompt no longer freezes the active streams |
| Stretch | Paged KV cache | More requests fit in the same memory |
| Stretch | Prefix caching | Prompts that start the same way skip the shared part |

Predictions are written in [PREDICTIONS.md](PREDICTIONS.md) before anything is measured, with the
result next to each.

## How it fits together

[The architecture page](docs/architecture.md) has diagrams of the parts and of a request's way through
them. Each milestone has a note in [docs/](docs) that explains it.

## Results

Tokens per second on the benchmark Mac, for 64 requests of mixed length:

| | Tokens per second | First token, median |
|---|---|---|
| Static batching | 363 | 11.9 s |
| Continuous batching | 554 | 3.8 s |
| vllm-metal 0.36.0 | 856 | 0.7 s |

- **Batching gives the most.** One request at a time makes 131 tokens a second. Sixteen equal requests
  together make 611.
- **The gap to vllm-metal** is 1.4 times with equal requests and up to 2.3 times when lengths differ.
  The widest gap is mostly because every row of the cache is read as wide as the longest.
  [The comparison](docs/6-comparison.md) explains it.
- **Smooth or fast.** Reading long prompts in chunks of 256 tokens cuts the longest pause from 811 to
  88 ms, and the long prompt starts 0.16 s later.

## Benchmarks

On the Mac, install [vllm-metal](https://github.com/vllm-project/vllm-metal) once. It goes in
`~/.venv-vllm-metal`; set `VLLM_BIN` if yours is elsewhere.

```
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
```

Then plug the Mac in, close other heavy apps, and run every milestone that has a prediction:

```
uv run python -m bench.run all
```

Each number is the median of five runs, and every run gets a fresh server. Add `--runs 1` for a
quick rough pass. Results go in `results/`, over the ones there. If it stops partway, run it again:
it keeps the server runs already done with the same code.

## Benchmark machine

MacBook Pro (Mac16,5): M4 Max with a 32-core GPU, 36 GB of memory, macOS 27.3.1. Apple lists 410 GB/s
of memory bandwidth for this chip.

## Run it

```
uv run python -m server
curl -N http://127.0.0.1:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 32, "stream": true}'
```

The server reserves its cache when it starts: 3.8 GB for 16 requests of up to 2,048 tokens each, on
top of 1.2 GB for the model. Lower `--batch` or `--max-length` on a smaller machine. A prompt plus its
output can't be longer than `--max-length`.
