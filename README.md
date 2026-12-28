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

Predictions are written in [PREDICTIONS.md](PREDICTIONS.md) before anything is measured.

## Benchmark machine

Not recorded yet: chip, memory and macOS version.

## Run it

```
uv run python -m server
curl -N http://127.0.0.1:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 32, "stream": true}'
```
