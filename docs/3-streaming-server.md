# 3. Streaming server and load generator

The server answers `POST /v1/completions` and streams tokens as they are made. The scheduler this
milestone adds, `serial`, works on one request at a time, which gives later milestones something to
beat.

## How it works

Two threads share the work:

- The **HTTP thread** (`server/app.py`) checks a request, puts it in a queue, and passes tokens back
  to the client as server-sent events.
- The **engine thread** (`server/engine.py`) runs a loop: retire finished requests, admit waiting
  ones, run one model step, hand out the new tokens. Only this thread touches the model and cache,
  so neither needs a lock.

The policy for choosing the next step lives in `core/scheduler.py`. Swapping the policy is all that
milestones 4 and 5 do, and the HTTP layer doesn't change.

If a client disconnects, its request is marked, and the engine drops it before the next step. If a
model step fails, every open request gets an error and the server reports itself unhealthy, because
the cache can't be trusted afterwards.

## The load generator

`bench/loadgen.py` sends token IDs rather than text, so a prompt is exactly as long as intended. It
turns off the end token, so outputs are too. It records when every token reaches the client:

- **Time to first token** covers waiting in the queue and the prefill.
- **Inter-token latency** is the gap between tokens in one stream.
- **Throughput** is all output tokens over the whole run.

It speaks only the OpenAI-style API, so the same command can test vllm-metal.

## Why one at a time is slow

The eighth of eight simultaneous requests waits for seven complete answers before its own prefill
starts. Its first token is late because of other people's output, not because the model is slow.

## Check

- The tests in `tests/test_server.py` cover streaming, limits, disconnects and engine failure against
  a real server on a tiny model.
- The same load generator runs unchanged against vllm-metal 0.36.0.

## Results

Eight requests at once, each with 512 tokens in and 128 out:

| | First token, median | First token, last request | Tokens per second |
|---|---|---|---|
| One at a time | 3.37 s | 6.67 s | 136 |
| vllm-metal | 0.42 s | 0.42 s | 846 |

A request alone gets its first token in 0.07 s. The last of eight waited 100 times as long, nearly all
of it spent on other people's answers. The arithmetic agrees: seven requests of 0.066 s prefill and 127
steps of 6.9 ms, plus one more prefill, come to 6.7 s.
