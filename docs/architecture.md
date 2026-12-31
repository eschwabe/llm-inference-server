# Architecture

The server is one process with two threads that matter: one speaks HTTP, the other runs the model.
This page shows the parts and how a request moves through them. The numbered notes explain each part.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/architecture-dark.svg">
  <img src="diagrams/architecture.svg" alt="A client sends a prompt to the HTTP thread, which checks it and queues it for the engine thread. There the scheduler sends tokens to the model, the model gives scores to the sampler, and the sampler gives the next token back. The scheduler takes and frees room in the KV cache, which the model reads and writes. Each new token goes back through the HTTP thread to the client.">
</picture>

At startup, `server/weights.py` loads the weights and builds the model. After that, the engine thread
(`server/engine.py`) goes round one loop: the scheduler picks tokens, the model scores them, and the
sampler chooses the next ones.

A `Request` (`core/request.py`) is what the parts pass around. It holds the prompt, the settings, the
output so far, and `emit`, the function that sends each token back to the HTTP thread.

The model holds only weights. Everything that changes from step to step is in the scheduler and the
cache, so each can be swapped without touching the rest. `--scheduler` chooses the policy:

| Scheduler | Cache | Explained in |
|---|---|---|
| `serial` | `KVCache`, one request | [2](2-kv-cache.md), [3](3-streaming-server.md) |
| `static` | `PaddedCache`, one group | [4](4-static-batching.md) |
| `continuous` (default) | `SlotCache`, a fixed slot per request | [5](5-continuous-batching.md), [7](7-chunked-prefill.md) |
| `continuous --paged-tokens N` | `PagedCache`, shared pages | [8](8-paged-cache.md), [9](9-prefix-caching.md) |

## The life of a request

Two clients stream at once here. Prompts are read one at a time, in turns with decode steps. Once
both are read, every decode step makes a token for both.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/request-dark.svg">
  <img src="diagrams/request.svg" alt="Client A sends a prompt, which the HTTP thread queues. The engine thread reads it and A gets its first token. Client B's prompt arrives, and the engine makes one more token for A before it reads it and B gets its first token. Then, until each is done, one decode step makes a token for both clients.">
</picture>

The two threads meet in only a few places: the queue going in, `emit` coming out, and a flag that
cancels. If a client disconnects, the HTTP thread sets the flag and the engine drops the request
before its next step. [The streaming server](3-streaming-server.md) explains why.

[Continuous batching](5-continuous-batching.md) shows how the engine picks each step.
