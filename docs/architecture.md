# Architecture

The server is one process with two threads that matter: one speaks HTTP, the other runs the model.
This page shows the parts and how a request moves through them. The numbered notes explain each part.

## Components

```mermaid
flowchart TB
    client["Client<br/>curl, bench/loadgen.py"]

    subgraph server["server/"]
        app["app.py<br/>checks requests, streams tokens"]
        engine["engine.py<br/>runs the loop on its own thread"]
        weights["weights.py<br/>loads the model at startup"]
    end

    subgraph core["core/ (knows nothing about HTTP)"]
        scheduler["scheduler.py<br/>picks the work for each step"]
        model["model.py<br/>Qwen3 forward pass"]
        cache["cache.py, batch.py<br/>keys and values of earlier tokens"]
        sampler["sampler.py<br/>picks the next token"]
    end

    client <-->|"HTTP, server-sent events"| app
    app -->|"requests, through a queue"| engine
    engine -->|"requests, one step at a time"| scheduler
    scheduler -->|"take and release room"| cache
    scheduler -->|"tokens to run"| model
    model <-->|"earlier keys and values"| cache
    scheduler -->|"scores"| sampler
    scheduler -.->|"each new token"| app
    weights -.->|"builds"| model
```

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

This is a streaming request. The two threads meet in only a few places: the queue going in, `emit`
coming out, and a flag that cancels. [The streaming server](3-streaming-server.md) explains why.

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HTTP thread
    participant E as Engine thread
    participant M as Model and cache

    C->>H: POST /v1/completions
    H->>H: Turn text into tokens, check limits
    H->>E: Put the request in the queue
    Note over E: Waits until the cache has room
    E->>M: Prefill: run the prompt
    M-->>E: Scores for the next token
    E-->>H: emit the first token
    H-->>C: data: first token
    loop Until an end token or max_tokens
        E->>M: Decode: run the newest token
        M-->>E: Scores for the next token
        E-->>H: emit the token
        H-->>C: data: next token
    end
    E-->>H: emit the finish reason
    H-->>C: data: finish reason, then [DONE]
    Note over E: Frees the room before its next step
    opt If the client disconnects at any point
        H->>E: Mark the request as cancelled
        Note over E: Drops it before its next step
    end
```

Other requests share these steps: with batching, one decode step makes a token for each of them.
[Continuous batching](5-continuous-batching.md) shows how the engine picks each step.
