# 8. Paged KV cache

Fixed slots reserve room for the longest request allowed, and short requests never use most of it.
With `--paged-tokens 24576`, requests share one pool of small pages and take only what they need.

## How it works

The pool is split into pages of 64 tokens. A request that will hold at most 200 tokens takes 4
pages, wherever they happen to be free. A table lists each request's pages in order, much as an
operating system maps memory for programs.

Here request A holds 4 pages and B holds 2. Each step copies them into rows before attention can read
them:

```mermaid
flowchart LR
    subgraph tables["Page tables"]
        a["Request A<br/>pages 1, 4, 5, 7"]
        b["Request B<br/>pages 2, 6"]
    end

    subgraph pool["Pool of 64-token pages"]
        p0["0: free"]
        p1["1: A"]
        p2["2: B"]
        p3["3: free"]
        p4["4: A"]
        p5["5: A"]
        p6["6: B"]
        p7["7: A"]
    end

    subgraph rows["Copied side by side, in every layer"]
        ra["Row A: 1, 4, 5, 7"]
        rb["Row B: 2, 6, filler, filler"]
    end

    a --> p1 & p4 & p5 & p7 --> ra
    b --> p2 & p6 --> rb
    ra & rb --> attention["Attention"]
```

Every row is as wide as the longest one, and the mask hides the filler.

In `core/cache.py`, `PagedCache` offers the same few methods as `SlotCache`, so the scheduler
doesn't know which one it has. A request that doesn't fit yet waits at the front of the queue.

Pages are reserved for a request's whole length before it starts. A request that has started can then
always finish. vLLM reserves less and fits more in. When it runs out, it has to push a request out
and redo its work later.

## The trade

- **More requests fit.** The benchmark's mixed requests need about 870 tokens on average, against
  slots of 1,536. The same memory should hold about 1.8 times as many.
- **Every step copies.** Attention needs a request's keys and values side by side, so plain PyTorch
  copies all the pages in use together, in every layer, at every step. vllm-metal avoids this with a
  GPU kernel that reads the pages where they lie. That kernel is out of scope here, which makes this
  a finding rather than a flaw: it shows what the kernel is for.
- **No idle rows.** Slots compute empty rows below the last one in use. Pages don't need to.

More requests at once only helps if the GPU has compute to spare. If 16 rows already keep it busy,
64 rows raise throughput little, and everyone's tokens come more slowly.

## Check

- Output is unchanged, token for token, on the tiny model and the real one, with and without chunks.
- The 1,000-request test leaks no pages.
- In the same memory, a test with short requests runs 8 at once instead of 2.

## Results

The `mixed` workload, with the same memory each time:

| | 16 slots | Pages, 16 at once | Pages, up to 64 |
|---|---|---|---|
| Most requests at once | 16 | 16 | 27 |
| Tokens per second | 554 | 429 | 460 |
| First token, median | 3.8 s | 7.0 s | 2.2 s |
| Gap between tokens, median | 20 ms | 31 ms | 42 ms |

Pages fit 1.7 times as many requests, but plain PyTorch loses more to copying than it gains. With 27
requests at once, half of them start within 2.2 s, and then everyone's text comes at half the speed.

A bare decode step for 16 requests of 512 tokens takes 21.3 ms with pages and 16.3 ms with slots, or
31% longer. The mixed workload suffers more, because its requests are longer and the copy is as wide
as the longest one.

**How the copy is written matters.** The first version used plain indexing, and in an earlier
one-run pass the same step took 53 ms. PyTorch's Apple GPU code for that looks up every 2-byte
number separately. `index_select` copies whole runs, 8 bytes at a time, and brought it down to 21
ms.
