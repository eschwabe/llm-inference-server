# 8. Paged KV cache

Fixed slots reserve room for the longest request allowed, and short requests never use most of it.
With `--paged-tokens 24576`, requests share one pool of small pages and take only what they need.

## How it works

The pool is split into pages of 64 tokens. A request that will hold at most 200 tokens takes 4
pages, wherever they happen to be free. A table lists each request's pages in order, much as an
operating system maps memory for programs.

In `core/cache.py`, `PagedCache` offers the same few methods as `SlotCache`, so the scheduler
doesn't know which one it has. A request that doesn't fit yet waits at the front of the queue.

Pages are reserved for a request's whole length before it starts. A request that has started can then
always finish. vLLM reserves less and fits more in. When it runs out, it has to push a request out
and redo its work later.

## The trade

- **More requests fit.** The benchmark's mixed requests need about 800 tokens on average, against
  slots of 1,536. The same memory should hold nearly twice as many.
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

Not measured yet. `python -m bench.run paged` compares 16 slots with the same memory in pages, first
with 16 requests at once, which shows the cost of copying, then with up to 64.
