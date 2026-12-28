# 2. KV cache

Without a cache, each new token runs the whole text through the model again. With one, the model
runs only the new token. `core/cache.py` is about 60 lines.

## How it works

In attention, a new token's query is compared with the keys of every earlier token, and mixes in
their values. An earlier token's key and value never change, because a token can't see what comes
after it. So they can be computed once and kept.

Generation then has two phases, and they behave very differently:

- **Prefill** runs the whole prompt in one pass and fills the cache. It does a lot of arithmetic for
  each byte of weights it reads, so compute is the limit.
- **Decode** runs one token at a time. It reads all the weights to do one token's arithmetic, so
  memory bandwidth sets the ceiling.

The cache is reserved at full size before the first token. Growing it instead would copy everything
at each step. Reads are rounded up to 64 tokens, and a mask hides the part that isn't filled yet. On
Apple GPUs PyTorch prepares each new tensor shape separately, and an exact read would have a new
shape at every step.

## What it costs

Each token keeps 2 (key and value) × 28 layers × 8 heads × 128 values × 2 bytes, or 112 KiB. A
1,000-token request takes about 112 MB, and 16 of them take 1.8 GB, more than the model itself. This
is where the memory side of the trade-off comes from: the cache buys time with memory, and that
memory limits how many requests can run at once.

## Check

Cached and uncached generation give the same 256 tokens on the real model, on CPU in float32. The
tests are in `tests/test_cache.py`.

## Results

| Tokens so far | Without cache | With cache | Ratio |
|---|---|---|---|
| 64 | 15.6 ms | 6.7 ms | 2.3 |
| 256 | 34.5 ms | 6.8 ms | 5.1 |
| 512 | 63.3 ms | 6.9 ms | 9.2 |

![Time per token, with and without the cache](../results/2-cache-growth.png)

Without the cache, the time grows with the length of the text. With it, the time hardly changes. At
6.9 ms a step, decoding runs at about 145 tokens a second, against a ceiling of 345 set by memory
bandwidth. So less than half of a step is spent reading weights.
