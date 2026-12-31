# 7. Chunked prefill

A long prompt no longer has to run in one step. With `--chunk 256`, a step takes at most 256 of its
tokens, and everyone else gets a token between chunks.

## The problem

Milestone 5 runs each prompt whole. While a 4,096-token prompt runs, no other request gets a token,
so every active stream shows one long gap at the same moment. A reader sees the text stop.

## How it works

The cache already allows a prompt to arrive in pieces: a chunk is stored after the last one, and may
look at everything before it. So this milestone changes only the scheduler. A slot can now be half
filled, and the loop alternates between one chunk and one decode step. Only the last chunk gives a
token.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/chunks-dark.svg">
  <img src="diagrams/chunks.svg" alt="Two timelines of active streams and one long prompt. Read whole, the prompt gives the streams one long pause. Read in small chunks, it gives them three short pauses with a token between each, and its own first token comes later.">
</picture>

## The trade

- **Active streams gain.** Their longest gap falls from one whole prefill to one chunk.
- **The long prompt usually pays.** A decode step now sits between its chunks, so with small chunks its
  first token comes later.
- **Chunks have a floor.** Every step reads all the weights, however few tokens it takes. Very small
  chunks spend most of their time on that and cut total throughput.

So small chunks favour smooth streams, and larger ones a fast first token. No size is right for
everyone.

## Check

- Output is unchanged, token for token, with chunks of 7 tokens, on the tiny model and the real one.
- The 1,000-request leak test also passes with chunks, including cancellations halfway through a
  prompt.

## Results

The number to watch is the longest gap, not p99. One freeze gives each stream a single long gap, too
few for the worst 1% to show. Chunking turns it into several shorter ones, which p99 does pick up, so
p99 looks worse while the pause a reader notices gets shorter.

A 4,096-token prompt arriving among eight active streams:

| | Whole prompt | Chunks of 1,024 | Chunks of 256 |
|---|---|---|---|
| Longest gap | 811 ms | 228 ms | 88 ms |
| p99 gap | 31 ms | 167 ms | 72 ms |
| Long prompt's first token | 0.80 s | 0.72 s | 0.96 s |
| Tokens per second | 361 | 366 | 351 |

Chunks of 256 made the longest gap 9 times shorter, not 16, because each gap also holds a decode step
and later chunks look back at more tokens. The price was a first token 0.16 s later.

Chunks of 1,024 beat the whole prompt on everything but p99, even on the long prompt's own first
token. Reading 4,096 tokens in one step takes 6 times as long as reading 1,024, so four chunks finish
sooner despite the decode steps between them.

On the `mixed` workload, where no prompt is longer than 1,024 tokens, chunks of 256 cost 5% of
throughput and cut the longest gap from 155 to 63 ms.
