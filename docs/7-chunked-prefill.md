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

## The trade

- **Active streams gain.** Their longest gap falls from one whole prefill to one chunk.
- **The long prompt pays.** A decode step now sits between its chunks, so its first token comes later.
- **Chunks have a floor.** Every step reads all the weights, however few tokens it takes. Very small
  chunks spend most of their time on that and cut total throughput.

So the chunk size sets the balance between smooth streams and a fast first token. Neither end is
right for everyone.

## Check

- Output is unchanged, token for token, with chunks of 7 tokens, on the tiny model and the real one.
- The 1,000-request leak test also passes with chunks, including cancellations halfway through a
  prompt.

## Results

The number to watch is the longest gap, not p99. One freeze gives each stream a single long gap, too
few for the worst 1% to show. Chunking turns it into several shorter ones, which p99 does pick up, so
p99 can look worse while the pause a reader notices gets shorter.

Not measured yet. `python -m bench.run chunked` compares whole prompts with chunks of 256 and 1,024.
