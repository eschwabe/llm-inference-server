# Predictions

Each one is written before its benchmark runs, and stays as written even when it turns out wrong.
Give a number and a reason. The "suggested starting point" comes from an agent: it shows a way to
reason about the question and may be wrong. For now the suggestions stand as the predictions, at
Eric's request.

Two numbers do most of the work:

- One decode step reads about 1.19 GB of weights, so one request can't decode faster than
  memory bandwidth ÷ 1.19 GB. At 100 GB/s that is 84 tokens a second; at 400 GB/s it is 336.
- The KV cache takes 112 KiB per token.

## 1. Forward pass

**Question:** Which layer type takes most of the time for a 512-token prompt: attention,
feed-forward, normalization or the output layer? What share?

**Suggested starting point:** Feed-forward, about half. Each layer's feed-forward weights hold 9.4M
values against 4.7M for attention, so it does about twice the multiplication. Attention also
compares every token with every other, but at 512 tokens that adds little.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## 2. KV cache

**Question:** How does the time per token grow with length, with and without the cache? What is the
ratio between them at 256 tokens?

**Suggested starting point:** Without the cache each step repeats the whole sequence, so time per
token grows in a straight line, after a flat start while the GPU still has compute to spare. With
the cache it stays almost flat. Guess 5 to 15 times apart at 256 tokens.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## 3. Streaming server

**Question:** With 8 simultaneous requests served one at a time, what is the last one's time to
first token?

**Suggested starting point:** Seven full requests, plus one prefill. With 512 tokens in and 128 out,
that is 7 × (prefill + 128 ÷ decode speed) + prefill. At 60 tokens a second and 0.2 s to prefill, it
comes to about 16.5 s.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## 4. Static batching

**Question:** With output lengths from 16 to 512 tokens, what share of batch slots sits idle?

**Suggested starting point:** A group runs until its longest request finishes. For lengths spread
evenly over 16 to 512, the average is 264 and the longest of 16 is about 483, so about 45% of slots
are idle.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## 5. Continuous batching

**Question:** On the mixed workload, how much does throughput improve over static batching? What
happens to active streams when a long prompt arrives?

**Suggested starting point:** If 45% of slots were idle, filling them gives at most 1 ÷ 0.55, or 1.8
times. Expect less, perhaps 1.4 times, because each arrival's prefill stops everyone else. A
4,096-token prompt should freeze the active streams for its whole prefill, perhaps 1 to 3 seconds.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## 6. Comparison with vllm-metal

**Question:** How large is the gap with one request at a time, and with 16 at once? Why?

**Suggested starting point:** vllm-metal 1.5 times faster for one request, which is mostly MLX
against PyTorch. At 16, perhaps 2 to 3 times faster, where the extra comes from batching and
scheduling.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## Stretch: chunked prefill

**Question:** With a 4,096-token prompt arriving mid-stream, what happens to p99 inter-token latency
for the others, and to the long prompt's own time to first token?

**Suggested starting point:** With 256-token chunks, the worst gap falls from one full prefill to
about one chunk, near 16 times shorter. The long prompt's first token comes later, since 16 decode
steps now sit between its chunks.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## Stretch: paged KV cache

**Question:** In the same memory, how many more requests fit on the mixed workload? What does it
cost in speed?

**Suggested starting point:** Slots reserve the 1,536-token maximum, while a mixed request uses
about 800 at most, so about 1.9 times as many should fit. Plain PyTorch has to copy pages together
at each step, so expect decode to be 10% to 40% slower.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_

## Stretch: prefix caching

**Question:** When requests share a 1,024-token system prompt followed by 64 of their own tokens,
how much does time to first token fall?

**Suggested starting point:** Only 64 of 1,088 tokens are left to process, but a small prefill has a
fixed cost of about one decode step. Guess 5 to 10 times faster rather than 17.

**Prediction:** The suggested starting point above, by an agent. Eric will reassess it once everything is
built.

**Result:** _not measured_
