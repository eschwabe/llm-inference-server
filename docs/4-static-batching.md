# 4. Static batching

The server takes up to 16 waiting requests, lines them up and runs them as one group until the
longest one finishes.

## Why batching pays

Each decode step reads all 1.19 GB of weights whether it makes one token or sixteen. With 16 rows,
the same read makes 16 tokens. Throughput climbs almost for free until the arithmetic for all the
rows takes longer than reading the weights.

## How it works

A batch is a rectangle, and prompts have different lengths, so `core/batch.py` pads the short ones.

- **Padding goes on the left.** Every row's newest token is then in the last column, so all rows can
  share one cache length.
- **Each row counts positions from its first real token.** Otherwise the rotary angles would differ
  from those it would get alone.
- **A mask hides the padding.** One trap: a padding token that may look at nothing gives attention a
  division by zero, and the NaN spreads. So every token may look at itself.

## What it wastes

- **Finished rows.** A request that wants 16 tokens, grouped with one that wants 512, leaves its row
  idle for 496 steps. The server counts this at `/stats`: idle share = 1 − `useful` ÷ `slots`,
  which also counts places that were never filled.
- **Padding.** Short prompts are padded to the longest in the group, and that work is thrown away.
- **Waiting.** A request that arrives just after a group starts waits for the whole group.

## Check

Batched output matches single-request output, token for token, on CPU in float32, for the tiny model
and for the real one. The tests are in `tests/test_scheduler.py`.

## Results

On the `mixed` workload, 57% of the slots sat idle, and the server made 363 tokens a second.

The prediction was 45%, for groups that are always full. That part holds: 64 requests in four full
groups would leave 44% idle. But a group starts with whoever is waiting. The first held one request
and the second four or five, so the requests took six groups. Waiting to fill a group would waste
fewer slots and make the first requests wait longer.

The queue shows the other cost. Half the requests waited more than 11.9 s for their first token.
