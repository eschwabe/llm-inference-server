# 5. Continuous batching

Requests now join and leave between model steps. A finished request's place goes to the next one in
the queue at once, instead of sitting idle until the whole group is done.

## How it works

`SlotCache` reserves one block of memory with 16 fixed slots, and each slot has its own length. The
engine loop does one thing per step:

1. Give back the slots of finished and cancelled requests.
2. If someone is waiting and a slot is free, run that request's whole prompt.
3. Otherwise, make one token for every request that has a slot.

Steps 2 and 3 take turns when both have work, so a steady stream of new prompts slows the active
requests but can't stop them.

```mermaid
---
config:
  layout: elk
---
flowchart TB
    free["Drop cancelled requests, free the slots of finished ones"]
    admit["Give the first in the queue a slot, if one is free and no prompt is pending"]
    pending{"Is a prompt pending?"}
    turn{"Is it the prompt's turn, or is nobody decoding?"}
    active{"Is anyone<br/>decoding?"}
    prefill["Prefill:<br/>run the prompt"]
    decode["Decode: one token for every request past its prompt"]
    idle(["Nothing to do:<br/>wait for a request"])

    free -->|"then"| admit
    admit -->|"then"| pending
    pending -->|"yes"| turn
    pending -->|"no"| active
    turn -->|"yes"| prefill
    turn -->|"no"| decode
    active -->|"yes"| decode
    active -->|"no"| idle
```

A pending prompt is one that has a slot but hasn't been run yet.

Rows of different lengths can share a step because each row has its own position and its own mask.
Nothing is padded: a row's tokens start at column 0 of its slot, and the mask hides what lies beyond
its length, including anything the slot's last owner left there.

One choice keeps the step cheap: new requests take the lowest free slot. The slots in use stay
packed at the front, so decode reads a plain slice of memory instead of copying scattered rows.

## What it still costs

- **Prefill stops everyone.** While one prompt runs, no other request gets a token. A 4,096-token
  prompt shows up as one long gap in every active stream. The chunked prefill stretch goal is about
  this gap.
- **Fixed slots waste memory.** Every slot reserves room for the longest request allowed. At 4,608
  tokens, 16 slots take 8.5 GB. The paged cache stretch goal is about this waste.

## Check

- Output matches single-request output on CPU in float32, for the tiny model and the real one.
- 1,000 requests with random arrivals, lengths and cancellations leak no slots. The test checks the
  slots after every step, and checks that no request saw another's leftovers.

## Results

The `mixed` workload, with 64 requests arriving over 14 seconds:

| | Static | Continuous |
|---|---|---|
| Tokens per second | 363 | 554 |
| Idle slots | 57% | 29% |
| First token, median | 11.9 s | 3.8 s |
| Gap between tokens, median | 17.6 ms | 20.0 ms |
| Longest gap | 31 ms | 155 ms |

Throughput rose 1.53 times, and the first token came 3 times sooner. The streams pay for it: they
now pause whenever someone else's prompt runs.

The remaining idle slots are mostly at the start of the run, before 16 requests have arrived, and at
the end, when fewer than 16 are left. In the `interruption` workload, a 4,096-token prompt froze
eight active streams for 0.81 s.
