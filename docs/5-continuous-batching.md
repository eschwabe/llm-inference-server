# 5. Continuous batching

Requests now join and leave between model steps. A finished request's place goes to the next one in
the queue at once, instead of sitting idle until the whole group is done.

## How it works

`SlotCache` reserves one block of memory with 16 fixed slots, and each slot has its own length. The
engine loop does one thing per step:

1. Give back the slots of finished and cancelled requests.
2. If someone is waiting and a slot is free, run that request's whole prompt.
3. Otherwise, make one token for every request that has a slot.

Rows of different lengths can share a step because each row has its own position and its own mask.
Nothing is padded: a row's tokens start at column 0 of its slot, and the mask hides what lies beyond
its length, including anything the slot's last owner left there.

Two choices keep the step cheap:

- **New requests take the lowest free slot.** The slots in use stay packed at the front, so decode
  reads a plain slice of memory instead of copying scattered rows.
- **Reads are rounded up to 64 tokens.** On Apple GPUs PyTorch prepares each new tensor shape
  separately, and an exact read would have a new shape at every step.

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

Not measured yet. Run `python -m bench.loadgen mixed` against `--scheduler static` and
`--scheduler continuous`, then `python -m bench.loadgen interruption`.
