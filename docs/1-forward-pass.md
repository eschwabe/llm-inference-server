# 1. Forward pass

`core/model.py` turns a list of token IDs into a score for every possible next token. It is about
150 lines, and every later milestone calls it.

## How it works

A token starts as a row of 1,024 numbers looked up in the embedding table. That row passes through
28 layers. Each layer adds two things to it:

1. **Attention** lets the token gather information from earlier tokens. The token's *query* is
   compared with every earlier token's *key*, and the scores decide how much of each *value* to mix
   in.
2. **Feed-forward** transforms each token on its own.

Then the row is compared with every row of the embedding table, which gives 151,936 scores. Qwen3
uses the same table for input and output, so the file's separate output layer is a copy and the
loader drops it.

The whole pass:

```mermaid
flowchart LR
    ids["Token IDs"] -->|"look up"| embedding["Embedding<br/>table"]
    embedding -->|"one row per token"| layers["28 layers"]
    layers -->|"final rows"| again["RMSNorm, then<br/>embedding table again"]
    again -->|"compare"| scores["151,936<br/>scores"]
```

Inside one layer, the row itself skips ahead to each **add**, so each part only adds to it:

```mermaid
---
config:
  layout: elk
---
flowchart TB
    before["Row from the layer before"] -->|"copy"| prepare["RMSNorm, then make<br/>query, key and value"]
    prepare -->|"new key and value"| cache[("KV cache<br/>from milestone 2")]
    prepare -->|"query"| attention["Attention"]
    cache -->|"all keys and values so far"| attention
    attention -->|"change to the row"| add1(("add"))
    before -->|"row, unchanged"| add1
    add1 -->|"copy"| ff["RMSNorm, then<br/>feed-forward"]
    ff -->|"change to the row"| add2(("add"))
    add1 -->|"row, unchanged"| add2
    add2 -->|"new row"| after["Next layer"]
```

Four details distinguish Qwen3 from a textbook transformer:

- **RMSNorm** rescales each vector before each step, so values don't grow layer by layer. It is done
  in float32 even when the model is in bfloat16, because squaring loses precision.
- **Rotary positions** turn each query and key by an angle that depends on its position. The dot
  product of two rotated vectors depends only on how far apart they are. Without this, attention
  couldn't tell word order.
- **Grouped-query attention** gives 16 query heads only 8 key and value heads. Two query heads share
  each pair, which halves the KV cache in milestone 2.
- **Query and key normalization** is an extra RMSNorm on each head, which Qwen3 adds to keep
  attention scores in range.

## Why it matters for serving

Reading a prompt handles all its tokens in one pass, so the GPU has plenty to do and compute is the
limit. Generating one token still reads all 1.19 GB of weights but does only one token's worth of
arithmetic, so memory bandwidth sets the ceiling. Nearly every later trade-off comes from that
difference.

## Check

On CPU in float32, the largest difference from `transformers` over five prompts is 0.00006, against
a limit of 0.001. The test is `tests/test_model.py`.

## Results

A 512-token prompt, on the benchmark Mac:

| Part | Time | Share |
|---|---|---|
| Attention | 42.9 ms | 37% |
| Feed-forward | 32.6 ms | 28% |
| Normalization | 24.7 ms | 21% |
| Output layer | 17.1 ms | 15% |

`python -m bench.layer_times` waits for the GPU after every layer to time each one. That slows the
pass from 78 to 117 ms, so read the shares as a rough guide.

The prediction counted weights and put feed-forward first. That missed two things. Attention costs
more than its weights suggest: it leads even with normalization left out. And normalization has
almost no weights, yet takes time, because it runs over every value several times per layer, in
float32. Its share is probably too high here, since it is the part timed most often.
