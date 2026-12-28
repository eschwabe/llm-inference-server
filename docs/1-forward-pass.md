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
arithmetic, so memory bandwidth is the limit. Nearly every later trade-off comes from that
difference.

## Check

On CPU in float32, the largest difference from `transformers` over five prompts is 0.00006, against
a limit of 0.001. The test is `tests/test_model.py`.

## Results

Not measured yet. `python -m bench.layer_times` runs once the prediction is committed. It waits for
the GPU after every layer to time each one, which slows the pass down, so it also prints the time
for an untouched pass.
