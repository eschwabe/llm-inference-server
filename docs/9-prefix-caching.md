# 9. Prefix caching

Many requests start with the same system prompt, and the server used to compute it every time. With
`--share-prefixes`, a request that starts like an earlier one reuses its pages and runs only the rest.

## How it works

A token's key and value depend only on the tokens up to it. So two prompts that share their first
1,024 tokens have identical cache contents for that part, and pages make it easy to share.

- **Naming.** Each full page of a prompt gets a name: a hash of its tokens and of the name before it.
  Including the earlier name matters, because the same words after a different start give different
  keys and values.
- **Finding.** A new request looks its pages up from the start and stops at the first miss. What it
  finds counts as already read, and prefill starts from there, just as it does after a chunk.
- **Sharing safely.** Only full pages are shared, and nobody writes to a full page. So requests can
  read the same page at once, and none ever has to be copied.
- **Forgetting.** A page nobody uses is kept until its room is needed. Then the one unused for longest
  goes first.

A page moves between three states:

```mermaid
stateDiagram-v2
    state "Empty" as empty
    state "In use, by one request or more" as used
    state "Kept, with no user" as kept

    [*] --> empty: Server starts
    empty --> used: A request reserves it
    used --> kept: Last user leaves, page has a name
    used --> empty: Last user leaves, page has no name
    kept --> used: A prompt matches, contents reused
    kept --> used: Room is needed, name and contents given up
```

Pages that hold output never get a name, so they always go back to empty.

At least one token of every prompt always runs, because its scores choose the first new token.

## What to expect

With 1,024 shared tokens and 64 new ones, prefill handles 64 tokens instead of 1,088. Time to first
token falls by less than 17 times, though, because every step reads all the weights, however few
tokens it takes. Tokens after the first are no faster.

Matching works in whole pages, so up to 63 shared tokens are computed again. Smaller pages would
waste less and need more bookkeeping.

Reuse also reveals something: a fast first token means someone sent that prefix recently. That is
harmless for one person's server, but a shared one needs to keep its customers' prefixes apart.

## Check

- Output is unchanged, token for token, on the tiny model and the real one, with and without chunks.
- Tests check exactly how many tokens are reused, including for a prompt shifted by one token, which
  must share nothing.
- The 1,000-request test accounts for every page, whether free, in use or kept for later.

## Results

| | Pages | Shared prefixes |
|---|---|---|
| First token, median | 148 ms | 26 ms |
| Tokens per second, shared prompt | 97 | 117 |
| Tokens per second, `mixed` | 429 | 426 |

The first token came 5.8 times sooner. All 15 requests after the first reused the full 1,024 tokens.
Later tokens were no faster, at 8.1 ms each.

When nothing is shared, the bookkeeping cost nothing that can be told apart from noise: the runs with
sharing ranged from 408 to 429 tokens a second.
