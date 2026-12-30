# Working in this repo

A small LLM inference server for Qwen3-0.6B, built to learn why serving latency, throughput and
memory trade off as they do.

## Ground rules

- Agents may write every part of the project, including the engine in `core/`.
- Predictions come before measurements. Don't run a milestone's benchmark until its prediction is
  committed in `PREDICTIONS.md`. An agent's suggestions stand as the predictions until Eric
  reassesses them.
- Keep wrong predictions. Never edit one after its benchmark has run.
- Exact output is checked on CPU in float32. On the GPU, rounding changes with batch shape, so
  compare logits within a tolerance there.
- Each milestone ends with a check that passes or fails, and a one-page note in `docs/`.

## Layout

- `core/`: the engine. It knows nothing about HTTP.
- `server/`: weights, HTTP and streaming.
- `bench/`: load generation, measurement and plots.
- `scripts/`: one-off setup commands.
- `docs/`: a note per milestone, and `architecture.md` for how the parts fit together.

## Diagrams

- Draw them in Mermaid inside the Markdown, and update them when the code they show changes.
- At most 12 nodes. Past that, split the diagram.
- Label every arrow.
- Keep context (what the server talks to) and detail (what is inside a part) in separate diagrams.
- Use `flowchart` with `subgraph` for structure, `sequenceDiagram` for order in time and
  `stateDiagram-v2` for states. No icon packs, because GitHub doesn't load them.
- Put `layout: elk` in the front matter of a flowchart whose arrows branch or join. Viewers without
  ELK fall back to the older layout, so check that the diagram reads well in both.
- Draw a plain chain top to bottom. GitHub's zoom buttons cover the end of a short, wide diagram.

## Commands

```
uv sync
uv run python -m scripts.download_model
uv run python -m scripts.save_reference
uv run pytest                     # everything but the slow tests
uv run pytest -m weights          # the real model, slow tests included: minutes
uv run pytest -m "not weights"    # tiny model only, seconds
uv run ruff check . && uv run ruff format .
```
