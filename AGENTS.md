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

- Sources are D2 files in `docs/diagrams/`. GitHub doesn't draw D2, so each one is also committed as
  a light and a dark SVG. When the code a diagram shows changes, update the diagram and its alt text,
  run `scripts.draw_diagrams` and look at both.
- Draw what words explain badly: how parts connect, what happens over time, or what sits where in
  memory. Steps that read well as a list stay a list.
- One idea per diagram, said in its headings.
- Colors carry meaning. Orange is the part to look at, blue is ordinary work, and a dashed outline is
  waste or waiting. They come from `style.d2`, `light.d2` and `dark.d2`. Keep orange to one idea per
  panel.
- In a sequence, replies are dashed arrows (the `reply` class).
- Animate only what moves over time, and give readers who turn motion off a still version, as
  `docs/5-continuous-batching.md` does.
- Keep it under 900 pixels wide, or GitHub shrinks the text.
- Give each source a `title`, and write alt text that says what the diagram shows.

## Commands

```
uv sync
uv run python -m scripts.download_model
uv run python -m scripts.save_reference
uv run pytest                     # everything but the slow tests
uv run pytest -m weights          # the real model, slow tests included: minutes
uv run pytest -m "not weights"    # tiny model only, seconds
uv run ruff check . && uv run ruff format .
uv run --only-group docs python -m scripts.draw_diagrams
```
