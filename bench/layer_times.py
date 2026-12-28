"""Milestone 1: where does a forward pass spend its time? Run: python -m bench.layer_times"""

import argparse
import statistics

import torch

from bench.common import best_device, now, save
from server.weights import load_model, model_dir

PARTS = ["attention", "feed_forward", "norm", "logits"]


def measure(model, tokens: torch.Tensor, device: str) -> dict[str, float]:
    """Seconds spent in each kind of layer during one forward pass."""
    spent = dict.fromkeys(PARTS, 0.0)
    running = []  # Attention calls norm, so a part must not count the time of a part inside it.

    def timed(name, call):
        def wrapper(*args, **kwargs):
            start = now(device)
            running.append(0.0)
            result = call(*args, **kwargs)
            total = now(device) - start
            spent[name] += total - running.pop()
            if running:
                running[-1] += total
            return result

        return wrapper

    for name in PARTS:
        setattr(model, name, timed(name, getattr(model, name)))
    try:
        model(tokens)
    finally:
        for name in PARTS:
            delattr(model, name)
    return spent


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", default=best_device())
    args.add_argument("--dtype", default="bfloat16")
    args.add_argument("--tokens", type=int, default=512)
    args.add_argument("--runs", type=int, default=5)
    args = args.parse_args()

    model = load_model(model_dir(), getattr(torch, args.dtype), args.device)
    tokens = torch.randint(1000, 100_000, (1, args.tokens), device=args.device)
    measure(model, tokens, args.device)  # warm-up
    start = now(args.device)
    model(tokens)
    whole = now(args.device) - start
    runs = [measure(model, tokens, args.device) for _ in range(args.runs)]
    parts = {name: statistics.median(run[name] for run in runs) for name in PARTS}
    total = sum(parts.values())
    for name, seconds in sorted(parts.items(), key=lambda item: -item[1]):
        print(f"{name:13} {seconds * 1000:8.1f} ms  {seconds / total:5.0%}")
    print(f"timed apart {total * 1000:.1f} ms, together {whole * 1000:.1f} ms")
    save("1-layer-times", {**vars(args), "seconds": parts, "whole_pass_seconds": whole})


if __name__ == "__main__":
    main()
