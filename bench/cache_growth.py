"""Milestone 2: time per token as the text grows, with and without the cache.

Run: python -m bench.cache_growth
"""

import argparse
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bench.common import RESULTS, best_device, now, save
from core.generate import generate, generate_uncached
from server.weights import load_model, model_dir


def token_times(generator, device: str) -> list[float]:
    """Seconds taken by each token."""
    times, last = [], now(device)
    for _ in generator:
        current = now(device)
        times.append(current - last)
        last = current
    return times


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", default=best_device())
    args.add_argument("--dtype", default="bfloat16")
    args.add_argument("--prompt", type=int, default=16)
    args.add_argument("--tokens", type=int, default=512)
    args.add_argument("--runs", type=int, default=3)
    args = args.parse_args()

    model = load_model(model_dir(), getattr(torch, args.dtype), args.device)
    prompt = torch.randint(1000, 100_000, (args.prompt,)).tolist()
    curves = {}
    for name, method in {"no cache": generate_uncached, "cache": generate}.items():
        token_times(method(model, prompt, 8), args.device)  # warm-up
        runs = [
            token_times(method(model, prompt, args.tokens), args.device) for _ in range(args.runs)
        ]
        curves[name] = [statistics.median(times) for times in zip(*runs, strict=True)]

    lengths = range(args.prompt + 1, args.prompt + args.tokens + 1)
    for name, times in curves.items():
        plt.plot(lengths, [t * 1000 for t in times], label=name)
    plt.xlabel("Tokens so far")
    plt.ylabel("Time for the next token (ms)")
    plt.title("The cache stops each token from repeating the last one's work")
    plt.legend()
    save("2-cache-growth", {**vars(args), "seconds_per_token": curves})
    plt.savefig(RESULTS / "2-cache-growth.png", dpi=150)
    for at in (64, 256, args.tokens):
        a, b = curves["no cache"][at - 1], curves["cache"][at - 1]
        print(f"token {at}: {a * 1000:.1f} ms without, {b * 1000:.1f} ms with, {a / b:.1f}x")


if __name__ == "__main__":
    main()
