"""Milestone 6's evidence: what one model step costs, with no server or scheduler around it.

Run: python -m bench.step_times
"""

import statistics

import torch

from bench.common import arguments, now, save
from core.cache import SlotCache
from core.model import Qwen3
from core.sampler import greedy
from server.weights import load_model, model_dir

BATCHES = [1, 2, 4, 8, 16]
PROMPTS = [64, 256, 512, 1024, 4096]


def step_time(model: Qwen3, view, tokens: torch.Tensor, device: str) -> float:
    start = now(device)
    greedy(model(tokens, view, last_only=True)[:, -1]).tolist()
    return now(device) - start


def decode_time(model: Qwen3, batch: int, device: str, length: int = 512, steps: int = 32) -> float:
    """Median seconds to give each of `batch` requests one token, with `length` tokens cached."""
    cache = SlotCache(model, batch, length + steps)
    cache.lengths = [length] * batch  # zeros are as slow to read as real keys and values
    tokens = torch.zeros((batch, 1), dtype=torch.long, device=device)
    times = [step_time(model, cache.many(range(batch)), tokens, device) for _ in range(steps)]
    return statistics.median(times[2:])


def prefill_time(model: Qwen3, length: int, device: str, runs: int) -> float:
    cache = SlotCache(model, 1, length)
    tokens = torch.randint(0, model.config.vocab_size, (1, length), device=device)
    times = []
    for _ in range(runs + 1):
        cache.lengths = [0]
        times.append(step_time(model, cache.one(0), tokens, device))
    return statistics.median(times[1:])


def main() -> None:
    args = arguments(__doc__).parse_args()
    model = load_model(model_dir(), getattr(torch, args.dtype), args.device)
    decode = {batch: decode_time(model, batch, args.device) for batch in BATCHES}
    prefill = {length: prefill_time(model, length, args.device, args.runs) for length in PROMPTS}
    for batch, seconds in decode.items():
        print(f"decode {batch:4} rows    {seconds * 1000:8.1f} ms {batch / seconds:8.0f} tok/s")
    for length, seconds in prefill.items():
        print(
            f"prefill {length:5} tokens {seconds * 1000:6.1f} ms {length / seconds:8.0f} tokens/s"
        )
    save("6-step-times", {**vars(args), "decode_seconds": decode, "prefill_seconds": prefill})


if __name__ == "__main__":
    main()
