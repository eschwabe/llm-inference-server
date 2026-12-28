"""Milestone 6's evidence: what one model step costs, with no server or scheduler around it.

Run: python -m bench.step_times
"""

import statistics

import torch

from bench.common import arguments, now, save
from core.cache import ROUND, PagedCache, SlotCache, pages_for
from core.model import Qwen3
from core.request import Request
from core.sampler import greedy
from server.weights import load_model, model_dir

BATCHES = [1, 2, 4, 8, 16]
PROMPTS = [64, 256, 512, 1024, 4096]


def step_time(model: Qwen3, view, tokens: torch.Tensor, device: str) -> float:
    start = now(device)
    greedy(model(tokens, view, last_only=True)[:, -1]).tolist()
    return now(device) - start


def decode_time(
    model: Qwen3, batch: int, device: str, length: int = 512, steps: int = 32, paged: bool = False
) -> float:
    """Median seconds to give each of `batch` requests one token, with `length` tokens cached."""
    room = pages_for(length + steps) * ROUND
    cache = PagedCache(model, batch * room) if paged else SlotCache(model, batch, room)
    places = [cache.take(Request([0] * length, steps + 1)) for _ in range(batch)]
    for place in places:
        cache.lengths[place] = length  # zeros are as slow to read as real keys and values
    tokens = torch.zeros((batch, 1), dtype=torch.long, device=device)
    times = [step_time(model, cache.many(places), tokens, device) for _ in range(steps)]
    return statistics.median(times[2:])


def prefill_time(model: Qwen3, length: int, device: str, runs: int) -> tuple[float, float]:
    """Seconds to run a prompt of a length the GPU hasn't seen yet, then the median after that."""
    cache = SlotCache(model, 1, length)
    tokens = torch.randint(0, model.config.vocab_size, (1, length), device=device)
    times = []
    for _ in range(runs + 1):
        cache.lengths = [0]
        times.append(step_time(model, cache.one(0), tokens, device))
    return times[0], statistics.median(times[1:])


def main() -> None:
    parser = arguments(__doc__)
    parser.add_argument("--paged", action="store_true", help="compare slots with pages instead")
    args = parser.parse_args()
    model = load_model(model_dir(), getattr(torch, args.dtype), args.device)

    def decode(paged: bool) -> dict[int, float]:
        times = {batch: decode_time(model, batch, args.device, paged=paged) for batch in BATCHES}
        for batch, seconds in times.items():
            rate = f"{batch / seconds:8.0f} tok/s"
            print(f"decode {batch:4} rows {seconds * 1000:9.1f} ms {rate}{', paged' * paged}")
        return times

    if args.paged:
        times = {"slots_decode_seconds": decode(False), "paged_decode_seconds": decode(True)}
        save("8-step-times", {**vars(args), **times})
        return

    times = {"decode_seconds": decode(False)}
    prefill_time(model, 100, args.device, 1)  # so the first length doesn't pay for start-up
    prefill = {length: prefill_time(model, length, args.device, args.runs) for length in PROMPTS}
    for length, (first, seconds) in prefill.items():
        rate = f"{length / seconds:8.0f} tok/s"
        print(
            f"prefill {length:5} tokens {seconds * 1000:6.1f} ms {rate}, first {first * 1000:.1f}"
        )
    times["prefill_first_then_median_seconds"] = prefill
    save("6-step-times", {**vars(args), **times})


if __name__ == "__main__":
    main()
