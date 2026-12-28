"""Generate one request at a time, with and without the cache."""

from collections.abc import Iterator

import torch

from core.cache import KVCache
from core.model import Qwen3
from core.sampler import greedy


def generate_uncached(model: Qwen3, prompt: list[int], max_tokens: int) -> Iterator[int]:
    """Run the whole sequence again for every new token."""
    tokens = list(prompt)
    for _ in range(max_tokens):
        logits = model(torch.tensor([tokens], device=model.device), last_only=True)
        tokens.append(int(greedy(logits[:, -1])))
        yield tokens[-1]


def generate(model: Qwen3, prompt: list[int], max_tokens: int) -> Iterator[int]:
    """Run the prompt once (prefill), then one new token at a time (decode)."""
    # The last token is never fed back, so it needs no room in the cache.
    capacity = len(prompt) + max_tokens - 1
    cache = KVCache(model.config, 1, capacity, model.dtype, model.device)
    step = prompt
    for _ in range(max_tokens):
        logits = model(torch.tensor([step], device=model.device), cache, last_only=True)
        token = int(greedy(logits[:, -1]))
        yield token
        step = [token]
