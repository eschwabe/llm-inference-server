"""Run prompts of different lengths together."""

import torch
from torch import Tensor

from core.cache import KVCache
from core.model import Qwen3


def pad(prompts: list[list[int]], device) -> tuple[Tensor, Tensor]:
    """Line prompts up on the right: tokens [B, T], and how much padding each row has [B].

    Padding goes on the left so that every row's newest token is in the last column.
    """
    longest = max(map(len, prompts))
    rows = [[0] * (longest - len(prompt)) + prompt for prompt in prompts]
    padding = [longest - len(prompt) for prompt in prompts]
    return torch.tensor(rows, device=device), torch.tensor(padding, device=device)


class PaddedCache(KVCache):
    """A cache for left-padded rows. Padding is stored like any token, but nobody looks at it."""

    def __init__(self, model: Qwen3, padding: Tensor, capacity: int):
        super().__init__(model, len(padding), capacity)
        self.padding = padding[:, None]  # [B, 1]

    def begin(self, tokens: int) -> tuple[Tensor, Tensor]:
        places, mask = super().begin(tokens)
        columns = torch.arange(self.width, device=places.device)
        real = columns >= self.padding
        # A token always sees itself, padding included. With nothing to look at, its softmax would
        # divide by zero, and the NaN would spread to the real tokens.
        itself = columns == places[..., None]
        # Each row counts from its first real token, just as it would alone.
        return (places - self.padding).clamp(min=0), mask & real[:, None, None] | itself
