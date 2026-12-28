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
        super().__init__(model.config, len(padding), capacity, model.dtype, model.device)
        self.padding = padding

    def positions(self, tokens: int) -> Tensor:
        # Each row counts from its first real token, just as it would alone.
        return (super().positions(tokens) - self.padding[:, None]).clamp(min=0)

    def mask(self, tokens: int) -> Tensor:
        total = self.length + tokens
        columns = torch.arange(total, device=self.keys.device)
        rows = columns[-tokens:, None]
        real = columns >= self.padding[:, None, None]
        # A token always sees itself, padding included. With nothing to look at, its softmax would
        # divide by zero, and the NaN would spread to the real tokens.
        return ((columns <= rows) & real | (columns == rows))[:, None]
