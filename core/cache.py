"""KV cache: keep each token's keys and values so they are computed once.

A cache tells the model three things about a step, in this order: `begin` says where the new tokens
sit and what they may look at, `store` adds one layer's keys and values and returns all it may look
at, and `advance` counts the tokens once every layer has them.
"""

import torch
from torch import Tensor

from core.model import Qwen3, look_back

# Reads are rounded up to this many tokens, and the mask hides the rest. On Apple GPUs PyTorch
# prepares each new tensor shape separately, so a read that grew by one token every step would pay
# for that every step.
ROUND = 64


def read_width(tokens: int, capacity: int) -> int:
    return min(-(-tokens // ROUND) * ROUND, capacity)


def allocate(model: Qwen3, rows: int, capacity: int) -> Tensor:
    """Room for keys (or values): [layers, rows, heads, capacity, head_dim]."""
    c = model.config
    shape = (c.num_hidden_layers, rows, c.num_key_value_heads, capacity, c.head_dim)
    return torch.zeros(shape, dtype=model.dtype, device=model.device)


class KVCache:
    """Keys and values for a batch whose rows all have the same length.

    The memory is reserved up front, so adding a token is a small write and never a copy.
    """

    def __init__(self, model: Qwen3, batch: int, capacity: int):
        self.keys = allocate(model, batch, capacity)
        self.values = allocate(model, batch, capacity)
        self.length = 0

    def begin(self, tokens: int) -> tuple[Tensor, Tensor]:
        """Positions [1 or B, T], and a mask [1 or B, 1, T, width] of what each may look at."""
        end = self.length + tokens
        capacity = self.keys.shape[3]
        if end > capacity:
            raise ValueError(f"{end} tokens don't fit in a cache of {capacity}")
        self.width = read_width(end, capacity)
        positions = torch.arange(self.length, end, device=self.keys.device)[None]
        return positions, look_back(positions, self.width)

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Add this step's [B, heads, T, head_dim]. Returns what the mask covers."""
        end = self.length + k.shape[2]
        self.keys[layer, :, :, self.length : end] = k
        self.values[layer, :, :, self.length : end] = v
        return self.keys[layer, :, :, : self.width], self.values[layer, :, :, : self.width]

    def advance(self, tokens: int) -> None:
        self.length += tokens
