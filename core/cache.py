"""KV cache: keep each token's keys and values so they are computed once.

Shapes: L layers, B batch, H key/value heads, T tokens, D values per head.
"""

import torch
from torch import Tensor

from core.model import Config, causal_mask


class KVCache:
    """Keys and values for a batch whose sequences all have the same length.

    The memory is reserved up front, so adding a token is a small write and never a copy.
    """

    def __init__(self, config: Config, batch: int, capacity: int, dtype, device):
        c = config
        shape = (c.num_hidden_layers, batch, c.num_key_value_heads, capacity, c.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.capacity = capacity
        self.length = 0

    def positions(self, tokens: int) -> Tensor:
        """Where the next tokens sit in their text: [1 or B, T]."""
        return torch.arange(self.length, self.length + tokens, device=self.keys.device)[None]

    def mask(self, tokens: int) -> Tensor | None:
        """What the next tokens may look at. None means everything."""
        return causal_mask(tokens, self.length + tokens, self.keys.device)

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Add this step's [B, H, T, D] and return everything the layer has seen so far."""
        end = self.length + k.shape[2]
        self.keys[layer, :, :, self.length : end] = k
        self.values[layer, :, :, self.length : end] = v
        return self.keys[layer, :, :, :end], self.values[layer, :, :, :end]

    def advance(self, tokens: int) -> None:
        """Count a step's tokens, once every layer has stored them."""
        self.length += tokens
