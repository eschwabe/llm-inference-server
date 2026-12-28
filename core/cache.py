"""KV cache: keep each token's keys and values so they are computed once.

Shapes: L layers, B batch, H key/value heads, T tokens, D values per head.
"""

import heapq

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


class SlotCache:
    """One block of memory split into fixed slots, so requests can come and go independently.

    Each slot has its own length. A model step uses a `SlotView`, which covers either one slot
    taking in a prompt or the first few slots each adding one token.
    """

    def __init__(self, model, slots: int, capacity: int):
        c = model.config
        shape = (c.num_hidden_layers, slots, c.num_key_value_heads, capacity, c.head_dim)
        self.keys = torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.values = torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.capacity = capacity
        self.lengths = [0] * slots
        self.free = list(range(slots))  # kept as a heap

    def take(self) -> int:
        # The lowest free slot, so the slots in use stay packed at the front and decode can run
        # on a plain slice instead of gathering scattered rows.
        return heapq.heappop(self.free)

    def release(self, slot: int) -> None:
        if slot in self.free:
            raise ValueError(f"slot {slot} is already free")
        self.lengths[slot] = 0  # the old contents stay, but nothing can look at them
        heapq.heappush(self.free, slot)

    def prefill(self, slot: int) -> "SlotView":
        return SlotView(self, slot, slot + 1, [slot])

    def decode(self, slots: list[int]) -> "SlotView":
        return SlotView(self, 0, max(slots) + 1, slots)


class SlotView:
    """Rows `first` to `last` of a SlotCache for one model step. Only `active` slots advance."""

    # Reads are rounded up to this many tokens. On Apple GPUs PyTorch prepares each new tensor
    # shape separately, so a read that grew by one token every step would pay for that every step.
    ROUND = 64

    def __init__(self, cache: SlotCache, first: int, last: int, active: list[int]):
        self.cache, self.first, self.last, self.active = cache, first, last, active
        device = cache.keys.device
        self.starts = torch.tensor(cache.lengths[first:last], device=device)
        self.rows = torch.arange(first, last, device=device)

    def positions(self, tokens: int) -> Tensor:
        return self.starts[:, None] + torch.arange(tokens, device=self.starts.device)

    def mask(self, tokens: int) -> Tensor:
        longest = max(self.cache.lengths[self.first : self.last]) + tokens
        self.total = min(-(-longest // self.ROUND) * self.ROUND, self.cache.capacity)
        columns = torch.arange(self.total, device=self.starts.device)
        return (columns <= self.positions(tokens)[:, :, None])[:, None]

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        keys, values = self.cache.keys[layer], self.cache.values[layer]
        if self.last - self.first == 1:
            start = self.cache.lengths[self.first]
            keys[self.first, :, start : start + k.shape[2]] = k[0]
            values[self.first, :, start : start + k.shape[2]] = v[0]
        else:
            # One token a row, each at its own place. An idle row writes too, just past its own
            # end, where the next real token will overwrite it.
            keys[self.rows, :, self.starts] = k[:, :, 0]
            values[self.rows, :, self.starts] = v[:, :, 0]
        rows = slice(self.first, self.last)
        return keys[rows, :, : self.total], values[rows, :, : self.total]

    def advance(self, tokens: int) -> None:
        for slot in self.active:
            self.cache.lengths[slot] += tokens
