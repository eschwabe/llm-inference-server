"""KV cache: keep each token's keys and values so they are computed once.

A cache tells the model three things about a step, in this order: `begin` says where the new tokens
sit and what they may look at, `store` adds one layer's keys and values and returns all it may look
at, and `advance` counts the tokens once every layer has them.
"""

import heapq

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


class SlotCache:
    """One block of memory split into fixed slots, so requests can come and go independently.

    Each slot has its own length. A model step uses a `SlotView`, which covers either one slot
    taking in a prompt or the first few slots each adding one token.
    """

    def __init__(self, model: Qwen3, slots: int, capacity: int):
        self.keys = allocate(model, slots, capacity)
        self.values = allocate(model, slots, capacity)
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

    def one(self, slot: int) -> "SlotView":
        """A step that adds any number of tokens to one slot."""
        return SlotView(self, slot, slot + 1, [slot])

    def many(self, slots: list[int]) -> "SlotView":
        """A step that adds one token to each of these slots. Its rows are slots 0 to the last."""
        return SlotView(self, 0, max(slots) + 1, slots)


class SlotView:
    """Rows `first` to `last` of a SlotCache for one model step. Only `active` slots advance."""

    def __init__(self, cache: SlotCache, first: int, last: int, active: list[int]):
        self.cache, self.first, self.last, self.active = cache, first, last, active

    def begin(self, tokens: int) -> tuple[Tensor, Tensor]:
        cache, device = self.cache, self.cache.keys.device
        end = max(cache.lengths[slot] for slot in self.active) + tokens
        if end > cache.capacity:
            raise ValueError(f"{end} tokens don't fit in a slot of {cache.capacity}")
        self.width = read_width(end, cache.capacity)
        starts = torch.tensor(cache.lengths[self.first : self.last], device=device)
        self.rows = torch.arange(self.first, self.last, device=device)[:, None]
        # An idle row writes too, just past its own end, where its next real token will go.
        self.places = starts[:, None] + torch.arange(tokens, device=device)
        return self.places, look_back(self.places, self.width)

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        keys, values = self.cache.keys[layer], self.cache.values[layer]
        keys[self.rows, :, self.places] = k.transpose(1, 2)
        values[self.rows, :, self.places] = v.transpose(1, 2)
        rows = slice(self.first, self.last)
        return keys[rows, :, : self.width], values[rows, :, : self.width]

    def advance(self, tokens: int) -> None:
        for slot in self.active:
            self.cache.lengths[slot] += tokens
