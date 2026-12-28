"""KV cache: keep each token's keys and values so they are computed once.

A cache tells the model three things about a step, in this order: `begin` says where the new tokens
sit and what they may look at, `store` adds one layer's keys and values and returns all it may look
at, and `advance` counts the tokens once every layer has them.
"""

import hashlib
import heapq
import itertools
from array import array
from collections import OrderedDict

import torch
from torch import Tensor

from core.model import Qwen3, look_back
from core.request import Request

# Reads are rounded up to this many tokens, and the mask hides the rest. On Apple GPUs PyTorch
# prepares each new tensor shape separately, so a read that grew by one token every step would pay
# for that every step.
ROUND = 64


def pages_for(tokens: int) -> int:
    """How many blocks of ROUND tokens it takes to hold this many."""
    return -(-tokens // ROUND)


def read_width(tokens: int, capacity: int) -> int:
    return min(pages_for(tokens) * ROUND, capacity)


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

    def take(self, request: Request) -> int | None:
        """Reserve room for a request. None means it has to wait."""
        if not self.free:
            return None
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
        return SlotView(self, range(slot, slot + 1), [slot])

    def many(self, slots: list[int]) -> "SlotView":
        """A step that adds one token to each of these slots. Its rows are slots 0 to the last."""
        return SlotView(self, range(max(slots) + 1), slots)


class SlotView:
    """Neighbouring slots, one a row, for one model step. Only `active` ones advance."""

    def __init__(self, cache: SlotCache, rows: range, active: list[int]):
        self.cache, self.rows, self.active = cache, rows, active

    def begin(self, tokens: int) -> tuple[Tensor, Tensor]:
        cache, device = self.cache, self.cache.keys.device
        end = max(cache.lengths[slot] for slot in self.active) + tokens
        if end > cache.capacity:
            raise ValueError(f"{end} tokens don't fit in a slot of {cache.capacity}")
        self.width = read_width(end, cache.capacity)
        starts = torch.tensor([cache.lengths[slot] for slot in self.rows], device=device)
        self.index = torch.arange(len(self.rows), device=device)[:, None] + self.rows.start
        # An idle row writes too, just past its own end, where its next real token will go.
        self.places = starts[:, None] + torch.arange(tokens, device=device)
        return self.places, look_back(self.places, self.width)

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        keys, values = self.cache.keys[layer], self.cache.values[layer]
        keys[self.index, :, self.places] = k.transpose(1, 2)
        values[self.index, :, self.places] = v.transpose(1, 2)
        rows = slice(self.rows.start, self.rows.stop)
        return keys[rows, :, : self.width], values[rows, :, : self.width]

    def advance(self, tokens: int) -> None:
        for slot in self.active:
            self.cache.lengths[slot] += tokens


def page_names(request: Request) -> list[bytes]:
    """A name for the prompt up to the end of each of its full pages.

    Each name also covers everything before its page, because the same tokens give different keys
    and values after a different start. The names are kept on the request, because one that waits
    is asked for them at every step.
    """
    if request.page_names is None:
        request.page_names, name = [], b""
        for end in range(ROUND, len(request.prompt) + 1, ROUND):
            page = array("q", request.prompt[end - ROUND : end]).tobytes()
            name = hashlib.sha256(name + page).digest()
            request.page_names.append(name)
    return request.page_names


class PagedCache:
    """Memory split into small pages, which each request takes only as many of as it needs.

    A request's pages can lie anywhere, so a step first copies them side by side. That copy is the
    price of the memory saved. Servers with their own GPU kernels, vllm-metal among them, avoid it
    by reading the pages where they lie.

    With `share`, prompts that start the same way use the same pages for that part and skip
    computing it. Only full pages are shared, and nobody writes to a full page, so no copy is
    needed. A page nobody uses any more is kept until its room is needed.
    """

    def __init__(self, model: Qwen3, tokens: int, share: bool = False):
        pages = tokens // ROUND
        self.capacity = pages * ROUND
        self.keys = allocate(model, pages, ROUND)
        self.values = allocate(model, pages, ROUND)
        # Pages without a user, the first to give up first: empty ones, then the longest unused.
        self.free = OrderedDict.fromkeys(range(pages))
        self.pages: dict[int, list[int]] = {}  # by owner
        self.lengths: dict[int, int] = {}
        self.names = itertools.count()

        self.share = share
        self.users = [0] * pages
        self.known: dict[bytes, int] = {}  # which page holds a prefix's last tokens
        self.prefix_of: dict[int, bytes] = {}  # the same, by page
        self.prefixes: dict[int, list[bytes]] = {}  # each owner's prompt, page by page

    def take(self, request: Request) -> int | None:
        """Reserve every page a request can come to need. None means it has to wait.

        Reserving up front means a request that has started can always finish. Real servers reserve
        less, fit more, and have to push a request out again when they guess wrong.
        """
        prefixes = page_names(request) if self.share else []
        shared = []
        # The last token always runs, because its scores choose the first new one.
        for prefix in prefixes[: (len(request.prompt) - 1) // ROUND]:
            if prefix not in self.known:
                break
            shared.append(self.known[prefix])

        needed = pages_for(request.length) - len(shared)
        if needed > len(self.free) - sum(page in self.free for page in shared):
            return None
        for page in shared:
            self.free.pop(page, None)
        pages = shared + [self.empty_page() for _ in range(needed)]
        for page in pages:
            self.users[page] += 1
        owner = next(self.names)
        self.pages[owner] = pages
        self.prefixes[owner] = prefixes
        self.lengths[owner] = len(shared) * ROUND
        return owner

    def empty_page(self) -> int:
        page, _ = self.free.popitem(last=False)
        if page in self.prefix_of:
            del self.known[self.prefix_of.pop(page)]
        return page

    def release(self, owner: int) -> None:
        # Last page first, so that a prefix is given up from its end. Without its start, the rest
        # could never be found.
        for page in reversed(self.pages.pop(owner)):
            self.users[page] -= 1
            if self.users[page] == 0:
                self.free[page] = None
                if page not in self.prefix_of:
                    self.free.move_to_end(page, last=False)
        del self.lengths[owner], self.prefixes[owner]

    def advance(self, owner: int, tokens: int) -> None:
        """Count new tokens, and let others share the prompt pages they filled."""
        before = self.lengths[owner]
        self.lengths[owner] = after = before + tokens
        prefixes = self.prefixes[owner]
        for i in range(before // ROUND, min(after // ROUND, len(prefixes))):
            if prefixes[i] not in self.known:
                page = self.pages[owner][i]
                self.known[prefixes[i]] = page
                self.prefix_of[page] = prefixes[i]

    def one(self, owner: int) -> "PagedView":
        return PagedView(self, [owner])

    def many(self, owners: list[int]) -> "PagedView":
        return PagedView(self, owners)


class PagedView:
    """The pages of a few requests, one request a row, for one model step."""

    def __init__(self, cache: PagedCache, owners: list[int]):
        self.cache, self.rows = cache, owners

    def begin(self, tokens: int) -> tuple[Tensor, Tensor]:
        cache, device = self.cache, self.cache.keys.device
        starts = [cache.lengths[owner] for owner in self.rows]
        for owner, start in zip(self.rows, starts, strict=True):
            if start + tokens > len(cache.pages[owner]) * ROUND:
                raise ValueError(f"{start + tokens} tokens don't fit in the pages reserved")
        count = pages_for(max(starts) + tokens)
        # Shorter rows are filled up with page 0, which their mask hides.
        table = [(cache.pages[owner][:count] + [0] * count)[:count] for owner in self.rows]
        table = torch.tensor(table, device=device)
        places = torch.tensor(starts, device=device)[:, None] + torch.arange(tokens, device=device)
        self.into = table.gather(1, places // ROUND), places % ROUND
        # Each head's part of a page is one run of memory. List them in the order attention reads.
        heads = cache.keys.shape[2]
        runs = table[:, None] * heads + torch.arange(heads, device=device)[None, :, None]
        self.runs = runs.flatten()
        return places, look_back(places, count * ROUND)

    def store(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        return self._store(self.cache.keys[layer], k), self._store(self.cache.values[layer], v)

    def _store(self, pool: Tensor, new: Tensor) -> Tensor:
        page, offset = self.into
        pool[page, :, offset] = new.transpose(1, 2)
        # On Apple GPUs PyTorch's `index_select` copies whole runs, eight bytes at a time. Plain
        # indexing looks up every single number.
        heads, size = pool.shape[1], pool.shape[3]
        copied = pool.flatten(0, 1).index_select(0, self.runs)
        return copied.view(len(self.rows), heads, -1, size)

    def advance(self, tokens: int) -> None:
        for owner in self.rows:
            self.cache.advance(owner, tokens)
