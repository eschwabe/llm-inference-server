"""Decide which requests the next model step works on.

A scheduler is used from one thread. `step` does one pass of the engine loop: retire finished
requests, admit waiting ones, run the model once, and hand each new token to its request.
"""

from collections import Counter, deque

import torch

from core.batch import PaddedCache, pad
from core.cache import KVCache, SlotCache
from core.model import Qwen3
from core.request import Request, State
from core.sampler import choose


class Scheduler:
    """What every scheduling policy shares: a first come, first served queue."""

    def __init__(self, model: Qwen3, max_length: int, batch: int = 1):
        self.model = model
        self.max_length = max_length
        self.batch = batch
        # Decode work so far: `steps` run, `rows` computed over all steps, and `useful` rows that
        # gave a token somebody was waiting for.
        self.stats = Counter(steps=0, rows=0, useful=0)
        self.waiting: deque[Request] = deque()

    def submit(self, request: Request) -> None:
        if not request.prompt or request.max_tokens < 1:
            raise ValueError("a request needs a prompt and room for at least one token")
        if request.length > self.max_length:
            raise ValueError(f"prompt and output need {request.length} of {self.max_length} tokens")
        self.waiting.append(request)

    def step(self) -> bool:
        """Do one step of work. False means there was nothing to do."""
        raise NotImplementedError

    def running(self) -> list[Request]:
        """Requests that have left the queue and aren't finished."""
        raise NotImplementedError

    def drop_cancelled(self) -> None:
        """Finish requests that were cancelled before they started."""
        for request in [r for r in self.waiting if r.cancelled]:
            self.waiting.remove(request)
            request.finish("cancelled")

    def fail_all(self) -> None:
        for request in [*self.running(), *self.waiting]:
            request.finish("error")
        self.waiting.clear()


class SerialScheduler(Scheduler):
    """One request at a time, start to finish."""

    current: Request | None = None
    cache: KVCache | None = None

    def running(self) -> list[Request]:
        return [self.current] if self.current else []

    def step(self) -> bool:
        self.drop_cancelled()
        if self.current and self.current.cancelled:
            self.current.finish("cancelled")
        if self.current and self.current.finished:
            self.current = self.cache = None
        if not self.current:
            if not self.waiting:
                return False
            self.current = self.waiting.popleft()
            self.current.state = State.PREFILLING
            self.cache = KVCache(
                self.model.config, 1, self.current.length, self.model.dtype, self.model.device
            )

        request = self.current
        if request.output:
            self.stats.update(steps=1, rows=1, useful=1)
        new = request.output[-1:] or request.prompt
        logits = self.model(
            torch.tensor([new], device=self.model.device), self.cache, last_only=True
        )
        request.receive(choose(logits[:, -1], [request])[0])
        return True


class StaticScheduler(Scheduler):
    """Take a group from the queue and run it until its longest request finishes.

    Nobody can join until the whole group is done, and a finished request's row keeps being
    computed for nothing. Milestone 5 fixes both.
    """

    def __init__(self, model: Qwen3, max_length: int, batch: int):
        super().__init__(model, max_length, batch)
        self.group: list[Request] = []
        self.cache: PaddedCache | None = None
        self.last: list[int] = []  # each row's newest token

    def running(self) -> list[Request]:
        return [r for r in self.group if not r.finished]

    def step(self) -> bool:
        self.drop_cancelled()
        for request in self.running():
            if request.cancelled:
                request.finish("cancelled")
        if self.group and not self.running():
            self.group, self.cache = [], None

        if self.group:
            self.stats.update(steps=1, rows=len(self.group), useful=len(self.running()))
            tokens = torch.tensor(self.last, device=self.model.device)[:, None]
        elif self.waiting:
            count = min(self.batch, len(self.waiting))
            self.group = [self.waiting.popleft() for _ in range(count)]
            for request in self.group:
                request.state = State.PREFILLING
            tokens, padding = pad([r.prompt for r in self.group], self.model.device)
            capacity = tokens.shape[1] + max(r.max_tokens for r in self.group) - 1
            self.cache = PaddedCache(self.model, padding, capacity)
        else:
            return False

        logits = self.model(tokens, self.cache, last_only=True)
        self.last = choose(logits[:, -1], self.group)
        for request, token in zip(self.group, self.last, strict=True):
            if not request.finished:
                request.receive(token)
        return True


class ContinuousScheduler(Scheduler):
    """Requests take a free slot as soon as there is one, and give it back as soon as they finish.

    A waiting request goes first: its whole prompt runs in one step, while everyone else pauses.
    """

    def __init__(self, model: Qwen3, max_length: int, batch: int):
        super().__init__(model, max_length, batch)
        self.cache = SlotCache(model, batch, max_length)
        self.slots: dict[int, Request] = {}

    def running(self) -> list[Request]:
        return list(self.slots.values())

    def step(self) -> bool:
        self.retire()
        if self.waiting and self.cache.free:
            self.prefill(self.waiting.popleft())
        elif self.slots:
            self.decode()
        else:
            return False
        return True

    def retire(self) -> None:
        self.drop_cancelled()
        for slot, request in list(self.slots.items()):
            if request.cancelled:
                request.finish("cancelled")
            if request.finished:
                del self.slots[slot]
                self.cache.release(slot)

    def prefill(self, request: Request) -> None:
        slot = self.cache.take()
        self.slots[slot] = request
        request.state = State.PREFILLING
        tokens = torch.tensor([request.prompt], device=self.model.device)
        logits = self.model(tokens, self.cache.prefill(slot), last_only=True)
        request.receive(choose(logits[:, -1], [request])[0])

    def decode(self) -> None:
        slots = sorted(self.slots)
        view = self.cache.decode(slots)
        self.stats.update(steps=1, rows=view.last, useful=len(slots))
        # Free slots below the last one in use are computed as well, and ignored.
        newest = [0] * view.last
        for slot in slots:
            newest[slot] = self.slots[slot].output[-1]
        tokens = torch.tensor(newest, device=self.model.device)[:, None]
        logits = self.model(tokens, view, last_only=True)[:, -1]
        if len(slots) < view.last:
            logits = logits[torch.tensor(slots, device=logits.device)]
        requests = [self.slots[slot] for slot in slots]
        for request, token in zip(requests, choose(logits, requests), strict=True):
            request.receive(token)
