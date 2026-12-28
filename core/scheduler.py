"""Decide which requests the next model step works on.

A scheduler is used from one thread. `step` does one pass of the engine loop: retire finished
requests, admit waiting ones, run the model once, and hand each new token to its request.
"""

from collections import deque

import torch

from core.cache import KVCache
from core.model import Qwen3
from core.request import Request
from core.sampler import choose


class Scheduler:
    """What every scheduling policy shares: a first come, first served queue."""

    def __init__(self, model: Qwen3, max_length: int):
        self.model = model
        self.max_length = max_length
        self.waiting: deque[Request] = deque()

    def check(self, request: Request) -> None:
        """Raise ValueError if this request could never run. Safe from any thread."""
        if not request.prompt or request.max_tokens < 1:
            raise ValueError("a request needs a prompt and room for at least one token")
        if request.length > self.max_length:
            raise ValueError(f"prompt and output need {request.length} of {self.max_length} tokens")

    def submit(self, request: Request) -> None:
        self.check(request)
        self.waiting.append(request)

    def step(self) -> bool:
        """Do one step of work. False means there was nothing to do."""
        raise NotImplementedError

    def running(self) -> list[Request]:
        """Requests that have left the queue and aren't finished."""
        raise NotImplementedError

    def drop_cancelled(self) -> None:
        """Finish cancelled requests. A running one still holds its place, for `step` to free."""
        for request in [r for r in self.waiting if r.cancelled]:
            self.waiting.remove(request)
            request.finish("cancelled")
        for request in self.running():
            if request.cancelled:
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
        if self.current and self.current.finished:
            self.current = self.cache = None
        if not self.current:
            if not self.waiting:
                return False
            self.current = self.waiting.popleft()
            self.cache = KVCache(self.model, 1, self.current.length)

        request = self.current
        new = request.output[-1:] or request.prompt
        logits = self.model(
            torch.tensor([new], device=self.model.device), self.cache, last_only=True
        )
        request.receive(choose(logits[:, -1], [request])[0])
        return True
