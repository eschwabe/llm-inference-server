"""Decide which requests the next model step works on.

A scheduler is used from one thread. `step` does one pass of the engine loop: retire finished
requests, admit waiting ones, run the model once, and hand each new token to its request.
"""

from collections import Counter, deque

import torch

from core.batch import PaddedCache, pad
from core.cache import KVCache, SlotCache
from core.model import Qwen3
from core.request import Request
from core.sampler import choose


class Scheduler:
    """What every scheduling policy shares: a first come, first served queue."""

    def __init__(self, model: Qwen3, max_length: int, batch: int = 1):
        if batch < 1:
            raise ValueError("a batch needs room for at least one request")
        self.model = model
        self.max_length = max_length
        self.batch = batch
        # Decode work so far: `steps` run, `slots` those steps had room for, `rows` computed, and
        # `useful` rows that gave a token somebody was waiting for.
        self.stats = Counter(steps=0, slots=0, rows=0, useful=0)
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

    def count_decode(self, rows: int, useful: int) -> None:
        self.stats.update(steps=1, slots=self.batch, rows=rows, useful=useful)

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
        if request.output:
            self.count_decode(1, 1)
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

    def running(self) -> list[Request]:
        return [r for r in self.group if not r.finished]

    def step(self) -> bool:
        self.drop_cancelled()
        running = self.running()
        if running:
            self.count_decode(len(self.group), len(running))
            tokens = torch.tensor([r.output[-1:] for r in self.group], device=self.model.device)
        else:
            self.group, self.cache = [], None
            if not self.waiting:
                return False
            self.group = self.next_group()
            tokens, padding = pad([r.prompt for r in self.group], self.model.device)
            capacity = tokens.shape[1] + max(r.max_tokens for r in self.group) - 1
            self.cache = PaddedCache(self.model, padding, capacity)

        logits = self.model(tokens, self.cache, last_only=True)
        for request, token in zip(self.group, choose(logits[:, -1], self.group), strict=True):
            if not request.finished:
                request.receive(token)
        return True

    def next_group(self) -> list[Request]:
        """The next requests in line, as long as the group fits in max_length.

        Every row is as long as the longest prompt plus the longest output, which can come from
        different requests, so a group can need more room than any one of its members.
        """
        group: list[Request] = []
        prompt = output = 0
        while self.waiting and len(group) < self.batch:
            prompt = max(prompt, len(self.waiting[0].prompt))
            output = max(output, self.waiting[0].max_tokens)
            if prompt + output - 1 > self.max_length:
                break
            group.append(self.waiting.popleft())
        return group


class ContinuousScheduler(Scheduler):
    """Requests take a free slot as soon as there is one, and give it back as soon as they finish.

    Prompt steps and decode steps take turns, so a stream of new arrivals slows the active requests
    but can't stop them. A prompt runs whole, unless `chunk` limits how many of its tokens one step
    may take. Short chunks mean short pauses for everyone else, and a longer wait for that prompt.
    """

    def __init__(self, model: Qwen3, max_length: int, batch: int, chunk: int | None = None):
        super().__init__(model, max_length, batch)
        if chunk is not None and chunk < 1:
            raise ValueError("a chunk needs at least one token")
        self.chunk = chunk
        self.cache = SlotCache(model, batch, max_length)
        self.slots: dict[int, Request] = {}
        self.filling: int | None = None  # the slot whose prompt is partly in the cache
        self.prompt_turn = True

    def running(self) -> list[Request]:
        return [r for r in self.slots.values() if not r.finished]

    def step(self) -> bool:
        self.drop_cancelled()
        self.free_finished()
        if self.filling is None and self.waiting and self.cache.free:
            self.filling = self.cache.take()
            self.slots[self.filling] = self.waiting.popleft()

        decoding = [slot for slot in self.slots if slot != self.filling]
        if self.filling is not None and (self.prompt_turn or not decoding):
            self.prefill(self.filling)
            self.prompt_turn = False
        elif decoding:
            self.decode(decoding)
            self.prompt_turn = True
        else:
            return False
        return True

    def free_finished(self) -> None:
        for slot in [slot for slot, request in self.slots.items() if request.finished]:
            del self.slots[slot]
            self.cache.release(slot)
            if slot == self.filling:
                self.filling = None

    def prefill(self, slot: int) -> None:
        """Run the next part of a prompt. The last part gives the first token."""
        request = self.slots[slot]
        done = self.cache.lengths[slot]
        end = min(done + (self.chunk or len(request.prompt)), len(request.prompt))
        tokens = torch.tensor([request.prompt[done:end]], device=self.model.device)
        logits = self.model(tokens, self.cache.one(slot), last_only=True)
        if end == len(request.prompt):
            self.filling = None
            request.receive(choose(logits[:, -1], [request])[0])

    def decode(self, slots: list[int]) -> None:
        view = self.cache.many(slots)
        # Other slots below the last one are computed as well, and ignored.
        rows = [self.slots[slot] if slot in slots else None for slot in range(view.last)]
        self.count_decode(len(rows), len(slots))
        newest = [[r.output[-1] if r else 0] for r in rows]
        logits = self.model(torch.tensor(newest, device=self.model.device), view, last_only=True)
        for request, token in zip(rows, choose(logits[:, -1], rows), strict=True):
            if request:
                request.receive(token)
