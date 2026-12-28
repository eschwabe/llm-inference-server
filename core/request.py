"""One request and its life: waiting, prefilling, decoding, finished."""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import torch


class State(Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    FINISHED = "finished"


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    end_tokens: frozenset[int] = frozenset()
    # Called on the engine thread with (token, None) for each token, then (None, reason) once.
    emit: Callable[[int | None, str | None], None] = lambda token, reason: None

    state: State = State.WAITING
    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    cancelled: bool = False
    generator: torch.Generator | None = None

    def __post_init__(self):
        if self.seed is not None:
            self.generator = torch.Generator().manual_seed(self.seed)

    @property
    def length(self) -> int:
        """The most tokens this request can ever hold in the cache."""
        return len(self.prompt) + self.max_tokens - 1

    @property
    def finished(self) -> bool:
        return self.state is State.FINISHED

    def cancel(self) -> None:
        """Ask the engine to drop this request before its next step. Safe from any thread."""
        self.cancelled = True

    def receive(self, token: int) -> None:
        """Take the next token, pass it on, and finish if it was the last."""
        self.state = State.DECODING
        self.output.append(token)
        self.emit(token, None)
        if token in self.end_tokens:
            self.finish("stop")
        elif len(self.output) == self.max_tokens:
            self.finish("length")

    def finish(self, reason: str) -> None:
        if not self.finished:
            self.state = State.FINISHED
            self.finish_reason = reason
            self.emit(None, reason)
