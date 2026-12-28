"""One request: what it asks for, what it has been given, and why it ended."""

import hashlib
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field

import torch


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

    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    cancelled: bool = False
    generator: torch.Generator | None = None
    _prefixes: list[bytes] | None = None  # kept, because a waiting request is asked at every step

    def __post_init__(self):
        if self.seed is not None:
            self.generator = torch.Generator().manual_seed(self.seed)

    @property
    def length(self) -> int:
        """The most tokens this request can ever hold in the cache."""
        return len(self.prompt) + self.max_tokens - 1

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    def prefixes(self, size: int) -> list[bytes]:
        """A name for the prompt up to the end of each full page of `size` tokens.

        Each name also covers everything before its page, because the same tokens give different
        keys and values after a different start.
        """
        if self._prefixes is None:
            self._prefixes, name = [], b""
            for end in range(size, len(self.prompt) + 1, size):
                page = array("q", self.prompt[end - size : end]).tobytes()
                name = hashlib.sha256(name + page).digest()
                self._prefixes.append(name)
        return self._prefixes

    def cancel(self) -> None:
        """Ask the engine to drop this request before its next step. Safe from any thread."""
        self.cancelled = True

    def receive(self, token: int) -> None:
        """Take the next token, pass it on, and finish if it was the last."""
        self.output.append(token)
        self.emit(token, None)
        if token in self.end_tokens:
            self.finish("stop")
        elif len(self.output) == self.max_tokens:
            self.finish("length")

    def finish(self, reason: str) -> None:
        if not self.finished:
            self.finish_reason = reason
            self.emit(None, reason)
