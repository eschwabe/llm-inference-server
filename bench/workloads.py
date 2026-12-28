"""The workloads. A seed fixes every prompt, length and arrival time."""

import random
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    prompt: list[int]
    output: int  # exact, because the load generator turns the end token off
    # When to send it: this many seconds after the start, or, if `after` is set, once every
    # earlier job has received that many tokens.
    at: float = 0.0
    after: int | None = None


@dataclass(frozen=True)
class Workload:
    jobs: Callable[[random.Random], list[Job]]
    # The longest request to make room for, so that every server gets the same limit.
    max_length: int


def _prompt(rng: random.Random, length: int) -> list[int]:
    # Random, so no server can win by reusing an earlier prompt. Special tokens
    # start at 151,643.
    return [rng.randrange(1000, 150_000) for _ in range(length)]


def single(rng: random.Random) -> list[Job]:
    """One at a time: each waits for the one before it to finish."""
    return [Job(_prompt(rng, 512), 128, after=128) for _ in range(8)]


def uniform(rng: random.Random) -> list[Job]:
    return [Job(_prompt(rng, 512), 128) for _ in range(16)]


def queue8(rng: random.Random) -> list[Job]:
    """Milestone 3's question: 8 requests at once."""
    return [Job(_prompt(rng, 512), 128) for _ in range(8)]


def mixed(rng: random.Random) -> list[Job]:
    """Arrivals at random, 4 a second on average: faster than the server can finish them, so
    there is always a queue and throughput shows what the scheduler can do."""
    jobs, at = [], 0.0
    for _ in range(64):
        jobs.append(Job(_prompt(rng, rng.randint(64, 1024)), rng.randint(16, 512), at))
        at += rng.expovariate(4)
    return jobs


def interruption(rng: random.Random) -> list[Job]:
    """One very long prompt lands while 8 short requests are mid-answer.

    It is sent by progress, not by the clock, because a fast server could be done with the short
    ones by any fixed time.
    """
    short = [Job(_prompt(rng, 128), 256) for _ in range(8)]
    return [*short, Job(_prompt(rng, 4096), 256, after=32)]


def shared(rng: random.Random) -> list[Job]:
    """The same 1,024-token system prompt every time, then 64 tokens of the request's own."""
    system = _prompt(rng, 1024)
    return [Job(system + _prompt(rng, 64), 64, after=64) for _ in range(16)]


WORKLOADS = {
    "single": Workload(single, 640),
    "uniform": Workload(uniform, 640),
    "mixed": Workload(mixed, 1536),
    "interruption": Workload(interruption, 4352),
    "shared": Workload(shared, 1152),
    "queue8": Workload(queue8, 640),
}


def build(name: str, seed: int = 0) -> list[Job]:
    return WORKLOADS[name].jobs(random.Random(f"{name}-{seed}"))
