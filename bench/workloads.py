"""The four workloads. A seed fixes every prompt, length and arrival time."""

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    prompt: list[int]
    output: int  # exact, because the load generator turns the end token off
    at: float | None  # seconds after the start; None waits for the job before it to finish


def _prompt(rng: random.Random, length: int) -> list[int]:
    # Random and unshared, so no server can win by reusing an earlier prompt. Special tokens
    # start at 151,643.
    return [rng.randrange(1000, 150_000) for _ in range(length)]


def single(rng: random.Random) -> list[Job]:
    return [Job(_prompt(rng, 512), 128, None) for _ in range(8)]


def uniform(rng: random.Random) -> list[Job]:
    return [Job(_prompt(rng, 512), 128, 0.0) for _ in range(16)]


def queue8(rng: random.Random) -> list[Job]:
    """Milestone 3's question: 8 requests at once."""
    return [Job(_prompt(rng, 512), 128, 0.0) for _ in range(8)]


def mixed(rng: random.Random) -> list[Job]:
    """Arrivals at random, 4 a second on average: faster than the server can finish them, so
    there is always a queue and throughput shows what the scheduler can do."""
    jobs, at = [], 0.0
    for _ in range(64):
        jobs.append(Job(_prompt(rng, rng.randint(64, 1024)), rng.randint(16, 512), at))
        at += rng.expovariate(4)
    return jobs


def interruption(rng: random.Random) -> list[Job]:
    """One very long prompt lands while 8 short requests are mid-answer."""
    short = [Job(_prompt(rng, 128), 256, 0.0) for _ in range(8)]
    return [*short, Job(_prompt(rng, 4096), 256, 2.0)]


def warmup(rng: random.Random) -> list[Job]:
    """Its timings are thrown away."""
    return [Job(_prompt(rng, 256), 32, 0.0) for _ in range(4)]


WORKLOADS = {
    "single": single,
    "uniform": uniform,
    "mixed": mixed,
    "interruption": interruption,
    "queue8": queue8,
    "warmup": warmup,
}


def build(name: str, seed: int = 0) -> list[Job]:
    return WORKLOADS[name](random.Random(f"{name}-{seed}"))
