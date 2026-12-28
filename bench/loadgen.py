"""Send a workload to any OpenAI-style completions server and time every token.

Run: python -m bench.loadgen mixed --url http://127.0.0.1:8000
"""

import argparse
import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import numpy as np

from bench.workloads import WORKLOADS, Job, build


@dataclass
class Timing:
    prompt_tokens: int
    output_tokens: int
    sent: float = 0.0
    arrivals: list[float] = field(default_factory=list)  # one per token

    @property
    def first_token(self) -> float:
        return self.arrivals[0] - self.sent

    @property
    def gaps(self) -> list[float]:
        return np.diff(self.arrivals).tolist()


async def lines(response: httpx.Response) -> AsyncIterator[str]:
    """Split on newlines only. httpx's own version also splits on rarer line breaks, such as
    U+2028, which a server may send unescaped inside the JSON."""
    rest = b""
    async for data in response.aiter_bytes():
        *whole, rest = (rest + data).split(b"\n")
        for line in whole:
            yield line.decode().rstrip("\r")


async def send(client: httpx.AsyncClient, model: str, job: Job, timing: Timing) -> None:
    body = {
        "model": model,
        "prompt": job.prompt,
        "max_tokens": job.output,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        # One chunk can carry several tokens, so count IDs rather than chunks.
        "return_token_ids": True,
    }
    timing.sent = time.perf_counter()
    async with client.stream("POST", "/v1/completions", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {(await response.aread()).decode()}")
        async for line in lines(response):
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            arrived = time.perf_counter()
            data = json.loads(line.removeprefix("data: "))
            if "error" in data:
                raise RuntimeError(f"the server failed mid-stream: {data['error']}")
            for choice in data["choices"]:
                timing.arrivals += [arrived] * len(choice.get("token_ids") or [])
    if len(timing.arrivals) != job.output:
        raise RuntimeError(f"asked for {job.output} tokens, got {len(timing.arrivals)}")


async def run(url: str, jobs: list[Job]) -> list[Timing]:
    timings = [Timing(len(job.prompt), job.output) for job in jobs]
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(base_url=url, timeout=None, limits=limits) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        start = time.perf_counter()
        # A failed request cancels the rest, instead of leaving a later one waiting on it forever.
        async with asyncio.TaskGroup() as group:
            for i, job in enumerate(jobs):
                if job.after is None:
                    await asyncio.sleep(max(0, start + job.at - time.perf_counter()))
                else:
                    while any(len(t.arrivals) < job.after for t in timings[:i]):
                        await asyncio.sleep(0.001)
                group.create_task(send(client, model, job, timings[i]))
    return timings


def summarize(timings: list[Timing]) -> dict:
    first = [t.first_token for t in timings]
    gaps = [gap for t in timings for gap in t.gaps]
    seconds = max(t.arrivals[-1] for t in timings) - min(t.sent for t in timings)
    return {
        "first_token_p50": float(np.percentile(first, 50)),
        "first_token_p99": float(np.percentile(first, 99)),
        "first_token_max": max(first),
        "first_token_last_sent": first[-1],
        "gap_p50": float(np.percentile(gaps, 50)),
        "gap_p99": float(np.percentile(gaps, 99)),
        "gap_max": max(gaps),
        "tokens_per_second": sum(len(t.arrivals) for t in timings) / seconds,
        "seconds": seconds,
    }


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("workload", choices=WORKLOADS)
    args.add_argument("--url", default="http://127.0.0.1:8000")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--out", type=Path, help="write every token's arrival time here")
    args = args.parse_args()

    timings = asyncio.run(run(args.url, build(args.workload, args.seed)))
    summary = summarize(timings)
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "requests": [asdict(t) for t in timings]})
        )


if __name__ == "__main__":
    main()
