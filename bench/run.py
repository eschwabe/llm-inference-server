"""Run the benchmarks whose predictions are written, one milestone, stretch goal or all of them.

    python -m bench.run 5          one milestone
    python -m bench.run chunked    one stretch goal
    python -m bench.run all        every milestone with a prediction and no result as thorough yet
    python -m bench.run all --runs 1    a quicker, rougher pass

Every run gets a fresh server and a discarded warm-up. Keep the Mac plugged in, with other heavy
apps closed.
"""

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import httpx

from bench.common import RESULTS, save
from bench.loadgen import run as send
from bench.loadgen import summarize
from bench.servers import ours, peak_memory, running, vllm_metal
from bench.workloads import WORKLOADS, build

ROOT = Path(__file__).parent.parent
UNWRITTEN = "_to be written_"


def prediction(text: str, title: str) -> str | None:
    """The prediction under a PREDICTIONS.md heading that starts with `title`, if written."""
    section = re.search(rf"^## {re.escape(title)}.*?(?=^## |\Z)", text, re.M | re.S)
    if not section:
        raise ValueError(f"PREDICTIONS.md has no section {title!r}")
    found = re.search(r"\*\*Prediction:\*\*(.*?)(?=\*\*Result:\*\*|\Z)", section[0], re.S)
    words = found[1].strip() if found else ""
    return None if words in ("", UNWRITTEN) else words


def committed_predictions() -> str:
    return subprocess.check_output(
        ["git", "show", "HEAD:PREDICTIONS.md"], text=True, cwd=ROOT, encoding="utf-8"
    )


def measure(name: str, command: Callable[..., list[str]], workload: str, runs: int) -> dict:
    """One server on one workload: the median and range of each number over fresh servers.

    Finished rows are kept, so a run that stops partway picks up where it left off, and
    milestones that share a row measure it once.
    """
    started = command(max_length=WORKLOADS[workload].max_length)
    row = {"workload": workload, "runs": runs, "command": started}
    kept = RESULTS / "scratch" / f"row-{digest(row)}.json"
    if kept.exists():
        print(f"  {name}, {workload}: already measured")
        return {"server": name, **json.loads(kept.read_text())}
    results = []
    for i in range(runs):
        print(f"  {name}, {workload}, run {i + 1} of {runs} ...", end=" ", flush=True)
        results.append(
            one_run(started, workload, RESULTS / "scratch" / f"{name}-{workload}-{i}.log")
        )
        print(f"{results[-1]['tokens_per_second']:.0f} tokens/s")
        time.sleep(3)  # let the chip settle
    for key in results[0]:
        values = [r[key] for r in results if r[key] is not None]
        if values:
            row[key] = {"median": statistics.median(values), "range": [min(values), max(values)]}
    kept.write_text(json.dumps(row))
    return {"server": name, **row}


def digest(row: dict) -> str:
    """Names a measurement by what was run, including the exact code of the engine and server."""
    code = subprocess.check_output(
        ["git", "rev-parse", "HEAD:core", "HEAD:server", "HEAD:bench/workloads.py"],
        text=True,
        cwd=ROOT,
    )
    return hashlib.sha256((json.dumps(row) + code).encode()).hexdigest()[:16]


def one_run(command: list[str], workload: str, log: Path) -> dict:
    with running(command, log) as (url, pid):
        # The warm-up is the same workload with other prompts, because the first use of each
        # tensor shape is slow on the GPU.
        asyncio.run(send(url, build(workload, seed=1)))
        httpx.post(f"{url}/stats/reset")  # other servers have neither this nor /stats
        result = summarize(asyncio.run(send(url, build(workload))))
        counts = stats(url)
        if counts.get("slots"):
            counts["idle_share"] = 1 - counts["useful"] / counts["slots"]
        return result | counts | {"peak_memory_bytes": peak_memory(pid)}


def stats(url: str) -> dict:
    """Our server's counts since the last reset. Other servers don't have them."""
    response = httpx.get(f"{url}/stats")
    return response.json() if response.status_code == 200 else {}


def script(module: str, *options: str) -> Callable[[int], None]:
    command = [sys.executable, "-m", module, *options, "--runs"]
    return lambda runs: subprocess.run([*command, str(runs)], check=True, cwd=ROOT)


def compare(name: str, cases: list[tuple[str, Callable[..., list[str]], str]]):
    """An experiment made of (server name, how to start it, workload)."""

    def go(runs: int) -> None:
        rows = [measure(server, command, workload, runs) for server, command, workload in cases]
        save(name, {"runs": runs, "rows": rows})
        print_table(rows)

    return go


def print_table(rows: list[dict]) -> None:
    columns = {
        "first p50": ("first_token_p50", 1, "s"),
        "first p99": ("first_token_p99", 1, "s"),
        "last sent": ("first_token_last_sent", 1, "s"),  # interruption's long prompt
        "gap p50": ("gap_p50", 1000, "ms"),
        "gap p99": ("gap_p99", 1000, "ms"),
        "gap max": ("gap_max", 1000, "ms"),
        "tokens/s": ("tokens_per_second", 1, ""),
        "idle slots": ("idle_share", 100, "%"),
        "most active": ("peak_active", 1, ""),
        "memory": ("peak_memory_bytes", 1e-9, "GB"),
    }
    print(f"\n{'server':22}{'workload':14}" + "".join(f"{name:>12}" for name in columns))
    for row in rows:
        cells = []
        for key, scale, unit in columns.values():
            value = row.get(key)
            cells.append(f"{value['median'] * scale:.2f} {unit}".strip() if value else "-")
        print(f"{row['server']:22}{row['workload']:14}" + "".join(f"{cell:>12}" for cell in cells))
    print()


# The same memory for the paged cache as for 16 slots of the mixed workload's longest request.
PAGED = ("--paged-tokens", str(16 * WORKLOADS["mixed"].max_length))


def policy(name: str, *options: str, batch: int = 16) -> Callable[..., list[str]]:
    return partial(ours, "--scheduler", name, *options, batch=batch)


@dataclass(frozen=True)
class Experiment:
    title: str  # how its heading in PREDICTIONS.md starts
    result: str  # the file it writes last
    run: Callable[[int], None]


def served(
    title: str,
    result: str,
    *cases: tuple[str, Callable[..., list[str]], str],
    first: Callable[[int], None] | None = None,
) -> Experiment:
    """An experiment that sends workloads to servers, after running `first` if there is one."""

    def go(runs: int) -> None:
        if first:
            first(runs)
        compare(result, list(cases))(runs)

    return Experiment(title, result, go)


def finished(result: str, runs: int) -> bool:
    """Whether a result exists that is at least as thorough as the one asked for."""
    path = RESULTS / f"{result}.json"
    return path.exists() and json.loads(path.read_text())["runs"] >= runs


EXPERIMENTS = {
    "1": Experiment("1. ", "1-layer-times", script("bench.layer_times")),
    "2": Experiment("2. ", "2-cache-growth", script("bench.cache_growth")),
    "3": served(
        "3. ",
        "3-one-at-a-time",
        ("serial", policy("serial"), "queue8"),
        ("vllm-metal", vllm_metal, "queue8"),
    ),
    "4": served("4. ", "4-static-batching", ("static", policy("static"), "mixed")),
    "5": served(
        "5. ",
        "5-continuous-batching",
        ("static", policy("static"), "mixed"),
        ("continuous", policy("continuous"), "mixed"),
        ("continuous", policy("continuous"), "interruption"),
    ),
    "6": served(
        "6. ",
        "6-comparison",
        *(
            (server, command, workload)
            for workload in ("single", "uniform", "mixed", "interruption")
            for server, command in (
                ("continuous", policy("continuous")),
                ("vllm-metal", vllm_metal),
            )
        ),
        first=script("bench.step_times"),
    ),
    "chunked": served(
        "Stretch: chunked prefill",
        "7-chunked-prefill",
        *(
            (name, policy("continuous", *options), workload)
            for workload in ("interruption", "mixed")
            for name, options in (
                ("whole prompts", ()),
                ("chunks of 256", ("--chunk", "256")),
                ("chunks of 1024", ("--chunk", "1024")),
            )
        ),
    ),
    "paged": served(
        "Stretch: paged KV cache",
        "8-paged-cache",
        ("16 slots", policy("continuous"), "mixed"),
        ("pages, 16 at once", policy("continuous", *PAGED), "mixed"),
        ("pages, up to 64", policy("continuous", *PAGED, batch=64), "mixed"),
        first=script("bench.step_times", "--paged"),
    ),
    "prefix": served(
        "Stretch: prefix caching",
        "9-prefix-caching",
        ("pages", policy("continuous", *PAGED), "shared"),
        ("shared prefixes", policy("continuous", *PAGED, "--share-prefixes"), "shared"),
        # What it costs when there is nothing to share.
        ("pages", policy("continuous", *PAGED), "mixed"),
        ("shared prefixes", policy("continuous", *PAGED, "--share-prefixes"), "mixed"),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("milestone", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    text = committed_predictions()
    chosen = list(EXPERIMENTS) if args.milestone == "all" else [args.milestone]
    failed = []
    for key in chosen:
        experiment = EXPERIMENTS[key]
        title = experiment.title.strip()
        if not prediction(text, experiment.title):
            message = f"{title} has no committed prediction in PREDICTIONS.md"
            if args.milestone != "all":
                sys.exit(f"{message}. Write it and commit it first.")
            print(f"Skipping: {message}.")
        elif args.milestone == "all" and finished(experiment.result, args.runs):
            print(f"Skipping: {title} already has a result.")
        else:
            print(f"Running {title}")
            try:
                experiment.run(args.runs)
            except (RuntimeError, httpx.HTTPError, OSError, ExceptionGroup) as error:
                # One broken server shouldn't lose an evening of other results.
                if args.milestone != "all":
                    raise
                print(f"\nFailed: {error}\n")
                failed.append(title)
    if failed:
        sys.exit(f"These failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
