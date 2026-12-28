"""Run the benchmarks whose predictions are written, one milestone or all of them.

    python -m bench.run 5          one milestone
    python -m bench.run all        every milestone with a prediction and no result yet
    python -m bench.run all --runs 1    a quicker, rougher pass

Every run gets a fresh server and a discarded warm-up. Keep the Mac plugged in, with other heavy
apps closed.
"""

import argparse
import asyncio
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from bench.common import RESULTS, save
from bench.loadgen import run as send
from bench.loadgen import summarize
from bench.servers import ours, peak_memory, running, vllm_metal
from bench.workloads import build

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


def measure(name: str, command: list[str], workload: str, runs: int) -> dict:
    """One server on one workload: the median and range of each number over fresh servers."""
    results = []
    for i in range(runs):
        print(f"  {name}, {workload}, run {i + 1} of {runs} ...", end=" ", flush=True)
        with running(command, RESULTS / "scratch" / f"{name}-{workload}-{i}.log") as (url, pid):
            asyncio.run(send(url, build("warmup")))
            before = stats(url)
            timings = asyncio.run(send(url, build(workload)))
            result = summarize(timings)
            after = stats(url)
            counts = {key: after[key] - before[key] for key in after}
            if counts.get("slots"):
                counts["idle_share"] = 1 - counts["useful"] / counts["slots"]
            result |= counts
            result["peak_memory_bytes"] = peak_memory(pid)
        print(f"{result['tokens_per_second']:.0f} tokens/s")
        results.append(result)
        time.sleep(3)  # let the chip settle
    summary = {}
    for key in results[0]:
        values = [r[key] for r in results if r[key] is not None]
        if values:
            summary[key] = {
                "median": statistics.median(values),
                "range": [min(values), max(values)],
            }
    return {"server": name, "workload": workload, "command": command, **summary}


def stats(url: str) -> dict:
    """Our server's decode counts. Other servers don't have them."""
    response = httpx.get(f"{url}/stats")
    return response.json() if response.status_code == 200 else {}


# The longest request in each workload, so that every server reserves the same room.
LENGTH = {"single": 640, "queue8": 640, "uniform": 640, "mixed": 1536, "interruption": 4352}


def script(module: str) -> Callable[[int], None]:
    command = [sys.executable, "-m", module, "--runs"]
    return lambda runs: subprocess.run([*command, str(runs)], check=True, cwd=ROOT)


def compare(name: str, cases: list[tuple[str, Callable[..., list[str]], str]]):
    """An experiment made of (server name, how to start it, workload)."""

    def go(runs: int) -> None:
        rows = [
            measure(server, command(max_length=LENGTH[workload]), workload, runs)
            for server, command, workload in cases
        ]
        save(name, {"runs": runs, "rows": rows})
        print_table(rows)

    return go


def print_table(rows: list[dict]) -> None:
    columns = {
        "first p50": ("first_token_p50", 1, "s"),
        "first p99": ("first_token_p99", 1, "s"),
        "gap p50": ("gap_p50", 1000, "ms"),
        "gap p99": ("gap_p99", 1000, "ms"),
        "gap max": ("gap_max", 1000, "ms"),
        "tokens/s": ("tokens_per_second", 1, ""),
        "memory": ("peak_memory_bytes", 1e-9, "GB"),
    }
    print(f"\n{'server':22}{'workload':14}" + "".join(f"{name:>12}" for name in columns))
    for row in rows:
        cells = []
        for key, scale, unit in columns.values():
            value = row.get(key)
            cells.append(f"{value['median'] * scale:.2f} {unit}".strip() if value else "-")
        print(
            f"{row['server']:22}{row['workload']:14}"
            + "".join(f"{cell:>12}" for cell in cells)
            + (f"   {row['idle_share']['median']:.0%} of slots idle" if "idle_share" in row else "")
        )
    print()


def policy(name: str, *options: str) -> Callable[..., list[str]]:
    return lambda **limits: ours("--scheduler", name, *options, **limits)


def compare_with_vllm(runs: int) -> None:
    script("bench.step_times")(runs)
    ours_and_theirs = [("continuous", policy("continuous")), ("vllm-metal", vllm_metal)]
    workloads = ("single", "uniform", "mixed", "interruption")
    compare("6-comparison", [(*each, load) for load in workloads for each in ours_and_theirs])(runs)


@dataclass(frozen=True)
class Experiment:
    title: str  # how its heading in PREDICTIONS.md starts
    result: str  # the file it writes last
    run: Callable[[int], None]


def served(title: str, result: str, *cases: tuple[str, Callable[..., list[str]], str]):
    return Experiment(title, result, compare(result, list(cases)))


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
    "6": Experiment("6. ", "6-comparison", compare_with_vllm),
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
        elif args.milestone == "all" and (RESULTS / f"{experiment.result}.json").exists():
            print(f"Skipping: {title} already has a result.")
        else:
            print(f"Running {title}")
            try:
                experiment.run(args.runs)
            except (RuntimeError, httpx.HTTPError, OSError, subprocess.CalledProcessError) as error:
                # One broken server shouldn't lose an evening of other results.
                if args.milestone != "all":
                    raise
                print(f"\nFailed: {error}\n")
                failed.append(title)
    if failed:
        sys.exit(f"These failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
