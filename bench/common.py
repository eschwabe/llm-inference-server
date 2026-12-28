"""Shared by the benchmarks: the model on the right device, honest timers and result files."""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch

RESULTS = Path(__file__).parent.parent / "results"


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def arguments(description: str) -> argparse.ArgumentParser:
    """The options every in-process benchmark has."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", default=best_device())
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--runs", type=int, default=5)
    return parser


def now(device: str) -> float:
    """The time, once the GPU has finished everything queued so far.

    GPU work is asynchronous: without the wait, a timer measures how long it took to ask.
    """
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.synchronize()
    elif kind != "cpu":
        raise ValueError(f"no way to wait for {kind} yet")
    return time.perf_counter()


def machine() -> dict:
    def sysctl(name: str) -> str | None:
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_bytes": sysctl("hw.memsize"),
        "os": platform.platform(),
        "torch": torch.__version__,
    }


def save(name: str, result: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"machine": machine(), **result}, indent=2) + "\n")
    return path
