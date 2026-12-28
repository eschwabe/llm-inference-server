"""Shared by the benchmarks: the model on the right device, honest timers and result files."""

import json
import platform
import subprocess
import time
from pathlib import Path

import torch

from core.model import Config, Qwen3
from server.weights import load_config, load_weights, model_dir

RESULTS = Path(__file__).parent.parent / "results"


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(device: str, dtype: str) -> Qwen3:
    path = model_dir()
    weights = load_weights(path, getattr(torch, dtype), device)
    return Qwen3(Config.from_dict(load_config(path)), weights)


def now(device: str) -> float:
    """The time, once the GPU has finished everything queued so far.

    GPU work is asynchronous: without the wait, a timer measures how long it took to ask.
    """
    if device == "mps":
        torch.mps.synchronize()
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
