"""Start and stop the servers under test, and read how much memory they used."""

import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from server.weights import REPO, REVISION

VLLM = Path(os.environ.get("VLLM_BIN", Path.home() / ".venv-vllm-metal" / "bin" / "vllm"))
UNITS = {"B": 1, "KB": 2**10, "MB": 2**20, "GB": 2**30}


def ours(*options: str, max_length: int, batch: int = 16) -> list[str]:
    command = [sys.executable, "-m", "server", "--port", "8000"]
    return [*command, "--max-length", str(max_length), "--batch", str(batch), *options]


def vllm_metal(max_length: int, batch: int = 16) -> list[str]:
    """Same model, same precision, no prefix caching, and the same limit on active requests."""
    return [
        *(str(VLLM), "serve", REPO, "--revision", REVISION),
        *("--host", "127.0.0.1", "--port", "8001", "--dtype", "bfloat16"),
        *("--max-model-len", str(max_length), "--max-num-seqs", str(batch)),
        "--no-enable-prefix-caching",
    ]


def family(pid: int) -> list[int]:
    """A process and everything it started."""
    table = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True)
    children: dict[int, list[int]] = {}
    for line in table.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    found = [pid]
    for each in found:
        found += children.get(each, [])
    return found


def peak_memory(pid: int) -> int | None:
    """Peak bytes used by a server so far, GPU memory included. None if it can't be read.

    On a Mac the GPU shares main memory, and `footprint` counts both. Ordinary process sizes
    leave the GPU's part out.
    """
    total = 0
    for each in family(pid):
        try:
            if sys.platform == "darwin":
                text = subprocess.check_output(["footprint", str(each)], text=True)
                size, unit = re.search(r"phys_footprint_peak:\s*([\d.]+)\s*(\w+)", text).groups()
                total += int(float(size) * UNITS[unit])
            else:
                text = Path(f"/proc/{each}/status").read_text()
                total += int(re.search(r"VmHWM:\s*(\d+)", text)[1]) * 1024
        except (OSError, subprocess.CalledProcessError, AttributeError, KeyError, TypeError):
            return None
    return total


@contextmanager
def running(command: list[str], log: Path):
    """Start a server, wait until it answers, and stop it and its children afterwards."""
    url = f"http://127.0.0.1:{command[command.index('--port') + 1]}"
    try:
        httpx.get(f"{url}/health", timeout=2)
    except httpx.TransportError:
        pass
    else:
        raise RuntimeError(f"something is already running at {url}; stop it first")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as out:
        process = subprocess.Popen(
            command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.time() + 300
            while True:
                if process.poll() is not None or time.time() > deadline:
                    tail = "\n".join(log.read_text().splitlines()[-15:])
                    raise RuntimeError(f"the server didn't start. End of {log}:\n{tail}")
                try:
                    if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            yield url, process.pid
        finally:
            stop(process)


def stop(process: subprocess.Popen, patience: float = 20) -> None:
    """Stop a server and everything it started, so that nothing of it slows down the next one."""
    for sign in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.time() + patience
        while time.time() < deadline:
            process.poll()  # collects the parent once it has ended, so it no longer counts
            try:
                os.killpg(process.pid, sign)
            except (ProcessLookupError, PermissionError):
                # Nobody is left. A Mac says "not permitted" when only ended processes remain.
                process.wait(patience)
                return
            time.sleep(0.2)
            sign = 0  # from here on, only ask whether the group still exists
    process.wait(patience)
