import functools
import subprocess
import sys
import time

import pytest

import bench.run
from bench.run import EXPERIMENTS, Experiment, committed_predictions, finished, measure, prediction
from bench.servers import ours, running, stop
from bench.step_times import decode_time, prefill_time
from bench.workloads import WORKLOADS, Job, Workload


def test_every_experiment_has_a_prediction_to_wait_for():
    text = committed_predictions()
    for experiment in EXPERIMENTS.values():
        prediction(text, experiment.title)  # raises if the section is missing


def test_only_a_written_prediction_counts():
    text = "## 1. A\n\n**Prediction:** _to be written_\n\n**Result:** x\n\n## 2. B\n\n"
    text += "**Prediction:** Half,\nbecause.\n\n**Result:** _not measured_\n"
    assert prediction(text, "1. ") is None
    assert prediction(text, "2. ") == "Half,\nbecause."
    with pytest.raises(ValueError):
        prediction(text, "3. ")


def test_nothing_runs_without_a_prediction(monkeypatch):
    monkeypatch.setattr(bench.run, "committed_predictions", lambda: "## 1. A\n\n**Prediction:**\n")
    monkeypatch.setitem(
        EXPERIMENTS, "1", Experiment("1. ", "x", lambda runs: pytest.fail("it ran"))
    )
    monkeypatch.setattr(sys, "argv", ["run", "1"])
    with pytest.raises(SystemExit, match="no committed prediction"):
        bench.run.main()


def test_a_rough_result_does_not_block_a_thorough_one(monkeypatch, tmp_path):
    monkeypatch.setattr(bench.run, "RESULTS", tmp_path)
    assert not finished("x", 1)
    (tmp_path / "x.json").write_text('{"runs": 1}')
    assert finished("x", 1)
    assert not finished("x", 5)


def test_stopping_a_server_stops_its_children():
    child = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    parent = f"""
import subprocess, sys, time
print(subprocess.Popen([sys.executable, "-c", {child!r}]).pid, flush=True)
time.sleep(60)
"""
    command = [sys.executable, "-c", parent]
    process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.PIPE)
    child_pid = process.stdout.readline().decode().strip()
    time.sleep(0.5)  # until the child ignores SIGTERM
    stop(process, patience=1)
    assert process.returncode is not None
    state = subprocess.run(["ps", "-o", "stat=", "-p", child_pid], capture_output=True, text=True)
    assert state.stdout.strip() in ("", "Z")  # gone, or ended and waiting to be collected


def test_a_server_that_cannot_start_says_why(tmp_path):
    command = [sys.executable, "-c", "raise SystemExit('no such GPU')", "--port", "8009"]
    with pytest.raises(RuntimeError, match="no such GPU"), running(command, tmp_path / "log"):
        pass


def test_step_times_cover_every_row(tiny_model):
    assert decode_time(tiny_model, 3, "cpu", length=20, steps=4) > 0
    assert decode_time(tiny_model, 3, "cpu", length=60, steps=8, paged=True) > 0
    assert min(prefill_time(tiny_model, 20, "cpu", runs=1)) > 0


@pytest.mark.weights
def test_measuring_a_real_server(real_model_dir, monkeypatch, tmp_path):
    """The whole path on a tiny workload. The numbers mean nothing here."""
    monkeypatch.setattr(bench.run, "RESULTS", tmp_path)
    small = Workload(lambda rng: [Job([1, 2, 3], 3), Job([1, 2, 3], 5)], max_length=64)
    monkeypatch.setitem(WORKLOADS, "smoke", small)
    command = functools.partial(ours, "--device", "cpu", batch=2)
    result = measure("ours", command, "smoke", runs=1)
    assert result["useful"]["median"] == 2 + 4
    assert 0 < result["idle_share"]["median"] < 1
    assert result["peak_memory_bytes"]["median"] > 0
    monkeypatch.setattr(bench.run, "one_run", lambda *args: pytest.fail("measured twice"))
    assert measure("ours", command, "smoke", runs=1) == result
