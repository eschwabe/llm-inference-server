import json
import sys

import pytest

import bench.run
from bench.run import EXPERIMENTS, Experiment, committed_predictions, measure, prediction
from bench.servers import ours, running
from bench.step_times import decode_time, prefill_time
from bench.workloads import WORKLOADS, Job, build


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


def test_workloads_fit_the_room_reserved():
    for name, length in bench.run.LENGTH.items():
        assert max(len(job.prompt) + job.output for job in build(name)) <= length
    assert set(bench.run.LENGTH) == set(WORKLOADS) - {"warmup"}


def test_a_server_that_cannot_start_says_why(tmp_path):
    command = [sys.executable, "-c", "raise SystemExit('no such GPU')", "--port", "8009"]
    with pytest.raises(RuntimeError, match="no such GPU"), running(command, tmp_path / "log"):
        pass


def test_step_times_cover_every_row(tiny_model):
    assert decode_time(tiny_model, 3, "cpu", length=20, steps=4) > 0
    assert prefill_time(tiny_model, 20, "cpu", runs=1) > 0


@pytest.mark.weights
def test_measuring_a_real_server(real_model_dir, monkeypatch, tmp_path):
    """The whole path on a tiny workload. The numbers mean nothing here."""
    monkeypatch.setattr(bench.run, "RESULTS", tmp_path)
    monkeypatch.setitem(WORKLOADS, "warmup", lambda rng: [_job(2)])
    monkeypatch.setitem(WORKLOADS, "smoke", lambda rng: [_job(3), _job(5)])
    result = measure("ours", ours("--device", "cpu", max_length=64, batch=2), "smoke", runs=1)
    assert result["useful"]["median"] == 2 + 4
    assert result["peak_memory_bytes"]["median"] > 2**30
    json.dumps(result)


def _job(output):
    return Job([1, 2, 3], output, 0.0)
