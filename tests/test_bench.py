import json
import sys

import pytest

import bench.run
from bench.run import EXPERIMENTS, FILES, committed_predictions, measure, prediction
from bench.servers import ours, running
from bench.workloads import WORKLOADS, build


def test_every_experiment_has_a_prediction_to_wait_for():
    text = committed_predictions()
    for title, _ in EXPERIMENTS.values():
        prediction(text, title)  # raises if the section is missing
    assert set(FILES) == set(EXPERIMENTS)


def test_only_a_written_prediction_counts():
    text = "## 1. A\n\n**Prediction:** _to be written_\n\n**Result:** x\n\n## 2. B\n\n"
    text += "**Prediction:** Half,\nbecause.\n\n**Result:** _not measured_\n"
    assert prediction(text, "1. ") is None
    assert prediction(text, "2. ") == "Half,\nbecause."
    with pytest.raises(ValueError):
        prediction(text, "3. ")


def test_nothing_runs_without_a_prediction(monkeypatch):
    monkeypatch.setattr(bench.run, "committed_predictions", lambda: "## 1. A\n\n**Prediction:**\n")
    monkeypatch.setitem(EXPERIMENTS, "1", ("1. ", lambda runs: pytest.fail("it ran")))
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
    from bench.workloads import Job

    return Job([1, 2, 3], output, 0.0)
