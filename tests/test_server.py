import asyncio
import json
import threading
import time

import httpx
import pytest
import uvicorn
from tokenizers import Tokenizer, models, pre_tokenizers

from bench.loadgen import lines, run, summarize
from bench.workloads import WORKLOADS, Job, build
from core.generate import generate
from core.scheduler import SerialScheduler
from server.app import create_app
from server.engine import Engine


def word_tokenizer() -> Tokenizer:
    """Token 7 is the word "w7"."""
    tokenizer = Tokenizer(models.WordLevel({f"w{i}": i for i in range(97)}, unk_token="w0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tokenizer


class Running:
    """A real server on a real port, so disconnects behave as they do in use."""

    def __init__(self, scheduler, end_tokens=()):
        self.engine = Engine(scheduler)
        app = create_app(self.engine, word_tokenizer(), "tiny", end_tokens)
        self.server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run)

    def __enter__(self):
        self.thread.start()
        wait_for(lambda: self.server.started)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.client = httpx.Client(base_url=self.url, timeout=30)
        return self

    def __exit__(self, *_):
        self.client.close()
        self.server.should_exit = True
        self.thread.join()

    def complete(self, **body):
        return self.client.post("/v1/completions", json={"temperature": 0, **body})


def wait_for(condition, seconds=10):
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.005)


@pytest.fixture
def server(tiny_model):
    with Running(SerialScheduler(tiny_model, 512)) as running:
        yield running


def chunks(response) -> list[dict]:
    lines = [line.removeprefix("data: ") for line in response.text.split("\n\n") if line]
    assert lines.pop() == "[DONE]"
    return [json.loads(line) for line in lines]


def test_completion(server, tiny_model):
    expected = list(generate(tiny_model, [1, 2, 3], 10))
    body = server.complete(prompt=[1, 2, 3], max_tokens=10, return_token_ids=True).json()
    assert body["choices"][0]["token_ids"] == expected
    assert body["choices"][0]["text"].split() == [f"w{t}" for t in expected]
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 10, "total_tokens": 13}


def test_streaming_gives_the_same_answer(server):
    ask = {"prompt": "w1 w2 w3", "max_tokens": 10, "return_token_ids": True}
    whole = server.complete(**ask).json()
    parts = chunks(server.complete(**ask, stream=True, stream_options={"include_usage": True}))
    assert parts.pop()["usage"] == whole["usage"]
    choices = [part["choices"][0] for part in parts]
    assert [t for c in choices for t in c["token_ids"]] == whole["choices"][0]["token_ids"]
    assert "".join(c["text"] for c in choices) == whole["choices"][0]["text"]
    assert [c["finish_reason"] for c in choices] == [None] * 10 + ["length"]


def test_end_token_stops_unless_ignored(tiny_model):
    expected = list(generate(tiny_model, [5], 20))
    end = expected[4]
    with Running(SerialScheduler(tiny_model, 512), end_tokens=[end]) as server:
        ask = {"prompt": [5], "max_tokens": 20, "return_token_ids": True}
        stopped = server.complete(**ask).json()["choices"][0]
        ignored = server.complete(**ask, ignore_eos=True).json()["choices"][0]
    assert stopped["token_ids"] == expected[: expected.index(end) + 1]
    assert stopped["finish_reason"] == "stop"
    assert ignored["token_ids"] == expected


def test_stats_count_and_reset(server):
    server.complete(prompt=[1], max_tokens=5)
    assert server.client.get("/stats").json()["useful"] == 4
    server.client.post("/stats/reset")
    assert not any(server.client.get("/stats").json().values())


def test_a_seed_repeats_a_random_answer(server):
    ask = {"prompt": [1], "max_tokens": 20, "temperature": 1.0, "return_token_ids": True}
    answers = [server.complete(**ask, seed=s).json()["choices"][0]["token_ids"] for s in (1, 1, 2)]
    assert answers[0] == answers[1] != answers[2]


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": []},
        {"prompt": [97]},
        {"prompt": [-1]},
        {"prompt": [1], "max_tokens": 0},
        {"prompt": [1], "max_tokens": 5000},
        {"prompt": [1], "n": 2},
        {"prompt": [1], "seed": 2**64},
        {"prompt": [1], "model": "other"},
    ],
)
def test_bad_requests_are_refused(server, body):
    assert server.complete(**body).status_code in (400, 404, 422)
    assert server.complete(prompt=[1], max_tokens=1).status_code == 200


@pytest.mark.parametrize("stream", [True, False])
def test_disconnecting_cancels_the_request(server, stream, monkeypatch):
    seen = []
    submit = server.engine.submit
    monkeypatch.setattr(server.engine, "submit", lambda r: (seen.append(r), submit(r)))
    # Slow the model down, so the request can't finish before the client leaves.
    model = server.engine.scheduler.model
    original = model.feed_forward
    monkeypatch.setattr(model, "feed_forward", lambda *a: (time.sleep(0.003), original(*a))[1])

    ask = {"prompt": [1], "max_tokens": 500, "temperature": 0, "stream": stream}
    with httpx.Client(base_url=server.url, timeout=0.3) as client:
        if stream:
            with client.stream("POST", "/v1/completions", json=ask) as response:
                next(response.iter_lines())
        else:
            with pytest.raises(httpx.ReadTimeout):
                client.post("/v1/completions", json=ask)
    wait_for(lambda: seen[0].finished, 5)
    assert seen[0].finish_reason == "cancelled"
    assert len(seen[0].output) < 500
    assert server.complete(prompt=[1], max_tokens=1).status_code == 200


@pytest.mark.parametrize("odd", [{"temperature": 1e-40}, {"temperature": 1, "top_p": 1e-50}])
def test_extreme_sampling_does_not_stop_the_server(server, odd):
    assert server.complete(prompt=[1], **odd).status_code == 200
    assert server.client.get("/health").status_code == 200


def test_load_generator_reports_a_refused_request(server):
    jobs = [Job([1], 5), Job([1], 5000), Job([1], 5, after=5)]
    with pytest.raises(ExceptionGroup, match="unhandled"):
        asyncio.run(run(server.url, jobs))


def test_load_generator_survives_unusual_line_breaks():
    class Odd(httpx.AsyncByteStream):
        async def __aiter__(self):
            for part in ("data: a\u2028b\r\n\nda".encode(), b"ta: c\n"):
                yield part

    async def collect():
        return [line async for line in lines(httpx.Response(200, stream=Odd()))]

    assert asyncio.run(collect()) == ["data: a\u2028b", "", "data: c"]


def test_a_crash_fails_requests_instead_of_hanging(tiny_model):
    class Broken(SerialScheduler):
        def step(self):
            raise RuntimeError("out of memory")

    with Running(Broken(tiny_model, 512)) as server:
        assert server.complete(prompt=[1]).status_code == 500
        assert server.complete(prompt=[1]).status_code == 503
        assert server.client.get("/health").status_code == 503


def test_load_generator_times_every_token(server):
    jobs = [Job([1, 2], 20), Job([3], 10), Job([4], 5, after=10)]
    timings = asyncio.run(run(server.url, jobs))
    assert [len(t.arrivals) for t in timings] == [20, 10, 5]
    assert timings[2].sent > max(timings[0].arrivals[9], timings[1].arrivals[9])
    assert summarize(timings)["tokens_per_second"] > 0


@pytest.mark.parametrize("name", WORKLOADS)
def test_workloads_repeat_exactly(name):
    assert build(name) == build(name)
    assert build(name) != build(name, seed=1)
    assert all(len(job.prompt) + job.output <= WORKLOADS[name].max_length for job in build(name))
