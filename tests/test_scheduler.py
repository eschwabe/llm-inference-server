import random

import pytest
import torch

from core.batch import PaddedCache, pad
from core.generate import generate
from core.request import Request
from core.scheduler import SerialScheduler, StaticScheduler
from tests.prompts import PROMPTS

BATCHED = [StaticScheduler]


def run(scheduler, limit=100_000) -> None:
    for _ in range(limit):
        if not scheduler.step():
            return
    raise AssertionError("the scheduler never ran out of work")


def random_requests(count: int, seed: int, vocab=97) -> list[Request]:
    rng = random.Random(seed)
    return [
        Request([rng.randrange(vocab) for _ in range(rng.randint(1, 60))], rng.randint(1, 40))
        for _ in range(count)
    ]


def test_padding_does_not_change_the_scores(tiny_model):
    prompts = [[1, 2, 3], list(range(20)), [7]]
    tokens, padding = pad(prompts, "cpu")
    logits = tiny_model(tokens, PaddedCache(tiny_model, padding, 20), last_only=True)
    assert not logits.isnan().any()
    for row, prompt in enumerate(prompts):
        alone = tiny_model(torch.tensor([prompt]), last_only=True)
        assert torch.allclose(logits[row], alone[0], atol=1e-5)


@pytest.mark.parametrize("policy", [SerialScheduler, *BATCHED])
def test_each_request_gets_the_answer_it_gets_alone(tiny_model, policy):
    scheduler = policy(tiny_model, 100, 4)
    requests = random_requests(15, seed=1)
    for request in requests:
        scheduler.submit(request)
    run(scheduler)
    for request in requests:
        assert request.output == list(generate(tiny_model, request.prompt, request.max_tokens))
        assert request.finish_reason == "length"


@pytest.mark.parametrize("policy", [SerialScheduler, *BATCHED])
def test_cancelling_one_leaves_the_others_alone(tiny_model, policy):
    scheduler = policy(tiny_model, 100, 4)
    requests = [Request([i + 1], 30) for i in range(6)]
    for request in requests:
        scheduler.submit(request)
    for _ in range(5):
        scheduler.step()
    requests[0].cancel()  # running
    requests[5].cancel()  # waiting
    run(scheduler)
    assert requests[0].finish_reason == requests[5].finish_reason == "cancelled"
    assert requests[5].output == []
    for request in requests[1:5]:
        assert request.output == list(generate(tiny_model, request.prompt, 30))


@pytest.mark.parametrize("policy", [SerialScheduler, *BATCHED])
def test_impossible_requests_are_refused(tiny_model, policy):
    scheduler = policy(tiny_model, 100, 4)
    for prompt, tokens in [([], 5), ([1], 0), ([1] * 50, 52)]:
        with pytest.raises(ValueError):
            scheduler.submit(Request(prompt, tokens))
    scheduler.submit(Request([1] * 50, 51))
    run(scheduler)


def test_static_batching_wastes_finished_rows(tiny_model):
    scheduler = StaticScheduler(tiny_model, 100, 4)
    for tokens in (1, 5, 5, 9):
        scheduler.submit(Request([1], tokens))
    run(scheduler)
    # Prefill gives the first token, then the longest request needs 8 more steps of 4 rows.
    assert scheduler.stats == {"steps": 8, "slots": 32, "rows": 32, "useful": 0 + 4 + 4 + 8}


def test_a_static_group_stays_within_max_length(tiny_model):
    scheduler = StaticScheduler(tiny_model, 100, 4)
    requests = [Request([1] * 99, 2), Request([1], 100), Request([1], 3)]
    for request in requests:
        scheduler.submit(request)
    scheduler.step()
    assert scheduler.group == requests[:1]
    run(scheduler)
    assert [len(r.output) for r in requests] == [2, 100, 3]


@pytest.mark.parametrize("policy", BATCHED)
def test_a_batch_of_zero_is_refused(tiny_model, policy):
    with pytest.raises(ValueError):
        policy(tiny_model, 100, 0)


@pytest.mark.weights
@pytest.mark.parametrize("policy", BATCHED)
def test_batched_output_matches_with_real_weights(real_model, policy):
    scheduler = policy(real_model, 256, 4)
    requests = [Request(p["tokens"], 8 * (i + 1)) for i, p in enumerate(PROMPTS)]
    for request in requests:
        scheduler.submit(request)
    run(scheduler)
    for request in requests:
        assert request.output == list(generate(real_model, request.prompt, request.max_tokens))
