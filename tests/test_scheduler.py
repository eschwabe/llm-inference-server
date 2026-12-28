import random
from functools import partial

import pytest
import torch

from core.batch import PaddedCache, pad
from core.cache import PagedCache
from core.generate import generate
from core.request import Request
from core.scheduler import ContinuousScheduler, SerialScheduler, StaticScheduler
from tests.prompts import PROMPTS


def paged(model, max_length, batch, tokens=512, share=False, **options):
    cache = PagedCache(model, tokens, share)
    return ContinuousScheduler(model, max_length, batch, cache=cache, **options)


CONTINUOUS = [
    ContinuousScheduler,
    partial(ContinuousScheduler, chunk=7),
    paged,
    partial(paged, chunk=7),
    partial(paged, share=True),
    partial(paged, chunk=7, share=True),
]
BATCHED = [StaticScheduler, *CONTINUOUS]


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


def test_a_new_request_joins_a_running_batch(tiny_model):
    scheduler = ContinuousScheduler(tiny_model, 100, 4)
    first, second = Request([1], 30), Request([2], 5)
    scheduler.submit(first)
    for _ in range(10):
        scheduler.step()
    scheduler.submit(second)
    run(scheduler)
    # The late one arrived after 10 tokens and was done before the early one.
    assert scheduler.stats == {
        "steps": 29,
        "slots": 116,
        "rows": 25 + 2 * 4,
        "useful": 29 + 4,
        "peak_active": 2,
        "reused_tokens": 0,
    }


def test_new_arrivals_cannot_starve_a_running_request(tiny_model):
    scheduler = ContinuousScheduler(tiny_model, 100, 4)
    first = Request([1], 50)
    scheduler.submit(first)
    scheduler.step()
    for _ in range(300):
        scheduler.submit(Request([2], 1))
    for _ in range(100):
        scheduler.step()
    assert first.finished


def test_chunks_let_others_decode_during_a_long_prompt(tiny_model):
    def tokens_during_long_prompt(chunk):
        scheduler = ContinuousScheduler(tiny_model, 200, 4, chunk)
        short, long = Request([1], 100), Request([2] * 90, 3)
        scheduler.submit(short)
        scheduler.step()
        scheduler.submit(long)
        before = len(short.output)
        while not long.output:
            scheduler.step()
        return len(short.output) - before

    assert tokens_during_long_prompt(None) <= 1
    assert tokens_during_long_prompt(10) >= 8


def test_cancelling_a_half_read_prompt_frees_its_slot(tiny_model):
    scheduler = ContinuousScheduler(tiny_model, 200, 1, chunk=10)
    first, second = Request([1] * 90, 5), Request([2] * 30, 5)
    scheduler.submit(first)
    scheduler.submit(second)
    for _ in range(3):
        scheduler.step()
    first.cancel()
    run(scheduler)
    assert first.output == []
    assert second.output == list(generate(tiny_model, second.prompt, 5))


@pytest.mark.parametrize("chunk", [None, 50])
def test_shared_prefixes_skip_work_and_keep_the_answer(tiny_model, chunk):
    rng = random.Random(3)
    system = [rng.randrange(97) for _ in range(150)]  # two full pages and a bit
    prompts = [system + [i] * 10 for i in range(5)]
    prompts += [system[:128], system[:64] + [9] * 100, [8, *system]]
    scheduler = paged(tiny_model, 256, 4, tokens=2048, share=True, chunk=chunk)
    reused = []
    for prompt in prompts:
        before = scheduler.stats["reused_tokens"]
        request = Request(prompt, 10)
        scheduler.submit(request)
        run(scheduler)
        assert request.output == list(generate(tiny_model, prompt, 10))
        reused.append(scheduler.stats["reused_tokens"] - before)
    # Exactly two pages leaves one page to reuse, since the last token must run. A prompt that is
    # merely shifted by one token shares nothing.
    assert reused == [0, 128, 128, 128, 128, 64, 64, 0]


def test_requests_running_together_share_pages(tiny_model):
    scheduler = paged(tiny_model, 256, 4, tokens=512, share=True)
    first, second = (Request([5] * 128 + [i], 40) for i in range(2))
    scheduler.submit(first)
    scheduler.step()
    scheduler.submit(second)
    scheduler.step()
    scheduler.step()
    one, two = scheduler.cache.pages.values()
    assert one[:2] == two[:2]
    assert set(one[2:]).isdisjoint(two[2:])
    first.cancel()
    run(scheduler)
    assert second.output == list(generate(tiny_model, second.prompt, 40))


def test_the_longest_unused_prefix_goes_first(tiny_model):
    scheduler = paged(tiny_model, 192, 1, tokens=64 * 5, share=True)

    def reuse(token):
        before = scheduler.stats["reused_tokens"]
        scheduler.submit(Request([token] * 100, 5))  # two pages, one of them full
        run(scheduler)
        return scheduler.stats["reused_tokens"] - before

    assert [reuse(t) for t in (1, 2, 3, 4)] == [0, 0, 0, 0]
    assert reuse(1) == 64  # five pages: four prefixes and one spare
    scheduler.submit(Request([9] * 100, 5))
    run(scheduler)
    assert reuse(1) == 64
    assert reuse(2) == 0


def held(scheduler) -> list[int]:
    """The slots or pages that running requests hold."""
    if isinstance(scheduler.cache, PagedCache):
        cache = scheduler.cache
        used = {page for pages in cache.pages.values() for page in pages}
        assert used.isdisjoint(cache.unused)
        return [*used, *cache.unused]
    return list(scheduler.active)


def test_pages_fit_more_requests_in_the_same_memory(tiny_model):
    def most_at_once(scheduler):
        for _ in range(12):
            scheduler.submit(Request([1] * 40, 20))  # 59 tokens: one page
        run(scheduler)
        return scheduler.stats["peak_active"]

    assert most_at_once(ContinuousScheduler(tiny_model, 256, 2)) == 2
    assert most_at_once(paged(tiny_model, 256, 16, tokens=512)) == 8


def test_a_request_waits_until_enough_pages_are_free(tiny_model):
    scheduler = paged(tiny_model, 256, 8, tokens=256)
    requests = [Request([1] * 100, 20), Request([2] * 150, 50), Request([3], 5)]
    for request in requests:
        scheduler.submit(request)
    run(scheduler)
    for request in requests:
        assert request.output == list(generate(tiny_model, request.prompt, request.max_tokens))
    with pytest.raises(ValueError, match="holds 256"):
        paged(tiny_model, 300, 8, tokens=256)


@pytest.mark.parametrize("policy", CONTINUOUS)
def test_a_thousand_random_requests_leak_nothing(tiny_model, policy):
    rng = random.Random(0)
    scheduler = policy(tiny_model, 100, 8)
    everything = sorted(scheduler.cache.free)
    arriving = random_requests(1000, seed=2)
    everyone = list(arriving)
    while arriving or scheduler.running() or scheduler.waiting:
        for _ in range(min(len(arriving), rng.choice([0, 0, 0, 1, 1, 2, 5]))):
            scheduler.submit(arriving.pop())
        current = [*scheduler.running(), *scheduler.waiting]
        if current and rng.random() < 0.03:
            rng.choice(current).cancel()
        scheduler.step()
        assert len(scheduler.running()) <= 8
        assert sorted([*scheduler.cache.free, *held(scheduler)]) == everything
    assert not scheduler.step()  # frees the last slots, and has nothing else to do
    assert sorted([*scheduler.cache.free, *held(scheduler)]) == everything
    assert not any(scheduler.cache.lengths)

    reasons = [request.finish_reason for request in everyone]
    assert reasons.count("cancelled") > 50
    assert reasons.count("length") + reasons.count("cancelled") == 1000
    # Slots were reused about 125 times each, so also check that nothing leaked between owners.
    for request in everyone[::10]:
        alone = list(generate(tiny_model, request.prompt, request.max_tokens))
        assert request.output == alone[: len(request.output)]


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
