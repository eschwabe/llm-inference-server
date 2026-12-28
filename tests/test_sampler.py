import torch

from core.request import Request
from core.sampler import choose, greedy, sample

LOGITS = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))


def draw(count=4000, **options):
    generator = torch.Generator().manual_seed(0)
    picks = sample(LOGITS.expand(count, -1), generator=generator, **options)
    return torch.bincount(picks, minlength=4) / count


def test_each_row_follows_its_own_request():
    rows = LOGITS.expand(4, -1)
    done = Request([1], 5, temperature=1.0, finish_reason="length")
    requests = [Request([1], 5), Request([1], 5, temperature=1.0, top_p=0.01), done, None]
    assert choose(rows, requests)[:2] == greedy(rows)[:2].tolist() == [0, 0]


def test_sampling_follows_the_probabilities():
    assert torch.allclose(draw(temperature=1), torch.tensor([0.5, 0.3, 0.15, 0.05]), atol=0.03)


def test_top_p_keeps_the_token_that_crosses_the_line():
    share = draw(temperature=1, top_p=0.7)
    assert share[2] == share[3] == 0
    assert torch.allclose(share[:2], torch.tensor([0.625, 0.375]), atol=0.03)


def test_tiny_top_p_still_picks_a_token():
    for top_p in (0.01, 1e-50, 0):
        assert draw(temperature=1, top_p=top_p).tolist() == [1, 0, 0, 0]


def test_barely_positive_temperature_is_greedy():
    for temperature in (1e-39, 1e-6):
        assert choose(LOGITS, [Request([1], 5, temperature=temperature)]) == [0]
