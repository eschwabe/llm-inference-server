import pytest
import torch

from core.cache import KVCache
from core.generate import generate, generate_uncached
from tests.prompts import PROMPTS


@pytest.mark.parametrize("length", [1, 2, 17])
def test_cache_gives_the_same_tokens(tiny_model, length):
    prompt = list(range(length))
    assert list(generate(tiny_model, prompt, 60)) == list(generate_uncached(tiny_model, prompt, 60))


def test_a_prompt_can_arrive_in_pieces(tiny_model):
    tokens = torch.arange(30)[None]
    cache = KVCache(tiny_model, 1, 30)
    pieces = [tiny_model(piece, cache) for piece in tokens.split([11, 1, 18], dim=1)]
    assert torch.allclose(torch.cat(pieces, dim=1), tiny_model(tokens), atol=1e-5)
    assert cache.length == 30


def test_generate_stays_inside_its_cache(tiny_model):
    assert len(list(generate(tiny_model, [1, 2, 3], 1))) == 1
    assert len(list(generate(tiny_model, [1, 2, 3], 5))) == 5


@pytest.mark.weights
def test_256_tokens_match_one_full_pass(real_model):
    """The same claim as the slow test below: each token depends only on the ones before it, so one
    uncached pass over the finished text shows every choice the uncached version would make."""
    prompt = PROMPTS[-1]["tokens"]
    cached = list(generate(real_model, prompt, 256))
    scores = real_model(torch.tensor([prompt + cached[:-1]]))
    assert cached == scores[0, len(prompt) - 1 :].argmax(-1).tolist()


@pytest.mark.weights
@pytest.mark.slow
def test_256_tokens_match_with_real_weights(real_model):
    prompt = PROMPTS[-1]["tokens"]
    cached = list(generate(real_model, prompt, 256))
    assert cached == list(generate_uncached(real_model, prompt, 256))


def test_a_full_cache_refuses_more(tiny_model):
    cache = KVCache(tiny_model, 1, 5)
    tiny_model(torch.arange(5)[None], cache)
    with pytest.raises(ValueError, match="don't fit"):
        tiny_model(torch.tensor([[1]]), cache)
