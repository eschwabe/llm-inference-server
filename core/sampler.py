"""Choose the next token from the model's scores."""

import torch
from torch import Tensor


def greedy(logits: Tensor) -> Tensor:
    """The highest-scoring token for each row of [B, vocab]."""
    return logits.argmax(dim=-1)


def sample(
    logits: Tensor, temperature: float, top_p: float = 1.0, generator: torch.Generator | None = None
) -> Tensor:
    """Pick at random, weighted by score, from the likeliest tokens that add up to top_p."""
    if temperature == 0:
        return greedy(logits)
    # On the CPU in 32 bits, so a seed gives the same tokens on every device.
    probs = torch.softmax(logits.float().cpu() / temperature, dim=-1)
    if top_p < 1:
        ordered, order = probs.sort(dim=-1, descending=True)
        # Drop a token if the likelier ones already reach top_p. The first always stays.
        ordered[ordered.cumsum(-1) - ordered >= top_p] = 0
        probs = torch.zeros_like(probs).scatter(-1, order, ordered)
    return torch.multinomial(probs, 1, generator=generator)[:, 0].to(logits.device)


def choose(logits: Tensor, requests: list) -> list[int]:
    """Pick the next token for each request, one row of [B, vocab] each, by its own settings."""
    # Reading a result makes the CPU wait for the GPU, so read the whole batch at once.
    tokens = greedy(logits).tolist()
    for row, request in enumerate(requests):
        if request.temperature > 0:
            picked = sample(
                logits[row : row + 1], request.temperature, request.top_p, request.generator
            )
            tokens[row] = int(picked)
    return tokens
