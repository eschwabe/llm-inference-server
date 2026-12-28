"""Choose the next token from the model's scores."""

import torch
from torch import Tensor


# Below this, dividing by the temperature could overflow, and the likeliest token wins anyway.
COLDEST = 1e-5


def greedy(logits: Tensor) -> Tensor:
    """The highest-scoring token for each row of [B, vocab]."""
    return logits.argmax(dim=-1)


def sample(
    logits: Tensor, temperature: float, top_p: float = 1.0, generator: torch.Generator | None = None
) -> Tensor:
    """Pick at random, weighted by score, from the likeliest tokens that add up to top_p."""
    if temperature < COLDEST:
        return greedy(logits)
    # On the CPU in 32 bits, so a seed gives the same tokens on every device.
    probs = torch.softmax(logits.float().cpu() / temperature, dim=-1)
    if top_p < 1:
        ordered, order = probs.sort(dim=-1, descending=True)
        # Drop a token if the likelier ones already reach top_p. The first always stays.
        drop = ordered.cumsum(-1) - ordered >= top_p
        drop[:, 0] = False
        ordered[drop] = 0
        probs = torch.zeros_like(probs).scatter(-1, order, ordered)
    return torch.multinomial(probs, 1, generator=generator)[:, 0].to(logits.device)
