"""Qwen3's forward pass in plain PyTorch.

Shapes use these letters: B batch, T tokens, H heads, D values per head.
"""

from dataclasses import dataclass, fields
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        """Pick the fields we use out of a Hugging Face config.json."""
        return cls(**{f.name: values[f.name] for f in fields(cls)})


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Scale each vector to unit root-mean-square, then by a learned weight per value."""
    # The mean of squares can overflow or lose precision in 16 bits, so work in 32.
    wide = x.float()
    wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
    return weight * wide.to(x.dtype)


def rope_table(positions: Tensor, head_dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """The cosine and sine of every rotation angle, each [B, 1, T, D]."""
    steps = torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim
    angles = positions.float()[..., None] / theta**steps
    angles = torch.cat([angles, angles], dim=-1)[:, None]
    return angles.cos(), angles.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Turn each pair of values by an angle set by the token's position.

    Attention compares queries with keys by dot product, and after this the dot product depends on
    how far apart two tokens are, not on where they sit.
    """
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-second, first], dim=-1) * sin


def look_back(positions: Tensor, width: int) -> Tensor:
    """What each position may see, itself and all before it: [B, T] to [B, 1, T, width]."""
    return (torch.arange(width, device=positions.device) <= positions[..., None])[:, None]


class Qwen3:
    """The model as a function of token IDs. It holds weights and no other state."""

    def __init__(self, config: Config, weights: dict[str, Tensor]):
        self.config = config
        self.embedding = weights["model.embed_tokens.weight"]
        self.final_norm = weights["model.norm.weight"]
        self.output = self.embedding if config.tie_word_embeddings else weights["lm_head.weight"]
        self.layers = []
        for i in range(config.num_hidden_layers):
            prefix = f"model.layers.{i}."
            self.layers.append(
                {
                    name.removeprefix(prefix).removesuffix(".weight"): tensor
                    for name, tensor in weights.items()
                    if name.startswith(prefix)
                }
            )

    @property
    def device(self) -> torch.device:
        return self.embedding.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embedding.dtype

    @torch.inference_mode()
    def __call__(self, tokens: Tensor, cache=None, last_only: bool = False) -> Tensor:
        """Token IDs [B, T] in, a score for every possible next token [B, T, vocab] out.

        With a cache, `tokens` holds only the tokens it hasn't seen, and the cache says where they
        sit and what they may look at. `last_only` scores just the last position, which is all that
        generation needs.
        """
        c = self.config
        T = tokens.shape[1]
        if cache:
            positions, mask = cache.begin(T)
        else:
            positions = torch.arange(T, device=tokens.device)[None]
            mask = look_back(positions, T)
        # One row per query, with the queries lined up as `attention` does it.
        mask = mask.repeat(1, 1, c.num_attention_heads // c.num_key_value_heads, 1)
        cos, sin = rope_table(positions, c.head_dim, c.rope_theta)
        rope = cos.to(self.dtype), sin.to(self.dtype)

        x = F.embedding(tokens, self.embedding)
        for i, layer in enumerate(self.layers):
            store = partial(cache.store, i) if cache else None
            x = x + self.attention(layer, self.norm(x, layer["input_layernorm"]), rope, mask, store)
            x = x + self.feed_forward(layer, self.norm(x, layer["post_attention_layernorm"]))
        if cache:
            cache.advance(T)
        if last_only:
            x = x[:, -1:]
        return self.logits(self.norm(x, self.final_norm))

    def norm(self, x: Tensor, weight: Tensor) -> Tensor:
        return rms_norm(x, weight, self.config.rms_norm_eps)

    def attention(
        self,
        layer: dict[str, Tensor],
        x: Tensor,
        rope: tuple[Tensor, Tensor],
        mask: Tensor,
        store=None,
    ) -> Tensor:
        """Let each token gather information from itself and the tokens before it."""
        c = self.config
        B, T, _ = x.shape

        def heads(name: str) -> Tensor:
            return F.linear(x, layer[f"self_attn.{name}"]).view(B, T, -1, c.head_dim)

        q = self.norm(heads("q_proj"), layer["self_attn.q_norm"]).transpose(1, 2)
        k = self.norm(heads("k_proj"), layer["self_attn.k_norm"]).transpose(1, 2)
        v = heads("v_proj").transpose(1, 2)
        q, k = rotate(q, *rope), rotate(k, *rope)
        if store:
            k, v = store(k, v)  # now includes the earlier tokens

        # Grouped-query attention: several query heads share one key and value head, which makes
        # the cache smaller. Line the sharing heads' queries up as extra rows, since repeating the
        # keys and values instead would copy the whole cache at every step.
        share = c.num_attention_heads // c.num_key_value_heads
        q = q.reshape(B, c.num_key_value_heads, share * T, c.head_dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.view(B, c.num_attention_heads, T, c.head_dim)
        return F.linear(out.transpose(1, 2).reshape(B, T, -1), layer["self_attn.o_proj"])

    def feed_forward(self, layer: dict[str, Tensor], x: Tensor) -> Tensor:
        """Transform each token on its own. One projection gates the other."""
        gate = F.silu(F.linear(x, layer["mlp.gate_proj"]))
        return F.linear(gate * F.linear(x, layer["mlp.up_proj"]), layer["mlp.down_proj"])

    def logits(self, x: Tensor) -> Tensor:
        return F.linear(x, self.output)
