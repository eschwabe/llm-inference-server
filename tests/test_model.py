"""core/model.py must agree with transformers."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).parent.parent
PROMPTS = json.loads((ROOT / "tests" / "prompts.json").read_text())
REFERENCE = ROOT / "data" / "reference_logits.safetensors"


@pytest.mark.weights
@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda p: p["name"])
def test_logits_match_transformers(prompt, real_model):
    if not REFERENCE.exists():
        pytest.skip("no reference logits: python -m scripts.save_reference")
    expected = load_file(REFERENCE)[prompt["name"]]
    actual = real_model(torch.tensor([prompt["tokens"]]))[0]
    assert (actual - expected).abs().max() < 0.001


def test_tiny_logits_match_transformers(tiny_model, tiny_reference):
    tokens = torch.randint(0, 97, (3, 50), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        expected = tiny_reference(tokens).logits
    assert (tiny_model(tokens) - expected).abs().max() < 1e-5


def test_a_token_never_sees_later_tokens(tiny_model):
    tokens = torch.arange(20)[None]
    changed = tokens.clone()
    changed[0, 12:] = 5
    before, after = tiny_model(tokens), tiny_model(changed)
    assert torch.equal(before[0, :12], after[0, :12])
    assert not torch.allclose(before[0, 12:], after[0, 12:])
