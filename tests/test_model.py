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
@pytest.mark.xfail(strict=True, raises=ImportError, reason="milestone 1 isn't built yet")
@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda p: p["name"])
def test_logits_match_transformers(prompt, real_model_dir):
    from core.model import Config, Qwen3
    from server.weights import load_config, load_weights

    if not REFERENCE.exists():
        pytest.skip("no reference logits: python -m scripts.save_reference")
    expected = load_file(REFERENCE)[prompt["name"]]
    model = Qwen3(Config.from_dict(load_config(real_model_dir)), load_weights(real_model_dir))
    actual = model(torch.tensor([prompt["tokens"]]))[0]
    assert (actual - expected).abs().max() < 0.001
