import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from core.model import Config, Qwen3
from server.weights import load_config, load_weights, model_dir

# Qwen3's shape at a size that runs in milliseconds. The sizes all differ, so a swapped
# dimension fails instead of passing by luck.
TINY = {
    "vocab_size": 97,
    "hidden_size": 24,
    "intermediate_size": 40,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 10,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "tie_word_embeddings": True,
}


@pytest.fixture(scope="session")
def tiny_reference():
    """A tiny, randomly initialized Qwen3 from transformers."""
    torch.manual_seed(0)
    config = Qwen3Config(
        **{k: v for k, v in TINY.items() if k != "rope_theta"},
        rope_parameters={"rope_type": "default", "rope_theta": 1000000},
    )
    return Qwen3ForCausalLM(config).to(torch.float32).eval()


@pytest.fixture(scope="session")
def tiny_weights(tiny_reference):
    weights = {k: v.detach().clone() for k, v in tiny_reference.state_dict().items()}
    weights.pop("lm_head.weight", None)
    return weights


@pytest.fixture(scope="session")
def tiny_model(tiny_weights):
    return Qwen3(Config.from_dict(TINY), tiny_weights)


@pytest.fixture(scope="session")
def real_model_dir():
    try:
        return model_dir()
    except FileNotFoundError:
        pytest.skip("Qwen3-0.6B isn't downloaded: python -m scripts.download_model")


@pytest.fixture(scope="session")
def real_model(real_model_dir):
    return Qwen3(Config.from_dict(load_config(real_model_dir)), load_weights(real_model_dir))
