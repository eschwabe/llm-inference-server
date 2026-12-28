import pytest

from server.weights import load_config, load_weights


@pytest.mark.weights
def test_weights_are_complete(real_model_dir):
    weights = load_weights(real_model_dir)
    layers = load_config(real_model_dir)["num_hidden_layers"]
    assert len(weights) == 2 + 11 * layers  # embedding, final norm, 11 tensors a layer
    assert "lm_head.weight" not in weights


def test_tiny_model_has_the_same_tensor_names(tiny_weights):
    assert len(tiny_weights) == 2 + 11 * 3
    assert "model.layers.0.self_attn.q_norm.weight" in tiny_weights
