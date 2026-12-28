"""Find the model on disk and load its weights into a plain dict of tensors."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from core.model import Config, Qwen3

REPO = "Qwen/Qwen3-0.6B"
# Pinned, so a change upstream can't move the reference output.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = ["config.json", "generation_config.json", "tokenizer.json", "*.safetensors"]


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_dir(download: bool = False) -> Path:
    """The local folder that holds the model. Raises if it isn't downloaded yet."""
    path = snapshot_download(
        REPO, revision=REVISION, allow_patterns=FILES, local_files_only=not download
    )
    if not list(Path(path).glob("*.safetensors")):
        raise FileNotFoundError(f"no weights in {path}; run scripts/download_model.py")
    return Path(path)


def load_config(path: Path) -> dict:
    return json.loads((path / "config.json").read_text())


def load_end_tokens(path: Path) -> list[int]:
    ids = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    return ids if isinstance(ids, list) else [ids]


def load_weights(
    path: Path, dtype: torch.dtype = torch.float32, device: str = "cpu"
) -> dict[str, torch.Tensor]:
    """Every weight, keyed by its Hugging Face name."""
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        for name, tensor in load_file(file).items():
            weights[name] = tensor.to(device=device, dtype=dtype)
    if load_config(path)["tie_word_embeddings"]:
        # The file stores the output layer too, but it is a copy of the embedding table.
        weights.pop("lm_head.weight", None)
    return weights


def load_model(path: Path, dtype: torch.dtype = torch.float32, device: str = "cpu") -> Qwen3:
    return Qwen3(Config.from_dict(load_config(path)), load_weights(path, dtype, device))
