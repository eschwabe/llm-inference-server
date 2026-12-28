"""Save logits from transformers for the fixed prompts, on CPU in float32.

core/model.py is checked against this file. Run: python -m scripts.save_reference
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from server.weights import model_dir

ROOT = Path(__file__).parent.parent
PROMPTS = ROOT / "tests" / "prompts.json"
REFERENCE = ROOT / "data" / "reference_logits.safetensors"

if __name__ == "__main__":
    model = AutoModelForCausalLM.from_pretrained(model_dir(), dtype=torch.float32).eval()
    logits = {}
    with torch.inference_mode():
        for prompt in json.loads(PROMPTS.read_text()):
            logits[prompt["name"]] = model(torch.tensor([prompt["tokens"]])).logits[0].clone()
    REFERENCE.parent.mkdir(exist_ok=True)
    save_file(logits, REFERENCE)
    print(f"saved {len(logits)} prompts to {REFERENCE}")
