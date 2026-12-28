import json
from pathlib import Path

PROMPTS = json.loads((Path(__file__).parent / "prompts.json").read_text())
