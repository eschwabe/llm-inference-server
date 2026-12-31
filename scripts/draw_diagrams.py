"""Draw docs/diagrams/*.d2 as SVG, once in light colors and once in dark.

GitHub doesn't draw D2, so the pictures are committed too.
Run: uv run --only-group docs python -m scripts.draw_diagrams
"""

import subprocess
from pathlib import Path

DIAGRAMS = Path(__file__).parent.parent / "docs" / "diagrams"
SHARED = {"light", "dark", "style"}  # colors and classes that the diagrams import
LIGHT = "...@light"


def draw(source: str, name: str) -> None:
    command = ["d2", "--scale", "1", "--omit-version", "-", name]
    subprocess.run(command, input=source, text=True, check=True, cwd=DIAGRAMS, encoding="utf-8")


if __name__ == "__main__":
    for path in sorted(DIAGRAMS.glob("*.d2")):
        if path.stem in SHARED:
            continue
        source = path.read_text(encoding="utf-8")
        if LIGHT not in source:
            raise ValueError(f"{path} doesn't import its colors with {LIGHT}")
        draw(source, f"{path.stem}.svg")
        draw(source.replace(LIGHT, "...@dark", 1), f"{path.stem}-dark.svg")
