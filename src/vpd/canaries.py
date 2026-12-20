"""Construction-labelled canary images.

Each canary is a white canvas with one random 6-digit code drawn in black at a
known font size and position. The answer is known because the code drew it, so
no labelling is needed. Two uses:

* Silent image drops. On large, easy canaries any endpoint that sees the image
  should read the code; accuracy near zero means the image never arrived.
* Effective resolution cap. The same font size is drawn on canvases of growing
  size. If an endpoint downscales large images before the model sees them,
  small text stops being legible on big canvases first.

Images are deterministic for a given seed, Pillow version and font. Their
SHA-256 values are written to data/canaries/<run>/manifest.jsonl, so a rerun on
another machine can tell whether it drew the same pixels.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import to_rel
from .images import encode, sha256_bytes


def _font(px: int) -> tuple[ImageFont.ImageFont, str]:
    """Pillow's bundled scalable font (Pillow >= 10.1), else DejaVu Sans if present."""
    try:
        return ImageFont.load_default(size=px), "pillow-default"
    except TypeError:
        pass
    for cand in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(cand, px), "DejaVuSans"
        except OSError:
            continue
    raise RuntimeError("No scalable font found: upgrade Pillow to >= 10.1")


def render(code: str, canvas: int, font_px: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (canvas, canvas), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font, _ = _font(font_px)
    x0, y0, x1, y1 = draw.textbbox((0, 0), code, font=font)
    tw, th = x1 - x0, y1 - y0
    margin = max(4, canvas // 32)
    x = rng.randint(margin, max(margin, canvas - tw - margin))
    y = rng.randint(margin, max(margin, canvas - th - margin))
    draw.text((x - x0, y - y0), code, fill=(0, 0, 0), font=font)
    return img


def make_canaries(out_dir: Path, cells: list[dict[str, int]], seed: int = 1729) -> list[dict[str, Any]]:
    """cells: [{"canvas": 1024, "font_px": 32, "n": 25}, ...]. Writes PNGs and returns rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for cell in cells:
        canvas, font_px, n = int(cell["canvas"]), int(cell["font_px"]), int(cell["n"])
        for i in range(n):
            code = f"{rng.randrange(10**6):06d}"
            img = render(code, canvas, font_px, rng)
            b = encode(img, "png")
            cid = f"canary_c{canvas}_f{font_px}_{i:03d}"
            path = out_dir / f"{cid}.png"
            path.write_bytes(b)
            rows.append({"item_id": cid, "benchmark": "canary", "task": "canary",
                         "question": "", "answers": [code], "canvas": canvas, "font_px": font_px,
                         "easy": font_px >= 32 and canvas <= 1024,
                         "image_path": to_rel(path), "image_sha256": sha256_bytes(b),
                         "font": _font(font_px)[1]})
    return rows
