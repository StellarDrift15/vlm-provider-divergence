"""Image preparation: one deterministic path from a benchmark image to the bytes sent.

Every image is converted to RGB, resized so its longest side is at most
`max_side` (aspect ratio kept, LANCZOS), and encoded as PNG or JPEG. The SHA-256
of the encoded bytes identifies the exact input in logs and cache keys, so two
providers are only compared on byte-identical inputs.
"""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

from PIL import Image


def load_rgb(src) -> Image.Image:
    """Accept a PIL image, a path, or raw bytes."""
    if isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(src))
    else:
        img = Image.open(Path(src))
    return img.convert("RGB")


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if max_side <= 0 or longest <= max_side:
        return img.copy()
    scale = max_side / longest
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def encode(img: Image.Image, fmt: str = "png", jpeg_quality: int = 95) -> bytes:
    buf = io.BytesIO()
    fmt = fmt.lower()
    if fmt == "png":
        img.save(buf, format="PNG")            # no optimize: keeps encoding fast and stable
    elif fmt in ("jpg", "jpeg"):
        img.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
    else:
        raise ValueError(f"unknown image format {fmt!r}")
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def data_url(b: bytes, fmt: str = "png") -> str:
    mime = "image/png" if fmt.lower() == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(b).decode("ascii")


def blank_like(img: Image.Image, grey: int = 128) -> Image.Image:
    """Uniform grey image of the same size: the blank-image control (A4)."""
    return Image.new("RGB", img.size, (grey, grey, grey))


def qwen_image_tokens(width: int, height: int, patch: int = 32) -> int:
    """Approximate image-token count for Qwen3-VL: one token per 32x32 patch, plus 2.
    Used only for cost estimates; the billed count is read from each response's usage."""
    return -(-width // patch) * -(-height // patch) + 2
