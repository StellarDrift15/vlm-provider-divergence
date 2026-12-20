"""Benchmarks: load from Hugging Face, sample deterministically, freeze the item list.

Every benchmark here ships its own answers, so scoring is automatic:

| key      | Hugging Face dataset | split      | task     | scored by                       |
|----------|----------------------|------------|----------|---------------------------------|
| ocrbench | echo840/OCRBench     | test       | ocr      | OCRBench substring match        |
| textvqa  | lmms-lab/textvqa     | validation | vqa      | VQA accuracy (10 references)    |
| chartqa  | lmms-lab/ChartQA     | test       | chart    | relaxed accuracy (5%)           |
| refcoco  | lmms-lab/RefCOCO     | val        | box      | IoU >= 0.5 with the gold box    |
| mmstar   | Lin-Chen/MMStar      | val        | mcq      | option letter exact match       |

Column names were written from the dataset cards and have NOT been checked from
this repository's build machine. Run `make inspect` first: it prints every
benchmark's columns and one example. If a column differs, `build_items` stops
with a message naming the columns it found; add the right name to FIELDS below.

Sampling: indices are drawn with random.Random(seed + benchmark offset) from the
full split, so the same config always yields the same items. The frozen list
(data/items/<run>.jsonl, committed) stores each item's source row and the SHA-256
of the exact image bytes that will be sent.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .config import DATA, to_rel
from .images import encode, load_rgb, resize_max_side, sha256_bytes

SPECS: dict[str, dict[str, str]] = {
    "ocrbench": {"hf": "echo840/OCRBench", "split": "test", "task": "ocr"},
    "textvqa": {"hf": "lmms-lab/textvqa", "split": "validation", "task": "vqa"},
    "chartqa": {"hf": "lmms-lab/ChartQA", "split": "test", "task": "chart"},
    "refcoco": {"hf": "lmms-lab/RefCOCO", "split": "val", "task": "box"},
    "mmstar": {"hf": "Lin-Chen/MMStar", "split": "val", "task": "mcq"},
}

# Candidate column names, tried in order. Extend here if `make inspect` shows others.
FIELDS: dict[str, dict[str, list[str]]] = {
    "ocrbench": {"image": ["image"], "question": ["question"], "answers": ["answer", "answers"],
                 "meta": ["question_type", "dataset"]},
    "textvqa": {"image": ["image"], "question": ["question"], "answers": ["answers"], "meta": []},
    "chartqa": {"image": ["image"], "question": ["question", "query"], "answers": ["answer", "label"],
                "meta": ["type"]},
    "refcoco": {"image": ["image"], "expression": ["answer", "refexp", "sentences", "sentence", "expression"],
                "bbox": ["bbox"], "meta": ["question_id"]},
    "mmstar": {"image": ["image"], "question": ["question"], "answers": ["answer"],
               "meta": ["category", "l2_category"]},
}

BENCH_OFFSET = {k: i * 1000 for i, k in enumerate(SPECS)}


class SchemaError(RuntimeError):
    pass


def _pick(row: dict[str, Any], names: list[str], bench: str, role: str) -> Any:
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    raise SchemaError(f"{bench}: no column for {role} among {names}; columns are {sorted(row)}. "
                      f"Add the right name to FIELDS['{bench}']['{role}'] in src/vpd/benchmarks.py.")


def _as_list(x: Any) -> list[str]:
    if isinstance(x, (list, tuple)):
        return [str(v) for v in x]
    return [str(x)]


def _bbox_norm_xyxy(bbox: list[float], w: int, h: int) -> list[float]:
    """COCO [x, y, width, height] in original pixels -> [x1, y1, x2, y2] in [0, 1]."""
    x, y, bw, bh = (float(v) for v in bbox)
    return [x / w, y / h, (x + bw) / w, (y + bh) / h]


def sample_indices(n_total: int, n: int, bench: str, seed: int, exclude: set[int] | None = None) -> list[int]:
    """Deterministic sample of row indices; rows in `exclude` (e.g. pilot items) are never drawn."""
    rng = random.Random(seed + BENCH_OFFSET[bench])
    pool = [i for i in range(n_total) if not exclude or i not in exclude]
    return sorted(rng.sample(pool, min(n, len(pool))))


def item_from_row(bench: str, idx: int, row: dict[str, Any], img_dir: Path, max_side: int) -> dict[str, Any]:
    spec, f = SPECS[bench], FIELDS[bench]
    img = load_rgb(_pick(row, f["image"], bench, "image"))
    w, h = img.size
    sent = resize_max_side(img, max_side)
    b = encode(sent, "png")
    item_id = f"{bench}_{idx:06d}"
    path = img_dir / bench / f"{item_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)
    item: dict[str, Any] = {"item_id": item_id, "benchmark": bench, "task": spec["task"],
                            "source": f"{spec['hf']}:{spec['split']}", "source_row": idx,
                            "orig_size": [w, h], "sent_size": list(sent.size),
                            "image_path": to_rel(path), "image_sha256": sha256_bytes(b)}
    if bench == "refcoco":
        expr = _as_list(_pick(row, f["expression"], bench, "expression"))[0]
        item["question"] = expr
        item["answers"] = []
        item["bbox_norm"] = _bbox_norm_xyxy(_pick(row, f["bbox"], bench, "bbox"), w, h)
    else:
        item["question"] = str(_pick(row, f["question"], bench, "question"))
        item["answers"] = _as_list(_pick(row, f["answers"], bench, "answers"))
    item["meta"] = {m: (row.get(m) if not hasattr(row.get(m), "size") else None)
                    for m in f.get("meta", []) if m in row}
    return item


def build_items(sizes: dict[str, int], seed: int, max_side: int, run: str,
                exclude: dict[str, set[int]] | None = None) -> list[dict[str, Any]]:
    """Download each benchmark (Hugging Face `datasets`), sample, resize, write images.
    `exclude` maps benchmark -> source rows already used (the pilot), kept out of this sample."""
    from datasets import load_dataset  # optional dependency: pip install datasets

    img_dir = DATA / "images" / run
    items: list[dict[str, Any]] = []
    for bench, n in sizes.items():
        if n <= 0:
            continue
        spec = SPECS[bench]
        ds = load_dataset(spec["hf"], split=spec["split"])
        idxs = sample_indices(len(ds), n, bench, seed, (exclude or {}).get(bench))
        for idx in idxs:
            items.append(item_from_row(bench, idx, ds[int(idx)], img_dir, max_side))
        print(f"  {bench}: {len(idxs)} items from {spec['hf']}:{spec['split']} ({len(ds)} rows)")
    return items


# ----------------------------------------------------------------------------- fixtures
def fixture_items(sizes: dict[str, int], seed: int, max_side: int, run: str) -> list[dict[str, Any]]:
    """Small synthetic items with the same shape as real ones, for --mock runs and tests.
    No downloads. Not used for any reported result."""
    from PIL import Image, ImageDraw

    from .canaries import _font

    rng = random.Random(seed)
    img_dir = DATA / "images" / "fixture" / run
    words = ["river", "lamp", "orbit", "maple", "cobalt", "violet", "pixel", "harbor"]
    items = []
    for bench, n in sizes.items():
        task = SPECS[bench]["task"]
        for i in range(min(n, 40)):
            img = Image.new("RGB", (320, 240), (255, 255, 255))
            d = ImageDraw.Draw(img)
            font, _ = _font(28)
            item: dict[str, Any] = {"item_id": f"{bench}_fx{i:04d}", "benchmark": bench, "task": task,
                                    "source": "fixture", "source_row": i, "meta": {}}
            if task in ("ocr", "vqa", "chart"):
                ans = str(rng.randrange(100, 999)) if task == "chart" else rng.choice(words)
                d.text((40, 100), ans, fill=(0, 0, 0), font=font)
                item["question"] = {"ocr": "What word is written in the image?",
                                    "vqa": "What does the sign say?",
                                    "chart": "What value is shown?"}[task]
                item["answers"] = [ans] * (10 if task == "vqa" else 1)
            elif task == "box":
                x, y = rng.randrange(20, 200), rng.randrange(20, 140)
                d.rectangle([x, y, x + 80, y + 60], fill=(220, 30, 30))
                item["question"] = "the red rectangle"
                item["answers"] = []
                item["bbox_norm"] = [x / 320, y / 240, (x + 80) / 320, (y + 60) / 240]
            else:  # mcq
                letter = rng.choice("ABCD")
                d.text((40, 100), f"Answer: {letter}", fill=(0, 0, 0), font=font)
                item["question"] = ("Which letter is shown?\nOptions: A: A, B: B, C: C, D: D")
                item["answers"] = [letter]
            sent = resize_max_side(img, max_side)
            b = encode(sent, "png")
            path = img_dir / bench / f"{item['item_id']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)
            item.update({"orig_size": [320, 240], "sent_size": list(sent.size),
                         "image_path": to_rel(path), "image_sha256": sha256_bytes(b)})
            items.append(item)
    return items


def rebuild_images(frozen: list[dict[str, Any]], max_side: int, run: str) -> list[str]:
    """Re-create the images of a frozen item list from the exact source rows (used on a new
    machine, since images are not committed). Returns item IDs whose bytes differ from the
    frozen SHA-256 (empty list = identical inputs)."""
    from datasets import load_dataset

    img_dir = DATA / "images" / run
    mismatched = []
    by: dict[str, list[dict[str, Any]]] = {}
    for it in frozen:
        by.setdefault(it["benchmark"], []).append(it)
    for bench, its in by.items():
        spec = SPECS[bench]
        ds = load_dataset(spec["hf"], split=spec["split"])
        for it in its:
            new = item_from_row(bench, int(it["source_row"]), ds[int(it["source_row"])], img_dir, max_side)
            if new["image_sha256"] != it["image_sha256"]:
                mismatched.append(it["item_id"])
            it["image_path"] = new["image_path"]
    return mismatched
