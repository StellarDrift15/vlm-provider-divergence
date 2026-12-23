"""The study's conditions, each turned into a list of pinned requests.

A1  main run: every item x every endpoint, repeat 0
A2  noise floor: a stratified subset again on the same endpoint, repeat 1
A3  canaries: construction-labelled digit images at several canvas and font sizes,
    sent at native size (no resizing)
A4  blank-image control: image-dependent items with a uniform grey image of the same size
A5  transport: the same resized image sent as JPEG (quality 95) instead of PNG
A6  drift: a subset rerun on a later date under a new run tag
A2b day-apart noise floor: the A2 requests again, repeat 2, at least 24 h after A2,
    under a run tag (main study)
A7  logprobs (exploratory): the A1 requests of the fine-grained items, re-sent to the
    endpoints in [conditions].a7_endpoints with logprobs on

Inputs are byte-identical across endpoints within a condition: each request carries
the SHA-256 of the exact bytes sent.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from . import prompts
from .config import DATA, endpoint_list, price, to_abs, to_rel
from .images import blank_like, encode, load_rgb, qwen_image_tokens, sha256_bytes
from .openrouter import Request

TEMPLATE = {"ocr": "tasks/ocr.txt", "vqa": "tasks/vqa.txt", "chart": "tasks/chart.txt",
            "box": "tasks/box.txt", "mcq": "tasks/mcq.txt", "canary": "tasks/canary.txt"}
IMAGE_DEPENDENT = ("ocrbench", "textvqa", "chartqa")
FINE = ("ocrbench", "textvqa", "chartqa", "refcoco")
A2B_MIN_GAP = timedelta(hours=24)


def per_bench(value: Any, default: int) -> int:
    """A per-benchmark sample size from the config: an integer, or "all"."""
    if value is None:
        return default
    if isinstance(value, str):
        if value.strip().lower() == "all":
            return 10**9
        return int(value)
    return int(value)


def a2b_gap_problem(a2_rows: list[dict[str, Any]], now: datetime | None = None) -> str | None:
    """Why A2b may not run yet (None if it may): it must start >= 24 h after the latest A2 reply."""
    times = [datetime.fromisoformat(r["utc_time"]) for r in a2_rows if r.get("utc_time")]
    if not times:
        return "no A2 responses with a timestamp: run A2 first"
    latest = max(times)
    now = now or datetime.now(timezone.utc)
    if now - latest < A2B_MIN_GAP:
        return (f"latest A2 reply was at {latest.isoformat()}; A2b may start only after "
                f"{(latest + A2B_MIN_GAP).isoformat()} (>= 24 h later)")
    return None


def _restrict(cfg: dict[str, Any], endpoints: list[str]) -> dict[str, Any]:
    """A copy of cfg whose [providers] keep only the listed endpoints ("model@provider")."""
    out = dict(cfg)
    out["providers"] = {mk: [p for p in provs if f"{mk}@{p}" in endpoints]
                        for mk, provs in cfg.get("providers", {}).items()}
    return out  # provider_tags and request_extra are kept


def render_prompt(item: dict[str, Any]) -> str:
    return prompts.load(TEMPLATE[item["task"]]).format(question=item.get("question", ""))


def mock_answer(item: dict[str, Any]) -> str:
    if item["task"] == "box":
        return "[" + ", ".join(str(round(v * 1000)) for v in item["bbox_norm"]) + "]"
    return str(item["answers"][0]) if item.get("answers") else ""


def est_cost(cfg: dict[str, Any], endpoint: str, size: list[int], prompt: str, max_tokens: int) -> float:
    pin, pout = price(cfg, endpoint)
    toks_in = qwen_image_tokens(*size) + len(prompt) // 4 + 20
    return (toks_in * pin + max_tokens * pout) / 1e6


def stratified_subset(items: list[dict[str, Any]], per_bench: int, seed: int,
                      benches: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    rng = random.Random(seed + 7)
    out = []
    by: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by.setdefault(it["benchmark"], []).append(it)
    for b in sorted(by):
        if benches and b not in benches:
            continue
        group = sorted(by[b], key=lambda x: x["item_id"])
        rng.shuffle(group)
        out.extend(group[:per_bench])
    return out


def _requests_for(cfg: dict[str, Any], items: list[dict[str, Any]], condition: str, *, repeat: int = 0,
                  run_tag: str = "", fmt: str = "png", image_override=None, mock_ok: bool = True,
                  top_logprobs: int = 0) -> list[Request]:
    mt = cfg["run"].get("max_tokens", {})
    reqs = []
    for ep in endpoint_list(cfg):
        for it in items:
            prompt = render_prompt(it)
            path, sha, size = it["image_path"], it["image_sha256"], it.get("sent_size") or [it["canvas"]] * 2
            if image_override is not None:
                path, sha, size = image_override(it)
            max_tokens = int(mt.get(it["task"], 32))
            reqs.append(Request(endpoint=ep["endpoint"], model=ep["model"], provider=ep["provider"],
                                item_id=it["item_id"], condition=condition, prompt=prompt,
                                image_path=path, image_sha256=sha, image_format=fmt,
                                max_tokens=max_tokens, temperature=float(cfg["run"].get("temperature", 0.0)),
                                repeat=repeat, run_tag=run_tag,
                                est_usd=est_cost(cfg, ep["endpoint"], size, prompt, max_tokens),
                                mock_answer=mock_answer(it) if mock_ok else None,
                                top_logprobs=top_logprobs, provider_tag=ep.get("tag", ""),
                                extra_body=ep.get("extra", {})))
    return reqs


def _blank_override(run: str):
    def f(it: dict[str, Any]):
        img = blank_like(load_rgb(to_abs(it["image_path"])))
        b = encode(img, "png")
        p = DATA / "images" / run / "blank" / f"{it['item_id']}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
        return to_rel(p), sha256_bytes(b), list(img.size)
    return f


def _jpeg_override(run: str, quality: int):
    def f(it: dict[str, Any]):
        img = load_rgb(to_abs(it["image_path"]))
        b = encode(img, "jpeg", jpeg_quality=quality)
        p = DATA / "images" / run / "jpeg" / f"{it['item_id']}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
        return to_rel(p), sha256_bytes(b), list(img.size)
    return f


def build(cfg: dict[str, Any], condition: str, items: list[dict[str, Any]],
          canaries: list[dict[str, Any]], run: str, run_tag: str = "") -> list[Request]:
    c = cfg.get("conditions", {})
    seed = int(cfg["run"].get("seed", 1729))
    if condition == "A1":
        return _requests_for(cfg, items, "A1")
    if condition == "A2":
        sub = stratified_subset(items, per_bench(c.get("a2_per_benchmark"), 10**9), seed)
        return _requests_for(cfg, sub, "A2", repeat=1)
    if condition == "A2b":
        if not run_tag:
            raise SystemExit("A2b needs --run-tag (e.g. a2b-20270107) so it makes fresh calls")
        sub = stratified_subset(items, per_bench(c.get("a2b_per_benchmark", c.get("a2_per_benchmark")), 10**9),
                                seed)
        return _requests_for(cfg, sub, "A2b", repeat=2, run_tag=run_tag)
    if condition == "A7":
        eps = list(c.get("a7_endpoints", []))
        if not eps:
            raise SystemExit("A7 needs [conditions].a7_endpoints in the config")
        k = int(c.get("a7_top_logprobs", 5))
        fine = [it for it in items if it["benchmark"] in FINE]
        return _requests_for(_restrict(cfg, eps), fine, "A7", top_logprobs=k)
    if condition == "A3":
        return _requests_for(cfg, canaries, "A3")
    if condition == "A4":
        sub = stratified_subset(items, per_bench(c.get("a4_per_benchmark"), 100), seed, IMAGE_DEPENDENT)
        return _requests_for(cfg, sub, "A4", image_override=_blank_override(run), mock_ok=False)
    if condition == "A5":
        sub = stratified_subset(items, per_bench(c.get("a5_per_benchmark"), 150), seed, ("ocrbench", "chartqa"))
        return _requests_for(cfg, sub, "A5", fmt="jpeg",
                             image_override=_jpeg_override(run, int(c.get("jpeg_quality", 95))))
    if condition == "A6":
        if not run_tag:
            raise SystemExit("A6 needs --run-tag (e.g. drift-20270115) so it makes fresh calls")
        sub = stratified_subset(items, per_bench(c.get("a6_per_benchmark"), 50), seed)
        easy = [k for k in canaries if k.get("easy")][: int(c.get("a6_canaries", 50))]
        return (_requests_for(cfg, sub, "A6", run_tag=run_tag)
                + _requests_for(cfg, easy, "A6", run_tag=run_tag))
    raise SystemExit(f"unknown condition {condition}")


def image_size(path: str) -> list[int]:
    with Image.open(Path(path)) as im:
        return list(im.size)
