"""Which providers serve each model on OpenRouter, saved as dated snapshots.

OpenRouter lists the providers behind a model at
    GET https://openrouter.ai/api/v1/models/<author>/<slug>/endpoints
The answer is saved whole (data/endpoints/<UTC date>.json) and summarised.
The provider list changes over time, so take a snapshot on every run day: the
changes themselves are reported in the paper (provider drift).

Field names are read defensively because OpenRouter may change its schema;
the raw JSON is always kept.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DATA

ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{slug}/endpoints"


def fetch(slug: str, timeout: float = 30.0) -> dict[str, Any]:
    import requests

    headers = {}
    if os.environ.get("OPENROUTER_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_API_KEY']}"
    r = requests.get(ENDPOINTS_URL.format(slug=slug), headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def summarise(slug: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    data = raw.get("data") or raw
    arch = data.get("architecture") or {}
    modalities = arch.get("input_modalities") or []
    rows = []
    for ep in data.get("endpoints") or []:
        pricing = ep.get("pricing") or {}

        def per_m(k: str) -> float | None:
            try:
                return round(float(pricing.get(k)) * 1e6, 4)
            except (TypeError, ValueError):
                return None

        rows.append({
            "model": slug,
            "provider": ep.get("provider_name") or ep.get("provider") or ep.get("name"),
            "endpoint_name": ep.get("name"),
            "quantization": ep.get("quantization"),
            "context_length": ep.get("context_length"),
            "status": ep.get("status"),
            "usd_per_m_in": per_m("prompt"),
            "usd_per_m_out": per_m("completion"),
            "usd_per_image": pricing.get("image"),
            "model_accepts_images": "image" in modalities,
        })
    return rows


def snapshot(slugs: list[str], out_dir: Path | None = None, fetcher=fetch) -> tuple[Path, list[dict]]:
    out_dir = out_dir or (DATA / "endpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    raw_all, rows = {}, []
    for slug in slugs:
        try:
            raw = fetcher(slug)
            raw_all[slug] = raw
            rows.extend(summarise(slug, raw))
        except Exception as e:  # noqa: BLE001
            raw_all[slug] = {"error": f"{type(e).__name__}: {e}"}
    path = out_dir / f"{day}.json"
    path.write_text(json.dumps({"utc_date": day, "raw": raw_all, "summary": rows}, indent=2) + "\n")
    return path, rows


def fixture_fetcher(slug: str) -> dict[str, Any]:
    """Offline stand-in for `fetch`, used by --mock runs and tests."""
    provs = {"large": ["ProvA", "ProvB"], "mid": ["ProvA", "ProvC"], "small": ["ProvB"]}
    key = "large" if "235b" in slug else "mid" if "30b" in slug else "small"
    return {"data": {"id": slug, "architecture": {"input_modalities": ["text", "image"]},
                     "endpoints": [{"provider_name": p, "name": f"{p} | {slug}", "quantization": "unknown",
                                    "pricing": {"prompt": "0.0000002", "completion": "0.000001"}}
                                   for p in provs[key]]}}
