"""Configuration loading and repository paths."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def to_rel(p: Path) -> str:
    """Store paths relative to the repository root, so item lists work on any machine."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def to_abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open("rb") as fh:
        cfg = tomllib.load(fh)
    cfg["_path"] = str(p.relative_to(ROOT))
    cfg["_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return cfg


def run_name(cfg: dict[str, Any], mock: bool) -> str:
    """Real and mock runs never share a name, a results folder or an item list."""
    return cfg["run"]["name"] + ("_mock" if mock else "")


def results_dir(cfg: dict[str, Any], mock: bool) -> Path:
    d = ROOT / "results" / run_name(cfg, mock)
    d.mkdir(parents=True, exist_ok=True)
    return d


MOCK_PROVIDERS = {"large": ["ProvA", "ProvB"], "mid": ["ProvA", "ProvC"], "small": ["ProvB"],
                  "gemma": ["ProvA", "ProvB", "ProvC"]}


def effective(cfg: dict[str, Any], mock: bool) -> dict[str, Any]:
    """Mock runs use fake provider names, so no mock row can be mistaken for a real one."""
    if not mock:
        return cfg
    out = dict(cfg)
    out["providers"] = {k: MOCK_PROVIDERS.get(k, ["ProvA"]) for k in cfg["models"]}
    out["provider_tags"] = {}          # real endpoint tags mean nothing for fake providers
    return out


def endpoint_list(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Every (model, provider) pair to query, from [models] and [providers].

    Returns dicts with keys: model_key, model, provider, endpoint ("<model_key>@<provider>"),
    tag (the exact endpoint to pin from [provider_tags], or "") and extra (request fields from
    [request_extra.<model_key>], or {}).
    """
    out = []
    tags = cfg.get("provider_tags", {})
    for mk, slug in cfg["models"].items():
        for prov in cfg.get("providers", {}).get(mk, []):
            ep = f"{mk}@{prov}"
            out.append({"model_key": mk, "model": slug, "provider": prov, "endpoint": ep,
                        "tag": tags.get(ep, ""), "extra": dict(cfg.get("request_extra", {}).get(mk, {}))})
    return out


def box_format(cfg: dict[str, Any], endpoint: str) -> str:
    """Box convention for an endpoint's model: [run.box_format_by_model], else [run].box_format."""
    mk = endpoint.split("@", 1)[0]
    return cfg["run"].get("box_format_by_model", {}).get(mk, cfg["run"].get("box_format", "rel1000"))


def price(cfg: dict[str, Any], endpoint: str) -> tuple[float, float]:
    """(input, output) USD per 1M tokens for an endpoint, falling back to [prices].default."""
    prices = cfg.get("prices", {})
    p = prices.get(endpoint) or prices.get("default") or {"in": 1.0, "out": 4.0}
    return float(p["in"]), float(p["out"])


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def write_run_meta(out_dir: Path, stage: str, cfg: dict[str, Any], mock: bool,
                   extra: dict[str, Any] | None = None) -> None:
    from .prompts import manifest_digest  # local import avoids a cycle

    meta = {
        "stage": stage,
        "mock": mock,
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_file": cfg.get("_path"),
        "config_sha256": cfg.get("_sha256"),
        "prompt_manifest_digest": manifest_digest(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if extra:
        meta.update(extra)
    (out_dir / f"{stage}_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
