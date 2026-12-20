"""Shared setup for the pipeline scripts: import path, config, file locations."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd.config import DATA, effective, load_config, results_dir, run_name  # noqa: E402


def setup(args):
    cfg = effective(load_config(args.config), args.mock)
    run = run_name(cfg, args.mock)
    paths = {
        "items": DATA / "items" / f"{run}.jsonl",
        "canaries": DATA / "items" / f"{run}_canaries.jsonl",
        "canary_dir": DATA / "canaries" / run,
        "results": results_dir(cfg, args.mock),
    }
    paths["responses"] = paths["results"] / "responses"
    return cfg, run, paths
