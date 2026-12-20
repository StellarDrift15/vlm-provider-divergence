"""Prompt files, loaded only if their SHA-256 matches prompts/MANIFEST.json.

`scripts/freeze_prompts.py` writes the manifest; commit it with the pre-registration.
Editing a prompt afterwards makes every stage refuse to run until the manifest is
regenerated, which leaves a visible commit in the history.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .config import ROOT

PROMPT_DIR = ROOT / "prompts"
MANIFEST = PROMPT_DIR / "MANIFEST.json"


class PromptNotFrozen(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_files() -> list[Path]:
    return sorted(p for p in PROMPT_DIR.rglob("*.txt"))


def build_manifest() -> dict[str, str]:
    return {str(p.relative_to(PROMPT_DIR)): _sha(p) for p in prompt_files()}


@lru_cache(maxsize=None)
def _manifest() -> dict[str, str]:
    if not MANIFEST.exists():
        raise PromptNotFrozen("prompts/MANIFEST.json missing: run `make freeze`")
    return json.loads(MANIFEST.read_text())


def manifest_digest() -> str:
    if not MANIFEST.exists():
        return "unfrozen"
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]


def load(rel: str) -> str:
    """Return the text of prompts/<rel>, after checking it against the manifest."""
    path = PROMPT_DIR / rel
    expected = _manifest().get(rel)
    if expected is None:
        raise PromptNotFrozen(f"{rel} is not in prompts/MANIFEST.json (run `make freeze`)")
    actual = _sha(path)
    if actual != expected:
        raise PromptNotFrozen(
            f"{rel} changed after freezing (sha256 {actual[:12]} != {expected[:12]}). "
            "Restore it, or re-freeze and record the change as a deviation.")
    return path.read_text()


def verify_all() -> list[str]:
    """Problems found (empty list when every prompt matches the manifest)."""
    problems = []
    current = build_manifest()
    frozen = _manifest()
    for k in sorted(set(current) | set(frozen)):
        if current.get(k) != frozen.get(k):
            problems.append(f"{k}: frozen={str(frozen.get(k))[:12]} current={str(current.get(k))[:12]}")
    return problems
