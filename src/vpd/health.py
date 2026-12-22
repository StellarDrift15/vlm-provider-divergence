"""Response-health checks per endpoint: errors, provider mismatches, truncations."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

MAX_BAD_SHARE = 0.20   # an endpoint above this share of bad responses cannot support a gate decision


def provider_mismatch(r: dict[str, Any]) -> bool:
    """True if a reply was served by a different provider than the one pinned in the request."""
    return bool(not r.get("error") and r.get("provider_served")
                and str(r["provider_served"]).lower() != str(r["provider_requested"]).lower())


def endpoint_health(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["endpoint"]].append(r)
    out = {}
    for ep, rs in sorted(by.items()):
        n = len(rs)
        err = sum(1 for r in rs if r.get("error"))
        mismatch = sum(1 for r in rs if provider_mismatch(r))
        trunc = sum(1 for r in rs if r.get("finish_reason") == "length")
        bad = err + mismatch
        out[ep] = {"n": n, "errors": err, "provider_mismatch": mismatch, "truncated": trunc,
                   "bad_share": bad / n if n else float("nan"),
                   "usable": (bad / n if n else 1.0) <= MAX_BAD_SHARE}
    return out
