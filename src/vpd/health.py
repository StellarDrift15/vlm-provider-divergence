"""Response-health checks per endpoint: errors, provider mismatches, truncations."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

MAX_BAD_SHARE = 0.20   # an endpoint above this share of bad responses cannot support a gate decision
HEALTH_CONDITIONS = ("A1", "A2", "A3")   # the rule counts these calls only (pilot and main prereg)


def provider_mismatch(r: dict[str, Any]) -> bool:
    """True if a reply was served by a different provider than the one pinned in the request."""
    return bool(not r.get("error") and r.get("provider_served")
                and str(r["provider_served"]).lower() != str(r["provider_requested"]).lower())


def endpoint_health(rows: list[dict[str, Any]],
                    conditions: tuple[str, ...] | None = HEALTH_CONDITIONS) -> dict[str, dict[str, Any]]:
    """Errors and provider mismatches per endpoint over the calls of `conditions` (None = all).
    By default only A1-A3 count, so an exploratory condition (e.g. A7 logprobs refused by a
    provider) cannot make an endpoint unusable."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if conditions is None or r["condition"] in conditions:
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
