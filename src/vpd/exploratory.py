"""Exploratory analyses of a finished run, from saved replies only (no API calls).

None of this is pre-registered. Confirmatory numbers come from analysis.py.

* fingerprint      do two providers bill the same prompt tokens for the same request?
* timing, caching  how far apart were the compared calls; how many used cached tokens?
* strict floor     excess over the NOISIER provider's repeat disagreement, not the mean
* three levels     disagreement on raw text, on the scored answer, and on correctness
* sample size      items needed before provider switching moves accuracy less than a target
* loops, cut-offs  replies stuck repeating one token, and replies that hit the token limit
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from datetime import datetime
from statistics import median
from typing import Any

from .analysis import A2_FLOOR, FINE, _agree, _four
from .scoring import normalize_raw

Z95 = 1.959963984540054
LOOP = re.compile(r"(?<!\S)(\S+)(?: \1){7,}(?!\S)")


def is_loop(text: str | None) -> bool:
    """True if one whitespace-separated token occurs at least 8 times in a row."""
    return bool(LOOP.search(text or ""))


def prompt_tokens(r: dict[str, Any]) -> int | None:
    return (r.get("usage") or {}).get("prompt_tokens")


def cached_tokens(r: dict[str, Any]) -> int:
    return ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def token_fingerprint(raw, item_ids, ep: str, eq: str, condition: str = "A1") -> dict[str, Any]:
    """Billed prompt tokens of the same request on two endpoints. Equal counts argue against
    different resizing where the count depends on image size; they cannot rule out different
    resampling or normalisation of the pixels."""
    d = []
    for i in item_ids:
        a, b = raw.get((condition, "", 0, ep, i)), raw.get((condition, "", 0, eq, i))
        if a and b and prompt_tokens(a) is not None and prompt_tokens(b) is not None:
            d.append(prompt_tokens(a) - prompt_tokens(b))
    return {"n": len(d), "n_identical": sum(x == 0 for x in d), "max_abs_diff": max(map(abs, d), default=None)}


def gap_minutes(raw, item_ids, a: tuple, b: tuple) -> dict[str, Any]:
    """Minutes between two calls on the same item; a and b are (condition, tag, repeat, endpoint)."""
    t = lambda r: datetime.fromisoformat(r["utc_time"]).timestamp()  # noqa: E731
    g = sorted(abs(t(raw[(*a, i)]) - t(raw[(*b, i)])) / 60 for i in item_ids
               if (*a, i) in raw and (*b, i) in raw)
    return {"n": len(g), "median": median(g) if g else None,
            "p95": g[int(0.95 * (len(g) - 1))] if g else None}


def disagreement_levels(idx, items_by_id, ep: str, eq: str, floor=A2_FLOOR,
                        benches: tuple[str, ...] = FINE) -> dict[str, Any]:
    """Cross-provider and own-repeat disagreement at three levels, on items with four replies."""
    same = {"raw_text": lambda it, a, b: normalize_raw(a["text"]) == normalize_raw(b["text"]),
            "answer": _agree,
            "correctness": lambda it, a, b: a["correct"] == b["correct"]}
    n = 0
    tot = {k: [0, 0, 0] for k in same}
    for i, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        p0, p1, q0, q1 = _four(idx, i, ep, eq, floor)
        if not all((p0, p1, q0, q1)):
            continue
        n += 1
        for k, f in same.items():
            for j, (a, b) in enumerate(((p0, q0), (p0, p1), (q0, q1))):
                tot[k][j] += not f(it, a, b)
    return {"n": n, **{k: {"cross": c / n, "own_p": a / n, "own_q": b / n, "excess": (c - (a + b) / 2) / n}
                       for k, (c, a, b) in tot.items() if n}}


def strict_floor_excess(idx, items_by_id, ep: str, eq: str, floor=A2_FLOOR,
                        benches: tuple[str, ...] = FINE, n_boot: int = 2000, seed: int = 2027) -> dict[str, Any]:
    """cross - max(own_p, own_q), pooled, with a percentile bootstrap CI over items. The maximum
    is taken again inside each resample."""
    rows = []
    for i, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        p0, p1, q0, q1 = _four(idx, i, ep, eq, floor)
        if all((p0, p1, q0, q1)):
            rows.append((not _agree(it, p0, q0), not _agree(it, p0, p1), not _agree(it, q0, q1)))
    if not rows:
        return {"n": 0, "excess": float("nan")}
    n, cells = len(rows), Counter(rows)

    def value(c: Counter) -> float:
        s = [sum(k[j] * v for k, v in c.items()) for j in range(3)]
        return (s[0] - max(s[1], s[2])) / n

    rng, keys, w = random.Random(seed), list(cells), list(cells.values())
    boot = sorted(value(Counter(rng.choices(keys, w, k=n))) for _ in range(n_boot))
    return {"n": n, "excess": value(cells), "ci_lo": boot[int(0.025 * n_boot)],
            "ci_hi": boot[int(0.975 * n_boot) - 1]}


def flip_stats(idx, items_by_id, ep: str, eq: str, benches: tuple[str, ...] = FINE) -> dict[str, Any]:
    """A1 correctness on two endpoints: discordant share and mean difference (p minus q)."""
    d = []
    for i, it in items_by_id.items():
        a, b = idx.get(("A1", "", 0, ep, i)), idx.get(("A1", "", 0, eq, i))
        if it["benchmark"] in benches and a and b:
            d.append(int(a["correct"]) - int(b["correct"]))
    n = len(d)
    return {"n": n, "discordant": sum(x != 0 for x in d) / n, "shift": sum(d) / n} if n else {"n": 0}


def items_needed(discordant: float, target: float, shift: float = 0.0) -> int | None:
    """Smallest n at which switching provider moves measured accuracy by less than `target` in
    about 95% of item samples (normal approximation): |shift| + 1.96 * sd / sqrt(n) <= target.
    A systematic shift does not shrink with n, so None if |shift| >= target."""
    room = target - abs(shift)
    if room <= 0:
        return None
    return math.ceil(Z95**2 * max(discordant - shift**2, 0.0) / room**2)


def provider_band(discordant: float, n: int, shift: float = 0.0) -> float:
    """Half-width of the ~95% band by which switching provider moves accuracy on n items."""
    return abs(shift) + Z95 * math.sqrt(max(discordant - shift**2, 0.0) / n)


def paired_contrast_power(sd_a: float, sd_b: float, n: int, corr: float = 0.0, z_alpha: float = 1.96,
                          z_beta: float = 0.8416) -> float:
    """Smallest mean paired difference detectable with 80% power (one-sided, alpha 0.025)."""
    return (z_alpha + z_beta) * math.sqrt((sd_a**2 + sd_b**2 - 2 * corr * sd_a * sd_b) / n)


def spread(values: list[float]) -> dict[str, float]:
    m = sum(values) / len(values)
    return {"n": len(values), "mean": m, "sd": math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))}
