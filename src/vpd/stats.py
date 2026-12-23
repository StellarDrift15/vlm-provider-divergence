"""Statistics for the pilot and the confirmatory analysis.

Pure Python (no SciPy), so results do not depend on library versions.
tests/test_stats.py checks the functions against known values.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts
    b (x=1, y=0) and c (x=0, y=1): binomial test of min(b, c) under p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_test(x: Sequence[int], y: Sequence[int]) -> dict[str, float]:
    """Difference in rates (x - y) on paired binary outcomes, with exact McNemar."""
    if len(x) != len(y):
        raise ValueError("paired sequences differ in length")
    n = len(x)
    b = sum(1 for a, d in zip(x, y) if a == 1 and d == 0)
    c = sum(1 for a, d in zip(x, y) if a == 0 and d == 1)
    kx, ky = sum(x), sum(y)
    return {"n": n, "rate_x": kx / n if n else float("nan"),
            "rate_y": ky / n if n else float("nan"),
            "diff": (kx - ky) / n if n else float("nan"),
            "b": b, "c": c, "p_exact_mcnemar": mcnemar_exact(b, c)}


def _resample_means(values: Sequence[float], n_boot: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    m = len(values)
    return [sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot)]


def bootstrap_ci(stat: Callable[[list], float], data: Sequence, n_boot: int = 10_000,
                 seed: int = 1729, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over items. `stat` maps a list of resampled items to a float;
    resamples where it is undefined (nan) are skipped."""
    rng = random.Random(seed)
    m = len(data)
    if m == 0:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        v = stat([data[rng.randrange(m)] for _ in range(m)])
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    lo = vals[int(math.floor(alpha / 2 * (len(vals) - 1)))]
    hi = vals[int(math.ceil((1 - alpha / 2) * (len(vals) - 1)))]
    return (lo, hi)


def excess_test(per_item: Sequence[float], n_boot: int = 10_000, seed: int = 1729) -> dict[str, float]:
    """One-sided paired bootstrap for H1.

    per_item[i] = cross-provider disagreement on item i minus the mean same-provider
    (repeat) disagreement on item i. Tests H1: mean > 0.
    p = share of bootstrap means <= 0 (one-sided). Also returns a two-sided 95% CI.
    """
    n = len(per_item)
    if n == 0:
        return {"n": 0, "excess": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p_one_sided": float("nan")}
    means = sorted(_resample_means(per_item, n_boot, seed))
    est = sum(per_item) / n
    p = sum(1 for v in means if v <= 0) / n_boot
    lo = means[int(math.floor(0.025 * (n_boot - 1)))]
    hi = means[int(math.ceil(0.975 * (n_boot - 1)))]
    return {"n": n, "excess": est, "ci_lo": lo, "ci_hi": hi, "p_one_sided": max(p, 1 / n_boot)}


def did_test(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
             seed: int = 1729) -> dict[str, float]:
    """H2: difference between two independent groups of per-item excess values
    (e.g. fine-grained benchmarks vs MMStar). Bootstrap each group separately.
    Returns mean(a) - mean(b), 95% CI and one-sided p for mean(a) - mean(b) > 0."""
    if not a or not b:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p_one_sided": float("nan")}
    ra = _resample_means(a, n_boot, seed)
    rb = _resample_means(b, n_boot, seed + 1)
    diffs = sorted(x - y for x, y in zip(ra, rb))
    est = sum(a) / len(a) - sum(b) / len(b)
    p = sum(1 for v in diffs if v <= 0) / n_boot
    return {"diff": est, "ci_lo": diffs[int(0.025 * (n_boot - 1))],
            "ci_hi": diffs[int(math.ceil(0.975 * (n_boot - 1)))],
            "p_one_sided": max(p, 1 / n_boot)}


def tost_equivalence(per_item: Sequence[float], margin: float, n_boot: int = 10_000,
                     seed: int = 1729) -> dict[str, float]:
    """Equivalence check for a pair that shows no divergence: the 90% bootstrap CI of the
    mean lies inside (-margin, +margin), i.e. TOST at alpha = 0.05."""
    if not per_item:
        return {"equivalent": False, "ci90_lo": float("nan"), "ci90_hi": float("nan")}
    means = sorted(_resample_means(per_item, n_boot, seed))
    lo = means[int(math.floor(0.05 * (n_boot - 1)))]
    hi = means[int(math.ceil(0.95 * (n_boot - 1)))]
    # bootstrap TOST p-value: the larger of the two one-sided tail shares beyond the margins
    p = max(sum(1 for v in means if v >= margin), sum(1 for v in means if v <= -margin)) / n_boot
    return {"equivalent": (-margin < lo) and (hi < margin), "ci90_lo": lo, "ci90_hi": hi,
            "margin": margin, "p_tost": max(p, 1 / n_boot)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone)."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def binom_test_greater(k: int, n: int, p0: float) -> float:
    """Exact one-sided binomial p-value P(X >= k) for X ~ Binomial(n, p0)."""
    if n == 0:
        return float("nan")
    if k <= 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1)))


def mean_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 1729,
            alpha: float = 0.05) -> dict[str, float]:
    """Mean with a percentile bootstrap CI over items."""
    if not values:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    lo, hi = bootstrap_ci(lambda xs: sum(xs) / len(xs), list(values), n_boot, seed, alpha)
    return {"n": len(values), "mean": sum(values) / len(values), "ci_lo": lo, "ci_hi": hi}


def mann_whitney(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Mann-Whitney U test, two-sided, normal approximation with tie correction.
    Returns U for x, the z score, the p-value and the medians."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return {"n_x": nx, "n_y": ny, "u": float("nan"), "z": float("nan"), "p_two_sided": float("nan"),
                "median_x": float("nan"), "median_y": float("nan")}
    pooled = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    ranks, ties, i = [0.0] * len(pooled), [], 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    rx = sum(r for r, (_, g) in zip(ranks, pooled) if g == 0)
    u = rx - nx * (nx + 1) / 2
    n = nx + ny
    mu = nx * ny / 2
    var = nx * ny / 12 * ((n + 1) - sum(t ** 3 - t for t in ties) / (n * (n - 1)))
    z = (u - mu) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))

    def med(v):
        s = sorted(v)
        m = len(s) // 2
        return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
    return {"n_x": nx, "n_y": ny, "u": u, "z": z, "p_two_sided": p, "median_x": med(x), "median_y": med(y)}
