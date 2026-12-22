"""Disagreement analysis and hypothesis tests (H1-H4).

Definitions (pre-registered in prereg/prereg_pilot.md):

For one model served by providers p and q, on an item that has a repeat-0 (A1) and a
repeat-1 (A2) reply from both providers:

    cross_i  = 1 if p's and q's repeat-0 answers disagree, else 0
    rep_i    = mean of [p repeat-0 vs repeat-1 disagree, q repeat-0 vs repeat-1 disagree]
    excess_i = cross_i - rep_i

Agreement uses scoring.agree (normalised text, numeric value, IoU >= 0.5 for boxes,
option letter, digits). Errors are dropped pairwise. Replies served by a different
provider than the one requested are dropped too (they would not measure the pinned
provider). Missing replies are not imputed.

Pairs are formed only for models listed in [analysis].pair_models (the small model is a
noise floor and canary check, not a pair). A pair with an endpoint that fails the
health rule (src/vpd/health.py) is still reported but marked excluded, and the gate
ignores it, as does any canary result from an unusable endpoint.

H1  mean excess > 0, pooled over the fine-grained benchmarks (one-sided paired bootstrap)
H2  mean excess on fine-grained benchmarks > mean excess on MMStar (bootstrap difference)
H3  per-benchmark paired correctness differs between providers (exact McNemar, Holm);
    descriptive check that RefCOCO shows the largest excess
H4  descriptive: canary failures, effective resolution caps, billed-token differences
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from statistics import median
from typing import Any

from . import stats
from .health import provider_mismatch
from .scoring import agree

FINE = ("ocrbench", "textvqa", "chartqa", "refcoco")
COARSE = ("mmstar",)


def _index(rows: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    idx = {}
    for r in rows:
        if r.get("error") or provider_mismatch(r):
            continue
        idx[(r["condition"], r.get("run_tag", ""), r["repeat"], r["endpoint"], r["item_id"])] = r
    return idx


def model_providers(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    mp: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        mk, prov = r["endpoint"].split("@", 1)
        mp[mk].add(prov)
    return {k: sorted(v) for k, v in mp.items()}


def pair_excess(idx, items_by_id, mk: str, p: str, q: str, benches: tuple[str, ...]) -> dict[str, list[float]]:
    """Per-benchmark lists of excess_i for provider pair (p, q) of model mk."""
    ep, eq = f"{mk}@{p}", f"{mk}@{q}"
    out: dict[str, list[float]] = defaultdict(list)
    for item_id, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        k = lambda cond, rep, e: idx.get((cond, "", rep, e, item_id))  # noqa: E731
        p0, p1, q0, q1 = k("A1", 0, ep), k("A2", 1, ep), k("A1", 0, eq), k("A2", 1, eq)
        if not all((p0, p1, q0, q1)):
            continue
        t = it["task"]
        cross = 0.0 if agree(t, p0["parsed"], q0["parsed"]) else 1.0
        rep = ((0.0 if agree(t, p0["parsed"], p1["parsed"]) else 1.0)
               + (0.0 if agree(t, q0["parsed"], q1["parsed"]) else 1.0)) / 2
        out[it["benchmark"]].append(cross - rep)
    return out


def accuracy_table(idx, items_by_id, endpoints: list[str]) -> dict[str, dict[str, Any]]:
    tab: dict[str, dict[str, Any]] = {}
    for ep in endpoints:
        per: dict[str, list[int]] = defaultdict(list)
        for item_id, it in items_by_id.items():
            r = idx.get(("A1", "", 0, ep, item_id))
            if r:
                per[it["benchmark"]].append(int(r["correct"]))
        tab[ep] = {b: {"n": len(v), "acc": sum(v) / len(v), "wilson95": stats.wilson(sum(v), len(v))}
                   for b, v in sorted(per.items()) if v}
    return tab


def canary_report(idx, canaries: list[dict[str, Any]], endpoints: list[str],
                  legible: float = 0.8) -> dict[str, dict[str, Any]]:
    rep = {}
    for ep in endpoints:
        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        easy: list[int] = []
        for c in canaries:
            r = idx.get(("A3", "", 0, ep, c["item_id"]))
            if not r:
                continue
            cells[(c["canvas"], c["font_px"])].append(int(r["correct"]))
            if c.get("easy"):
                easy.append(int(r["correct"]))
        acc = {f"c{cv}_f{fp}": sum(v) / len(v) for (cv, fp), v in sorted(cells.items()) if v}
        caps = {}
        for cv in sorted({cv for cv, _ in cells}):
            ok = [fp for (c2, fp), v in cells.items() if c2 == cv and v and sum(v) / len(v) >= legible]
            caps[f"canvas_{cv}"] = min(ok) if ok else None
        rep[ep] = {"easy_acc": sum(easy) / len(easy) if easy else float("nan"), "n_easy": len(easy),
                   "cell_acc": acc, "smallest_legible_font_px": caps}
    return rep


def billed_tokens(idx, items_by_id, mk: str, p: str, q: str) -> dict[str, Any]:
    ratios = []
    for item_id in items_by_id:
        a = idx.get(("A1", "", 0, f"{mk}@{p}", item_id))
        b = idx.get(("A1", "", 0, f"{mk}@{q}", item_id))
        if a and b and a.get("prompt_tokens") and b.get("prompt_tokens"):
            ratios.append(a["prompt_tokens"] / b["prompt_tokens"])
    return {"n": len(ratios), "median_ratio_p_over_q": median(ratios) if ratios else None}


def condition_flip_rate(idx, items_by_id, ep: str, cond: str, run_tag: str = "") -> dict[str, Any]:
    """Share of items whose answer under `cond` disagrees with the A1 answer on the same endpoint."""
    flips = []
    for item_id, it in items_by_id.items():
        a = idx.get(("A1", "", 0, ep, item_id))
        b = idx.get((cond, run_tag, 0, ep, item_id))
        if a and b:
            flips.append(0 if agree(it["task"], a["parsed"], b["parsed"]) else 1)
    return {"n": len(flips), "flip_rate": sum(flips) / len(flips) if flips else float("nan")}


def blank_control(idx, items_by_id, ep: str) -> dict[str, Any]:
    a1, a4 = [], []
    for item_id in items_by_id:
        b = idx.get(("A4", "", 0, ep, item_id))
        a = idx.get(("A1", "", 0, ep, item_id))
        if a and b:
            a1.append(int(a["correct"]))
            a4.append(int(b["correct"]))
    return {"n": len(a4), "acc_real_image": sum(a1) / len(a1) if a1 else float("nan"),
            "acc_blank_image": sum(a4) / len(a4) if a4 else float("nan")}


def analyse(rows: list[dict[str, Any]], items: list[dict[str, Any]], canaries: list[dict[str, Any]],
            n_boot: int = 10_000, seed: int = 1729, tost_margin: float = 0.02,
            pair_models: list[str] | None = None,
            unusable: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """pair_models: model keys that form provider pairs (None = all).
    unusable: endpoints failing the health rule; their pairs are marked excluded."""
    idx = _index(rows)
    items_by_id = {it["item_id"]: it for it in items}
    endpoints = sorted({r["endpoint"] for r in rows})
    mp = model_providers(rows)
    out: dict[str, Any] = {"endpoints": endpoints, "models": mp,
                           "accuracy_A1": accuracy_table(idx, items_by_id, endpoints),
                           "pairs": {}, "canaries": canary_report(idx, canaries, endpoints),
                           "blank_control_A4": {ep: blank_control(idx, items_by_id, ep) for ep in endpoints},
                           "jpeg_vs_png_A5": {ep: condition_flip_rate(idx, items_by_id, ep, "A5")
                                              for ep in endpoints}}
    out["pair_models"] = sorted(mp) if pair_models is None else sorted(pair_models)
    for mk, provs in mp.items():
        if pair_models is not None and mk not in pair_models:
            continue
        for p, q in combinations(provs, 2):
            ex = pair_excess(idx, items_by_id, mk, p, q, FINE + COARSE)
            fine = [v for b in FINE for v in ex.get(b, [])]
            coarse = [v for b in COARSE for v in ex.get(b, [])]
            per_bench = {b: {"n": len(v), "excess": sum(v) / len(v) if v else float("nan")}
                         for b, v in sorted(ex.items())}
            mcn = {}
            for b in sorted({it["benchmark"] for it in items}):
                x, y = [], []
                for item_id, it in items_by_id.items():
                    if it["benchmark"] != b:
                        continue
                    a = idx.get(("A1", "", 0, f"{mk}@{p}", item_id))
                    c = idx.get(("A1", "", 0, f"{mk}@{q}", item_id))
                    if a and c:
                        x.append(int(a["correct"]))
                        y.append(int(c["correct"]))
                if x:
                    mcn[b] = stats.paired_test(x, y)
            holm = stats.holm({b: v["p_exact_mcnemar"] for b, v in mcn.items()}) if mcn else {}
            for b in mcn:
                mcn[b]["p_holm"] = holm[b]
            fine_bench = {b: v["excess"] for b, v in per_bench.items() if b in FINE and v["n"]}
            eps = [f"{mk}@{p}", f"{mk}@{q}"]
            out["pairs"][f"{mk}: {p} vs {q}"] = {
                "endpoints": eps,
                "excluded_unusable_endpoint": [e for e in eps if e in unusable],
                "H1_excess_fine": stats.excess_test(fine, n_boot, seed),
                "H1_tost_fine": stats.tost_equivalence(fine, tost_margin, n_boot, seed),
                "H2_fine_minus_mmstar": stats.did_test(fine, coarse, n_boot, seed),
                "H3_mcnemar_by_benchmark": mcn,
                "H3_largest_excess_benchmark": max(fine_bench, key=fine_bench.get) if fine_bench else None,
                "excess_by_benchmark": per_bench,
                "H4_billed_tokens": billed_tokens(idx, items_by_id, mk, p, q),
            }
    return out


def gate(summary: dict[str, Any], excess_pp: float, easy_canary_min: float) -> dict[str, Any]:
    """Pilot go/no-go (prereg/prereg_pilot.md): GO if any model's provider pair shows
    excess disagreement >= excess_pp on at least one fine-grained benchmark, OR any
    endpoint reads fewer than easy_canary_min of the easy canaries.

    Endpoints that fail the health rule (summary["health"][ep]["usable"] is False) cannot
    support a GO: pairs containing one, and their canary results, are ignored here."""
    unusable = {ep for ep, h in summary.get("health", {}).items() if not h["usable"]}
    reasons, excluded = [], []
    for pair, v in summary["pairs"].items():
        if unusable.intersection(v.get("endpoints", [])):
            excluded.append(pair)
            continue
        for b, e in v["excess_by_benchmark"].items():
            if b in FINE and e["n"] and e["excess"] >= excess_pp:
                reasons.append(f"{pair}: excess {e['excess']:.3f} on {b} (n={e['n']})")
    for ep, c in summary["canaries"].items():
        if ep in unusable:
            continue
        if c["n_easy"] and c["easy_acc"] < easy_canary_min:
            reasons.append(f"{ep}: easy-canary accuracy {c['easy_acc']:.2f} < {easy_canary_min}")
    return {"decision": "GO" if reasons else "NO-GO", "reasons": reasons,
            "unusable_endpoints": sorted(unusable), "excluded_pairs": excluded,
            "thresholds": {"excess_pp": excess_pp, "easy_canary_min": easy_canary_min}}
