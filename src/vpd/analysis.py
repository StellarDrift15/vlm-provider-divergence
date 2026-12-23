"""Disagreement analysis and hypothesis tests.

Definitions (pre-registered in prereg/prereg_pilot.md and prereg/prereg_main.md):

For one model served by providers p and q, on an item that has a repeat-0 (A1) and a
repeat-1 (A2) reply from both providers:

    cross_i  = 1 if p's and q's repeat-0 answers disagree, else 0
    rep_i    = mean of [p repeat-0 vs repeat-1 disagree, q repeat-0 vs repeat-1 disagree]
    excess_i = cross_i - rep_i

With a day-apart repeat (A2b, repeat 2) the same excess is also computed with A2b in
place of A2 as the noise floor.

Agreement uses scoring.agree (normalised text, numeric value, IoU >= 0.5 for boxes,
option letter, digits; unparsed replies are compared by their normalised raw text).
Errors are dropped pairwise. Replies served by a different provider than the one
requested are dropped too (they would not measure the pinned provider). Missing replies
are not imputed.

Pairs are formed only for models listed in [analysis].pair_models (the small model is a
noise floor and canary check, not a pair). A pair with an endpoint that fails the
health rule (src/vpd/health.py) is still reported but marked excluded, and the pilot
gate ignores it, as does any canary result from an unusable endpoint.

Main-study hypotheses (per pair; Holm across pairs is applied in the report):
H1  mean fine-grained excess > 0 (one-sided paired bootstrap), A2 floor; the A2b floor
    is a robustness check
H2  among items whose four replies (p0, p1, q0, q1) split exactly 2 vs 2, the share
    split by provider ({p0 p1 | q0 q1}) > 1/3 (exact one-sided binomial test)
H3  paired A1 accuracy difference within +-margin (TOST via the 90% bootstrap CI)
Secondary: per-benchmark excess (Holm within pair), per-benchmark accuracy TOST, exact
McNemar (descriptive). Conclusions (descriptive): does the choice of provider change
which model looks better, or the ranking of all models, on a benchmark (`conclusions`). Exploratory: A7 first-token margins, canaries, billed tokens.
The pilot's H2 (fine-grained minus MMStar) is kept as a descriptive number.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import median
from typing import Any

from . import stats
from .health import provider_mismatch
from .scoring import agree

FINE = ("ocrbench", "textvqa", "chartqa", "refcoco")
COARSE = ("mmstar",)
A2_FLOOR = ("A2", "", 1)


def _index(rows: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    idx = {}
    for r in rows:
        if r.get("error") or provider_mismatch(r):
            continue
        idx[(r["condition"], r.get("run_tag", ""), r["repeat"], r["endpoint"], r["item_id"])] = r
    return idx


def _agree(it: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> bool:
    return agree(it["task"], a["parsed"], b["parsed"], a.get("text"), b.get("text"))


def model_providers(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    mp: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        mk, prov = r["endpoint"].split("@", 1)
        mp[mk].add(prov)
    return {k: sorted(v) for k, v in mp.items()}


def a2b_floor(rows: list[dict[str, Any]]) -> tuple[tuple[str, str, int] | None, list[str]]:
    """The A2b noise floor to use: (condition, run tag, repeat) of the latest A2b tag, and all tags seen."""
    tags = sorted({r.get("run_tag", "") for r in rows if r["condition"] == "A2b"})
    return (("A2b", tags[-1], 2) if tags else None), tags


def _four(idx, item_id, ep, eq, floor):
    cond, tag, rep = floor
    k = lambda c, t, r, e: idx.get((c, t, r, e, item_id))  # noqa: E731
    return k("A1", "", 0, ep), k(cond, tag, rep, ep), k("A1", "", 0, eq), k(cond, tag, rep, eq)


def pair_excess(idx, items_by_id, mk: str, p: str, q: str, benches: tuple[str, ...],
                floor: tuple[str, str, int] = A2_FLOOR) -> dict[str, list[float]]:
    """Per-benchmark lists of excess_i for provider pair (p, q) of model mk, using `floor`
    (condition, run tag, repeat) as the same-provider repeat."""
    ep, eq = f"{mk}@{p}", f"{mk}@{q}"
    out: dict[str, list[float]] = defaultdict(list)
    for item_id, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        p0, p1, q0, q1 = _four(idx, item_id, ep, eq, floor)
        if not all((p0, p1, q0, q1)):
            continue
        cross = 0.0 if _agree(it, p0, q0) else 1.0
        rep = ((0.0 if _agree(it, p0, p1) else 1.0) + (0.0 if _agree(it, q0, q1) else 1.0)) / 2
        out[it["benchmark"]].append(cross - rep)
    return out


def split_records(idx, items_by_id, mk: str, p: str, q: str,
                  benches: tuple[str, ...]) -> list[dict[str, Any]]:
    """Per item with all four replies (p0 = p A1, p1 = p A2, q0, q1): whether the replies split
    exactly 2 vs 2 and, if so, whether the split follows the provider; and whether a
    cross-provider disagreement is stable (both providers repeat themselves).

    A 2-vs-2 split: exactly one of the pairings {p0p1|q0q1}, {p0q0|p1q1}, {p0q1|p1q0} has both
    halves agreeing internally and every cross comparison disagreeing."""
    ep, eq = f"{mk}@{p}", f"{mk}@{q}"
    out = []
    for item_id, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        r = dict(zip(("p0", "p1", "q0", "q1"), _four(idx, item_id, ep, eq, A2_FLOOR)))
        if not all(r.values()):
            continue
        ag = {frozenset((a, b)): _agree(it, r[a], r[b]) for a, b in combinations(r, 2)}
        A = lambda a, b: ag[frozenset((a, b))]  # noqa: E731
        pairings = {"provider": (("p0", "p1"), ("q0", "q1")), "repeat": (("p0", "q0"), ("p1", "q1")),
                    "crossed": (("p0", "q1"), ("p1", "q0"))}
        valid = [name for name, ((a, b), (c, d)) in pairings.items()
                 if A(a, b) and A(c, d) and not any(A(x, y) for x in (a, b) for y in (c, d))]
        cross = not A("p0", "q0")
        out.append({"item_id": item_id, "benchmark": it["benchmark"],
                    "split_2v2": len(valid) == 1, "provider_aligned": valid == ["provider"],
                    "cross_disagree": cross, "stable": cross and A("p0", "p1") and A("q0", "q1"),
                    "all_agree": all(ag.values())})
    return out


def split_test(recs: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    """H2: share of 2-vs-2 items split by provider, Wilson CI, exact one-sided binomial vs 1/3;
    plus the descriptive stable share of cross-provider disagreements with a bootstrap CI."""
    splits = [r for r in recs if r["split_2v2"]]
    k, n = sum(r["provider_aligned"] for r in splits), len(splits)
    lo, hi = stats.wilson(k, n)
    stable = stats.mean_ci([1.0 if r["stable"] else 0.0 for r in recs if r["cross_disagree"]], n_boot, seed)
    return {"n_items_with_four_replies": len(recs), "n_split_2v2": n, "n_provider_aligned": k,
            "share": k / n if n else float("nan"), "wilson95": [lo, hi],
            "p_binom_one_sided_vs_1_3": stats.binom_test_greater(k, n, 1 / 3),
            "stable_share_of_cross_disagreements": stable}


def accuracy_diffs(idx, items_by_id, mk: str, p: str, q: str) -> dict[str, list[float]]:
    """Per-benchmark lists of paired A1 correctness differences (p minus q)."""
    out: dict[str, list[float]] = defaultdict(list)
    for item_id, it in items_by_id.items():
        a = idx.get(("A1", "", 0, f"{mk}@{p}", item_id))
        b = idx.get(("A1", "", 0, f"{mk}@{q}", item_id))
        if a and b:
            out[it["benchmark"]].append(float(int(a["correct"]) - int(b["correct"])))
    return out


def self_disagreement(idx, items_by_id, ep: str, floor: tuple[str, str, int]) -> dict[str, Any]:
    """Share of items whose repeat (floor) disagrees with A1 on the same endpoint, per benchmark."""
    per: dict[str, list[int]] = defaultdict(list)
    for item_id, it in items_by_id.items():
        a = idx.get(("A1", "", 0, ep, item_id))
        b = idx.get((floor[0], floor[1], floor[2], ep, item_id))
        if a and b:
            per[it["benchmark"]].append(0 if _agree(it, a, b) else 1)
    fine = [v for bch in FINE for v in per.get(bch, [])]
    return {"fine_pooled": {"n": len(fine), "rate": sum(fine) / len(fine) if fine else float("nan")},
            "by_benchmark": {b: {"n": len(v), "rate": sum(v) / len(v)} for b, v in sorted(per.items()) if v}}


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


def canary_pair_agreement(idx, canaries: list[dict[str, Any]], mk: str, p: str, q: str) -> dict[str, Any]:
    """Descriptive: how often the two providers of a model give the same canary reading, per cell."""
    cells: dict[str, list[int]] = defaultdict(list)
    for c in canaries:
        a = idx.get(("A3", "", 0, f"{mk}@{p}", c["item_id"]))
        b = idx.get(("A3", "", 0, f"{mk}@{q}", c["item_id"]))
        if a and b:
            cells[f"c{c['canvas']}_f{c['font_px']}"].append(1 if _agree(c, a, b) else 0)
    allv = [v for vs in cells.values() for v in vs]
    return {"n": len(allv), "agreement": sum(allv) / len(allv) if allv else float("nan"),
            "by_cell": {k: sum(v) / len(v) for k, v in sorted(cells.items())}}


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
            flips.append(0 if _agree(it, a, b) else 1)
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


def logprob_report(idx, items_by_id, ep: str, partner: str | None) -> dict[str, Any]:
    """A7 (exploratory) for one endpoint: (a) does the A7 answer equal the endpoint's A1 answer;
    (b) first-token margin on items with a stable cross-provider disagreement vs items where
    all four replies agree (Mann-Whitney, two-sided, uncorrected)."""
    same, a7_items = [], {}
    for item_id, it in items_by_id.items():
        a7 = idx.get(("A7", "", 0, ep, item_id))
        a1 = idx.get(("A1", "", 0, ep, item_id))
        if a7:
            a7_items[item_id] = a7
        if a7 and a1:
            same.append(1 if _agree(it, a7, a1) else 0)
    out: dict[str, Any] = {"n_a7": len(a7_items),
                           "agreement_with_A1": {"n": len(same), "rate": sum(same) / len(same) if same else float("nan")}}
    if partner:
        mk, p = ep.split("@", 1)
        q = partner.split("@", 1)[1]
        recs = split_records(idx, items_by_id, mk, p, q, FINE)
        stable = [a7_items[r["item_id"]]["logprob_margin"] for r in recs
                  if r["stable"] and r["item_id"] in a7_items and a7_items[r["item_id"]].get("logprob_margin") is not None]
        agree_all = [a7_items[r["item_id"]]["logprob_margin"] for r in recs
                     if r["all_agree"] and r["item_id"] in a7_items and a7_items[r["item_id"]].get("logprob_margin") is not None]
        out["partner"] = partner
        out["margin_stable_disagreement_vs_full_agreement"] = stats.mann_whitney(stable, agree_all)
    return out


def _correct_table(idx, items_by_id, endpoints: list[str], benches: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """item_id -> endpoint -> A1 correctness, for items in `benches` answered by every endpoint."""
    out = {}
    for item_id, it in items_by_id.items():
        if it["benchmark"] not in benches:
            continue
        rs = [idx.get(("A1", "", 0, ep, item_id)) for ep in endpoints]
        if all(rs):
            out[item_id] = {ep: int(r["correct"]) for ep, r in zip(endpoints, rs)}
    return out


def conclusions(idx, items_by_id, mp: dict[str, list[str]]) -> dict[str, Any]:
    """Descriptive: would the choice of provider change an evaluation's conclusion?

    For each benchmark and for the fine-grained pool, on the items answered by every endpoint:
    - provider_dependent_items: per model with >= 2 providers, the share of items whose A1
      correctness differs between its providers;
    - model_gaps: per pair of models, the accuracy gap (model 1 minus model 2) for every
      combination of one provider each, its exact McNemar p (uncorrected), and whether the
      sign or the p < 0.05 verdict changes across combinations;
    - rankings: the ranking of all models by accuracy under every assignment of one provider
      per model; how many distinct rankings occur and the share taken by the most common one.
    """
    models = sorted(mp)
    all_eps = [f"{m}@{p}" for m in models for p in mp[m]]
    groups = {b: (b,) for b in sorted({it["benchmark"] for it in items_by_id.values()})}
    groups["fine_pooled"] = FINE
    out: dict[str, Any] = {}
    for name, benches in groups.items():
        tab = _correct_table(idx, items_by_id, all_eps, benches)
        n = len(tab)
        if n == 0:
            continue
        acc = {ep: sum(t[ep] for t in tab.values()) / n for ep in all_eps}
        dep = {}
        for m in models:
            if len(mp[m]) >= 2:
                eps = [f"{m}@{p}" for p in mp[m]]
                k = sum(1 for t in tab.values() if len({t[e] for e in eps}) > 1)
                dep[m] = {"n": n, "share": k / n}
        gaps = {}
        for m1, m2 in combinations(models, 2):
            combos = {}
            for p, q in product(mp[m1], mp[m2]):
                e1, e2 = f"{m1}@{p}", f"{m2}@{q}"
                pt = stats.paired_test([t[e1] for t in tab.values()], [t[e2] for t in tab.values()])
                combos[f"{p} vs {q}"] = {"gap": pt["diff"], "p_exact_mcnemar": pt["p_exact_mcnemar"]}
            gs = [c["gap"] for c in combos.values()]
            sig = {c["p_exact_mcnemar"] < 0.05 for c in combos.values()}
            gaps[f"{m1} vs {m2}"] = {"n": n, "combinations": combos, "gap_min": min(gs), "gap_max": max(gs),
                                     "sign_changes": min(gs) < 0 < max(gs),
                                     "significance_changes": len(sig) > 1}
        ranks = Counter()
        for assign in product(*[mp[m] for m in models]):
            a = {m: acc[f"{m}@{p}"] for m, p in zip(models, assign)}
            ranks[tuple(sorted(models, key=lambda m: (-a[m], m)))] += 1
        total = sum(ranks.values())
        modal, modal_n = ranks.most_common(1)[0]
        out[name] = {"n_items": n, "accuracy": acc, "provider_dependent_items": dep, "model_gaps": gaps,
                     "rankings": {"n_assignments": total, "n_distinct": len(ranks),
                                  "modal_ranking": list(modal), "modal_share": modal_n / total,
                                  "all": {" > ".join(r): c for r, c in ranks.most_common()}}}
    return out


def analyse(rows: list[dict[str, Any]], items: list[dict[str, Any]], canaries: list[dict[str, Any]],
            n_boot: int = 10_000, seed: int = 1729, tost_margin: float = 0.02,
            pair_models: list[str] | None = None,
            unusable: set[str] | frozenset[str] = frozenset(),
            h3_margin_pooled: float = 0.01, h3_margin_bench: float = 0.02) -> dict[str, Any]:
    """pair_models: model keys that form provider pairs (None = all).
    unusable: endpoints failing the health rule; their pairs are marked excluded."""
    idx = _index(rows)
    items_by_id = {it["item_id"]: it for it in items}
    endpoints = sorted({r["endpoint"] for r in rows})
    mp = model_providers(rows)
    day_floor, day_tags = a2b_floor(rows)
    out: dict[str, Any] = {"endpoints": endpoints, "models": mp,
                           "accuracy_A1": accuracy_table(idx, items_by_id, endpoints),
                           "pairs": {}, "canaries": canary_report(idx, canaries, endpoints),
                           "self_disagreement": {
                               ep: {"A2_short_range": self_disagreement(idx, items_by_id, ep, A2_FLOOR),
                                    "A2b_day_apart": (self_disagreement(idx, items_by_id, ep, day_floor)
                                                      if day_floor else None)}
                               for ep in endpoints},
                           "a2b_run_tags": day_tags,
                           "blank_control_A4": {ep: blank_control(idx, items_by_id, ep) for ep in endpoints},
                           "jpeg_vs_png_A5": {ep: condition_flip_rate(idx, items_by_id, ep, "A5")
                                              for ep in endpoints}}
    out["pair_models"] = sorted(mp) if pair_models is None else sorted(pair_models)
    a7_eps = sorted({r["endpoint"] for r in rows if r["condition"] == "A7"})
    for mk, provs in mp.items():
        if pair_models is not None and mk not in pair_models:
            continue
        for p, q in combinations(provs, 2):
            ex = pair_excess(idx, items_by_id, mk, p, q, FINE + COARSE)
            fine = [v for b in FINE for v in ex.get(b, [])]
            coarse = [v for b in COARSE for v in ex.get(b, [])]
            per_bench = {b: {"n": len(v), "excess": sum(v) / len(v) if v else float("nan")}
                         for b, v in sorted(ex.items())}
            bench_tests = {b: stats.excess_test(v, n_boot, seed) for b, v in sorted(ex.items()) if v}
            holm_b = stats.holm({b: t["p_one_sided"] for b, t in bench_tests.items()}) if bench_tests else {}
            for b in bench_tests:
                bench_tests[b]["p_holm_within_pair"] = holm_b[b]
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
            recs = split_records(idx, items_by_id, mk, p, q, FINE + COARSE)
            acc = accuracy_diffs(idx, items_by_id, mk, p, q)
            acc_fine = [v for b in FINE for v in acc.get(b, [])]
            eps = [f"{mk}@{p}", f"{mk}@{q}"]
            entry = {
                "endpoints": eps,
                "excluded_unusable_endpoint": [e for e in eps if e in unusable],
                "H1_excess_fine": stats.excess_test(fine, n_boot, seed),
                "H1_tost_fine": stats.tost_equivalence(fine, tost_margin, n_boot, seed),
                "H2_provider_aligned_splits_fine": split_test([r for r in recs if r["benchmark"] in FINE],
                                                              n_boot, seed),
                "H2_provider_aligned_splits_all": split_test(recs, n_boot, seed),
                "H2_provider_aligned_splits_by_benchmark": {
                    b: split_test([r for r in recs if r["benchmark"] == b], n_boot, seed)
                    for b in sorted({r["benchmark"] for r in recs})},
                "H3_accuracy_tost_fine": {"mean_diff_p_minus_q": (sum(acc_fine) / len(acc_fine)
                                                                  if acc_fine else float("nan")),
                                          "n": len(acc_fine),
                                          **stats.tost_equivalence(acc_fine, h3_margin_pooled, n_boot, seed)},
                "H3_accuracy_tost_by_benchmark": {
                    b: {"mean_diff_p_minus_q": sum(v) / len(v), "n": len(v),
                        **stats.tost_equivalence(v, h3_margin_bench, n_boot, seed)}
                    for b, v in sorted(acc.items()) if v},
                "H3_mcnemar_by_benchmark": mcn,
                "excess_by_benchmark": per_bench,
                "excess_by_benchmark_test": bench_tests,
                "pilot_H2_fine_minus_mmstar": stats.did_test(fine, coarse, n_boot, seed),
                "H4_billed_tokens": billed_tokens(idx, items_by_id, mk, p, q),
                "canary_agreement": canary_pair_agreement(idx, canaries, mk, p, q),
            }
            if day_floor:
                exd = pair_excess(idx, items_by_id, mk, p, q, FINE + COARSE, floor=day_floor)
                fine_d = [v for b in FINE for v in exd.get(b, [])]
                entry["H1_excess_fine_A2b_floor"] = {**stats.excess_test(fine_d, n_boot, seed),
                                                     "run_tag": day_floor[1]}
                entry["excess_by_benchmark_A2b_floor"] = {b: {"n": len(v), "excess": sum(v) / len(v)}
                                                          for b, v in sorted(exd.items()) if v}
            out["pairs"][f"{mk}: {p} vs {q}"] = entry
    out["conclusions"] = conclusions(idx, items_by_id, mp)
    if a7_eps:
        out["logprobs_A7"] = {}
        for ep in a7_eps:
            mk, prov = ep.split("@", 1)
            partners = [f"{mk}@{o}" for o in mp.get(mk, []) if o != prov]
            out["logprobs_A7"][ep] = logprob_report(idx, items_by_id, ep, partners[0] if partners else None)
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
