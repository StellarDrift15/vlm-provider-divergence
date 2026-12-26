"""Follow-up tests J, B, L and K (prereg/prereg_followup.md).

K0  original prompts, 2,400 fine-grained items, one provider per model   K0b  the same again
K1  rewording 1      K2  rewording 2
B1  the Gemma part of K0 on the same company's second endpoint           B2   the same again
L1  MMStar on the nine paired endpoints with a 512-token limit           L2   the same again
U1  ten temperature-1 draws per item with the image                      U2   with text instead

Requests are sent in stages. S1 holds K0, K1, K2 and B1 in one random order, and S2 holds K0b and
B2 in the same relative order, so time of day cannot look like a rewording or endpoint effect.
L1, L2, U1 and U2 are stages of their own. S2 and L2 are repeat 1 and start 2.5 to 4 h after S1
and L1. Every condition has its own run tag, so no reply of an earlier study can be reused by mistake. J compares provider
replies that already exist (A1/A2 and T1/T2) at equal uncertainty.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from . import prompts, stats
from . import textonly as tx
from .analysis import _agree, _index
from .conditions import FINE, TEMPLATE, est_cost, mock_answer
from .config import DATA, box_format, endpoint_list, price
from .io import read_jsonl
from .openrouter import Request
from .scoring import score

CONDITIONS = ("K0", "K1", "K2", "K0b", "B1", "B2", "L1", "L2", "U1", "U2")
REPEAT_OF = {"K0b": "K0", "B2": "B1", "L2": "L1"}
STAGES = {"S1": ("K0", "K1", "K2", "B1"), "S2": ("K0b", "B2"), "L1": ("L1",), "L2": ("L2",), "U1": ("U1",), "U2": ("U2",)}
REPEAT_STAGE = {"S2": "S1", "L2": "L1"}
NEEDS = {"J": ("U1", "U2"), "B": ("K0", "K0b", "B1", "B2"), "L": ("L1", "L2"), "K": ("K0", "K1", "K2", "K0b")}
TAG = "vlm-prereg-followup"
PREREG = "prereg/prereg_followup.md"


# ------------------------------------------------------------------------- items and requests
def load_items(cfg: dict[str, Any], mock: bool) -> list[dict[str, Any]]:
    """The main study's items; those of the text-only control also carry their text ("context")."""
    f, s = cfg["followup"], "_mock" if mock else ""
    text = {i["item_id"]: i["context"] for i in tx.load_items(
        {"run": {"name": f["text_run"]}, "textonly": {"image_run": f["image_run"]}}, mock)}
    return [{**i, **({"context": text[i["item_id"]]} if i["item_id"] in text else {})}
            for i in read_jsonl(DATA / "items" / f"{f['image_run']}{s}.jsonl")]


def single_endpoints(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One endpoint per model on the provider that serves all three (mock runs: the first one)."""
    eps = endpoint_list(cfg)
    out = [e for e in eps if e["provider"] == cfg["followup"]["provider"]]
    if not out:
        first: dict[str, dict[str, Any]] = {}
        for e in eps:
            first.setdefault(e["model_key"], e)
        out = list(first.values())
    return out


def second_endpoint(cfg: dict[str, Any]) -> dict[str, Any]:
    """B: the same model and company as gemma's K0 endpoint, pinned to the other endpoint tag."""
    g = next(e for e in single_endpoints(cfg) if e["model_key"] == "gemma")
    tag = cfg["followup"]["second_tag"]
    return {**g, "tag": tag, "endpoint": f"{g['endpoint']}/{tag.rsplit('/', 1)[-1]}"}


def provider_pairs(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """Every provider pair within a model, named in the main study's order."""
    eps = [e["endpoint"] for e in endpoint_list(cfg)]
    return [(p, q) for m in cfg["models"] for p, q in combinations(sorted(e for e in eps if e.split("@")[0] == m), 2)]


def endpoints_for(cfg: dict[str, Any], condition: str) -> list[dict[str, Any]]:
    if condition[0] == "L":
        return endpoint_list(cfg)
    if condition[0] == "U":
        return [e for e in endpoint_list(cfg) if e["model_key"] in cfg["analysis"]["confirmatory_models"]]
    return [second_endpoint(cfg)] if condition[0] == "B" else single_endpoints(cfg)


def items_for(condition: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if condition[0] == "U":
        return [i for i in items if "context" in i]
    return [i for i in items if (i["benchmark"] == "mmstar" if condition[0] == "L" else i["benchmark"] in FINE)]


def sampled(cfg: dict[str, Any], ep: dict[str, Any], item: dict[str, Any]) -> bool:
    """J draws ChartQA on both providers of a Qwen pair, and TextVQA (descriptive) on one."""
    return item["benchmark"] == "chartqa" or ep["endpoint"] in {e["endpoint"] for e in single_endpoints(cfg)}


def render_prompt(item: dict[str, Any], condition: str) -> str:
    if condition == "U2":
        return tx.render_prompt(item)
    name = TEMPLATE[item["task"]]
    if condition in ("K1", "K2"):
        name = name.replace(".txt", f"_r{condition[1]}.txt")
    return prompts.load(name).format(question=item.get("question", ""))


def build(cfg: dict[str, Any], condition: str, items: list[dict[str, Any]]) -> list[Request]:
    f, seed = cfg["followup"], int(cfg["run"]["seed"])
    draws = range(1, int(f["draws"]) + 1) if condition[0] == "U" else [None]
    reqs = []
    for ep in endpoints_for(cfg, condition):
        pin, pout = price(cfg, ep["endpoint"])
        for it in items_for(condition, items):
            if condition[0] == "U" and not sampled(cfg, ep, it):
                continue
            prompt = render_prompt(it, condition)
            mt = int(f["mcq_max_tokens"] if condition[0] == "L" else cfg["run"]["max_tokens"][it["task"]])
            if condition == "U2":
                img = {"image_path": "", "image_sha256": "", "image_format": "none"}
                est = ((len(prompt) / 2 + 20) * pin + mt * pout) / 1e6
            else:
                img = {"image_path": it["image_path"], "image_sha256": it["image_sha256"], "image_format": "png"}
                est = est_cost(cfg, ep["endpoint"], it["sent_size"], prompt, mt)
            for k in draws:
                reqs.append(Request(
                    endpoint=ep["endpoint"], model=ep["model"], provider=ep["provider"], item_id=it["item_id"],
                    condition=condition, prompt=prompt, max_tokens=mt, est_usd=est, **img,
                    temperature=float(cfg["run"]["temperature"] if k is None else f["draw_temperature"]),
                    repeat=int(condition in REPEAT_OF) if k is None else k, run_tag=f"followup-{condition}",
                    seed=None if k is None else seed + k,
                    mock_answer=mock_answer(it), provider_tag=ep["tag"], extra_body=ep["extra"]))
    return reqs


def build_stage(cfg: dict[str, Any], stage: str, items: list[dict[str, Any]]) -> list[Request]:
    """All requests of a stage in sending order."""
    reqs = [r for c in STAGES[stage] for r in build(cfg, c, items)]
    if stage not in ("S1", "S2"):
        return reqs
    s1 = reqs if stage == "S1" else [r for c in STAGES["S1"] for r in build(cfg, c, items)]
    keys = [(r.condition, r.endpoint, r.item_id) for r in s1]
    random.Random(int(cfg["run"]["seed"])).shuffle(keys)
    place = {k: n for n, k in enumerate(keys)}
    return sorted(reqs, key=lambda r: place[REPEAT_OF.get(r.condition, r.condition), r.endpoint, r.item_id])


# ------------------------------------------------------------------------- checks before spending
def timing_problems(cfg: dict[str, Any], stage: str, times: dict[str, list[datetime]],
                    now: datetime) -> tuple[list[str], list[str]]:
    """(reasons to refuse, notes). `times` holds the reply times so far, by stage."""
    lo, hi = (timedelta(hours=h) for h in cfg["followup"]["gap_hours"])
    stop, notes = [], []
    if times.get(stage):
        if now - min(times[stage]) > timedelta(hours=24):
            notes.append("more than 24 h since this stage started: a retry now needs a Deviations entry")
        return stop, notes
    if (first := REPEAT_STAGE.get(stage)):
        if not times.get(first):
            stop.append(f"no {first} replies yet: run {first} first")
        elif now - min(times[first]) < lo:
            stop.append(f"{stage} may start at {(min(times[first]) + lo).isoformat(timespec='seconds')} "
                        f"({lo.total_seconds() / 3600:g} h after {first} started)")
        elif now - min(times[first]) > hi:
            notes.append(f"{first} started more than {hi.total_seconds() / 3600:g} h ago: starting {stage} "
                         "now needs a Deviations entry")
    return stop, notes


def listing_problems(cfg: dict[str, Any], stage: str, snap: dict[str, Any]) -> list[str]:
    """Every endpoint the stage uses must be listed, with the precision B's design assumes."""
    out = []
    for ep in {e["endpoint"]: e for c in STAGES[stage] for e in endpoints_for(cfg, c)}.values():
        rows = [e for e in ((snap["raw"].get(ep["model"]) or {}).get("data") or {}).get("endpoints") or []
                if (e.get("tag") == ep["tag"] if ep["tag"]
                    else str(e.get("provider_name", "")).lower() == ep["provider"].lower())]
        want = cfg["followup"]["listed"].get(ep["tag"])
        if not rows:
            out.append(f"{ep['endpoint']} is not in today's endpoint list")
        elif want and rows[0].get("quantization") != want:
            out.append(f"{ep['endpoint']} is listed as {rows[0].get('quantization')}, the plan assumes {want}")
    return out


def preflight(cfg: dict[str, Any], stage: str, responses: Path, mock: bool) -> tuple[list[str], list[str]]:
    if mock:
        return [], []
    now = datetime.now(timezone.utc)
    stop, notes = timing_problems(cfg, stage, {s: [t for c in cs for t in tx._times(responses / f"{c}.jsonl")]
                                               for s, cs in STAGES.items()}, now)
    if (p := tx.prereg_problem(PREREG, TAG)):
        stop.append(p)
    snap = DATA / "endpoints" / f"{now:%Y-%m-%d}.json"
    if snap.exists():
        stop += listing_problems(cfg, stage, json.loads(snap.read_text()))
    else:
        stop.append(f"no endpoint snapshot for {now:%Y-%m-%d} (UTC): run pilot_experiments/00_snapshot_endpoints.py "
                    "--config configs/main.toml (free; the main config lists every model)")
    return stop, notes


# ------------------------------------------------------------------------- scoring
# "A" can be a word, so it is not read as an answer when an ordinary lower-case word follows it.
_L = r"(?:[BCD]\b|A\b(?!\s+(?!(?:because|since|as|and|so|but|which|due|based|not)\b)[a-z]))"
_STATED = re.compile(r"(?i:\b(?:answer|option|choice)\s*(?:is|:)\s*:?\s*(?:(?:option|choice)\s+)?)[(\[]?(" + _L + ")"
                     r"|\\boxed\{\s*(?:\\text\{\s*)?[(\[]?([A-D])\b")
_LINE = re.compile(r"^[(\[]?([A-D])(?:[.:)\]]|\s*$)")


def read_letter(text: str | None) -> str | None:
    """L: the last stated answer; else a first or last line that is, or starts with, a letter; else None."""
    t = re.sub(r"\*|`|\$|(?<!\w)_|_(?!\w)", "", text or "").strip()
    if (m := list(_STATED.finditer(t))):
        return m[-1].group(1) or m[-1].group(2)
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    for x in lines[:1] + lines[-1:]:
        if (m := _LINE.match(x)):
            return m.group(1)
    return None


def score_rows(cfg: dict[str, Any], rows: list[dict[str, Any]], items: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        it = items[r["item_id"]]
        if r.get("error"):
            s = {"correct": 0, "score": 0.0, "parsed": None}
        elif it["task"] == "mcq":
            x = read_letter(r["text"])
            ok = int(x is not None and x == str(it["answers"][0]).strip().upper()[:1])
            s = {"correct": ok, "score": float(ok), "parsed": x}
        else:
            s = score(it, r["text"], box_format(cfg, r["endpoint"]))
        out.append({**{k: r.get(k) for k in ("endpoint", "item_id", "condition", "repeat", "run_tag", "provider_requested",
                                             "provider_served", "error", "prompt_tokens", "completion_tokens",
                                             "cost_usd", "finish_reason", "utc_time")},
                    "benchmark": it["benchmark"], "task": it["task"], "text": r["text"], **s})
    return out


def by_item(rows: list[dict[str, Any]], condition: str, endpoint: str) -> dict[str, dict[str, Any]]:
    """Valid replies of one condition and endpoint, by item."""
    return {k[4]: r for k, r in _index([r for r in rows if r["condition"] == condition and r["endpoint"] == endpoint]).items()}


def excess(items, p0, p1, q0, q1) -> dict[str, float]:
    """excess_i on items with all four replies (same formula as textonly.item_excess)."""
    d = lambda i, a, b: not _agree(items[i], a[i], b[i])  # noqa: E731
    return {i: d(i, p0, q0) - (d(i, p0, p1) + d(i, q0, q1)) / 2 for i in items if i in p0 and i in p1 and i in q0 and i in q1}


# ------------------------------------------------------------------------- J
def uncertainty(items, rows: list[dict[str, Any]], min_draws: int) -> dict[str, dict[str, float]]:
    """{endpoint: {item: share of reply pairs that disagree}} over the valid temperature-1 draws."""
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (_, _, _, ep, i), r in _index(rows).items():
        by[ep, i].append(r)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (ep, i), rs in by.items():
        if len(rs) >= min_draws:
            ps = list(combinations(rs, 2))
            out[ep][i] = sum(not _agree(items[i], a, b) for a, b in ps) / len(ps)
    return out


def bin_of(u: float, edges: list[float]) -> int:
    return sum(u > e + 1e-9 for e in edges)


def merge_bins(image: list[int], text: list[int], n_bins: int, least: int) -> list[int]:
    """bin -> merged bin. From the top, a bin with fewer than `least` items in either version joins
    the bin below it; a lowest bin that is still too small joins the one above."""
    ci, ct = Counter(image), Counter(text)
    groups = [[b] for b in range(n_bins)]
    size = lambda g: min(sum(ci[b] for b in g), sum(ct[b] for b in g))  # noqa: E731
    k = len(groups) - 1
    while k > 0:
        if size(groups[k]) < least:
            groups[k - 1] += groups.pop(k)
        k -= 1
    if len(groups) > 1 and size(groups[0]) < least:
        groups[0] += groups.pop(1)
    out = [0] * n_bins
    for g, bs in enumerate(groups):
        for b in bs:
            out[b] = g
    return out


def _j_stats(cells: dict[tuple, int]) -> tuple[float | None, float | None]:
    """(matched image minus text, uncertain minus certain) from {(ei, bi, ui>0, et, bt, ut>0): count}."""
    s: dict[tuple, float] = defaultdict(float)
    n: dict[tuple, int] = defaultdict(int)
    for (ei, bi, zi, et, bt, zt), c in cells.items():
        for key, e in ((("i", bi), ei), (("t", bt), et), (("i", "u", zi), ei), (("t", "u", zt), et)):
            s[key] += c * e
            n[key] += c
    bins = {k[1] for k in n if len(k) == 2}
    total = sum(cells.values())
    matched = (sum((n["i", b] + n["t", b]) / (2 * total) * (s["i", b] / n["i", b] - s["t", b] / n["t", b]) for b in bins)
               if all(n.get(("i", b)) and n.get(("t", b)) for b in bins) else None)
    cuts = [(v, "u", z) for v in "it" for z in (True, False)]
    slope = (sum((1 if z else -1) * s[v, "u", z] / n[v, "u", z] for v, _, z in cuts) / 2
             if all(n.get(c) for c in cuts) else None)
    return matched, slope


def matched_test(image: dict[str, float], text: dict[str, float], u_image: dict[str, float], u_text: dict[str, float],
                 edges: list[float], least: int, n_boot: int, seed: int) -> dict[str, Any]:
    ids = sorted(set(image) & set(text) & set(u_image) & set(u_text))
    if not ids:
        return {"n": 0}
    bi, bt = ([bin_of(u[i], edges) for i in ids] for u in (u_image, u_text))
    m = merge_bins(bi, bt, len(edges) + 1, least)
    rows = [(image[i], m[a], u_image[i] > 0, text[i], m[b], u_text[i] > 0) for i, a, b in zip(ids, bi, bt)]
    est = _j_stats(Counter(rows))
    kinds = Counter(rows)
    pop, w = list(kinds), list(kinds.values())
    rng = random.Random(seed)
    boot = [_j_stats(Counter(rng.choices(pop, w, k=len(rows)))) for _ in range(n_boot)]

    def summary(j: int) -> dict[str, Any]:
        v = sorted(b[j] for b in boot if b[j] is not None)
        if est[j] is None or not v:
            return {"diff": None, "p_one_sided": None}
        return {"diff": est[j], "ci_lo": v[int(math.floor(.025 * (len(v) - 1)))], "ci_hi": v[int(math.ceil(.975 * (len(v) - 1)))],
                "p_one_sided": max(sum(x <= 0 for x in v) / len(v), 1 / len(v)), "undefined_resamples": n_boot - len(v)}
    mean = lambda x: sum(x) / len(x) if x else None  # noqa: E731
    return {"n": len(ids), "bin_merge": m, "matched": summary(0), "uncertain_minus_certain": summary(1),
            "raw": mean([image[i] - text[i] for i in ids]),
            "by_bin": {v: {str(g): {"n": sum(r[c] == g for r in rows), "excess": mean([r[c - 1] for r in rows if r[c] == g])}
                           for g in sorted(set(m))} for v, c in (("image", 1), ("text", 4))}}


def noise_corrected(image: dict[str, float], text: dict[str, float], u_image: list[dict[str, float]],
                    u_text: list[dict[str, float]], n_boot: int, seed: int) -> dict[str, Any]:
    """Image minus text after a straight-line adjustment for uncertainty that allows for noise in u.

    u is an unbiased but noisy measure. The slope of excess on u is estimated within each version as
    cov(excess, u) / cov(u on one provider, u on the other): noise in the two providers' draws is
    independent, so it does not flatten the slope the way it does in bins."""
    ids = sorted(set(image) & set(text) & set(u_image[0]) & set(u_image[1]) & set(u_text[0]) & set(u_text[1]))
    if not ids:
        return {"n": 0, "diff": None, "p_one_sided": None}
    n = len(ids)
    v = [[np.array([d[i] for i in ids], float) for d in (e, *u)] for e, u in ((image, u_image), (text, u_text))]
    cols = np.stack([c for e, a, b in v for c in (e, a, b, e * (a + b) / 2, a * b)], axis=1)
    rng = np.random.default_rng(seed)
    means = np.stack([cols.mean(0)] + [cols[rng.integers(0, n, n)].mean(0) for _ in range(n_boot)])
    (ei, ai, bi, xi, yi), (et, at, bt, xt, yt) = means[:, :5].T, means[:, 5:].T
    num = xi - ei * (ai + bi) / 2 + xt - et * (at + bt) / 2
    den = yi - ai * bi + yt - at * bt
    ok = den > 1e-12
    slope = np.where(ok, num / np.where(ok, den, 1), np.nan)
    d = ei - et - slope * ((ai + bi) - (at + bt)) / 2
    b = np.sort(d[1:][ok[1:]])
    if not ok[0] or not len(b):
        return {"n": n, "diff": None, "p_one_sided": None}
    return {"n": n, "diff": float(d[0]), "slope": float(slope[0]), "ci_lo": float(b[int(math.floor(.025 * (len(b) - 1)))]),
            "ci_hi": float(b[int(math.ceil(.975 * (len(b) - 1)))]),
            "p_one_sided": max(float((b <= 0).mean()), 1 / len(b)), "undefined_resamples": int(n_boot - len(b))}


def mean_u(us: list[dict[str, float]]) -> dict[str, float]:
    """Mean uncertainty over the sampled providers, for items measured on all of them."""
    return {i: sum(u[i] for u in us) / len(us) for i in us[0] if all(i in u for u in us)}


def image_effect(image, text, u_image: list[dict[str, float]], u_text: list[dict[str, float]], edges: list[float],
                 least: int, n_boot: int, seed: int) -> dict[str, Any]:
    """The matched test, plus the noise-corrected one when both providers were sampled. J-H1 needs
    both, so its p-value is the larger of the two."""
    r = matched_test(image, text, mean_u(u_image), mean_u(u_text), edges, least, n_boot, seed)
    if r["n"] and len(u_image) == 2:
        c = r["noise_corrected"] = noise_corrected(image, text, u_image, u_text, n_boot, seed)
        ps = (r["matched"]["p_one_sided"], c["p_one_sided"])
        r["both"] = {"p_one_sided": None if None in ps else max(ps)}
    return r


def pearson(x: list[float], y: list[float]) -> float | None:
    if not x:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx, sy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sx * sy) if sx and sy else None


# ------------------------------------------------------------------------- K
def yardstick(items, k0, k0b, k1, k2, provider: dict[str, float], margin: float, n_boot: int, seed: int) -> dict[str, Any]:
    """Rewording excess on one endpoint, and the provider excess of one pair minus it, on shared items."""
    d = lambda i, a, b: int(not _agree(items[i], a[i], b[i]))  # noqa: E731
    ids = [i for i in items if all(i in x for x in (k0, k0b, k1, k2))]
    each = [{i: d(i, k0, k) - d(i, k0, k0b) for i in ids} for k in (k1, k2)]
    rw = {i: (each[0][i] + each[1][i]) / 2 for i in ids}
    diff = [provider[i] - rw[i] for i in ids if i in provider]
    c = stats.mean_ci(diff, n_boot, seed)
    if not diff:
        verdict = "no data"
    elif c["ci_lo"] > 0:
        verdict = "more than rewording"
    elif c["ci_hi"] < 0:
        verdict = "fewer than rewording"
    else:
        verdict = "about as many as rewording" if -margin < c["ci_lo"] and c["ci_hi"] < margin else "unclear"
    return {"reword_excess": stats.mean_ci(list(rw.values()), n_boot, seed),
            "each_rewording": [stats.mean_ci(list(e.values()), n_boot, seed) for e in each],
            "provider_minus_reword": c, "verdict": verdict}


# ------------------------------------------------------------------------- B
def billed_like(cfg: dict[str, Any], rows: list[dict[str, Any]], endpoint: str) -> float | None:
    """Share of replies whose billed cost fits the endpoint's listed price within 2%. OpenRouter names
    only the company that answered, so price is the one sign of which of its endpoints did."""
    pin, pout = price(cfg, endpoint)
    ok = [r for r in rows if r["endpoint"] == endpoint and not r["error"] and r["cost_usd"] and r["prompt_tokens"]]
    fits = [abs(r["cost_usd"] - (e := (r["prompt_tokens"] * pin + r["completion_tokens"] * pout) / 1e6)) <= .02 * e for r in ok]
    return sum(fits) / len(fits) if fits else None


def billed_as_fp8(cfg: dict[str, Any], r: dict[str, Any]) -> bool:
    """Was this reply charged at the price of one of DeepInfra's fp8 endpoints, and not at turbo's? (Deviations)"""
    if r["error"] or not r["cost_usd"] or not r["prompt_tokens"]:
        return False
    fits = lambda p: abs(r["cost_usd"] - (r["prompt_tokens"] * p[0] + r["completion_tokens"] * p[1]) / 1e6) <= .004 * r["cost_usd"]  # noqa: E731
    return any(fits(p) for p in cfg["followup"]["fp8_prices"]) and not fits(price(cfg, second_endpoint(cfg)["endpoint"]))


# ------------------------------------------------------------------------- shared
def holm_family(tests: dict[str, dict[str, Any]], models: list[str], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm across the pairs of `models` that have a p-value."""
    ps = {k: t["p_one_sided"] for k, t in tests.items() if k.split("@")[0] in models and t.get("p_one_sided") is not None
          and t["p_one_sided"] == t["p_one_sided"]}
    return {k: {"holm_p": p, "supported": p < alpha} for k, p in stats.holm(ps).items()}
