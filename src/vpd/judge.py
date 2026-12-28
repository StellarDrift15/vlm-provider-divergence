"""Test M (prereg/prereg_followup.md): do scored disagreements differ in meaning?

Two language models label every pair of non-identical A1/A2 replies on OCRBench, TextVQA and
ChartQA, across providers and within one provider's repeats. They see the question and the two
replies in random order, never the provider, the kind of pair or the reference answer. Exploratory.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Any

from . import prompts
from .analysis import _agree
from .config import price
from .openrouter import Request

BENCHES = ("ocrbench", "textvqa", "chartqa")


def text_key(item_id: str, a: dict[str, Any], b: dict[str, Any]) -> tuple[str, str, str] | None:
    """The same two texts on the same item are judged once. None = identical replies."""
    x, y = sorted((a["text"].strip(), b["text"].strip()))
    return None if x == y else (item_id, x, y)


def unique_pairs(items: dict[str, dict[str, Any]], a1: dict[str, dict], a2: dict[str, dict],
                 pairs: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    out = set()
    for i, it in items.items():
        if it["benchmark"] in BENCHES:
            two = [(a1[p], a1[q]) for p, q in pairs] + [(a1[e], a2[e]) for e in {x for pq in pairs for x in pq}]
            out |= {text_key(i, x[i], y[i]) for x, y in two if i in x and i in y}
    return sorted(out - {None})


def endpoints(cfg: dict[str, Any], mock: bool = False) -> list[dict[str, Any]]:
    return [{**m, "endpoint": f"{k}@{m['provider']}", "tag": "" if mock else m["tag"]} for k, m in cfg["judge"]["models"].items()]


def build(cfg: dict[str, Any], items: dict[str, dict[str, Any]], pairs: list[tuple[str, str, str]], mock: bool = False) -> list[Request]:
    template, seed, out = prompts.load("tasks/judge.txt"), int(cfg["run"]["seed"]), []
    for j in endpoints(cfg, mock):
        rng, (pin, pout) = random.Random(f"{seed}-{j['endpoint']}"), price(cfg, j["endpoint"])
        order = list(enumerate(pairs))
        rng.shuffle(order)
        for n, (i, x, y) in order:
            first, second = rng.sample((x, y), 2)
            prompt = template.format(question=items[i]["question"], first=first, second=second)
            mt = int(cfg["judge"]["max_tokens"])
            out.append(Request(endpoint=j["endpoint"], model=j["model"], provider=j["provider"], provider_tag=j["tag"], item_id=f"m{n:05d}",
                               condition="M", prompt=prompt, image_path="", image_sha256="", image_format="none", max_tokens=mt,
                               run_tag="followup-M", est_usd=((len(prompt) / 3 + 20) * pin + mt * pout) / 1e6, extra_body=j["extra"],
                               mock_answer="DIFFERENT" if n % 4 else "SAME"))
    return out


def retry_requests(cfg: dict[str, Any], reqs: list[Request], rows: list[dict[str, Any]]) -> list[Request]:
    """Deviations 2026-12-27: the same requests with a higher limit, for replies that were empty or cut off."""
    old, new = int(cfg["judge"]["max_tokens"]), int(cfg["judge"]["retry_max_tokens"])
    again = {(r["endpoint"], r["item_id"]) for r in rows if r.get("error") or r.get("finish_reason") == "length"}
    return [replace(r, max_tokens=new, run_tag="followup-M-retry", est_usd=r.est_usd + (new - old) * price(cfg, r.endpoint)[1] / 1e6)
            for r in reqs if (r.endpoint, r.item_id) in again]


def merge_retry(rows: list[dict[str, Any]], retry: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The second try replaces the first reply, whether or not it succeeded."""
    new = {(r["endpoint"], r["item_id"]): r for r in retry}
    return [new.get((r["endpoint"], r["item_id"]), r) for r in rows]


def verdict(text: str | None) -> str | None:
    """The one word the judge gave; None if it gave neither or both."""
    w = {x.upper() for x in re.findall(r"\b(same|different)\b", text or "", re.I)}
    return w.pop().lower() if len(w) == 1 else None


def combine(pairs: list[tuple[str, str, str]], rows: list[dict[str, Any]], judges: list[str]) -> dict[tuple, tuple]:
    """{text pair: (verdict of each judge)}"""
    got = {(r["endpoint"], r["item_id"]): None if r.get("error") else verdict(r["text"]) for r in rows}
    return {p: tuple(got.get((j, f"m{n:05d}")) for j in judges) for n, p in enumerate(pairs)}


def agreement(labels: list[tuple]) -> dict[str, Any]:
    both = [v for v in labels if None not in v]
    n = len(both)
    if not n:
        return {"n": 0, "agree": None, "kappa": None}
    po = sum(a == b for a, b in both) / n
    pa, pb = (sum(v[k] == "different" for v in both) / n for k in (0, 1))
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "different_share": [pa, pb], "unread": len(labels) - n}


def per_item(items: dict[str, dict[str, Any]], labels: dict[tuple, tuple], p0, p1, q0, q1,
             judges: tuple[int, ...] = (0, 1), complete_only: bool = False) -> dict[str, dict[str, Any]]:
    """Excess by meaning (a pair differs only if both judges say so) and by the main study's rule.

    Sensitivity checks: `judges` picks whose labels count (positions in the label tuple);
    `complete_only` leaves out items where one of the three comparisons lacks a readable label."""
    def means(i, a, b):
        k = text_key(i, a[i], b[i])
        return int(k is not None and all(labels[k][j] == "different" for j in judges))

    def complete(i):
        ks = (text_key(i, a[i], b[i]) for a, b in ((p0, q0), (p0, p1), (q0, q1)))
        return all(k is None or all(labels[k][j] is not None for j in judges) for k in ks)
    out = {}
    for i, it in items.items():
        if it["benchmark"] in BENCHES and all(i in x for x in (p0, p1, q0, q1)) and (not complete_only or complete(i)):
            f = lambda d: d(p0, q0) - (d(p0, p1) + d(q0, q1)) / 2  # noqa: E731
            out[i] = {"meaning": f(lambda a, b: means(i, a, b)), "rule": f(lambda a, b: int(not _agree(it, a[i], b[i]))),
                      "scored_different": not _agree(it, p0[i], q0[i]), "judged_different": bool(means(i, p0, q0))}
    return out
