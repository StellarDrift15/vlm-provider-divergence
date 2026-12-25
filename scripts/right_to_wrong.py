#!/usr/bin/env python3
"""How often does switching provider turn a right answer wrong? (exploratory, not pre-registered;
no API calls)

    PYTHONPATH=src python scripts/right_to_wrong.py

Fine-grained items with all four replies (A1 and A2 on both providers). Writes
results/main/right_to_wrong.json.
"""
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from vpd.analysis import _agree, _index

ROOT = Path(__file__).resolve().parents[1]
FG = ("ocrbench", "textvqa", "chartqa", "refcoco")
N_BOOT, SEED = 2000, 2027
PROV = {"large": ["DeepInfra", "Parasail"], "mid": ["DeepInfra", "SiliconFlow"],
        "gemma": ["DeepInfra", "Featherless", "Parasail", "PrimeIntellect", "SiliconFlow"]}


def ci(vals):
    """Mean with a percentile bootstrap CI over items, in points."""
    n, c, rng = len(vals), Counter(vals), random.Random(SEED)
    ks, ws = list(c), list(c.values())           # few distinct values: resample counts quickly
    b = sorted(sum(rng.choices(ks, ws, k=n)) / n for _ in range(N_BOOT))
    return {"pts": round(100 * sum(vals) / n, 2),
            "ci": [round(100 * b[int(.025 * N_BOOT)], 2), round(100 * b[int(.975 * N_BOOT) - 1], 2)]}


def pair(I, idx, p, q, benches):
    rows, dis = [], Counter()
    for i, it in I.items():
        if it["benchmark"] not in benches:
            continue
        r = [idx.get((c, "", k, e, i)) for e in (p, q) for c, k in (("A1", 0), ("A2", 1))]
        if not all(r):
            continue
        p0, p1, q0, q1 = (int(x["correct"]) for x in r)
        rows.append((p0, p1, q0, q1))
        if not _agree(it, r[0], r[2]):
            dis["one_right" if p0 != q0 else "both_right" if p0 else "both_wrong"] += 1
    n, d = len(rows), sum(dis.values())
    return {"n": n,
            "right_at_first_wrong_at_second": round(100 * sum(a and not c for a, _, c, _ in rows) / n, 2),
            "wrong_at_first_right_at_second": round(100 * sum(c and not a for a, _, c, _ in rows) / n, 2),
            "own_repeat_changes": [round(100 * sum(a != b for a, b, _, _ in rows) / n, 2),
                                   round(100 * sum(c != e for _, _, c, e in rows) / n, 2)],
            "excess": ci([(a != c) - ((a != b) + (c != e)) / 2 for a, b, c, e in rows]),
            "stable": {"right_at_first_only": sum(a and b and not c and not e for a, b, c, e in rows),
                       "right_at_second_only": sum(c and e and not a and not b for a, b, c, e in rows)},
            "scored_disagreements": {"n": d, **{k: round(100 * dis[k] / d, 1) for k in ("one_right", "both_wrong", "both_right")}}}


def main():
    rows = [json.loads(x) for x in open(ROOT / "results/main/scored.jsonl")]
    rows = [r for r in rows if r["condition"] in ("A1", "A2")]
    I = {r["item_id"]: {"benchmark": r["benchmark"], "task": r["task"]} for r in rows}
    idx = _index(rows)
    res = {}
    for m, ps in PROV.items():
        for a, b in combinations(ps, 2):
            p, q = f"{m}@{a}", f"{m}@{b}"
            res[f"{p} vs {b}"] = {"fine-grained": pair(I, idx, p, q, FG),
                                 "without refcoco": pair(I, idx, p, q, FG[:3])["scored_disagreements"]}
    (ROOT / "results/main/right_to_wrong.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
