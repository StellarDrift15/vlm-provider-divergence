#!/usr/bin/env python3
"""Free checks prompted by an outside review (exploratory, not pre-registered; no API calls).

    PYTHONPATH=src python scripts/review_checks.py

Reads results/main/scored.jsonl and results/textonly/scored.jsonl and writes
results/main/review_checks.json.
"""
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from vpd.analysis import _agree, _index
from vpd.scoring import iou

ROOT = Path(__file__).resolve().parents[1]
FG = ("ocrbench", "textvqa", "chartqa", "refcoco")
N_BOOT, SEED = 2000, 2027
PROV = {"large": ["DeepInfra", "Parasail"], "mid": ["DeepInfra", "SiliconFlow"],
        "gemma": ["DeepInfra", "Featherless", "Parasail", "PrimeIntellect", "SiliconFlow"]}
PAIRS = [(f"{m}@{p}", f"{m}@{q}") for m, ps in PROV.items() for p, q in combinations(ps, 2)]
read = lambda f: [json.loads(x) for x in open(ROOT / f)]  # noqa: E731


def ci(vals, rng):
    if not vals:
        return None
    n = len(vals)
    c = Counter(vals)                      # few distinct values: resample counts quickly
    ks, ws = list(c), list(c.values())
    b = sorted(sum(rng.choices(ks, ws, k=n)) / n for _ in range(N_BOOT))
    return {"n": n, "pts": round(100 * sum(vals) / n, 2), "ci": [round(100 * b[int(.025 * N_BOOT)], 2),
                                                               round(100 * b[int(.975 * N_BOOT) - 1], 2)]}


def excess(four, ag):
    a, a2, b, b2 = four
    return (not ag(a, b)) - ((not ag(a, a2)) + (not ag(b, b2))) / 2


def load():
    main, text = read("results/main/scored.jsonl"), read("results/textonly/scored.jsonl")
    I = {r["item_id"]: {"benchmark": r["benchmark"], "task": r["task"]} for r in main if r["condition"] == "A1"}
    mi = _index(main)
    ti = _index(text)
    img = lambda e, i, k: mi.get(("A1", "", 0, e, i) if k == 0 else ("A2", "", 1, e, i))  # noqa: E731
    txt = lambda e, i, k: ti.get(("T1", "", 0, e, i) if k == 0 else ("T2", "", 1, e, i))  # noqa: E731
    return I, mi, img, txt


def one_pair(pq):
    p, q = pq
    rng = random.Random(SEED)
    I, mi, img, txt = load()
    ids = [i for i in I if I[i]["benchmark"] in FG]
    four = lambda g, i: (g(p, i, 0), g(p, i, 1), g(q, i, 0), g(q, i, 1))  # noqa: E731
    ag = lambda i: (lambda x, y: _agree(I[i], x, y))  # noqa: E731
    out = {}

    # RefCOCO: how much does the agreement rule matter?
    box = {}
    for t in (0.5, 0.75, 0.9):
        v = [excess(f, lambda x, y: iou(x["parsed"], y["parsed"]) >= t)
             for i in ids if I[i]["benchmark"] == "refcoco" and all(f := four(img, i))]
        box[str(t)] = ci(v, rng)
    out["refcoco_excess_by_iou_rule"] = box

    # MMStar: only items where none of the four replies was cut off
    mm = [(i, four(img, i)) for i in I if I[i]["benchmark"] == "mmstar"]
    mm = [(i, f) for i, f in mm if all(f)]
    out["mmstar_all"] = ci([excess(f, ag(i)) for i, f in mm], rng)
    out["mmstar_not_cut_off"] = ci([excess(f, ag(i)) for i, f in mm if all(r["finish_reason"] != "length" for r in f)], rng)

    # A2b: worst case for missing repeats. cross_i is known from A1; a missing own-repeat counts as
    # a disagreement (lowest possible excess) or an agreement (highest).
    tag = sorted({k[1] for k in mi if k[0] == "A2b"})[-1]
    lo, hi, missing = [], [], 0
    for i in ids:
        a, b = img(p, i, 0), img(q, i, 0)
        if not (a and b):
            continue
        reps = [(x, mi.get(("A2b", tag, 2, e, i))) for x, e in ((a, p), (b, q))]
        d = [None if y is None else int(not _agree(I[i], x, y)) for x, y in reps]
        missing += None in d
        cross = int(not _agree(I[i], a, b))
        lo.append(cross - sum(1 if x is None else x for x in d) / 2)
        hi.append(cross - sum(0 if x is None else x for x in d) / 2)
    out["a2b_bounds"] = {"items_with_missing_repeat": missing, "worst": ci(lo, rng), "best": ci(hi, rng)}

    # Uncertainty, measured without this pair's own replies: do the two OTHER models disagree
    # on the item in the same arm? (one fixed provider each)
    others = [f"{m}@DeepInfra" for m in PROV if m != p.split("@")[0]]
    unc = {}
    for bench in ("chartqa", "textvqa", "both"):
        rows = []
        for i in ids:
            if I[i]["benchmark"] not in (("chartqa", "textvqa") if bench == "both" else (bench,)):
                continue
            fi, ft = four(img, i), four(txt, i)
            oi, ot = [img(e, i, 0) for e in others], [txt(e, i, 0) for e in others]
            if all(fi) and all(ft) and all(oi) and all(ot):
                rows.append((excess(fi, ag(i)), int(not _agree(I[i], *oi)), excess(ft, ag(i)), int(not _agree(I[i], *ot))))

        def stat(rs):
            cell = defaultdict(list)
            for ei, ui, et, ut in rs:
                cell["image", ui].append(ei)
                cell["text", ut].append(et)
            m = {k: sum(v) / len(v) for k, v in cell.items()}
            if len(m) < 4:
                return None
            w = (len(cell["image", 1]) + len(cell["text", 1])) / (2 * len(rs))
            raw = sum(r[0] - r[2] for r in rs) / len(rs)
            matched = (1 - w) * (m["image", 0] - m["text", 0]) + w * (m["image", 1] - m["text", 1])
            slope = ((m["image", 1] - m["image", 0]) + (m["text", 1] - m["text", 0])) / 2
            return raw, matched, slope, m, {k: len(v) for k, v in cell.items()}
        s = stat(rows)
        bs = [x[:3] for _ in range(N_BOOT) if (x := stat(rng.choices(rows, k=len(rows))))]
        q95 = lambda j: [round(100 * sorted(x[j] for x in bs)[int(z * len(bs))], 2) for z in (.025, .974)]  # noqa: E731
        unc[bench] = {"n": len(rows), "uncertain_share": {a: round(s[4][a, 1] / len(rows), 3) for a in ("image", "text")},
                      "excess_pts": {f"{a}, {'uncertain' if u else 'certain'}": round(100 * s[3][a, u], 2) for a in ("image", "text") for u in (0, 1)},
                      "image_minus_text_raw": [round(100 * s[0], 2), q95(0)],
                      "image_minus_text_matched": [round(100 * s[1], 2), q95(1)],
                      "uncertain_minus_certain": [round(100 * s[2], 2), q95(2)]}
    out["uncertainty"] = unc
    return f"{p} vs {q.split('@')[1]}", out


def main():
    I, mi, img, _ = load()
    eps = sorted({k[3] for k in mi})
    acc = {}
    for b in (*FG, "mmstar", "fine-grained"):
        acc[b] = {}
        for m in ("large", "mid", "small", "gemma"):
            v = []
            for e in (e for e in eps if e.startswith(m + "@")):
                r = [img(e, i, 0) for i in I if I[i]["benchmark"] in (FG if b == "fine-grained" else (b,))]
                r = [x["correct"] for x in r if x]
                v.append(100 * sum(r) / len(r))
            acc[b][m] = [round(min(v), 1), round(max(v), 1)]
    tok = {}
    for p, q in PAIRS:
        both = [(img(p, i, 0), img(q, i, 0)) for i in I]
        both = [(x, y) for x, y in both if x and y]
        tok[f"{p} vs {q.split('@')[1]}"] = [sum(x["prompt_tokens"] == y["prompt_tokens"] for x, y in both), len(both)]
    fails = Counter((r["endpoint"], r["condition"]) for r in read("results/main/scored.jsonl") if r["error"])
    with ProcessPoolExecutor(4) as ex:
        pairs = dict(ex.map(one_pair, PAIRS))
    res = {"accuracy_range_over_providers": acc, "identical_prompt_tokens": tok,
           "failed_calls": {f"{e} {c}": n for (e, c), n in sorted(fails.items())}, "pairs": pairs}
    (ROOT / "results/main/review_checks.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}))
    for k, v in pairs.items():
        print("\n##", k)
        for a, b in v.items():
            if a == "uncertainty":
                for c, d in b.items():
                    print("  U", c, json.dumps(d))
            else:
                print("  ", a, json.dumps(b))


if __name__ == "__main__":
    main()
