#!/usr/bin/env python3
"""Can samples from ONE host find the items whose answer changes with the host? (exploratory, not
pre-registered; no API calls)

    PYTHONPATH=src python scripts/one_host_uncertainty.py

Test J measured uncertainty with ten temperature-1 replies from both hosts. A user has one host. An item is
flagged if one host's first k replies (k = 10; also 5 and 3) do not all agree. Compared with two
references: both hosts' ten replies (test J), and a changed answer between that host's own two temperature-0
runs. Image version only; the sampled replies are separate from the A1/A2 replies that define the excess.
These choices were fixed before the results were looked at. Writes results/followup/one_host.json.
"""
import json
import random
from collections import Counter
from pathlib import Path

from vpd import followup as fu
from vpd.analysis import _agree
from vpd.config import load_config
from vpd.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 10_000, 2027
cfg = load_config("configs/followup.toml")
name = cfg["followup"]["image_run"]
items = {i["item_id"]: i for i in read_jsonl(ROOT / "data" / "items" / f"{name}.jsonl")}
main = read_jsonl(ROOT / "results" / name / "scored.jsonl")
draws = [r for r in read_jsonl(ROOT / "results/followup/scored_J.jsonl") if r["condition"] == "U1"]


def stats(cells):
    n1, n0 = sum(c for (f, _, _), c in cells.items() if f), sum(c for (f, _, _), c in cells.items() if not f)
    s1, s0 = sum(c * e for (f, e, _), c in cells.items() if f), sum(c * e for (f, e, _), c in cells.items() if not f)
    d1, d = sum(c * x for (f, _, x), c in cells.items() if f), sum(c * x for (_, _, x), c in cells.items())
    return {"flagged_share": n1 / (n1 + n0), "excess_flagged": s1 / n1 if n1 else None, "excess_unflagged": s0 / n0 if n0 else None,
            "flagged_minus_unflagged": s1 / n1 - s0 / n0 if n1 and n0 else None,
            "share_of_total_excess": s1 / (s1 + s0) if s1 + s0 else None, "share_of_changed_answers": d1 / d if d else None}


def report(flag, exc, cross):
    ids = sorted(set(flag) & set(exc))
    cells = Counter((flag[i], exc[i], cross[i]) for i in ids)
    ks, ws, rng = list(cells), list(cells.values()), random.Random(SEED)
    boot = [stats(Counter(rng.choices(ks, ws, k=len(ids)))) for _ in range(N_BOOT)]
    out = {"n": len(ids), "n_flagged": sum(flag[i] for i in ids), "n_changed_answers": sum(cross[i] for i in ids)}
    for k, v in stats(cells).items():
        b = sorted(x[k] for x in boot if x[k] is not None)
        out[k] = {"est": round(100 * v, 1), "ci": [round(100 * b[int(.025 * len(b))], 1), round(100 * b[int(.975 * len(b)) - 1], 1)]}
    return out


res = {}
for p, q in fu.provider_pairs(cfg):
    if p.startswith("gemma"):
        continue
    p0, p1, q0, q1 = (fu.by_item(main, c, e) for e in (p, q) for c in ("A1", "A2"))
    for bench in ("chartqa", "textvqa"):
        its = {i: v for i, v in items.items() if v["benchmark"] == bench}
        exc = fu.excess(its, p0, p1, q0, q1)
        cross = {i: int(not _agree(its[i], p0[i], q0[i])) for i in exc}
        mine = [r for r in draws if r["item_id"] in its and r["endpoint"] in (p, q)]
        r, u10 = {}, {}
        for e in sorted({x["endpoint"] for x in mine}):
            for k in (10, 5, 3):
                rows = [x for x in mine if x["endpoint"] == e and x["repeat"] <= k]
                u = fu.uncertainty(its, rows, min(k, 8)).get(e, {})
                r[f"{e}, {k} samples"] = report({i: v > 0 for i, v in u.items()}, exc, cross)
                if k == 10:
                    u10[e] = u
            a, b = (p0, p1) if e == p else (q0, q1)
            r[f"{e}, two temperature-0 runs"] = report({i: not _agree(its[i], a[i], b[i]) for i in exc}, exc, cross)
        if len(u10) == 2:
            x, y = u10.values()
            r["both hosts, 10 samples each"] = report({i: x[i] + y[i] > 0 for i in set(x) & set(y)}, exc, cross)
        res[f"{p} vs {q.split('@')[1]}, {bench}"] = r
(ROOT / "results/followup/one_host.json").write_text(json.dumps({"exploratory": True, "n_boot": N_BOOT, "pairs": res}, indent=1) + "\n")
for k, v in res.items():
    print("\n" + k)
    for s, x in v.items():
        print(f"  {s:42s} n={x['n']} flagged {x['flagged_share']['est']:5.1f}%  excess {x['excess_flagged']['est']:5.1f} vs {x['excess_unflagged']['est']:4.1f}"
              f"  diff {x['flagged_minus_unflagged']['ci']}  of excess {x['share_of_total_excess']['est']:5.1f}%  of changed answers {x['share_of_changed_answers']['est']:5.1f}% {x['share_of_changed_answers']['ci']} (of {x['n_changed_answers']})")
