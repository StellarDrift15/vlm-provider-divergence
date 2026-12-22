#!/usr/bin/env python3
"""Exploratory (NOT pre-registered) diagnostics for a finished run, from cached outputs only.

Writes results/<run>/diagnostics.json:
  - canary accuracy by (canvas, font_px), pooled and per endpoint
  - truncated replies (finish_reason == "length") by benchmark and endpoint
  - unparsed replies by benchmark and endpoint
  - excess disagreement per pair and benchmark after dropping every item that had a
    truncated reply on any endpoint of that model
  - errors by endpoint with the provider's message

    python scripts/pilot_diagnostics.py --run pilot
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd.analysis import _index, model_providers, pair_excess  # noqa: E402
from vpd.io import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="pilot")
args = ap.parse_args()

res = ROOT / "results" / args.run
scored = read_jsonl(res / "scored.jsonl")
summary = json.loads((res / "summary.json").read_text())
items = {it["item_id"]: it for it in read_jsonl(ROOT / "data" / "items" / f"{args.run}.jsonl")}
canaries = {c["item_id"]: c for c in read_jsonl(ROOT / "data" / "items" / f"{args.run}_canaries.jsonl")}
pair_models = summary.get("pair_models")

out: dict = {"note": "Exploratory diagnostics, not pre-registered. Confirmatory numbers are in summary.json and gate.json."}

# canaries by cell
cell, cell_ep = defaultdict(list), defaultdict(lambda: defaultdict(list))
for r in scored:
    c = canaries.get(r["item_id"])
    if r["condition"] != "A3" or c is None:
        continue
    k = f"canvas{c['canvas']}_font{c['font_px']}{'_easy' if c.get('easy') else ''}"
    cell[k].append(int(r["correct"]))
    cell_ep[k][r["endpoint"]].append(int(r["correct"]))
out["canary_accuracy_by_cell"] = {k: {"pooled": round(sum(v) / len(v), 3), "n": len(v),
                                      "by_endpoint": {e: round(sum(x) / len(x), 3) for e, x in sorted(cell_ep[k].items())}}
                                  for k, v in sorted(cell.items())}

# truncation and parse failures
bench_rows = [r for r in scored if r["condition"] in ("A1", "A2")]
tr = Counter(f"{r['benchmark']}|{r['endpoint']}" for r in bench_rows if r.get("finish_reason") == "length")
up = Counter(f"{r['benchmark']}|{r['endpoint']}" for r in bench_rows if not r.get("error") and r.get("parsed") is None)
out["truncated_A1A2_by_benchmark_endpoint"] = dict(sorted(tr.items()))
out["unparsed_A1A2_by_benchmark_endpoint"] = dict(sorted(up.items()))
out["truncated_A3"] = sum(1 for r in scored if r["condition"] == "A3" and r.get("finish_reason") == "length")

# excess without truncated items
trunc = {(r["endpoint"].split("@")[0], r["item_id"]) for r in bench_rows if r.get("finish_reason") == "length"}
benches = tuple(sorted({it["benchmark"] for it in items.values()}))
ex_out = {}
for mk, provs in model_providers(bench_rows).items():
    if pair_models is not None and mk not in pair_models:
        continue
    keep = [r for r in bench_rows if (mk, r["item_id"]) not in trunc]
    for p, q in combinations(provs, 2):
        ex = pair_excess(_index(keep), items, mk, p, q, benches)
        ex_out[f"{mk}: {p} vs {q}"] = {b: {"excess": round(sum(v) / len(v), 4), "n": len(v)} for b, v in sorted(ex.items()) if v}
out["excess_excluding_truncated_items"] = ex_out

# errors
out["errors"] = [{"endpoint": r["endpoint"], "item_id": r["item_id"], "condition": r["condition"],
                  "error": str(r["error"])[:300]} for r in scored if r.get("error")]

p = res / "diagnostics.json"
p.write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {p.relative_to(ROOT)}")
