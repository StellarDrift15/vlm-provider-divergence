#!/usr/bin/env python3
"""Stage 5: disagreement analysis, hypothesis tests and endpoint health (no API calls)."""

import json

from _common import setup

from vpd.analysis import analyse
from vpd.health import endpoint_health
from vpd.io import read_jsonl, rel, stage_args

args = stage_args(__doc__)
cfg, run, paths = setup(args)
scored = read_jsonl(paths["results"] / "scored.jsonl")
items = read_jsonl(paths["items"])
canaries = read_jsonl(paths["canaries"]) if paths["canaries"].exists() else []
g = cfg.get("gate", {})
summary = analyse(scored, items, canaries, n_boot=int(g.get("n_boot", 10_000)),
                  seed=int(cfg["run"]["seed"]), tost_margin=float(g.get("tost_margin", 0.02)))
summary["health"] = endpoint_health(scored)
summary["spend_usd_reported"] = round(sum(r.get("cost_usd") or 0 for r in scored), 4)
out = paths["results"] / "summary.json"
out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
print(f"wrote {rel(out)}")
for pair, v in summary["pairs"].items():
    h1 = v["H1_excess_fine"]
    print(f"  {pair}: excess (fine-grained) {h1['excess']:+.3f} "
          f"[{h1['ci_lo']:+.3f}, {h1['ci_hi']:+.3f}], one-sided p={h1['p_one_sided']:.4f}, n={h1['n']}")
