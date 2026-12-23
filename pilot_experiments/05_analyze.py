#!/usr/bin/env python3
"""Stage 5: disagreement analysis, hypothesis tests and endpoint health (no API calls)."""

import json

from _common import ROOT, setup

from vpd import stats
from vpd.analysis import analyse
from vpd.health import endpoint_health
from vpd.io import read_jsonl, rel, stage_args

args = stage_args(__doc__)
cfg, run, paths = setup(args)
scored = read_jsonl(paths["results"] / "scored.jsonl")
items = read_jsonl(paths["items"])
canaries = read_jsonl(paths["canaries"]) if paths["canaries"].exists() else []
g = cfg.get("gate", {})
health = endpoint_health(scored)
an = cfg.get("analysis", {})
pair_models = an.get("pair_models")
summary = analyse(scored, items, canaries, n_boot=int(g.get("n_boot", 10_000)),
                  seed=int(cfg["run"]["seed"]), tost_margin=float(g.get("tost_margin", 0.02)),
                  pair_models=pair_models, unusable={ep for ep, h in health.items() if not h["usable"]},
                  h3_margin_pooled=float(an.get("h3_margin_pooled", 0.01)),
                  h3_margin_bench=float(an.get("h3_margin_bench", 0.02)))
summary["health"] = health
summary["health_all_conditions"] = endpoint_health(scored, conditions=None)   # descriptive only

# Holm across the usable pairs, within each hypothesis and each family of models:
# "confirmatory" ([analysis].confirmatory_models) and "replication" ([analysis].replication_models).
usable_pairs = {k: v for k, v in summary["pairs"].items() if not v["excluded_unusable_endpoint"]}
fam_models = {"confirmatory": an.get("confirmatory_models", pair_models or sorted(summary["models"])),
              "replication": an.get("replication_models", [])}
getters = {"H1": lambda v: v["H1_excess_fine"]["p_one_sided"],
           "H2": lambda v: v["H2_provider_aligned_splits_fine"]["p_binom_one_sided_vs_1_3"],
           "H3": lambda v: v["H3_accuracy_tost_fine"]["p_tost"]}
summary["holm_across_pairs"] = {}
for fam, ms in fam_models.items():
    fam_pairs = {k: v for k, v in usable_pairs.items() if k.split(":", 1)[0] in ms}
    if not fam_pairs:
        continue
    summary["holm_across_pairs"][fam] = {}
    for name, get in getters.items():
        ps = {k: get(v) for k, v in fam_pairs.items() if get(v) == get(v)}
        summary["holm_across_pairs"][fam][name] = stats.holm(ps) if ps else {}

# Which sampling parameters each endpoint supports, from the latest endpoint snapshot
snaps = sorted((ROOT / "data" / "endpoints").glob("*.json"))
params = {}
if snaps and not args.mock:
    snap = json.loads(snaps[-1].read_text())
    listed = {(slug, e.get("provider_name", "").lower()): e.get("supported_parameters", [])
              for slug, v in snap.get("raw", {}).items() for e in v.get("data", {}).get("endpoints", [])}
    for ep in summary["endpoints"]:
        mk, prov = ep.split("@", 1)
        sp = listed.get((cfg["models"].get(mk), prov.lower()))
        params[ep] = {"snapshot": snaps[-1].name, "supported_parameters": sp,
                      **({k: k in sp for k in ("seed", "logprobs", "top_logprobs")} if sp is not None else {})}
summary["endpoint_parameters"] = params
summary["spend_usd_reported"] = round(sum(r.get("cost_usd") or 0 for r in scored), 4)
out = paths["results"] / "summary.json"
out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
print(f"wrote {rel(out)}")
for pair, v in summary["pairs"].items():
    h1 = v["H1_excess_fine"]
    flag = f"  [EXCLUDED: unusable {', '.join(v['excluded_unusable_endpoint'])}]" if v["excluded_unusable_endpoint"] else ""
    print(f"  {pair}: excess (fine-grained) {h1['excess']:+.3f} "
          f"[{h1['ci_lo']:+.3f}, {h1['ci_hi']:+.3f}], one-sided p={h1['p_one_sided']:.4f}, n={h1['n']}{flag}")
