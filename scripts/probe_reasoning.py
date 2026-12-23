#!/usr/bin/env python3
"""Check that every endpoint of one model answers directly (no hidden reasoning) with the
config's request fields, on a few items per benchmark (about $0.01 for 5 endpoints).

Sends each item once to every endpoint of --model, exactly as A1 would (same prompt,
reply limit and [request_extra]), and prints per endpoint: reasoning tokens billed,
completion tokens, finish reason, and the reply. Run it before tagging a prereg that
adds the model.

    python scripts/probe_reasoning.py --config configs/main.toml --model gemma \
        --items data/items/pilot.jsonl --per-benchmark 1
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import conditions  # noqa: E402
from vpd.config import effective, load_config  # noqa: E402
from vpd.io import read_jsonl  # noqa: E402
from vpd.openrouter import make_client  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/main.toml")
ap.add_argument("--model", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--per-benchmark", type=int, default=1)
ap.add_argument("--mock", action="store_true")
args = ap.parse_args()

cfg = effective(load_config(args.config), args.mock)
src = Path(args.items)
items, seen = [], {}
for it in read_jsonl(src if src.is_absolute() else ROOT / src):
    if seen.get(it["benchmark"], 0) < args.per_benchmark:
        seen[it["benchmark"]] = seen.get(it["benchmark"], 0) + 1
        items.append(it)
cfg1 = dict(cfg)
cfg1["models"] = {args.model: cfg["models"][args.model]}
cfg1["providers"] = {args.model: cfg["providers"][args.model]}
reqs = conditions._requests_for(cfg1, items, "probe", run_tag="probe-reasoning")
print(f"{len(reqs)} calls ({len(items)} items x {len(cfg1['providers'][args.model])} endpoints)")
client = make_client(cfg, args.mock)
results, stop = client.call_many(reqs, progress_every=0)
rows = []
for r in sorted(results, key=lambda r: (r.endpoint, r.item_id)):
    u = r.usage or {}
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    rows.append({"endpoint": r.endpoint, "item_id": r.item_id, "provider_served": r.provider_served,
                 "reasoning_tokens": rt, "completion_tokens": u.get("completion_tokens"),
                 "prompt_tokens": u.get("prompt_tokens"), "finish_reason": r.finish_reason,
                 "error": r.error, "text": r.text[:100], "cost_usd": r.cost_usd})
    print(f"{r.endpoint:22s} {r.item_id:18s} served={r.provider_served} reasoning={rt} "
          f"completion={u.get('completion_tokens')} prompt={u.get('prompt_tokens')} finish={r.finish_reason} "
          f"err={(r.error or '')[:60]!r} reply={r.text[:60]!r}")
print(f"total reported cost ${sum(r.cost_usd or 0 for r in results):.4f}" + (f"  STOPPED: {stop}" if stop else ""))
out = ROOT / "results" / f"probe_reasoning_{args.model}.json"
if not args.mock:
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
