#!/usr/bin/env python3
"""Stage 3: send one condition's requests to every pinned endpoint.

    python pilot_experiments/03_run.py --condition A1
    python pilot_experiments/03_run.py --condition A6 --run-tag drift-20270115
    python pilot_experiments/03_run.py --condition A2b --run-tag a2b-20270107   (>= 24 h after A2)
    python pilot_experiments/03_run.py --config configs/textonly.toml --condition T1   (then T2)
    python pilot_experiments/03_run.py --config configs/followup.toml --condition S1   (see prereg_followup.md)

Shows the number of uncached calls and an estimated cost, asks before spending,
then writes every response (with provider served, usage and cost) to
results/<run>/responses/<condition>[_<tag>].jsonl. Cached responses are free, so
an interrupted run can simply be restarted.
"""

import json
import sys
from dataclasses import asdict

from _common import setup

from vpd import conditions, followup, textonly
from vpd.config import write_run_meta
from vpd.io import confirm_spend, read_jsonl, rel, stage_args, write_jsonl
from vpd.openrouter import make_client
from vpd.prompts import verify_all


def extra(ap):
    ap.add_argument("--condition", required=True, choices=["A1", "A2", "A2b", "A3", "A4", "A5", "A6", "A7", "T1", "T2",
                                                                 *followup.STAGES])
    ap.add_argument("--run-tag", default="", help="required for A2b (day-apart repeat) and A6 (drift rerun)")


args = stage_args(__doc__, extra)
if args.out:
    sys.exit("--out is for re-analysis (stages 4-6); 03_run.py always writes to the run's own folder")
cfg, run, paths = setup(args)
problems = verify_all()
if problems:
    sys.exit("prompts differ from prompts/MANIFEST.json; run `make freeze` and record why:\n  "
             + "\n  ".join(problems))
if args.condition == "A2b":
    a2_file = paths["responses"] / "A2.jsonl"
    problem = conditions.a2b_gap_problem(read_jsonl(a2_file) if a2_file.exists() else [])
    if problem and args.mock:
        print(f"[A2b] mock run: 24 h rule not enforced ({problem})")
    elif problem:
        sys.exit(f"A2b refused: {problem}")
if (args.condition in textonly.CONDITIONS) != ("textonly" in cfg):
    sys.exit("T1 and T2 run with --config configs/textonly.toml, and only they do")
if (args.condition in followup.STAGES) != ("followup" in cfg):
    sys.exit(f"{', '.join(followup.STAGES)} run with --config configs/followup.toml, and only they do")
if args.condition in (*textonly.CONDITIONS, *followup.STAGES):
    if args.run_tag:
        sys.exit(f"{args.condition} takes no --run-tag")
    module = textonly if args.condition in textonly.CONDITIONS else followup
    stop_for, notes = module.preflight(cfg, args.condition, paths["responses"], args.mock)
    for n in notes:
        print(f"[{args.condition}] NOTE: {n}")
    if stop_for:
        sys.exit(f"{args.condition} refused:\n  " + "\n  ".join(stop_for))
    build = textonly.build if module is textonly else followup.build_stage     # a stage can hold several conditions
    reqs = build(cfg, args.condition, module.load_items(cfg, args.mock))
else:
    items = read_jsonl(paths["items"])
    canaries = read_jsonl(paths["canaries"]) if paths["canaries"].exists() else []
    reqs = conditions.build(cfg, args.condition, items, canaries, run, args.run_tag)
client = make_client(cfg, args.mock)
todo = list({client.key(r): r for r in reqs if not client.is_cached(r)}.values())  # unique inputs
confirm_spend(len(todo), sum(r.est_usd for r in todo), f"{args.condition}", args.mock, args.yes)

results, stop = client.call_many(reqs)
rows = []
for res in results:
    d = asdict(res)
    d["prompt_tokens"] = (res.usage or {}).get("prompt_tokens")
    d["completion_tokens"] = (res.usage or {}).get("completion_tokens")
    rows.append(d)
rows.sort(key=lambda r: (r["endpoint"], r["item_id"]))
name = args.condition + (f"_{args.run_tag}" if args.run_tag else "")
out = paths["responses"] / f"{name}.jsonl"
if args.condition in followup.STAGES:
    for c in followup.STAGES[args.condition]:
        out = paths["responses"] / f"{c}.jsonl"
        write_jsonl(out, [r for r in rows if r["condition"] == c])
else:
    write_jsonl(out, rows)
n_err = sum(1 for r in rows if r["error"])
write_run_meta(paths["results"], f"run_{name}", cfg, args.mock,
               {"requests": len(reqs), "new_calls": client.new_calls, "errors": n_err,
                "spent_usd_this_stage": round(client.spent_usd, 4), "stopped_early": stop})
print(f"{args.condition}: {len(rows)} responses ({n_err} errors), {client.new_calls} new calls, "
      f"~${client.spent_usd:.3f} -> {rel(out)}")
if stop:
    print(json.dumps({"stopped_early": stop}))
    sys.exit(2)
