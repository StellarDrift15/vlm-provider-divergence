#!/usr/bin/env python3
"""Follow-up test M: two AI judges label whether differing replies differ in meaning.

    python pilot_experiments/11_judge.py --config configs/followup.toml run        (paid; asks first)
    python pilot_experiments/11_judge.py --config configs/followup.toml retry      (paid; asks first)
    python pilot_experiments/11_judge.py --config configs/followup.toml analyze    (free)

`retry` asks once more, with a higher reply limit, where a judge's reply was empty or cut off (see
Deviations). `analyze` refuses until that has been done.

`analyze` waits for the author's own labels (10_handcheck.py analyze), so the author cannot have seen
the judges' results while labelling. --no-author-check says that check was not done. It also waits for the
second rater's labels (10_handcheck.py analyze-second); --no-second-rater says there are none.
"""

import json
import sys
from dataclasses import asdict

from _common import setup

from vpd import followup as fu
from vpd import judge, stats
from vpd import textonly as tx
from vpd.config import DATA, ROOT, write_run_meta
from vpd.io import confirm_spend, read_jsonl, rel, stage_args, write_jsonl
from vpd.openrouter import make_client
from vpd.prompts import verify_all

args = stage_args(__doc__, lambda ap: (ap.add_argument("action", choices=["run", "retry", "analyze"]),
                                       ap.add_argument("--no-author-check", action="store_true"),
                                       ap.add_argument("--no-second-rater", action="store_true")))
cfg, run, paths = setup(args)
if "followup" not in cfg:
    sys.exit("run this with --config configs/followup.toml")
if (bad := verify_all()):
    sys.exit("prompts differ from prompts/MANIFEST.json:\n  " + "\n  ".join(bad))
if not args.mock and (p := tx.prereg_problem(fu.PREREG, fu.TAG)):
    sys.exit(f"refused: {p}")
s, name = "_mock" if args.mock else "", cfg["followup"]["image_run"]
items = {i["item_id"]: i for i in read_jsonl(DATA / "items" / f"{name}{s}.jsonl")}
main = read_jsonl(ROOT / "results" / f"{name}{s}" / "scored.jsonl")
provider_pairs = fu.provider_pairs(cfg)
a1, a2 = ({e: fu.by_item(main, c, e) for e in {x for pq in provider_pairs for x in pq}} for c in ("A1", "A2"))
pairs = judge.unique_pairs(items, a1, a2, provider_pairs)
reqs = judge.build(cfg, items, pairs, args.mock)
file, retry_file = paths["responses"] / "M.jsonl", paths["responses"] / "M_retry.jsonl"

if args.action == "run":
    client = make_client(cfg, args.mock)
    todo = [r for r in reqs if not client.is_cached(r)]
    confirm_spend(len(todo), sum(r.est_usd for r in todo), "M", args.mock, args.yes)
    results, stop = client.call_many(reqs)
    rows = sorted((asdict(r) for r in results), key=lambda r: (r["endpoint"], r["item_id"]))
    write_jsonl(file, rows)
    n_err = sum(1 for r in rows if r["error"])
    write_run_meta(paths["results"], "run_M", cfg, args.mock, {"requests": len(reqs), "new_calls": client.new_calls, "errors": n_err,
                                                             "spent_usd_this_stage": round(client.spent_usd, 4), "stopped_early": stop})
    print(f"M: {len(rows)} replies ({n_err} errors), ~${client.spent_usd:.3f} -> {rel(file)}")
    sys.exit(2 if stop else 0)

rows = read_jsonl(file)
if {(r["endpoint"], r["item_id"]) for r in rows} != {(r.endpoint, r.item_id) for r in reqs}:
    sys.exit("M is incomplete: run it again (finished replies are free)")
again = judge.retry_requests(cfg, reqs, rows)

if args.action == "retry":
    client = make_client(cfg, args.mock)
    client.max_usd, client.max_retries = float(cfg["judge"]["retry_max_usd"]), 1      # one attempt per pair
    todo = [r for r in again if not client.is_cached(r)]
    confirm_spend(len(todo), sum(r.est_usd for r in todo), "M retry", args.mock, args.yes)
    results, stop = client.call_many(again)
    got = sorted((asdict(r) for r in results), key=lambda r: (r["endpoint"], r["item_id"]))
    write_jsonl(retry_file, got)
    n_err = sum(1 for r in got if r["error"])
    write_run_meta(paths["results"], "run_M_retry", cfg, args.mock, {"requests": len(again), "new_calls": client.new_calls, "errors": n_err,
                                                                   "spent_usd_this_stage": round(client.spent_usd, 4), "stopped_early": stop})
    print(f"M retry: {len(got)} replies ({n_err} errors), ~${client.spent_usd:.3f} -> {rel(retry_file)}")
    sys.exit(2 if stop else 0)

retry = read_jsonl(retry_file) if retry_file.exists() else []
if {(r["endpoint"], r["item_id"]) for r in retry} != {(r.endpoint, r.item_id) for r in again}:
    sys.exit(f"{len(again)} judge replies were empty or cut off: run the retry action first")
rows = judge.merge_retry(rows, retry)
if not (args.no_author_check or (paths["results"] / "N.json").exists()):
    sys.exit("label the 50 author-check rows first (10_handcheck.py), or pass --no-author-check")
if not (args.no_author_check or args.no_second_rater or (paths["results"] / "N_second.json").exists()):
    sys.exit("analyse the second rater's labels first (10_handcheck.py analyze-second), or pass --no-second-rater")
labels = judge.combine(pairs, rows, [j["endpoint"] for j in judge.endpoints(cfg, args.mock)])
boot = int(cfg["analysis"]["n_boot"]), int(cfg["run"]["seed"])
out = {"run": run, "mock": args.mock, "exploratory": True, "text_pairs": len(pairs), "asked_again_with_higher_limit": len(again), "judges": judge.agreement(list(labels.values())), "pairs": {}}
md = ["# Follow-up test M: do the disagreements differ in meaning?", "", "Exploratory. Generated by `pilot_experiments/11_judge.py`; all numbers are in `M.json`.",
      "No independent person verified the judges' labels; the hand checks cover 50 rows only.", "", "| pair | excess by the main rule | excess by meaning | scored disagreements both judges call different |", "|---|---|---|---|"]
for p, q in provider_pairs:
    d = judge.per_item(items, labels, a1[p], a2[p], a1[q], a2[q])
    r = {k: stats.excess_test([v[k] for v in d.values()], *boot) for k in ("rule", "meaning")}
    r["by_benchmark"] = {b: {k: sum(v[k] for v in x) / len(x) for k in ("rule", "meaning")} for b in judge.BENCHES
                         if (x := [v for i, v in d.items() if items[i]["benchmark"] == b])}
    hit = [v["judged_different"] for v in d.values() if v["scored_different"]]
    r["scored_different"], r["judged_different_of_those"] = len(hit), sum(hit)
    r["judged_different_but_scored_same"] = sum(v["judged_different"] and not v["scored_different"] for v in d.values())
    out["pairs"][f"{p} vs {q.split('@')[1]}"] = r
    f = lambda x: f"{100 * x['excess']:+.1f} [{100 * x['ci_lo']:+.1f}, {100 * x['ci_hi']:+.1f}]"  # noqa: E731
    md.append(f"| {p} vs {q.split('@')[1]} | {f(r['rule'])} | {f(r['meaning'])} | {sum(hit)} of {len(hit)} |")
# Sensitivity checks added before any label was looked at (Deviations 2026-12-27, second entry)
terra = [j["endpoint"].startswith("terra@") for j in judge.endpoints(cfg, args.mock)].index(True)
checks = {"items_with_all_labels": ("Only items where both judges gave a readable label for every comparison", {"complete_only": True}),
          "terra_alone": ("GPT-6.1 Terra alone, which labelled every pair", {"judges": (terra,)})}
out["sensitivity"] = {}
for c, (title, kw) in checks.items():
    out["sensitivity"][c] = {}
    md += ["", f"Sensitivity check: {title}.", "", "| pair | items | excess by the main rule | excess by meaning | scored disagreements called different |", "|---|---|---|---|---|"]
    for p, q in provider_pairs:
        d = judge.per_item(items, labels, a1[p], a2[p], a1[q], a2[q], **kw)
        r = {k: stats.excess_test([v[k] for v in d.values()], *boot) for k in ("rule", "meaning")}
        hit = [v["judged_different"] for v in d.values() if v["scored_different"]]
        r["scored_different"], r["judged_different_of_those"] = len(hit), sum(hit)
        out["sensitivity"][c][f"{p} vs {q.split('@')[1]}"] = r
        md.append(f"| {p} vs {q.split('@')[1]} | {len(d)} | {f(r['rule'])} | {f(r['meaning'])} | {sum(hit)} of {len(hit)} |")
for file_n, who, name_n in (("N.json", "author", "The author's"), ("N_second.json", "second", "The second rater's")):
    if not (paths["results"] / file_n).exists():
        continue
    n = json.loads((paths["results"] / file_n).read_text())["rows"]
    n = [r for r in n if r[who] != "cannot tell"]
    key = lambda r: judge.text_key(r["item_id"], a1[r["left"]][r["item_id"]], a1[r["right"]][r["item_id"]])  # noqa: E731
    same = sum((labels[key(r)] == ("different", "different")) == (r[who] == "different") for r in n)
    out[f"{who}_agrees_with_judges"] = {"n": len(n), "agree": same}
    md += ["", f"{name_n} blind labels match the judges' on {same} of {len(n)} rows."]
g = out["judges"]
md += ["", f"The judges agree on {g['agree']:.0%} of {g['n']} text pairs (kappa {g['kappa'] if g['kappa'] is None else round(g['kappa'], 2)}); {g['unread']} pairs lack a readable label and count as not different."]
(paths["results"] / "M.json").write_text(json.dumps(out, indent=1) + "\n")
(paths["results"] / "M.md").write_text("\n".join(md) + "\n")
print(f"wrote {rel(paths['results'] / 'M.json')} and M.md")
