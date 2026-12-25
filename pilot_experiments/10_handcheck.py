#!/usr/bin/env python3
"""Follow-up test N: the author checks 50 answer pairs with the providers hidden (no API calls).

    python pilot_experiments/10_handcheck.py --config configs/followup.toml make
    python pilot_experiments/10_handcheck.py --config configs/followup.toml analyze author_labels.csv

`make` writes check.html and key.json to data/handcheck/ (not committed: the page holds benchmark
images). Do not open key.json before labelling. `analyze` writes results/<run>/N.json.
"""

import json
import sys

from _common import setup

from vpd import followup as fu
from vpd import handcheck as hc
from vpd import textonly as tx
from vpd.config import DATA, ROOT, endpoint_list, to_abs
from vpd.io import read_jsonl, rel, stage_args

args = stage_args(__doc__, lambda ap: (ap.add_argument("action", choices=["make", "analyze"]),
                                       ap.add_argument("labels", nargs="*")))
cfg, run, paths = setup(args)
if "followup" not in cfg:
    sys.exit("run this with --config configs/followup.toml")
if args.mock:
    sys.exit("the hand check has no mock run; tests/test_followup.py covers it")
out = DATA / "handcheck"
if args.action == "make":
    if (p := tx.prereg_problem(fu.PREREG, fu.TAG)):
        sys.exit(f"refused: {p}")
    if (out / "key.json").exists():
        sys.exit(f"{rel(out / 'key.json')} already exists; the sample is drawn once")
    name = cfg["followup"]["image_run"]
    items = {i["item_id"]: i for i in read_jsonl(DATA / "items" / f"{name}.jsonl")}
    main = read_jsonl(ROOT / "results" / name / "scored.jsonl")
    eps = [e["endpoint"] for e in endpoint_list(cfg)]
    seed = int(cfg["run"]["seed"])
    rows = hc.sample(items, {e: fu.by_item(main, "A1", e) for e in eps}, fu.provider_pairs(cfg), seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.html").write_text(hc.page(rows, items, lambda p: hc.jpeg(to_abs(p))))
    (out / "key.json").write_text(hc.dumps(rows))
    print(f"wrote {len(rows)} rows to {rel(out)}/check.html")
else:
    if len(args.labels) != 1:
        sys.exit("give the CSV file with your labels")
    labels = hc.read_labels(args.labels[0])
    key = json.loads((out / "key.json").read_text())
    res = hc.analyse(key, labels)
    res["rows"] = [{**{k: v for k, v in r.items() if k not in ("left_text", "right_text")}, "author": labels[r["code"]]} for r in key]
    (paths["results"] / "N.json").write_text(hc.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
