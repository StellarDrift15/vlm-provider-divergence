#!/usr/bin/env python3
"""Follow-up test I: check scored disagreements by hand (no API calls).

    python pilot_experiments/10_handcheck.py --config configs/followup.toml make
    python pilot_experiments/10_handcheck.py --config configs/followup.toml analyze labels_1.csv labels_2.csv [agreed.csv]

`make` writes rater_1.html, rater_2.html and key.json to data/handcheck/ (not committed: the pages
hold benchmark images). Raters must not open key.json. `analyze` writes results/<run>/I.json.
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
    pages = {r: hc.page(rows, items, r, seed, lambda p: hc.jpeg(to_abs(p))) for r in ("1", "2")}
    out.mkdir(parents=True, exist_ok=True)
    for r, text in pages.items():
        (out / f"rater_{r}.html").write_text(text)
    (out / "key.json").write_text(hc.dumps(rows))
    print(f"wrote {len(rows)} rows to {rel(out)}/rater_1.html and rater_2.html")
else:
    if len(args.labels) not in (2, 3):
        sys.exit("give the two raters' CSV files, and optionally the agreed labels")
    labels = [hc.read_labels(f) for f in args.labels]
    key = json.loads((out / "key.json").read_text())
    res = hc.analyse(key, *labels)
    hidden = ("left_text", "right_text")
    res["rows"] = [{**{k: v for k, v in r.items() if k not in hidden}, "rater_1": labels[0][r["code"]],
                    "rater_2": labels[1][r["code"]], **({"agreed": labels[2].get(r["code"])} if len(labels) == 3 else {})} for r in key]
    (paths["results"] / "I.json").write_text(hc.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
