#!/usr/bin/env python3
"""Text-only control, step 1: build the text that replaces each image. Free (no model calls).

    python pilot_experiments/07_textonly_items.py --config configs/textonly.toml

ChartQA items get the chart's data table from the ChartQA authors' release; TextVQA items
get the OCR tokens that ship with the dataset. Texts go to data/text/<run>/ (not committed);
data/items/<run>.jsonl holds IDs and SHA-256 hashes only. If that list already exists, the
texts are rebuilt and checked against it, and the list is not rewritten.
"""

import statistics
import sys

from _common import setup

from vpd import textonly as tx
from vpd.config import DATA, ROOT
from vpd.io import read_jsonl, rel, stage_args, write_jsonl

args = stage_args(__doc__)
cfg, run, paths = setup(args)
if "textonly" not in cfg:
    sys.exit("run this with --config configs/textonly.toml")
image_run = tx._names(cfg, args.mock)[1]
main = [i for i in read_jsonl(DATA / "items" / f"{image_run}.jsonl") if i["benchmark"] in cfg["textonly"]["benchmarks"]]
charts = [i for i in main if i["benchmark"] == "chartqa"]
photos = [i for i in main if i["benchmark"] == "textvqa"]

source: dict[str, tuple[str, str]] = {}          # item_id -> (group, text)
if args.mock:
    source = {i["item_id"]: (i["item_id"], f"Label,Value\n{i['item_id']},{i['answers'][0]}") for i in main}
else:
    ann, tables = tx.chartqa_source()
    for it in charts:
        name = tx.match_chart(it, ann)
        source[it["item_id"]] = (name, tables[name])
    source.update(tx.textvqa_source(photos))

rows, texts, dropped = [], {}, []
for it in main:
    group, raw = source[it["item_id"]]
    text = tx.clean_text(raw)
    if not text:
        dropped.append(it["item_id"])
        continue
    texts[it["item_id"]] = text
    rows.append(tx.item_row(it, group, text))

out = paths["items"]
if out.exists() and not args.mock:
    if rows != read_jsonl(out):
        sys.exit(f"the rebuilt texts differ from the frozen list {rel(out)}; nothing was written")
    print(f"{rel(out)}: {len(rows)} frozen items, texts match")
for item_id, text in texts.items():
    p = tx.text_path(run, item_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode())
if args.mock or not out.exists():
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} items to {rel(out)} (IDs and hashes; texts in {(DATA / 'text' / run).relative_to(ROOT)})")
for b in cfg["textonly"]["benchmarks"]:
    rs = [r for r in rows if r["benchmark"] == b]
    n = [r["n_chars"] for r in rs]
    ans = {i["item_id"]: i["answers"] for i in main}
    hit = sum(any(a.lower() in texts[r["item_id"]].lower() for a in ans[r["item_id"]]) for r in rs)
    print(f"  {b}: {len(rs)} items, {len({r['group'] for r in rs})} sources, characters median "
          f"{statistics.median(n):g}, max {max(n)}; an answer appears literally in {hit}")
print(f"  dropped (no text): {len(dropped)} {dropped}")
