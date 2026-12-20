#!/usr/bin/env python3
"""Stage 1: sample benchmark items and freeze the list (data/items/<run>.jsonl).

First run: downloads each benchmark from Hugging Face, samples rows with the config
seed, resizes images and writes the list (commit it). Later runs, or a new machine:
re-creates the images from the frozen source rows and checks every SHA-256, so all
providers and all reruns see byte-identical inputs. --mock uses built-in fixtures.
"""

import sys

from _common import setup

from vpd.benchmarks import build_items, fixture_items, rebuild_images
from vpd.config import ROOT, to_abs
from vpd.io import read_jsonl, rel, stage_args, write_jsonl

args = stage_args(__doc__)
cfg, run, paths = setup(args)
sizes = {k: int(v) for k, v in cfg["benchmarks"].items()}
seed = int(cfg["run"]["seed"])
max_side = int(cfg["images"]["max_side"])
out = paths["items"]

if args.mock:
    items = fixture_items(sizes, seed, max_side, run)
    write_jsonl(out, items)
    print(f"wrote {len(items)} fixture items to {rel(out)}")
    sys.exit(0)

if out.exists():
    frozen = read_jsonl(out)
    missing = [it for it in frozen if not to_abs(it["image_path"]).exists()]
    if missing:
        print(f"{len(missing)} images missing locally; re-creating from the frozen source rows ...")
        bad = rebuild_images(frozen, max_side, run)
        if bad:
            raise SystemExit(f"{len(bad)} re-created images differ from the frozen SHA-256 "
                             f"(first: {bad[:5]}). Pillow or dataset versions differ: record this as a "
                             "deviation before any paid run.")
        write_jsonl(out, frozen)
    print(f"{rel(out)}: {len(frozen)} frozen items, images verified")
    sys.exit(0)

exclude = {}
src = cfg["run"].get("exclude_items_from")
if src:
    for it in read_jsonl(ROOT / src):
        exclude.setdefault(it["benchmark"], set()).add(int(it["source_row"]))
    print(f"excluding {sum(len(v) for v in exclude.values())} rows already used in {src}")
items = build_items(sizes, seed, max_side, run, exclude)
write_jsonl(out, items)
print(f"wrote {len(items)} items to {rel(out)} (commit this file; images stay local)")
