#!/usr/bin/env python3
"""Stage 2: render the canary images (6-digit codes at known canvas and font sizes).

Writes PNGs to data/canaries/<run>/ and the list with SHA-256 values to
data/items/<run>_canaries.jsonl (commit the list). If a list already exists, the
images are re-rendered and compared; a mismatch (different Pillow or font) stops
the run unless --accept-new is given.
"""

import sys

from _common import setup

from vpd.canaries import make_canaries
from vpd.io import read_jsonl, rel, stage_args, write_jsonl

args = stage_args(__doc__, extra=lambda ap: ap.add_argument("--accept-new", action="store_true"))
cfg, run, paths = setup(args)
cells = cfg.get("canaries", [])
rows = make_canaries(paths["canary_dir"], cells, seed=int(cfg["run"]["seed"]))
out = paths["canaries"]
if out.exists() and not args.mock and not args.accept_new:
    old = {r["item_id"]: r["image_sha256"] for r in read_jsonl(out)}
    bad = [r["item_id"] for r in rows if old.get(r["item_id"]) != r["image_sha256"]]
    if bad:
        sys.exit(f"{len(bad)} canaries differ from {rel(out)} (first: {bad[:3]}). Pillow or font differs; "
                 "rerun with --accept-new and record a deviation, or use the original machine.")
write_jsonl(out, rows)
n_easy = sum(r["easy"] for r in rows)
print(f"wrote {len(rows)} canaries ({n_easy} easy) to {rel(out)}; font: {rows[0]['font'] if rows else '-'}")
