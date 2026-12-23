#!/usr/bin/env python3
"""Check which box convention a model uses, on 5 RefCOCO pilot items (about $0.01).

Sends 5 box prompts to one endpoint and scores the replies under each convention
('rel1000', 'rel1', 'abs_sent'). Pick the convention with clearly higher IoU, put it
in [run].box_format (or [run.box_format_by_model] for one model), and do this BEFORE
tagging the pre-registration.

    python scripts/check_box_format.py --endpoint large@DeepInfra
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import conditions  # noqa: E402
from vpd.config import effective, endpoint_list, load_config, run_name, DATA  # noqa: E402
from vpd.io import read_jsonl  # noqa: E402
from vpd.openrouter import make_client  # noqa: E402
from vpd.scoring import iou, parse_box  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/pilot.toml")
ap.add_argument("--endpoint", required=True)
ap.add_argument("--mock", action="store_true")
ap.add_argument("--items", default="", help="item list to draw the 5 RefCOCO items from "
                "(default: the config run's own list), e.g. data/items/pilot.jsonl")
args = ap.parse_args()

cfg = effective(load_config(args.config), args.mock)
src = Path(args.items) if args.items else DATA / "items" / f"{run_name(cfg, args.mock)}.jsonl"
items = [it for it in read_jsonl(src if src.is_absolute() else ROOT / src) if it["task"] == "box"][:5]
eps = [e for e in endpoint_list(cfg) if e["endpoint"] == args.endpoint]
if not eps or not items:
    sys.exit("endpoint not in config, or no RefCOCO items built yet (run `make items` first)")
cfg1 = dict(cfg)
mk, prov = args.endpoint.split("@")
cfg1["models"] = {mk: cfg["models"][mk]}
cfg1["providers"] = {mk: [prov]}
reqs = conditions._requests_for(cfg1, items, "boxcheck")
client = make_client(cfg, args.mock)
results, _ = client.call_many(reqs, progress_every=0)
by = {r.item_id: r for r in results}
for fmt in ("rel1000", "rel1000_yx", "rel1", "abs_sent"):
    vals = [iou(parse_box(by[it["item_id"]].text, fmt, it["sent_size"]), it["bbox_norm"]) for it in items
            if it["item_id"] in by]
    print(f"{fmt:9s} mean IoU {sum(vals) / max(1, len(vals)):.3f}   ({', '.join(f'{v:.2f}' for v in vals)})")
for it in items:
    if it["item_id"] in by:
        print(f"  {it['item_id']}: {by[it['item_id']].text[:80]!r}")
