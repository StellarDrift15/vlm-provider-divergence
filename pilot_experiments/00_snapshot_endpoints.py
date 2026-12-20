#!/usr/bin/env python3
"""Stage 0: snapshot which providers serve each model on OpenRouter today.

Free (no completion calls). Saves data/endpoints/<UTC date>.json and checks the
config's [providers] against it. Run it on every day you make paid calls.
"""

import json

from _common import setup

from vpd.endpoints import fixture_fetcher, fetch, snapshot
from vpd.io import stage_args

args = stage_args(__doc__)
cfg, run, paths = setup(args)
out_dir = paths["results"] if args.mock else None
path, rows = snapshot(list(cfg["models"].values()), out_dir=out_dir,
                      fetcher=fixture_fetcher if args.mock else fetch)
print(f"saved {path}")
print(f"{'model':45s} {'provider':16s} {'quant':10s} {'$/M in':>7s} {'$/M out':>8s} image")
for r in rows:
    print(f"{r['model']:45s} {str(r['provider']):16s} {str(r['quantization']):10s} "
          f"{str(r['usd_per_m_in']):>7s} {str(r['usd_per_m_out']):>8s} {r['model_accepts_images']}")

listed = {}
for r in rows:
    listed.setdefault(r["model"], set()).add(str(r["provider"]).lower())
problems = []
for mk, slug in cfg["models"].items():
    want = cfg["providers"].get(mk, [])
    have = listed.get(slug, set())
    for p in want:
        if p.lower() not in have:
            problems.append(f"{mk}: configured provider {p!r} is not listed for {slug} today")
    if len(have) < 2:
        problems.append(f"{mk}: {slug} has {len(have)} provider(s) listed, so no cross-provider pair")
    extra = sorted(have - {p.lower() for p in want})
    if extra:
        print(f"note: {mk} has other providers you could add: {extra}")
if problems:
    print("\nCHECK BEFORE A PAID RUN:\n  " + "\n  ".join(problems))
(paths["results"] / "endpoint_check.json").write_text(json.dumps({"snapshot": str(path), "problems": problems},
                                                                  indent=2) + "\n")
