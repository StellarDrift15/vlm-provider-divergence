#!/usr/bin/env python3
"""Exploratory, not in the plan: how often raw replies differ within and between DeepInfra's two Gemma
endpoints, with Parasail for scale. No API calls. Writes results/followup/B_raw_text.json."""
import json
from itertools import combinations
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def load(path, endpoint):
    with open(R / path) as fh:
        return {r["item_id"]: r["text"] for r in map(json.loads, fh) if r["endpoint"] == endpoint and not r["error"]}


D = "gemma@DeepInfra"
sets = {"fp8 K0": load("followup/responses/K0.jsonl", D), "fp8 K0b": load("followup/responses/K0b.jsonl", D),
        "turbo B1": load("followup/responses/B1.jsonl", D + "/turbo"), "turbo B2": load("followup/responses/B2.jsonl", D + "/turbo"),
        "fp8 main A1": load("main/responses/A1.jsonl", D), "Parasail main A1": load("main/responses/A1.jsonl", "gemma@Parasail")}
ids = set.intersection(*map(set, sets.values()))
out = {"n": len(ids), "raw_text_differs_pct": {f"{a} vs {b}": round(100 * sum(sets[a][i] != sets[b][i] for i in ids) / len(ids), 1)
                                               for a, b in combinations(sets, 2)}}
(R / "followup" / "B_raw_text.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
