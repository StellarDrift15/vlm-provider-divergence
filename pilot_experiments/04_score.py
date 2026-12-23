#!/usr/bin/env python3
"""Stage 4: score every response against the benchmark's own answers (no API calls)."""

from _common import setup

from vpd.io import read_jsonl, rel, stage_args, write_jsonl
from vpd.scoring import score

args = stage_args(__doc__)
cfg, run, paths = setup(args)
items = {it["item_id"]: it for it in read_jsonl(paths["items"])}
if paths["canaries"].exists():
    items.update({c["item_id"]: c for c in read_jsonl(paths["canaries"])})
from vpd.config import box_format  # noqa: E402

rows = []
for f in sorted(paths["responses"].glob("*.jsonl")):
    for r in read_jsonl(f):
        it = items.get(r["item_id"])
        if it is None:
            continue
        s = score(it, r["text"], box_format(cfg, r["endpoint"])) if not r.get("error") else {"correct": 0, "score": 0.0, "parsed": None}
        rows.append({**{k: r.get(k) for k in ("endpoint", "item_id", "condition", "repeat", "run_tag",
                                               "provider_requested", "provider_served", "error",
                                               "prompt_tokens", "completion_tokens", "cost_usd",
                                               "finish_reason", "image_sha256", "image_format",
                                               "utc_time", "latency_s", "logprob_margin", "first_token_top")},
                     "benchmark": it["benchmark"], "task": it["task"], "text": r["text"], **s})
out = paths["results"] / "scored.jsonl"
write_jsonl(out, rows)
print(f"scored {len(rows)} responses -> {rel(out)}")
