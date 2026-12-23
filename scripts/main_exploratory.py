#!/usr/bin/env python3
"""Exploratory (NOT pre-registered) analyses of the main study, from saved replies only.
No API calls. Writes results/<run>/exploratory.json and results/<run>/EXPLORATORY.md.

    python scripts/main_exploratory.py --run main
"""

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import exploratory as ex  # noqa: E402
from vpd.analysis import A2_FLOOR, FINE, _index, a2b_floor, pair_excess  # noqa: E402
from vpd.io import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", default="main")
args = ap.parse_args()
res = ROOT / "results" / args.run
scored = read_jsonl(res / "scored.jsonl")
summary = json.loads((res / "summary.json").read_text())
items = {i["item_id"]: i for i in read_jsonl(ROOT / "data" / "items" / f"{args.run}.jsonl")}
canary_canvas = {c["item_id"]: c["canvas"] for c in read_jsonl(ROOT / "data" / "items" / f"{args.run}_canaries.jsonl")}
canaries = list(canary_canvas)
raw_rows = [r for f in sorted((res / "responses").glob("*.jsonl")) if f.name.split("_")[0].split(".")[0]
            in ("A1", "A2", "A2b", "A3") for r in read_jsonl(f)]
raw, idx = _index(raw_rows), _index(scored)
floors = {"A2": A2_FLOOR}
if a2b_floor(scored)[0]:
    floors["A2b"] = a2b_floor(scored)[0]
endpoints = summary["endpoints"]
pairs = [(f"{m}@{p}", f"{m}@{q}") for m in summary["pair_models"]
         for p, q in combinations(summary["models"][m], 2)]
pairs.sort(key=lambda e: (e[0].startswith("gemma"), e))
TARGETS, SIZES = (0.01, 0.02, 0.03), (500, 1000, 2400)

used_cache = {(r["condition"], r.get("run_tag", ""), r["repeat"], r["endpoint"], r["item_id"])
              for r in raw_rows if not r.get("error") and ex.cached_tokens(r)}
idx_nocache = {k: v for k, v in idx.items() if k not in used_cache}

out = {"note": "Exploratory, not pre-registered. Confirmatory numbers are in summary.json.",
       "endpoints": {}, "pairs": {}}
for e in endpoints:
    a12 = [r for r in scored if r["endpoint"] == e and r["condition"] in ("A1", "A2") and not r["error"]]
    a1 = [r for r in raw_rows if r["endpoint"] == e and r["condition"] == "A1" and not r.get("error")]
    toks = [ex.prompt_tokens(r) for r in a1]
    cut = Counter(r["benchmark"] == "mmstar" for r in a12 if r["condition"] == "A1" and r["finish_reason"] == "length")
    by_canvas: dict = {cv: set() for cv in sorted(set(canary_canvas.values()))}
    for i, cv in canary_canvas.items():
        if ("A3", "", 0, e, i) in raw:
            by_canvas[cv].add(ex.prompt_tokens(raw[("A3", "", 0, e, i)]))
    out["endpoints"][e] = {
        "prompt_tokens_A1": {"min": min(toks), "max": max(toks)},
        "canary_prompt_tokens_by_canvas": {str(cv): sorted(v) for cv, v in by_canvas.items()},
        "cached_token_share": {c: sum((c, "", rep, e, i) in used_cache for i in items) / len(items)
                               for c, rep in (("A1", 0), ("A2", 1))},
        "own_repeat_gap_min": {k: ex.gap_minutes(raw, items, ("A1", "", 0, e), (*f, e)) for k, f in floors.items()},
        "loops_A1A2": sum(ex.is_loop(r["text"]) for r in a12), "n_A1A2": len(a12),
        "cut_off_A1": {"mmstar": cut[True], "fine": cut[False]}}
for p, q in pairs:
    mk, pp, qq = p.split("@")[0], p.split("@")[1], q.split("@")[1]
    fl = ex.flip_stats(idx, items, p, q)
    fine = lambda ix, f=A2_FLOOR: [v for b in pair_excess(ix, items, mk, pp, qq, FINE, f).values() for v in b]  # noqa: E731
    text_able = [v for b in pair_excess(idx, items, mk, pp, qq, ("chartqa", "textvqa")).values() for v in b]
    chart = pair_excess(idx, items, mk, pp, qq, ("chartqa",))["chartqa"]
    out["pairs"][f"{mk}: {pp} vs {qq}"] = {
        "token_fingerprint_A1": ex.token_fingerprint(raw, items, p, q),
        "token_fingerprint_canaries": ex.token_fingerprint(raw, canaries, p, q, "A3"),
        "cross_gap_min_A1": ex.gap_minutes(raw, items, ("A1", "", 0, p), ("A1", "", 0, q)),
        "excess": ex.spread(fine(idx)), "excess_without_cached": ex.spread(fine(idx_nocache)),
        "strict_floor": {k: ex.strict_floor_excess(idx, items, p, q, f) for k, f in floors.items()},
        "levels": {k: ex.disagreement_levels(idx, items, p, q, f) for k, f in floors.items()},
        "correctness_flips": fl,
        "items_needed_no_shift": {str(t): ex.items_needed(fl["discordant"], t) for t in TARGETS},
        "items_needed_with_observed_shift": {str(t): ex.items_needed(fl["discordant"], t, fl["shift"]) for t in TARGETS},
        "provider_band_no_shift": {str(n): ex.provider_band(fl["discordant"], n) for n in SIZES},
        "image_excess_chartqa": ex.spread(chart), "image_excess_chartqa_textvqa": ex.spread(text_able)}
(res / "exploratory.json").write_text(json.dumps(out, indent=1) + "\n")

P, E = out["pairs"], out["endpoints"]
pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
num = lambda x: "never" if x is None else f"{x:,}"  # noqa: E731
md = []
w = md.append


def table(head, rows):
    w("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        w("| " + " | ".join(map(str, r)) + " |")
    w("")


w(f"""# Exploratory analyses: {args.run} study

**Not pre-registered.** Generated by `scripts/main_exploratory.py` from saved replies; every
number is in `exploratory.json`. "Fine-grained" pools OCRBench, TextVQA, ChartQA and RefCOCO.
Noise floors available: {", ".join(floors)}.

## 1. Image-token fingerprint

Billed prompt tokens for the same request on both providers.
""")
table(["pair", "benchmark items identical", "canaries identical"],
      [[k, *(f"{v[f]['n_identical']:,}/{v[f]['n']:,}" if v[f]["n"] else "no data"
             for f in ("token_fingerprint_A1", "token_fingerprint_canaries"))] for k, v in P.items()])
w("Prompt tokens billed for canaries, whose prompt is constant, by canvas size:\n")
table(["endpoint", *(f"{cv:,} px" for cv in sorted(set(canary_canvas.values())))],
      [[k, *(", ".join(f"{x:,}" for x in t) or "no data" for t in v["canary_prompt_tokens_by_canvas"].values())]
       for k, v in E.items()])
w("""Identical counts argue against different resizing for the Qwen models, whose token count
grows with image size. Gemma bills the same count at every canvas size, so equality says
nothing about its resizing. Equal counts cannot rule out different resampling or pixel
normalisation.

## 2. Timing and caching
""")
table(["pair", "minutes between providers, A1: median (95th pct)", "excess, pts", "excess without cached replies, pts (n)"],
      [[k, f"{v['cross_gap_min_A1']['median']:.0f} ({v['cross_gap_min_A1']['p95']:.0f})", pts(v["excess"]["mean"]),
        f"{pts(v['excess_without_cached']['mean'])} ({v['excess_without_cached']['n']:,})"] for k, v in P.items()])
table(["endpoint", *(f"own repeat gap {f}, median hours" for f in floors), "A1 replies with cached tokens, %", "A2, %"],
      [[k, *(f"{v['own_repeat_gap_min'][f]['median'] / 60:.1f}" for f in floors),
        pc(v["cached_token_share"]["A1"]), pc(v["cached_token_share"]["A2"])] for k, v in E.items()])
w("""Providers were compared at a shorter time gap than each provider's own repeats. If answers
drift with time, that inflates the noise floor and makes the excess conservative.

## 3. Stricter noise floor

Excess over the noisier provider's own disagreement instead of the mean of the two.
""")
table(["pair", *(f"{f} floor, pts [95% CI]" for f in floors)],
      [[k, *(f"{pts(s['excess'])} [{pts(s['ci_lo'])}, {pts(s['ci_hi'])}]" for s in v["strict_floor"].values())]
       for k, v in P.items()])
w("""## 4. Disagreement at three levels (A2 floor)

Cross-provider %, then each provider's own repeat %.
""")
table(["pair", "raw text", "scored answer", "right/wrong"],
      [[k, *(f"{pc(v['levels']['A2'][l]['cross'])} (own {pc(v['levels']['A2'][l]['own_p'])}, "
             f"{pc(v['levels']['A2'][l]['own_q'])})" for l in ("raw_text", "answer", "correctness"))] for k, v in P.items()])
w("""## 5. How many items does a comparison need?

Items needed so that switching one model's provider moves its measured accuracy by less than
the target in about 95% of item samples. `n = 1.96^2 * d / target^2`, where `d` is the share of
items whose right/wrong label differs between providers. This assumes no systematic accuracy
gap. If both compared models may switch provider, add their `d` values.
""")
table(["pair", "d, %", *(f"n for {100 * t:.0f} pt" for t in TARGETS), "observed shift, pts",
       *(f"band at n = {n:,}, pts" for n in SIZES)],
      [[k, pc(v["correctness_flips"]["discordant"]), *(num(v["items_needed_no_shift"][str(t)]) for t in TARGETS),
        pts(v["correctness_flips"]["shift"]), *(f"±{100 * v['provider_band_no_shift'][str(n)]:.1f}" for n in SIZES)]
       for k, v in P.items()])
w("""A systematic gap does not shrink with more items. `exploratory.json` also gives the counts
with the observed shift included. `d` includes ordinary run-to-run noise.

## 6. Broken and cut-off replies
""")
table(["endpoint", "repetition loops, A1 + A2", "cut off, A1 fine-grained", "cut off, A1 MMStar"],
      [[k, f"{v['loops_A1A2']} of {v['n_A1A2']:,}", v["cut_off_A1"]["fine"], v["cut_off_A1"]["mmstar"]] for k, v in E.items()])
(res / "EXPLORATORY.md").write_text("\n".join(md).rstrip() + "\n")
print(f"wrote results/{args.run}/exploratory.json and EXPLORATORY.md")
