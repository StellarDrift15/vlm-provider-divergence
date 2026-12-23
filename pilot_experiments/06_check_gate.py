#!/usr/bin/env python3
"""Stage 6: pilot go/no-go, written to results/<run>/GATE_REPORT.md and gate.json.

The thresholds come from the config's [gate] table; this script also checks that
the pre-registration states the same numbers, and stops if they disagree.
"""

import json
import re
import sys

from _common import ROOT, setup

from vpd.analysis import gate
from vpd.io import rel, stage_args

args = stage_args(__doc__)
cfg, run, paths = setup(args)
if cfg["run"]["name"] != "pilot":
    print(f"06_check_gate: skipped for run {cfg['run']['name']!r}: only the pilot has a go/no-go gate "
          "(see its pre-registration). Results are in summary.json.")
    sys.exit(0)
g = cfg["gate"]
excess_pp, easy = float(g["excess_pp"]), float(g["easy_canary_min"])

prereg_path = ROOT / "prereg" / f"prereg_{cfg['run']['name']}.md"
if not prereg_path.exists():
    sys.exit(f"{prereg_path.relative_to(ROOT)} not found: write and tag it before this run")
prereg = prereg_path.read_text()
want = [f"{excess_pp * 100:g} percentage points", f"{easy * 100:g}%"]
missing = [w for w in want if not re.search(re.escape(w), prereg)]
if missing:
    sys.exit(f"config [gate] and {prereg_path.name} disagree: the pre-registration lacks {missing}")

summary = json.loads((paths["results"] / "summary.json").read_text())
decision = gate(summary, excess_pp, easy)
unusable = decision["unusable_endpoints"]
(paths["results"] / "gate.json").write_text(json.dumps(decision, indent=2) + "\n")

lines = [f"# Pilot gate: {decision['decision']}", "",
         f"Run: `{run}`{' (MOCK: fake responses, meaningless numbers)' if args.mock else ''}", "",
         f"Rule (prereg): GO if excess disagreement >= {excess_pp * 100:g} percentage points on any "
         f"fine-grained benchmark for any provider pair, or any endpoint reads < {easy * 100:g}% of easy canaries. "
         f"Endpoints with >20% errors or provider mismatches, and pairs containing them, are ignored.",
         "", "## Reasons", ""]
lines += [f"- {r}" for r in decision["reasons"]] or ["- none met"]
lines += ["", "## Excess disagreement by pair (fine-grained pooled)", "",
          "| pair | excess | 95% CI | one-sided p | n | TOST equivalent (±2 pts) | in H1–H3 |", "|---|---|---|---|---|---|---|"]
for pair, v in summary["pairs"].items():
    h, t = v["H1_excess_fine"], v["H1_tost_fine"]
    lines.append(f"| {pair} | {h['excess']:+.3f} | [{h['ci_lo']:+.3f}, {h['ci_hi']:+.3f}] | "
                 f"{h['p_one_sided']:.4f} | {h['n']} | {t['equivalent']} | "
                 f"{'no (unusable endpoint)' if v.get('excluded_unusable_endpoint') else 'yes'} |")
lines += ["", "## Endpoint health", "", "| endpoint | n | errors | provider mismatch | usable |", "|---|---|---|---|---|"]
for ep, h in summary["health"].items():
    lines.append(f"| {ep} | {h['n']} | {h['errors']} | {h['provider_mismatch']} | {h['usable']} |")
lines += ["", "## Easy canaries", "", "| endpoint | easy accuracy | n |", "|---|---|---|"]
for ep, c in summary["canaries"].items():
    lines.append(f"| {ep} | {c['easy_acc']:.2f} | {c['n_easy']} |")
if unusable:
    lines += ["", f"**Unusable endpoints (>20% errors or mismatches):** {', '.join(unusable)}. "
              "Their pairs drop from H1–H3 and the gate ignores them; missing replies are not imputed."]
out = paths["results"] / "GATE_REPORT.md"
out.write_text("\n".join(lines) + "\n")
print(f"{decision['decision']} -> {rel(out)}")
