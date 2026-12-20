# Pre-registration: pilot

**Status: DRAFT.** Not frozen until the commit is tagged `vlm-prereg-pilot` and pushed.
Fill every `TODO`, run `make endpoints`, `make freeze` and the box-format check, then tag.
Any change after the tag goes under Deviations with the date and reason.

## Question

For one open-weight vision-language model served through OpenRouter, do item-level
answers differ between providers by more than each provider's own run-to-run noise?
Is the difference larger on fine-grained visual tasks (text reading, chart numbers,
box grounding) than on multiple-choice questions?

## Models and endpoints

Three Qwen3-VL sizes, each pinned to one provider per request
(`provider.order = [name]`, `allow_fallbacks = false`), temperature 0, seed 1729:

| key | OpenRouter slug | providers |
|---|---|---|
| large | qwen/qwen3-vl-235b-a22b-instruct | Parasail, DeepInfra |
| mid | qwen/qwen3-vl-30b-a3b-instruct | DeepInfra, SiliconFlow |
| small | qwen/qwen3-vl-8b-instruct | Parasail |

TODO: replace the provider list with today's `make endpoints` output and attach the
snapshot file name: `data/endpoints/YYYY-MM-DD.json`. A model with one provider
contributes a noise floor and canary results, not a cross-provider pair.

## Data

100 items each from OCRBench (test), TextVQA (validation), ChartQA (test),
RefCOCO (val) and MMStar (val), sampled with seed 1729 (`data/items/pilot.jsonl`),
plus 100 canary images (6-digit codes at known canvas and font sizes,
`data/items/pilot_canaries.jsonl`). Images are resized to a longest side of 1,024 px
and sent as PNG; the SHA-256 of every image sent is logged. Pilot items are excluded
from the main study.

## Conditions

- **A1** every item on every endpoint (repeat 0).
- **A2** every item again on every endpoint (repeat 1): the noise floor.
- **A3** every canary on every endpoint, at native size.

## Outcomes and scoring

All scoring is automatic, against the benchmarks' own answers (see `src/vpd/scoring.py`):
OCRBench substring rule, VQA accuracy (binary = 1.0), ChartQA relaxed accuracy (5%),
RefCOCO IoU >= 0.5, MMStar option letter, canary digits.
Box convention: `rel1000` (TODO: confirm with `scripts/check_box_format.py` before the tag).

Agreement between two replies: normalised text, numeric value, IoU >= 0.5 for boxes,
option letter, digits. For a provider pair (p, q) of one model, on each item:
`excess_i = cross_i - rep_i`, where `cross_i` is 1 if p and q disagree on repeat 0,
and `rep_i` is the mean of p's and q's repeat-0 vs repeat-1 disagreement.

## Hypotheses (pilot estimates; confirmed only in the main study)

- **H1** mean excess > 0, pooled over OCRBench, TextVQA, ChartQA and RefCOCO
  (one-sided paired bootstrap over items, 10,000 resamples, alpha 0.05, per pair).
- **H2** mean excess on the four fine-grained benchmarks > mean excess on MMStar.
- **H3** RefCOCO shows the largest excess; per-benchmark paired correctness compared
  with exact McNemar tests, Holm-corrected within each pair.
- **H4** (descriptive) at least one endpoint shows an image-pipeline anomaly: easy-canary
  failure, a different smallest-legible font size from its sibling provider, or different
  billed prompt tokens for identical inputs.

## Pilot gate

**GO** to the main study if, for any provider pair, excess disagreement is at least
**2 percentage points** on at least one fine-grained benchmark, **or** any endpoint reads
fewer than **90%** of the easy canaries (font >= 32 px on a canvas <= 1,024 px).
Otherwise **NO-GO**: switch to the cost-matched resolution study, reusing this harness.
An endpoint with more than 20% errors or provider mismatches cannot support a GO.
The thresholds above are also in `configs/pilot.toml` [gate]; `06_check_gate.py`
refuses to run if the two disagree.

## Budget

About 5,500 calls, estimated $2; hard stops at 7,000 new calls and $4.

## Deviations

None yet.
