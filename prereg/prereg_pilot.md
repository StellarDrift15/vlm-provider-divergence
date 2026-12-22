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

| key | OpenRouter slug | providers (quantization as listed) | role |
|---|---|---|---|
| large | qwen/qwen3-vl-235b-a22b-instruct | DeepInfra (fp8), Parasail (fp8) | cross-provider pair |
| mid | qwen/qwen3-vl-30b-a3b-instruct | DeepInfra (fp8), SiliconFlow (fp8) | cross-provider pair |
| small | qwen/qwen3-vl-8b-instruct | Parasail (bf16) | noise floor and canaries only |

Providers from the snapshot `data/endpoints/2026-12-20.json`. On that day SiliconFlow's
`mid` endpoint was listed as degraded (status -5); the endpoint-health rule below decides
whether its pair counts. Both pairs have the same listed quantization, so any difference is
reported as a provider effect, not a quantization effect. The small model is excluded from
H1–H3 and from the excess part of the gate, even if a second provider appears; its canary
results count toward H4 and the canary part of the gate. The run day's snapshot is
compared with this one before any paid call; a change in providers or quantization is
recorded under Deviations before spending.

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
Box convention: `rel1000` (checked 2026-12-22 on 5 RefCOCO pilot items, large@DeepInfra, `scripts/check_box_format.py`: mean IoU 0.761 vs 0.000 for `rel1` and 0.106 for `abs_sent`).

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

**Endpoint health.** An endpoint with more than 20% errors or provider mismatches over its
pilot calls (A1–A3 together) is unusable: it cannot support a GO, neither through excess
disagreement nor through canaries, and any pair that contains it drops from H1–H3 (it is
still reported, marked excluded). Missing replies are not imputed. A reply served by a
different provider than the one requested is dropped from all analyses.
The thresholds above are also in `configs/pilot.toml` [gate]; `06_check_gate.py`
refuses to run if the two disagree.

## Budget

About 5,500 calls, estimated $2; hard stops at 7,000 new calls and $4.

## Deviations

None yet.
