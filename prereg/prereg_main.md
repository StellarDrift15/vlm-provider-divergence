# Pre-registration: main study

**Status: DRAFT** for the author's line-by-line review. Not frozen until the commit is
tagged `vlm-prereg-main` and pushed. Any change after the tag goes under Deviations with
the date and reason.

## Question

When one open-weight vision-language model is served through OpenRouter by different
providers, do item-level answers differ between providers by more than each provider's
own run-to-run noise (a provider effect)? Is the difference systematic, meaning each
provider repeats its own answer? And does it leave benchmark accuracy unchanged?

This study is about the measurement validity of evaluations of hosted VLMs. Any
difference found is reported as a **provider effect**. Both pairs have the same listed
quantization (fp8), so a difference is not attributed to quantization.

## Background: the pilot

The pilot (`prereg/prereg_pilot.md`, tag `vlm-prereg-pilot`; results in
`results/pilot/`, commit `d55750b`) passed its gate (GO). Pilot effect sizes are
**estimates, not confirmations**:

- Fine-grained excess disagreement was +0.040 for large (95% CI [+0.021, +0.061]) and
  +0.029 for mid (95% CI [+0.011, +0.049]) (`results/pilot/summary.json`).
- Re-analysed with this study's code (`results/pilot_reanalysis/`), every 2-vs-2 split
  among fine-grained items followed the provider: 15/15 for large and 11/11 for mid.
- Accuracy hardly moved. Paired correctness differed on 2.5% (large) and 1.8% (mid) of
  fine-grained items.

## Models and endpoints

Three Qwen3-VL sizes. Each request is pinned to one provider
(`provider.order = [name]`, `allow_fallbacks = false`), with temperature 0 and seed 2027:

| key | OpenRouter slug | providers (quantization as listed) | role |
|---|---|---|---|
| large | qwen/qwen3-vl-235b-a22b-instruct | DeepInfra (fp8), Parasail (fp8) | cross-provider pair |
| mid | qwen/qwen3-vl-30b-a3b-instruct | DeepInfra (fp8), SiliconFlow (fp8) | cross-provider pair |
| small | qwen/qwen3-vl-8b-instruct | Parasail (bf16) | noise floor and canaries only |

- Providers are taken from the endpoint snapshot committed before the tag
  (`data/endpoints/YYYY-MM-DD.json`, the file of the item-building day).
- A new snapshot is taken on every day with paid calls. Any change in providers or
  quantization is recorded under Deviations before spending.
- In the 2026-12-22 snapshot, mid@SiliconFlow does not list `seed` as a supported
  parameter, and only Parasail lists `logprobs`. The summary reports each endpoint's
  supported parameters.
- The small model is in no hypothesis.

**Endpoint health.** An endpoint with more than 20% errors or provider mismatches over
its A1, A2 and A3 calls is unusable. Its pair drops from every hypothesis; it is still
reported, marked excluded. Missing replies are not imputed. A reply served by a
different provider than the one requested is dropped from all analyses. Exploratory
conditions (A7) and later-day conditions (A2b, A6) do not count toward the rule.

## Data

- **Items:** OCRBench (test) 900, TextVQA (validation) 500, ChartQA (test) 500,
  RefCOCO (val) 500 and MMStar (val) 500. That is 2,900 items, 2,400 of them
  fine-grained (all but MMStar). Sampled with seed 2027 (`data/items/main.jsonl`).
- **Pilot items excluded:** sampling skips every source row in `data/items/pilot.jsonl`.
  Before the tag we check that no item ID or source row overlaps.
- **Canaries:** 200 images with 6-digit codes, 20 per cell over canvas sizes 512, 1,024
  and 2,048 px and several font sizes (`data/items/main_canaries.jsonl`).
- **Images:** resized to a longest side of 1,024 px and sent as PNG, except canaries
  (native size) and A5 (JPEG). The SHA-256 of every image sent is logged.
- **Frozen before the tag:** item lists, canary lists and the endpoint snapshot are
  committed before the tag.

## Conditions

| condition | what | endpoints | items | when |
|---|---|---|---|---|
| **A1** | every item, repeat 0 | all 5 | 2,900 | day 1 |
| **A2** | every item again, repeat 1 (short-range noise floor) | all 5 | 2,900 | day 1, after A1 |
| **A2b** | every item again, repeat 2 (day-apart noise floor); run tag `a2b-YYYYMMDD` | all 5 | 2,900 | ≥ 24 h after the last A2 reply (enforced by the code) |
| **A3** | canaries, native size | all 5 | 200 | day 1 |
| **A4** | blank-image control: uniform grey image of the same size | all 5 | 100 each of OCRBench, TextVQA, ChartQA | day 1 |
| **A5** | the same resized image as JPEG (quality 95) instead of PNG | all 5 | 50 each of OCRBench, ChartQA | day 1 |
| **A6** | drift rerun under run tag `drift-YYYYMMDD` | all 5 | 50 per benchmark + 50 canaries | about 3 weeks after day 1, finished by about 25 January 2027 |
| **A7** | A1 requests with `logprobs` and `top_logprobs = 5` (exploratory) | large@Parasail | 2,400 fine-grained | day 1 |

- Within a condition, inputs are byte-identical across endpoints.
- A7 is a separate condition so that A1 requests stay identical across providers.
- If the provider refuses A7's parameters, the error is recorded and the item skipped,
  with no fallback to another provider.

## Outcomes and scoring

**Scoring.** All scoring is automatic, against the benchmarks' own answers
(`src/vpd/scoring.py`):
- OCRBench: substring rule.
- TextVQA: VQA accuracy, counted as correct at 1.0.
- ChartQA: relaxed accuracy (5%).
- RefCOCO: IoU ≥ 0.5, with boxes on Qwen3-VL's 0–1000 grid (`rel1000`, confirmed in
  the pilot).
- MMStar: option letter.
- Canaries: digits.

**Agreement between two replies.** Normalised text, numeric value, IoU ≥ 0.5 for boxes,
option letter, or digits. If either reply does not parse (empty parsed answer), the two
raw replies are compared instead: lowercased, whitespace collapsed, punctuation
stripped at both ends. Two unparsed replies agree only if those texts are equal.

**Excess disagreement.** For a provider pair (p, q) of one model, on each item with all
four replies:
`excess_i = cross_i − rep_i`
- `cross_i` = 1 if p's and q's A1 answers disagree.
- `rep_i` = the mean of p's and q's own A1-vs-A2 disagreement.

For the robustness check, `rep_i` uses A1 vs A2b instead.

## Confirmatory hypotheses

- **Pairs:** large DeepInfra vs Parasail, and mid DeepInfra vs SiliconFlow, unless the
  health rule drops one.
- **Error control:** one-sided alpha 0.05, with Holm correction across the usable pairs
  within each hypothesis.
- **Fine-grained** means OCRBench, TextVQA, ChartQA and RefCOCO pooled.

- **H1 (provider effect exists):** mean fine-grained excess > 0, using the A2 noise floor.
  - Test: one-sided paired bootstrap over items, 10,000 resamples.
  - Robustness check: the same test with the A2b day-apart noise floor, reported
    whatever it shows.
- **H2 (the effect is systematic):** take the fine-grained items where all four replies
  (p A1, p A2, q A1, q A2) exist and split exactly 2 vs 2. That means exactly one of the
  three pairings {pA1 pA2 | qA1 qA2}, {pA1 qA1 | pA2 qA2}, {pA1 qA2 | pA2 qA1} has both
  halves agreeing internally and every cross comparison disagreeing.
  - The share of these items split by provider (the first pairing) is greater than 1/3.
  - Test: exact one-sided binomial test against 1/3, with a Wilson 95% CI.
- **H3 (accuracy is unchanged):** the paired difference in A1 correctness between the two
  providers, pooled fine-grained, lies within ±1 percentage point.
  - Test: TOST at alpha 0.05, using the 90% paired bootstrap CI.
  - Holm is applied to the bootstrap TOST p-values.
  - A pair whose CI falls outside the margin is reported as **not shown equivalent**.

## Secondary analyses

- **Per-benchmark excess:** for each pair and benchmark, the mean excess with a 95%
  bootstrap CI and a one-sided p, Holm-corrected across the 5 benchmarks within each
  pair. Benchmarks are not tested against each other.
- **Per-benchmark accuracy equivalence:** TOST at ±2 points.
- **MMStar:** excess and H2 splits on MMStar alone, and H2 over all five benchmarks.
- **Exact McNemar tests** on per-benchmark correctness (descriptive).
- **Stable share:** of the cross-provider disagreements, the share where both providers
  repeat their own answer, with a bootstrap CI.
- **Self-disagreement:** each endpoint's own short-range (A2) and day-apart (A2b)
  disagreement rates.
- **Descriptives:**
  - A4: accuracy with a blank image vs the real image.
  - A5: JPEG-vs-PNG answer flip rate.
  - A6: drift-rerun flip rate and canary readings.
  - Providers listed on each run day.

## Exploratory analyses

- **A7 logprobs (large@Parasail):**
  - (a) How often the A7 answer equals the A1 answer.
  - (b) The first-token margin (logprob of top 1 minus top 2) on items with a stable
    cross-provider disagreement vs items where all four replies agree. Mann-Whitney
    test, two-sided, uncorrected.
- **Canaries:** per-cell accuracy, smallest legible font per endpoint, and agreement
  between the providers of each model. The pilot showed that large-font canaries fail
  for model-level reasons, so canaries play no part in any hypothesis.
- **Other:** billed prompt tokens per pair, latency, and anything not listed above.

The main study has no go/no-go gate.

## Changes from the pilot, with reasons

1. **Reply limits:** OCR 32 → 64 tokens and multiple choice 8 → 32 tokens. In the pilot,
   150 MMStar replies and some OCRBench formula replies were cut off before an answer.
   Prompts are unchanged.
2. **Agreement for unparsed replies:** these are now compared by raw text. In the pilot,
   two unparsed replies always counted as agreeing, which biases disagreement downwards.
3. **A2 covers every item:** the pilot design for the main study had 200 per benchmark,
   but excess needs a repeat for every item.
4. **New A2b:** the pilot's A2 ran 7.5–12.2 minutes after A1 (median 9.1–10.1 per
   endpoint; 5 A1 replies reused from the box-format check are excluded), which
   measures short-range noise only.
5. **New A7:** an exploratory logprob check of whether stable disagreements are
   low-margin answers.
6. **A5 is smaller:** 50 per benchmark (was 150), to save budget for A2b.
7. **H2 rewritten:** the pilot's H2 (fine-grained excess > MMStar excess) was not
   supported, since MMStar showed as much excess. The pilot did show that splits follow
   the provider, so H2 now tests that.
8. **H3 rewritten:** the pilot's H3 (RefCOCO shows the largest excess) was not
   supported, and McNemar found no accuracy differences. H3 now tests accuracy
   equivalence.
9. **Canaries are descriptive only:** the pilot's "easy" canaries failed for model-level
   reasons.
10. **No gate:** the gate belonged to the pilot.
11. **Health rule:** now counts only A1, A2 and A3 calls, which is the pilot's rule
    stated explicitly. An exploratory condition cannot drop a pair.

## Budget

- About 50,400 calls in total: A1 14,500, A2 14,500, A3 1,000, A4 1,500, A5 500,
  A7 2,400, A2b 14,500, A6 1,500.
- About $7 at the pilot's cost per call ($0.000133). The higher reply limits may raise
  this a little.
- Hard stops of 60,000 new calls and $20 apply to each stage run (`03_run.py`). The
  author approves each paid stage, and actual spend is logged per reply.

## Deviations

None yet.
