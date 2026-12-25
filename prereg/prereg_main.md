# Pre-registration: main study

**Status: FROZEN** at tag `vlm-prereg-main` (2026-12-23). Any change after the tag goes
under Deviations with the date and reason.

## Question

When one open-weight vision-language model is served through OpenRouter by different
providers, do item-level answers differ between providers by more than each provider's
own run-to-run noise (a provider effect)? Is the difference systematic, meaning each
provider repeats its own answer? And does it leave benchmark accuracy unchanged?
Does the same hold for a second model family? And can the choice of provider change
which model looks better on a benchmark?

This study is about the measurement validity of evaluations of hosted VLMs. Any
difference found is reported as a **provider effect**. Every pair in a hypothesis has
the same listed quantization (fp8), so a difference is not attributed to quantization.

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

Three Qwen3-VL sizes and one Gemma 4 model. Each request is pinned to one provider
(`provider.order = [name]`, or the exact endpoint tag where a provider lists several;
`allow_fallbacks = false`), with temperature 0 and seed 2027:

| key | OpenRouter slug | providers (quantization as listed) | role |
|---|---|---|---|
| large | qwen/qwen3-vl-235b-a22b-instruct | DeepInfra (fp8), Parasail (fp8) | cross-provider pair (confirmatory) |
| mid | qwen/qwen3-vl-30b-a3b-instruct | DeepInfra (fp8), SiliconFlow (fp8) | cross-provider pair (confirmatory) |
| small | qwen/qwen3-vl-8b-instruct | Parasail (bf16) | noise floor and canaries only |
| gemma | google/gemma-4-31b-it | Featherless, Parasail, DeepInfra, PrimeIntellect, SiliconFlow (all fp8) | 10 cross-provider pairs (replication, secondary) |

**Gemma 4 details.**
- DeepInfra lists several Gemma 4 endpoints, one of them fp4, so every Gemma request
  names its endpoint exactly: `featherless/fp8`, `parasail/fp8`, `deepinfra/fp8`,
  `primeintellect/fp8` and `siliconflow/fp8` (`configs/main.toml` [provider_tags]).
- Gemma 4 lists reasoning parameters on every endpoint. Every Gemma request sends
  `reasoning: {enabled: false}`, so all providers are asked for a direct answer within the
  same reply limits. Checked on 2026-12-22 with `scripts/probe_reasoning.py`: 1 pilot item
  per benchmark on each of the 5 endpoints. All 25 replies were served by the requested
  provider, billed 0 reasoning tokens and ended normally (`results/probe_reasoning_gemma.json`).
- Prompts are the same as for Qwen. Gemma returns boxes as **[y1, x1, y2, x2]** on a
  0–1000 grid (`rel1000_yx`). Checked on 2026-12-22 with `scripts/check_box_format.py` on
  5 pilot RefCOCO items, gemma@Parasail: mean IoU 0.859 for `rel1000_yx`, against 0.152
  for `rel1000`, 0.080 for `abs_sent` and 0.000 for `rel1`.

- Providers are taken from the endpoint snapshot of the item-building day,
  `data/endpoints/2026-12-23.json`, committed before the tag. It lists every endpoint
  above, with the pinned tags and the quantizations shown. On that day SiliconFlow's
  Gemma endpoint had status −2 (degraded); the health rule decides whether its pairs
  count.
- A new snapshot is taken on every day with paid calls. Any change in providers or
  quantization is recorded under Deviations before spending.
- In the 2026-12-22 snapshot, mid@SiliconFlow does not list `seed` as a supported
  parameter, and only Parasail lists `logprobs`. The summary reports each endpoint's
  supported parameters.
- The small model is in no hypothesis. It does appear in the conclusions analysis.
- In the 2026-12-22 endpoint list, SiliconFlow's Gemma endpoint does not list `seed`;
  Parasail and PrimeIntellect list `logprobs`.

**Endpoint health.** An endpoint with more than 20% errors or provider mismatches over
its A1, A2 and A3 calls is unusable. Its pair drops from every hypothesis; it is still
reported, marked excluded. Missing replies are not imputed. A reply served by a
different provider than the one requested is dropped from all analyses. Exploratory
conditions (A7) and the later-day condition (A2b) do not count toward the rule.

## Data

- **Items:** OCRBench (test) 900, TextVQA (validation) 500, ChartQA (test) 500,
  RefCOCO (val) 500 and MMStar (val) 500. That is 2,900 items, 2,400 of them
  fine-grained (all but MMStar). Sampled with seed 2027 (`data/items/main.jsonl`).
- **Pilot items excluded:** sampling skips every source row in `data/items/pilot.jsonl`.
  Checked before the tag: no item ID or source row overlaps. 40 main items share an
  image with a pilot item. 38 of them ask a different question, as is normal for these
  benchmarks. Two MMStar items (`mmstar_000145`, `mmstar_000617`) are duplicate rows
  within MMStar of pilot items `mmstar_000668` and `mmstar_000883`: same image, question
  and answer. They are kept as sampled. MMStar is in no confirmatory hypothesis, and
  the main study uses a different seed, so no pilot reply is reused.
- **Canaries:** 200 images with 6-digit codes, 20 per cell over canvas sizes 512, 1,024
  and 2,048 px and several font sizes (`data/items/main_canaries.jsonl`).
- **Images:** resized to a longest side of 1,024 px and sent as PNG, except canaries
  (native size) and A5 (JPEG). The SHA-256 of every image sent is logged.
- **Frozen before the tag:** item lists, canary lists and the endpoint snapshot are
  committed before the tag.

## Conditions

| condition | what | endpoints | items | when |
|---|---|---|---|---|
| **A1** | every item, repeat 0 | all 10 | 2,900 | day 1 |
| **A2** | every item again, repeat 1 (short-range noise floor) | all 10 | 2,900 | day 1, after A1 |
| **A2b** | every item again, repeat 2 (day-apart noise floor); run tag `a2b-YYYYMMDD` | all 10 | 2,900 | ≥ 24 h after the last A2 reply (enforced by the code) |
| **A3** | canaries, native size | all 10 | 200 | day 1 |
| **A4** | blank-image control: uniform grey image of the same size | all 10 | 100 each of OCRBench, TextVQA, ChartQA | day 1 |
| **A5** | the same resized image as JPEG (quality 95) instead of PNG | all 10 | 50 each of OCRBench, ChartQA | day 1 |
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
  the pilot); Gemma's boxes are read as `rel1000_yx` (above).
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
  health rule drops one. Gemma's pairs are not part of this family (see Secondary).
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

- **Replication in a second family (Gemma 4 31B):** H1, H2 and H3 exactly as above, for
  each of the 10 pairs among Gemma's 5 providers, with Holm correction across the usable
  Gemma pairs within each hypothesis. This is a separate family from the confirmatory
  Qwen pairs, so it cannot change their result. Reported pair by pair, plus the number of
  pairs that pass each hypothesis.
- **Conclusions (does the provider change the verdict?):** on the A1 items answered by
  every endpoint, for each benchmark and the fine-grained pool (descriptive):
  - for each model with ≥ 2 providers, the share of items whose correctness depends on
    the provider;
  - for each pair of models, the accuracy gap for every combination of one provider
    each, its exact McNemar p (uncorrected), and whether the sign of the gap or the
    p < 0.05 verdict changes across combinations;
  - the ranking of all four models by accuracy under every assignment of one provider
    per model (2 × 2 × 1 × 5 = 20 assignments): the number of distinct rankings and the
    share taken by the most common one.
  - Pilot estimate (`results/pilot_reanalysis/`, Qwen only): which of large and mid
    ranks higher on the fine-grained pool depends on the provider pair (gap −0.3 to
    +1.5 points), as it does on TextVQA and ChartQA.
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
12. **No drift rerun:** the earlier plan had a rerun about 3 weeks later (A6). It was
    dropped because it tested no hypothesis, could only detect large changes at 50 items
    per benchmark, and would have pushed data collection close to the deadline.
    Week-scale provider drift is out of scope and reported as a limitation.
13. **Second model family:** Gemma 4 31B on 5 fp8 providers, as a secondary replication,
    to test whether the provider effect is specific to Qwen3-VL. Chosen from the
    2026-12-22 OpenRouter list as a different family with the most same-quantization
    providers among vision models.
14. **Conclusions analysis:** added to show whether provider choice changes benchmark
    verdicts, not only individual answers.

## Budget

- About 95,400 calls in total.
  - Qwen endpoints, 48,900: A1 14,500, A2 14,500, A3 1,000, A4 1,500, A5 500, A7 2,400,
    A2b 14,500.
  - Gemma endpoints, 46,500: A1 14,500, A2 14,500, A3 1,000, A4 1,500, A5 500,
    A2b 14,500.
- About $7 for Qwen at the pilot's cost per call ($0.000133), and about $5 for Gemma
  ($0.000096 per call in the reasoning probe; Gemma's images bill about 300 prompt
  tokens against Qwen's 1,050). The higher reply limits may raise this a little.
- Hard stops of 60,000 new calls and $20 apply to each stage run (`03_run.py`). The
  author approves each paid stage, and actual spend is logged per reply.

## Deviations

- **2026-12-24: late retry of gemma@Featherless in A3, A4 and A5.** The plan runs these
  conditions on day 1. On 2026-12-23 all 600 gemma@Featherless calls in them failed with
  HTTP 429 (rate limited), so that endpoint had no canary, blank-image or JPEG data. The
  same requests were sent again between 2026-12-24 21:06 and 2026-12-25 01:52 UTC, after
  the A2b results had been seen. 586 succeeded; 14 canary calls were rate limited again
  and stay missing.
  - Every reply that had succeeded on day 1 is unchanged.
  - Prompts, images and settings are unchanged. Only the date differs, so comparisons
    between Featherless and other providers in A3, and between its A5 and A1 replies,
    span one to two days instead of hours.
  - H1, H2, H3 and the A2b robustness check do not use A3, A4 or A5.
- **2026-12-25: no endpoint snapshot on 2026-12-24.** The plan takes a snapshot on every
  day with paid calls. None was taken on 2026-12-24 (UTC), when A2b and the A3 part of the
  retry above ran. This was an oversight, found on 2026-12-25. A snapshot was taken that
  day at about 01:56 UTC, minutes after the retry ended
  (`data/endpoints/2026-12-25.json`), and also covers the A4 and A5 retries.
  - All ten pinned endpoints have the same listed quantization, status and supported
    parameters as in the 2026-12-23 snapshot. The only listed change among them is a lower
    price for gemma@PrimeIntellect.
  - A change that appeared and was reversed between the two snapshots would not be seen.
- **2026-12-25: two prompt files added to the manifest.** `prompts/tasks/chart_text.txt` and
  `prompts/tasks/vqa_text.txt` belong to the text-only control
  (`prereg/prereg_textonly.md`). The six prompts of this study are byte-identical, and all of
  its replies were collected before the change. Only the manifest digest differs.
- **2026-12-25: eight prompt files added to the manifest.** The files `prompts/tasks/*_r1.txt` and
  `*_r2.txt` are the reworded prompts of the follow-up tests (`prereg/prereg_followup.md`). The
  prompts of this study are byte-identical, and all of its replies were collected before the
  change. Only the manifest digest differs.
- **2026-12-25: one more prompt file, and one reworded prompt changed.** `prompts/tasks/judge.txt`
  belongs to follow-up test M, and `prompts/tasks/vqa_r1.txt` was changed before any use, so that it keeps
  the meaning of the original. The prompts of this study are byte-identical, and all of its replies were
  collected before the change. Only the manifest digest differs.
