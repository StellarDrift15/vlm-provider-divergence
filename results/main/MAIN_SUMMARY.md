# Main study summary: VLM provider divergence (run 2026-12-23 to 2026-12-25)

For whoever analyses these outputs next (a person or an agent). Pre-registered statistics
are in `summary.json`; if this file disagrees with it, the JSON is right. Items marked
**exploratory** were not pre-registered; those computed directly from `scored.jsonl` say so.

**Status:** all pre-registered conditions are complete. A1-A5 and A7 ran on 2026-12-23, and
the day-apart repeat (A2b) on 2026-12-24. The failed gemma@Featherless calls in A3-A5 were
retried on 2026-12-24/25. That late retry and a missed endpoint snapshot are recorded under
Deviations in the prereg. The separate text-only control ran on 2026-12-25 and has its own
section near the end.

## What was run

- **Pre-registration:** `prereg/prereg_main.md`, frozen at git tag `vlm-prereg-main`.
- **Items:** 2,900 (OCRBench 900; TextVQA, ChartQA, RefCOCO, MMStar 500 each) and 200
  canaries. "Fine-grained" is the first four benchmarks pooled (2,400 items).
- **Models:** Qwen3-VL large (235B), mid (30B) and small (8B, one provider, no pair), and
  Gemma 4 31B on five providers. Temperature 0, seed 2027, one pinned provider per
  request, no fallbacks. No reply came from a provider other than the one requested.
- **Conditions:** A1 main run, A2 repeat about 3 h later (noise floor), A2b repeat about
  38 h after A1 (day-apart noise floor), A3 canaries, A4 blank image,
  A5 JPEG, A7 logprobs on large@Parasail.
- **Size and cost:** 95,400 responses; $9.69 summed over the stage logs, $9.58 summed over
  the responses (`spend_usd_reported`). The retry overwrote the A3-A5 stage logs, so the
  day 1 originals are kept as `day1_run_*_run_meta.json`; count both.
- **Metric:** `excess_i = cross_i - rep_i`, where `cross_i` is 1 if the two providers
  disagree in A1 and `rep_i` is the mean of their own A1-vs-A2 disagreements.

## Pre-registered results

Confirmatory family: the two Qwen pairs. Replication family (secondary): the ten Gemma pairs.

- **H1 (provider effect exists):** supported in 2/2 Qwen pairs; passes in 10/10 Gemma pairs.
- **H2 (splits follow the provider):** supported in 2/2 Qwen pairs; passes in 10/10 Gemma pairs.
- **H3 (accuracy within 1 point):** supported in 2/2 Qwen pairs; passes in 0/10 Gemma
  pairs after Holm correction. That means "not shown equivalent", not "shown different".

| pair | H1 excess, pts [95% CI] | H2 provider-aligned / 2-vs-2 splits | H3 accuracy diff, pts [90% CI] | H3 Holm p |
|---|---|---|---|---|
| large: DeepInfra vs Parasail | +4.2 [+3.4, +5.1] | 93/94 | +0.3 [-0.2, +0.8] | 0.016 |
| mid: DeepInfra vs SiliconFlow | +3.5 [+2.7, +4.3] | 71/73 | +0.0 [-0.6, +0.6] | 0.009 |
| gemma: DeepInfra vs Featherless | +7.3 [+6.2, +8.4] | 169/169 | +0.2 [-0.4, +0.8] | 0.102 |
| gemma: DeepInfra vs Parasail | +4.9 [+4.0, +5.8] | 114/116 | +0.5 [+0.0, +1.0] | 0.456 |
| gemma: DeepInfra vs PrimeIntellect | +4.9 [+4.1, +5.8] | 105/105 | +1.5 [+1.0, +2.1] | 1.000 |
| gemma: DeepInfra vs SiliconFlow | +7.7 [+6.6, +8.8] | 165/166 | +0.7 [-0.0, +1.4] | 1.000 |
| gemma: Featherless vs Parasail | +6.4 [+5.4, +7.4] | 144/144 | +0.4 [-0.2, +1.0] | 0.401 |
| gemma: Featherless vs PrimeIntellect | +7.5 [+6.4, +8.5] | 163/163 | +1.3 [+0.7, +2.0] | 1.000 |
| gemma: Featherless vs SiliconFlow | +8.0 [+6.9, +9.1] | 173/173 | +0.5 [-0.2, +1.2] | 0.752 |
| gemma: Parasail vs PrimeIntellect | +4.6 [+3.8, +5.6] | 101/104 | +1.0 [+0.4, +1.5] | 1.000 |
| gemma: Parasail vs SiliconFlow | +7.4 [+6.3, +8.4] | 160/161 | +0.1 [-0.5, +0.8] | 0.185 |
| gemma: PrimeIntellect vs SiliconFlow | +7.9 [+6.8, +9.1] | 173/175 | -0.8 [-1.6, -0.1] | 1.000 |

All Holm-corrected p-values for H1 are 0.001 or less, and for H2 below 1e-30. The accuracy
difference is first-named provider minus second. n = 2,400 per pair, except mid (2,383).

**H1 robustness check (pre-registered): day-apart noise floor.** The same test with each
provider's own repeats taken about 38 hours after A1 (A2b) instead of about 3 hours (A2).
The effect stays above zero in all 12 pairs (every uncorrected one-sided p = 0.0001, the
smallest value 10,000 resamples can give).

| pair | A2 floor, pts [95% CI] | A2b floor, pts [95% CI] | n, A2b |
|---|---|---|---|
| large: DeepInfra vs Parasail | +4.2 [+3.4, +5.1] | +4.4 [+3.6, +5.3] | 2,400 |
| mid: DeepInfra vs SiliconFlow | +3.5 [+2.7, +4.3] | +3.6 [+2.7, +4.4] | 2,383 |
| gemma: DeepInfra vs Featherless | +7.3 [+6.2, +8.4] | +7.5 [+6.4, +8.6] | 2,224 |
| gemma: DeepInfra vs Parasail | +4.9 [+4.0, +5.8] | +5.1 [+4.2, +6.0] | 2,400 |
| gemma: DeepInfra vs PrimeIntellect | +4.9 [+4.1, +5.8] | +4.9 [+4.0, +5.8] | 2,400 |
| gemma: DeepInfra vs SiliconFlow | +7.7 [+6.6, +8.8] | +7.9 [+6.8, +9.0] | 2,400 |
| gemma: Featherless vs Parasail | +6.4 [+5.4, +7.4] | +6.7 [+5.7, +7.8] | 2,224 |
| gemma: Featherless vs PrimeIntellect | +7.5 [+6.4, +8.5] | +7.5 [+6.4, +8.5] | 2,224 |
| gemma: Featherless vs SiliconFlow | +8.0 [+6.9, +9.1] | +8.3 [+7.1, +9.5] | 2,224 |
| gemma: Parasail vs PrimeIntellect | +4.6 [+3.8, +5.6] | +4.6 [+3.8, +5.5] | 2,400 |
| gemma: Parasail vs SiliconFlow | +7.4 [+6.3, +8.4] | +7.6 [+6.5, +8.7] | 2,400 |
| gemma: PrimeIntellect vs SiliconFlow | +7.9 [+6.8, +9.1] | +7.9 [+6.8, +9.0] | 2,400 |

Fine-grained disagreement of each endpoint with its own A1 replies (%):

| endpoint | A2, about 3 h | A2b, about 38 h | n, A2b |
|---|---|---|---|
| gemma@DeepInfra | 0.9 | 0.7 | 2,400 |
| gemma@Featherless | 0.9 | 1.1 | 2,224 |
| gemma@Parasail | 1.0 | 0.8 | 2,400 |
| gemma@PrimeIntellect | 1.8 | 2.1 | 2,400 |
| gemma@SiliconFlow | 3.2 | 3.1 | 2,400 |
| large@DeepInfra | 1.8 | 1.7 | 2,400 |
| large@Parasail | 1.8 | 1.5 | 2,400 |
| mid@DeepInfra | 2.1 | 2.1 | 2,400 |
| mid@SiliconFlow | 4.3 | 4.1 | 2,383 |
| small@Parasail | 0.3 | 0.8 | 2,153 |

Repeats a day and a half apart are about as noisy as repeats three hours apart, so change
over that period does not explain the provider effect. This says nothing about longer
periods. The small@Parasail and gemma@Featherless A2b rates leave out rate-limited items.

**Excess by benchmark (points):**

| pair | ocrbench | textvqa | chartqa | refcoco | mmstar |
|---|---|---|---|---|---|
| large: DeepInfra vs Parasail | +3.7 | +6.1 | +5.8 | +1.7 | +7.4 |
| mid: DeepInfra vs SiliconFlow | +2.9 | +4.7 | +6.5 | +0.3 | +7.4 |
| gemma: DeepInfra vs Featherless | +6.9 | +11.1 | +8.8 | +2.6 | +17.0 |
| gemma: DeepInfra vs Parasail | +4.7 | +6.1 | +6.6 | +2.2 | +12.2 |
| gemma: DeepInfra vs PrimeIntellect | +4.2 | +5.7 | +7.5 | +2.8 | +13.1 |
| gemma: DeepInfra vs SiliconFlow | +6.9 | +10.3 | +10.1 | +4.0 | +17.9 |
| gemma: Featherless vs Parasail | +4.9 | +10.2 | +8.8 | +2.8 | +11.2 |
| gemma: Featherless vs PrimeIntellect | +6.9 | +9.6 | +10.7 | +3.0 | +14.9 |
| gemma: Featherless vs SiliconFlow | +7.2 | +11.8 | +10.7 | +2.8 | +16.1 |
| gemma: Parasail vs PrimeIntellect | +3.8 | +6.4 | +6.5 | +2.6 | +10.1 |
| gemma: Parasail vs SiliconFlow | +6.7 | +11.0 | +8.9 | +3.4 | +17.1 |
| gemma: PrimeIntellect vs SiliconFlow | +7.3 | +10.0 | +11.0 | +3.8 | +16.0 |

**A1 accuracy (%) and each endpoint's own A1-vs-A2 disagreement (fine-grained, %):**

| endpoint | ocrbench | textvqa | chartqa | refcoco | mmstar | self-disagreement |
|---|---|---|---|---|---|---|
| gemma@DeepInfra | 81.0 | 65.6 | 81.8 | 84.6 | 51.0 | 0.9 |
| gemma@Featherless | 79.8 | 65.8 | 81.8 | 85.8 | 50.0 | 0.9 |
| gemma@Parasail | 80.3 | 65.4 | 80.6 | 84.6 | 51.0 | 1.0 |
| gemma@PrimeIntellect | 79.7 | 65.4 | 78.2 | 83.6 | 51.6 | 1.8 |
| gemma@SiliconFlow | 79.9 | 65.8 | 79.8 | 85.2 | 49.8 | 3.2 |
| large@DeepInfra | 89.6 | 82.8 | 89.8 | 94.8 | 68.2 | 1.8 |
| large@Parasail | 88.8 | 82.6 | 89.4 | 95.4 | 68.2 | 1.8 |
| mid@DeepInfra | 86.4 | 80.6 | 86.4 | 94.0 | 53.2 | 2.1 |
| mid@SiliconFlow | 86.3 | 80.6 | 86.2 | 94.8 | 57.0 | 4.3 |
| small@Parasail | 83.2 | 79.4 | 85.0 | 93.4 | 64.2 | 0.3 |

## Does the provider change the verdict? (pre-registered, descriptive)

- **Rankings do not change.** All 20 provider assignments give large > mid > small > gemma
  on the fine-grained pool and on each fine-grained benchmark, and large > small > mid >
  gemma on MMStar. The pilot's large/mid order flip did not replicate.
- **Significance can change.** An uncorrected exact McNemar test crosses 0.05 depending on
  the provider for gemma vs small (ChartQA, OCRBench) and gemma vs mid (MMStar).
- **Items whose correctness depends on the provider** (fine-grained): large
  2.4%, mid 3.3%, gemma 7.8%.
  Gemma has five providers and Qwen two, so these shares are not directly comparable.

## Reply quality (exploratory, from `scored.jsonl`)

**Repetition loops on gemma@PrimeIntellect.** Some replies start normally, then repeat
"ze ze ze ..." until the token limit. Replies in A1 + A2 (5,800 per endpoint) that repeat one
token at least 8 times in a row, and those containing the "ze" loop:

| endpoint | any loop | "ze" loop |
|---|---|---|
| gemma@DeepInfra | 0 | 0 |
| gemma@Featherless | 0 | 0 |
| gemma@Parasail | 0 | 0 |
| gemma@PrimeIntellect | 37 | 37 |
| gemma@SiliconFlow | 0 | 0 |
| large@DeepInfra | 0 | 0 |
| large@Parasail | 0 | 0 |
| mid@DeepInfra | 0 | 0 |
| mid@SiliconFlow | 0 | 0 |
| small@Parasail | 0 | 0 |

On gemma@PrimeIntellect, 27 items loop in A1 and 10 in A2; 5 loop in both. 12 replies loop in
A2b, again only on this endpoint.
Cut-off replies account for about half of its accuracy gap to gemma@DeepInfra: +1.5 points on
all items, +0.7 on the 2,362 items where neither reply was cut off. On ChartQA alone the
gap goes from +3.6 to +1.6 (487 items). The cause is not known. The provider effect does not
depend on this endpoint: H1 and H2 also pass in all six Gemma pairs without it.

**MMStar replies hit the 32-token limit.** A1 replies cut off, out of 500 MMStar and 2,400
fine-grained items:

| endpoint | MMStar | fine-grained |
|---|---|---|
| gemma@DeepInfra | 149 | 9 |
| gemma@Featherless | 153 | 7 |
| gemma@Parasail | 150 | 8 |
| gemma@PrimeIntellect | 146 | 36 |
| gemma@SiliconFlow | 141 | 6 |
| large@DeepInfra | 22 | 4 |
| large@Parasail | 30 | 4 |
| mid@DeepInfra | 105 | 5 |
| mid@SiliconFlow | 88 | 4 |
| small@Parasail | 5 | 5 |

MMStar accuracy is therefore partly a measure of answer style, and should not be compared
across models without this caveat. mid@SiliconFlow scores 3.8 points above mid@DeepInfra on
MMStar (exact McNemar, Holm p = 0.003 within the pair). On the 395 items where neither reply
was cut off the gap is 2.0 points, so part of it may come from cut-offs. The restricted
comparisons select on the outcome and are only indicative. H1-H3 do not use MMStar.

## Controls

- **Blank image (A4):** accuracy falls from 74-87% to 2-11%, so answers depend on the image.
- **JPEG vs PNG (A5):** re-encoding alone flips 4-16% of answers (about 100 items per
  endpoint, OCRBench and ChartQA only). Useful as a scale for the provider effect.
- **Canaries (A3):** providers of the same model agree on 97.0-99.5% of canaries for Gemma,
  85.5% for large and 88% for mid. Qwen fails on large fonts on every provider, as in the
  pilot. Descriptive only.
- **Logprobs (A7, exploratory):** on large@Parasail the median first-token margin is 3.0 on
  the 93 items where the providers stably disagree and 10.1 on the 2,230 where all agree.
- **Billed prompt tokens:** the median ratio is 1.0 for every pair.

## Data problems

1. **gemma@Featherless A3-A5 were collected late.** All 600 calls failed on day 1 (HTTP 429,
   rate limited). A retry on 2026-12-24/25 recovered 586; 14 canary calls are still missing.
   Its A3-A5 replies are therefore one to two days later than the other endpoints'.
2. **mid@SiliconFlow rejects 17 OCRBench images** in A1, A2 and A2b (HTTP 400: Qwen3-VL
   images there must be larger than 28 px per side). They are dropped, not imputed.
   The same error appears on 3 A4 calls and 1 A5 call.
3. **A2b has 473 failed calls out of 29,000.** 250 on small@Parasail and 206 on
   gemma@Featherless were rate limited; 17 are the images above. They were not retried and
   not imputed. The four Featherless pairs use 2,224 of 2,400 items for the A2b check.
4. **No endpoint is unusable** under the 20% health rule (A1-A3). The worst is
   mid@SiliconFlow at 0.6%.
5. **No endpoint snapshot was taken on 2026-12-24.** The snapshot of 2026-12-25 shows the
   same quantization, status and parameters for all ten pinned endpoints as day 1.
6. **Two MMStar items are duplicated** in the item list (disclosed in the prereg).
7. **A connection loss after A2** meant A3-A7 were started separately later the same day.
8. **Account ID removed.** The OpenRouter account ID inside error messages was replaced
   with `user_REDACTED`. Nothing else in the responses was changed.

## Text-only control (separate pre-registration)

The ChartQA and TextVQA questions were asked again with the image replaced by text (the
chart's data table, or OCR tokens). Plan: `prereg/prereg_textonly.md`, tag
`vlm-prereg-textonly`. All numbers: `results/textonly/summary.json`; full tables:
`results/textonly/SUMMARY.md`.

**Run:** 2026-12-25 UTC. T1 and T2 have 8,928 replies each, with no errors and no provider
mismatches. T2 started 2 h 42 min after T1 (planned: 2.5 to 4 h). $0.57 in total. No
deviations. The image arm reuses A1 and A2.

**Hypotheses (ChartQA, 500 items).** Excess in points, 95% CI:

| pair | text only | image | image minus text | T-H1 Holm p | T-H2 Holm p |
|---|---|---|---|---|---|
| large: DeepInfra vs Parasail | +2.0 [+0.5, +3.6] | +5.8 [+3.7, +8.0] | +3.8 [+1.3, +6.4] | 0.0048 | 0.0032 |
| mid: DeepInfra vs SiliconFlow | +2.9 [+1.3, +4.5] | +6.5 [+4.2, +8.8] | +3.6 [+0.9, +6.3] | 0.0002 | 0.0044 |

- **Both hypotheses are supported for both pairs.** The reading fixed in advance: part of the
  effect appears without images, and it is larger with them.
- **Gemma replication:** the text-only effect is supported in 10 of 10 pairs (+1.3 to +5.3).
  "Larger with images" is supported in 7 of 10. In the other three (DeepInfra vs Parasail,
  DeepInfra vs PrimeIntellect, Parasail vs PrimeIntellect) the difference is about +2 and
  inconclusive.
- **Secondary:** resampling charts instead of items gives nearly the same intervals. In the
  text arm, 2-vs-2 splits follow the provider in 11 of 11 cases (large) and 10 of 11 (mid).

**TextVQA (descriptive, 492 items) does not show the same pattern.** For large the effect is
bigger with text only (+11.0 vs +6.3; image minus text -4.7 [-8.4, -0.9]). Mid leans the same
way (-3.0 [-6.6, +0.5]). Gemma is mixed (-4.0 to +7.6). Report this next to the ChartQA result.

**Limits.** The arms also differ in difficulty, prompt wording and run day, so this does not
show that the vision encoder is the cause. Text-only accuracy is lower: for large, 81% vs
89-90% on ChartQA and 42% vs 83% on TextVQA. OCR tokens are a weak substitute for the photo.

## Checks after an outside review (exploratory, 2026-12-25)

From `scripts/review_checks.py`; all numbers are in `review_checks.json`. No API calls.

- **MMStar and cut-off replies:** on items where none of the four replies was cut off, the
  excess falls from +7.4 to +6.2 (large), +7.4 to +3.2 (mid), and from +10.1 to +17.9 down to
  +2.3 to +8.6 (Gemma pairs). This selects on the outcome and is only indicative.
- **RefCOCO and the agreement rule:** boxes agree at IoU >= 0.5. At IoU >= 0.9 the excess is
  +5.4 (large), +0.9 (mid) and +3.8 to +11.8 (Gemma). Do not rank benchmarks by sensitivity.
- **Rankings:** fine-grained accuracy is 89.0-89.3 (large), 86.8-86.9 (mid), 84.9 (small) and
  77.2-78.7 (Gemma). The smallest gap between models (1.9) exceeds the largest provider shift
  (1.5), so unchanged rankings were an easy test.
- **Missing A2b repeats:** counting every missing repeat as a disagreement, the four
  Featherless pairs still show +2.8 to +4.3, all intervals above zero.
- **Uncertainty:** an item is "uncertain" if the two other models disagree on it. On ChartQA
  and TextVQA together the excess is 8.5 to 17.5 points larger on uncertain items, in 12 of 12
  pairs. Image minus text, matched on this measure: ChartQA +3.5 [1.1, 6.0] (large) and +3.1
  [0.4, 5.7] (mid); TextVQA -2.4 [-6.1, 1.4] and -2.3 [-5.8, 1.2]. The measure is crude.

## Right answers turned wrong (exploratory, 2026-12-25)

From `scripts/right_to_wrong.py`; all numbers are in `right_to_wrong.json`. No API calls. Added
after reading Sun et al. (arXiv 2503.06794). Fine-grained items with all four replies.

| | large | mid | Gemma (10 pairs) |
|---|---|---|---|
| right at the first provider, wrong at the second, % of items | 1.3 | 1.6 | 1.3 to 2.8 |
| the reverse, % of items | 1.0 | 1.6 | 0.7 to 2.9 |
| changes in correctness beyond own repeats, pts [95% CI] | +1.8 [1.2, 2.3] | +2.0 [1.4, 2.7] | +1.9 to +3.9, all intervals above 0 |
| items right twice at one provider and wrong twice at the other | 39 of 2,400 | 47 of 2,383 | 44 to 94 of 2,400 |

First provider: DeepInfra for large and mid. The two directions mostly cancel, which is why
accuracy moves so little.

**Are the disagreements real?** No person checked them. Of the answers scored as different, one
was graded right and the other wrong in 36% (large), 47% (mid) and 34 to 45% (Gemma). Both were
graded right in 24%, 22% and 9 to 14%; these may be wording differences. Both were graded wrong
in the rest, which says nothing either way. The correctness row above is therefore the safer
number: it is smaller than the headline excess, and wording alone rarely changes a grade.

## Wording

Report a "provider effect", never a "quantization effect": providers may differ in hardware,
software and preprocessing, and this study cannot separate them.
