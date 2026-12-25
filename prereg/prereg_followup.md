# Pre-registration: follow-up tests

**Status: DRAFT, not frozen.** To be frozen at git tag `vlm-prereg-followup` before any request
below is sent. After the tag, only the Deviations section may change. This changes nothing in
`prereg_main.md` or `prereg_textonly.md`.

## Why these tests

The main study found a provider effect, and the text-only control found that part of it
remains without images. An outside review of the results asked four questions this plan answers:

| test | question | type |
|---|---|---|
| **J** | At equal uncertainty, do images still add provider disagreement? | hypothesis |
| **B** | Does the effect appear between two endpoints of one company with different listed precision? | hypothesis |
| **L** | Does the MMStar effect survive when replies are not cut off? | hypothesis |
| **K** | How does switching provider compare with rewording the prompt? | estimate only |
| **I** | Are the recorded disagreements real differences in meaning? | estimate only |

J, B, L and K need paid calls. I uses saved replies.

## What was already known when this was written

All replies of the main study and the text-only control had been collected and analysed.

- **J:** a crude version was already run (`results/main/review_checks.json`). An item counted as
  uncertain if two other models disagreed on it. Image minus text on ChartQA, matched on that
  measure, was +3.5 points [1.1, 6.0] for large and +3.1 [0.4, 5.7] for mid. The provider
  replies in J are the same ones. **J is therefore not an independent confirmation.** Only
  the uncertainty measure is new, and it is fixed here before it is collected.
- **L:** with a 32-token limit the MMStar excess was +7.4 for both Qwen pairs. On items where no
  reply was cut off it was +6.2 (large) and +3.2 (mid). The old letter parser is also weak on
  explained answers. In A1 it read no letter in 126 to 134 of 500 replies per Gemma endpoint, 72
  and 88 for mid, and 16 and 20 for large. In up to 20 more per endpoint the letter came from
  mid-sentence, sometimes the word "A". H1-H3 of the main study do not use MMStar.
- **B:** no reply from the second DeepInfra endpoint has been collected on the items B uses. Two
  test calls on pilot items are described under "Before freezing".
- **K:** no reworded prompt has been sent.

## Common rules

- Same models, provider pins, item lists, image bytes, reasoning setting, agreement rules and
  excess measure as the main study, except where a test says otherwise.
- Temperature 0 and seed 2027, except the sampling in J.
- `excess_i = cross_i - rep_i`, as in `prereg_main.md`.
- One-sided alpha 0.05, 10,000 bootstrap resamples over items. Holm correction across the two
  Qwen pairs within each hypothesis. J, B and L are separate questions and are not corrected
  against each other. The paper will say so.
- "Not supported" never means "no effect".
- Differences are called a provider or endpoint effect, never a "quantization effect".
- An endpoint list is saved on every run day (UTC).
- Failed calls are retried within 24 hours by re-running the same condition. Anything still
  missing is dropped pairwise and counted. An endpoint with more than 20% errors or provider
  mismatches is unusable.
- One analysis per test, after its last condition is complete.

## J. Matched uncertainty

**Data.** The 500 ChartQA and 492 TextVQA items of the text-only control, with image and with
text. Provider replies are reused: A1 and A2 (image), T1 and T2 (text).

**New calls.** Ten replies per item and version at temperature 1, for large, mid and gemma, all
on DeepInfra, the one provider that serves all three. Draw k (1 to 10) sends seed 2027 + k,
because one fixed seed could return the same reply ten times. The study seed stays 2027.

| condition | what | calls |
|---|---|---|
| **U1** | image version | 29,760 |
| **U2** | text version | 29,760 |

**Uncertainty.** `u_i` is the share of the 45 pairs among the ten replies that disagree, by the
main study's agreement rule. It is computed separately for each model, item and version. Items
with fewer than 8 valid replies in either version are dropped.

**Matching.** `u` is cut into four fixed bins: 0; above 0 to 0.2; above 0.2 to 0.5; above 0.5.
In each bin, take the mean image excess minus the mean text excess. The matched difference is
the weighted mean over bins, where a bin's weight is the average of its share of image items
and its share of text items. A bin with fewer than 10 items in either version is merged with
the bin below it (the lowest bin merges upward). Merging is decided once on the full data. The
bootstrap resamples items and keeps both versions of an item together.

- **J-H1:** on ChartQA, the matched image-minus-text excess is above 0 (two Qwen pairs).
- **J-H2:** on ChartQA, items with `u > 0` have a larger excess than items with `u = 0`,
  averaged over the two versions (two Qwen pairs).

| J-H1 | reading |
|---|---|
| supported | at equal measured uncertainty, provider disagreement is larger with the image |
| not supported | no evidence that images add disagreement beyond measured uncertainty |

**Descriptive:** the same for TextVQA and for the ten Gemma pairs; excess by bin; the
correlation of `u` with instability at temperature 0.

**Power.** If matching leaves the standard error near its raw value (about 1.3 points for large
and 1.4 for mid), a true difference of 3.5 points is detected about 85% of the time for large,
and 3.1 points about 70% for mid, before Holm correction.

**Limit.** `u` is measured on one provider of each pair, so it may fit that provider better.
Matching on `u` does not match prompt length, wording or run day.

## B. One company, two listed precisions

DeepInfra lists Gemma 4 31B at `deepinfra/fp8` (used in the main study) and at `deepinfra/turbo`,
listed as fp4.

**Data.** The 2,400 fine-grained items, twice on each endpoint. The fp8 replies are the gemma
replies of conditions K0 and K0b below.

| condition | what | calls |
|---|---|---|
| **B1** | all items on `deepinfra/turbo`, in the same session as K0 | 2,400 |
| **B2** | B1 again, 2.5 to 4 hours after B1 starts, in the same session as K0b | 2,400 |

- **B-H1:** mean excess between the two endpoints is above 0.
- If B-H1 is not supported, a TOST at ±2 points decides whether the effect is called negligible.

**Descriptive:** the size next to the ten cross-company Gemma pairs; the accuracy difference
with a 90% CI; excess by benchmark.

**Power.** With a standard error like the Gemma pairs' (about 0.5 points), the smallest effect
detectable with 80% power is about 1.2 points.

**Limit.** The two endpoints may differ in more than precision, such as software or hardware.
Listed precision is self-reported. A positive result shows that two endpoints of one company
differ. It does not show that precision is the reason. OpenRouter reports only the company that
answered, not the endpoint. As a check, the share of replies billed at each endpoint's listed
price is reported.

## L. MMStar without cut-off replies

**Data.** The 500 MMStar items on all nine paired endpoints, with the main study's prompt and a
limit of 512 tokens instead of 32.

| condition | what | calls |
|---|---|---|
| **L1** | all items on nine endpoints | 4,500 |
| **L2** | L1 again, 2.5 to 4 hours after L1 starts | 4,500 |

**Reading the letter.** The main study's parser takes the first stand-alone A to D, which can be
the word "A" in a longer reply. L uses these rules in order, ignoring bold marks and opening
brackets (`read_letter` in `src/vpd/followup.py`):

1. the last "answer is X", "answer: X", "option is X", "choice is X" or `\boxed{X}`;
2. the first line, then the last line, if it is only a letter or starts with a letter followed by
   a period, colon or closing bracket;
3. otherwise the reply is unread.

Under rule 1, "A" does not count when an ordinary lower-case word follows it ("the answer is A
trapezoid").

- **L-H1:** mean MMStar excess is above 0 (two Qwen pairs), on items where all four replies
  could be read.

**Reported with it:** cut-off and unread replies per endpoint; the result with unread replies
compared as raw text, as in the main study; the ten Gemma pairs as a separate Holm family; the
change from the 32-token result, without a test. If more than 10% of a pair's items are lost to
unread replies, L-H1 is called inconclusive for that pair.

**Power.** The smallest effect detectable with 80% power is about 2.9 points for large and 3.5
for mid, using the 32-token standard errors.

## K. Rewording as a yardstick

**Data.** The 2,400 fine-grained items on the DeepInfra endpoint of each model.

| condition | what | calls |
|---|---|---|
| **K0** | original prompts | 7,200 |
| **K1** | rewording 1, same session as K0 | 7,200 |
| **K2** | rewording 2, same session as K0 | 7,200 |
| **K0b** | original prompts again, 2.5 to 4 hours after K0 starts | 7,200 |

Only the instruction line changes. The question, image and required answer format stay the same.

| task | original | rewording 1 | rewording 2 |
|---|---|---|---|
| OCRBench | Answer with the text only, no explanation. | Reply with only the text and no explanation. | Give just the text as your answer, without explaining. |
| TextVQA | Answer the question using a single word or phrase. | Reply to the question with one word or a short phrase. | Use a single word or phrase as your answer to the question. |
| ChartQA | Answer with a single word or number only. | Reply with one word or one number only. | Give only a single word or number as your answer. |
| RefCOCO, first line | Locate the object described by: "{question}". | Find the object that matches this description: "{question}". | Identify where this object is in the image: "{question}". |

**Estimate.** For each rewording, `reword_excess_i` is 1 if K0 and the reworded reply disagree,
minus 1 if K0 and K0b disagree. The result is the mean of the two rewordings, with a 95% CI, per
model. It is shown next to the provider excess of the pairs that include that DeepInfra
endpoint, with the paired difference and its 95% CI.

**No hypothesis is tested.** The paper may say that switching provider changes "about as many",
"more" or "fewer" answers than rewording. "More" or "fewer" requires the 95% CI of the
difference to exclude 0, and this is checked first. "About as many" requires the interval to
include 0 and lie within ±2 points. Otherwise the comparison is called unclear.

**Limit.** Two rewordings do not represent all harmless rewordings. The yardstick subtracts one
endpoint's own repeat noise, while the provider excess subtracts the mean of two. The provider
replies are from 2026-12-23.

## I. Checking disagreements by hand

**Sample.** Drawn with seed 2027 from A1 replies to OCRBench, TextVQA and ChartQA, where a pair's
answers were scored as different: 100 from the two Qwen pairs (50 each) and 100 from the ten
Gemma pairs (10 each). Another 40 are controls, scored as the same although the raw texts
differ. No item appears twice. RefCOCO is left out because its rule is geometric.

**Rating.** Two people rate all 240 separately. They see the image, the question and the two
answers in random order. They do not see the provider, the model, the scoring or which rows are
controls. Labels: *same meaning*, *different meaning*, *cannot tell*.

**Reported:** Cohen's kappa; the share of scored disagreements that both raters call different,
with a 95% interval, for Qwen and Gemma separately; the share of controls that both call the
same. Rows on which the raters differ are discussed, and both the first and the agreed labels
are published.

If fewer than 80% of scored disagreements are real in either family, the paper gives the
adjusted effect next to the headline number: the excess multiplied by the share that is real.
This assumes that disagreements within a provider are real equally often.

## Schedule and budget

1. **Session 1:** K0, K1, K2, B1, L1.
2. **Session 2,** starting 2.5 to 4 hours after session 1 starts: K0b, B2, L2.
3. **Any time after the tag:** U1, U2 and the hand check.

Target: data complete by 2027-01-10.

| test | calls | expected cost |
|---|---|---|
| J | 59,520 | about $4.10 |
| K | 28,800 | about $2.40 |
| B | 4,800 | about $0.25 |
| L | 9,000 | about $2 (at most about $4.10) |
| **total** | **102,120** | **about $9** |

Costs use the token counts of earlier runs and prices listed on 2026-12-25. If every reply used
its full token limit, the total would be about $13.60. The author approves
each paid stage. The guards of 60,000 new calls and $20 per stage apply.

## Before freezing

1. The author reads this and settles the open decisions below.
2. Test calls: done 2026-12-25, $0.0001. Two pilot items, which are not used in B, were sent to
   `deepinfra/turbo`. It read both images correctly, returned no reasoning tokens and billed at
   its listed price. B stays in the plan.
3. Code: done 2026-12-25. `src/vpd/followup.py`, `src/vpd/handcheck.py`, `configs/followup.toml`,
   `pilot_experiments/09_followup_analyze.py` and `10_handcheck.py`, with tests and a mock run.
   `03_run.py` refuses a real run without the tag, without that day's endpoint snapshot, if an
   endpoint's listing no longer fits this plan, or if a repeat is too early.
4. The eight reworded prompts are in `prompts/MANIFEST.json`. The existing prompts are
   byte-identical, and the addition is recorded in the Deviations of the earlier plans. Every
   new condition has its own run tag, so no saved reply is reused by mistake.
5. Commit, then tag `vlm-prereg-followup`.

**Open decisions for the author:**

- **Who rates (I)?** Two people are needed. If the author is one of them, the paper will say so.
- **Second repeat for K:** K0b also serves B. Dropping it for large and mid saves about $0.35, but
  would mean using older repeats as the noise floor. Recommended: keep it.
- **Mentor feedback:** wait for it before freezing, or freeze now? Recommended: wait a few
  days, because the plan cannot change after the tag.

## Not included

Running a model ourselves (test A) needs its own plan once a GPU is confirmed. More models,
longer answers, default routing and a repeat after several weeks are not planned here.

## Deviations

None yet.
