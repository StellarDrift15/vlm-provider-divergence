# Pre-registration: follow-up tests

**Status: FROZEN 2026-12-25 (UTC)** at git tag `vlm-prereg-followup`, before any request of the
conditions below was sent. Only the Deviations section may change after the tag. This changes nothing
in `prereg_main.md` or `prereg_textonly.md`.

## Why these tests

The main study found a provider effect, and the text-only control found that part of it
remains without images. An AI-assisted review of the results raised the questions below.

| test | question | type |
|---|---|---|
| **J** | At equal uncertainty, do images still add provider disagreement? | hypothesis |
| **B** | Does the effect appear between two endpoints of one company with different listed precision? | hypothesis |
| **L** | Does the MMStar effect survive when replies are not cut off? | hypothesis |
| **K** | How does switching provider compare with rewording the prompt? | estimate only |
| **M** | Do answers scored as different also differ in meaning, according to two AI judges? | exploratory |
| **N** | Does the author, without seeing the providers, agree with the scoring? | optional check |

J, B, L, K and M need paid calls. N is free.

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
- **Right-to-wrong count:** already run on saved replies (`results/main/right_to_wrong.json`).
  The change in correctness between providers exceeds each provider's own repeats by 1.8 points
  for large, 2.0 for mid and 1.9 to 3.9 for the Gemma pairs. The paper reports these counts in
  the main text, labelled exploratory. They are not a test in this plan.
- **M and N:** the scored disagreements were known. No judge or author label had been collected.

## Closest prior work

- **The excess measure is not new.** Ning and Li (arXiv 2608.22856) also subtract same-state
  repeat disagreement from cross-state disagreement, for retrieval systems. They average four
  cross pairs per item; this study uses one. Higton, Tucker and Barrie (SocArXiv sr9hy) split
  within-provider from between-provider variance for text. The paper will credit both.
- **J:** Hoque, Ahon and Hakim (arXiv 2612.17862) compared a request typed into an image with the
  same request as plain text. At a matched decision margin, 4-bit weights turned more safe
  verdicts unsafe in the image version (matched odds ratio 1.62, one model). Their versions also
  differ in wording. J therefore claims novelty only for hosting providers on standard
  benchmarks, not for matching images and text on uncertainty in general.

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

**New calls.** Ten replies per item and version at temperature 1. ChartQA is sampled on both
providers of each Qwen pair. TextVQA is sampled on DeepInfra only and is descriptive. Gemma is not
sampled. Draw k (1 to 10) sends seed 2027 + k, because one fixed seed could return the same reply
ten times. The study seed stays 2027.

| condition | what | calls |
|---|---|---|
| **U1** | image version | 29,840 |
| **U2** | text version | 29,840 |

**Uncertainty.** `u` is the share of the 45 pairs among the ten replies that disagree, by the main
study's agreement rule. It is computed for each provider, item and version. An item needs at least 8
valid replies in both versions on every sampled provider. Otherwise it is dropped.

**Estimate 1, matched.** Each item's `u` is the mean over the sampled providers. It is cut into four
fixed bins: 0; above 0 to 0.3; above 0.3 to 0.5; above 0.5. In each bin, take the mean image excess
minus the mean text excess. The matched difference is the weighted mean over bins, where a bin's
weight is the average of its share of image items and its share of text items. A bin with fewer than
10 items in either version is merged with the bin below it (the lowest bin merges upward). Merging
is decided once on the full data.

**Estimate 2, noise-corrected.** Ten draws measure `u` with noise, so items in the same bin can still
differ in true uncertainty. Estimate 2 allows for that:

- `slope = cov(excess, mean u) / cov(u on provider 1, u on provider 2)`, where each covariance is
  taken within a version and then summed over the two versions. The draws of the two providers are
  independent, so their noise does not flatten this slope.
- `corrected difference = (mean image excess - mean text excess) - slope * (mean image u - mean text u)`

It assumes a straight-line relation between uncertainty and excess. It needs both providers, so it
exists for ChartQA only. Both bootstraps resample items and keep the versions of an item together.

- **J-H1:** on ChartQA, the image-minus-text excess at equal uncertainty is above 0 (two Qwen
  pairs). **Both estimates must be above 0:** the p-value is the larger of the two, and Holm is
  applied to it.
- **J-H2:** on ChartQA, items with `u > 0` have a larger excess than items with `u = 0`,
  averaged over the two versions (two Qwen pairs).

| J-H1 | reading |
|---|---|
| supported | at equal measured uncertainty, provider disagreement is larger with the image |
| not supported | no evidence that images add disagreement beyond measured uncertainty |

**Descriptive:** both estimates on their own; estimate 1 for TextVQA; excess by bin; the
correlation of `u` with instability at temperature 0.

**Why both estimates.** The rule was chosen by simulation (`scripts/sim_matched_uncertainty.py`,
output in `prereg/followup_j_simulation.txt`). In nine made-up worlds where images change only
uncertainty, a 5% test passed this often:

| rule | false passes |
|---|---|
| estimate 1 with one provider sampled (first draft of this plan) | 5% to 69% |
| estimate 1 with both providers sampled | 4% to 42% |
| both estimates required | 0% to 3% |

The simulation gives each item two possible answers and ideal draws, so real rates may differ.

**Power.** This is lower than for estimate 1 alone. In the simulation, before Holm correction,
requiring both estimates found a real difference in raw excess of 4 to 5 points 92% to 96% of the time when
uncertainty differed little between the versions, one of about 3 points 59% of the time, and
one of about 5 points 52% of the time when uncertainty differed a lot. For mid, estimate 1 alone has about 60% power after Holm
correction for the 3.1 points seen earlier. A miss would therefore say little.

**Limits.** Because `u` is noisy, matching may be incomplete, which would bias J-H1 upward. Estimate 2
is meant to remove that bias, but only as far as its straight line holds. Matching on `u` does not
match prompt length, wording or run day.

## B. One company, two listed precisions

DeepInfra lists Gemma 4 31B at `deepinfra/fp8` (used in the main study) and at `deepinfra/turbo`,
listed as fp4.

**Data.** The 2,400 fine-grained items, twice on each endpoint. The fp8 replies are the gemma
replies of conditions K0 and K0b below.

| condition | what | calls |
|---|---|---|
| **B1** | all items on `deepinfra/turbo`, mixed with K0 | 2,400 |
| **B2** | B1 again, mixed with K0b, 2.5 to 4 hours later | 2,400 |

- **B-H1:** mean excess between the two endpoints is above 0.
- If B-H1 is not supported, a TOST at ±2 points decides whether the effect is called negligible.

**Descriptive:** the size next to the ten cross-company Gemma pairs; the accuracy difference
with a 90% CI; excess by benchmark.

**Power.** With a standard error like the Gemma pairs' (about 0.5 points), the smallest effect
detectable with 80% power is about 1.2 points.

**Limit.** The two endpoints may differ in more than precision, such as software or hardware.
Listed precision is self-reported. A positive result shows that two endpoints of one company
differ. It does not show that precision is the reason: Hoque et al. found that random weight
noise of the same size flipped about as many verdicts as 4-bit weights did. OpenRouter reports
only the company that answered, not the endpoint. As a check, the share of replies billed at each
endpoint's listed price is reported.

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

Under rule 1, "A" does not count when a lower-case word follows it ("the answer is A trapezoid"),
unless that word is because, since, as, and, so, but, which, due, based or not ("the answer is A
because ...").

- **L-H1:** mean MMStar excess is above 0 (two Qwen pairs), on items where all four replies
  could be read.

**Reported with it:** cut-off and unread replies per endpoint; the result with unread replies
compared as raw text, as in the main study; the ten Gemma pairs as a separate Holm family; the
change from the 32-token result, without a test. If more than 10% of a pair's items are lost to
unread replies, L-H1 is called inconclusive for that pair.

**Power.** The smallest effect detectable with 80% power is about 2.9 points for large and 3.5
for mid, using the 32-token standard errors. For mid, the 3.2 points seen earlier on uncut replies
would be found only about 60% of the time after Holm correction, so a miss there would say little.

## K. Rewording as a yardstick

**Data.** The 2,400 fine-grained items on the DeepInfra endpoint of each model.

| condition | what | calls |
|---|---|---|
| **K0** | original prompts | 7,200 |
| **K1** | rewording 1 | 7,200 |
| **K2** | rewording 2 | 7,200 |
| **K0b** | original prompts again, 2.5 to 4 hours after K0 starts | 7,200 |

K0, K1, K2 and B1 are sent as one stage (S1) in a single random order fixed by the study seed, so time
of day cannot look like a rewording or endpoint effect. K0b and B2 are sent as a second stage (S2) in
the same relative order.

Only the instruction line changes. The question, image and required answer format stay the same.

| task | original | rewording 1 | rewording 2 |
|---|---|---|---|
| OCRBench | Answer with the text only, no explanation. | Reply with only the text and no explanation. | Give just the text as your answer, without explaining. |
| TextVQA | Answer the question using a single word or phrase. | Reply to the question with one word or a phrase. | Use a single word or phrase as your answer to the question. |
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
replies are from 2026-12-23. Published paraphrase rates, such as 8-23% of answers in Zhang et al.
(arXiv 2610.26805), are raw flips on multiple-choice pathology questions, so they are not
compared with the noise-corrected excess here.

## M. Do the disagreements differ in meaning? (exploratory)

**Data.** Every pair of non-identical replies in A1 and A2 on OCRBench, TextVQA and ChartQA, both
across providers (all 12 pairs) and within one provider's repeats. RefCOCO boxes and MMStar letters
are left out. The same two texts on the same item are judged once: 1,350 text pairs.

**Judges.** GPT-6.1 Terra (OpenAI) and Mistral Large 4 (Mistral). Judges from Alibaba and Google are
left out because they made the studied models, and Claude is left out because it helped build the
study. Each judge labels all 1,350 text pairs once at temperature 0, with low
reasoning effort: 2,700 calls. OpenRouter does not
list a temperature setting for GPT-6.1 Terra, so that judge may ignore it.

**What a judge sees.** The question and the two replies in random order (`prompts/tasks/judge.txt`). It
is not told the providers, whether the pair is a repeat, or the reference answer. It does not see the
image. It answers SAME or DIFFERENT.

**Estimate.** Two replies count as different in meaning only if **both** judges say DIFFERENT. Identical
replies count as the same. A pair without a readable label from both judges counts as not different, and
the number of such pairs is reported. The excess is then recomputed with this rule, using the same formula
and 95% CIs, per provider pair and benchmark, next to the excess under the main study's rule. Also
reported: the share of scored disagreements that both judges call different, pairs called different that
the main rule scored as the same, and the judges' agreement (percent and Cohen's kappa).

**Limit.** No hypothesis is tested. Two language models can share the same mistakes. No independent
person verified the labels, and the paper will say so.

## N. Author check (optional)

The author labels 50 A1 answer pairs as same meaning, different meaning or cannot tell, on a page that
shows the image, the question and the two answers with the providers hidden. The sample is drawn once
with the study seed: 44 scored disagreements (12 from each Qwen pair, 2 from each Gemma pair) and 6
controls whose texts differ but were scored as the same (3 from each Qwen pair).

The author labels before seeing any result of M. The analysis script of M refuses to run until the
labels are in, unless it is told that the check was not done.

Reported: the share of disagreements labelled different, with a 95% Wilson interval, for the Qwen and
Gemma rows separately; the controls labelled the same; and how often the author and the judges agree. The
paper calls this an author check, not an independent rating. If it is not done, the paper says so.

## Schedule and budget

| order | stage | holds | when |
|---|---|---|---|
| 1 | **S1** | K0, K1, K2, B1 (mixed) | after the tag |
| 2 | **L1** | L1 | after S1 |
| 3 | **S2** | K0b, B2 (mixed) | 2.5 to 4 hours after S1 starts |
| 4 | **L2** | L2 | 2.5 to 4 hours after L1 starts |
| 5 | **U1**, then **U2** | J | any time after the tag |
| 6 | **M** | M | any time after the tag |

N can be labelled any time after the tag, before M is analysed. Target: data complete by 2027-01-10.

| test | calls | expected cost | if every reply used its full limit |
|---|---|---|---|
| J | 59,680 | about $4.30 | $6.40 |
| K and B | 33,600 | about $2.65 | $3.85 |
| L | 9,000 | about $2 | $4.10 |
| M | 2,700 | about $1 | $5.35 |
| **total** | **104,980** | **about $10** | **about $19.70** |

Expected costs use the token counts of earlier runs and prices listed on 2026-12-25. For M there is
only one test call per judge, so its figure is a rough guess. The author approves each paid stage. The guards of 60,000 new
calls and $20 apply to each stage separately. U1 and U2 are separate stages.

## Before freezing

1. The author approved this plan and settled the decision below on 2026-12-25.
2. Test calls: done 2026-12-25, $0.0001. Two pilot items, which are not used in B, were sent to
   `deepinfra/turbo`. It read both images correctly, returned no reasoning tokens and billed at
   its listed price. B stays in the plan.
3. Code: done 2026-12-25. `src/vpd/followup.py`, `src/vpd/judge.py`, `src/vpd/handcheck.py`,
   `configs/followup.toml` and scripts `09` to `11` in `pilot_experiments/`, with tests and a mock run.
   `03_run.py` refuses a real run without the tag, without that day's endpoint snapshot, if an
   endpoint's listing no longer fits this plan, or if a repeat is too early.
4. The nine new prompts (eight rewordings and the judge prompt) are in `prompts/MANIFEST.json`. The
   prompts of the earlier studies are byte-identical, and the additions are recorded in the Deviations
   of the earlier plans. Every new condition has its own run tag, so no saved reply is reused by mistake.
5. Judge test calls: done 2026-12-25, $0.0004, on a pilot item not used in M. Both judges gave a readable
   label. Mistral Large 4 first rejected the request, because its reasoning cannot be turned off. It was
   then set to low, the same setting as GPT-6.1 Terra, and answered.
6. Commit, then tag `vlm-prereg-followup`.

**Decided by the author:** the second repeat for K (K0b) is kept. It also serves B. Dropping it for large
and mid would have saved about $0.35, but would have meant using older repeats as the noise floor.

## Not included

A draft of this plan had two independent people check disagreements by hand. The author dropped it before
freezing. M and N partly replace it, but no independent person has verified that scored disagreements are
differences in meaning. The paper will list this as a limitation.

Running a model ourselves (test A) needs its own plan once a GPU is confirmed. More models,
longer answers, default routing and a repeat after several weeks are not planned here.

## Deviations

- **2026-12-26: S2 starts late.** S1 started at 21:49 UTC on 2026-12-25, so S2 was due to start between
  00:19 and 01:49 UTC. The author missed that window, and S2 had not started by 03:22 UTC.
  This was written before S2 was sent, and no result of K or B had been computed. S2 is run as soon
  as possible, and its real start time is in the reply files. In the main study, repeats about 38 hours apart
  were about as noisy as repeats about 3 hours apart, so a small effect is expected. S1 is not repeated.
  Added after S2: it ran from 06:47 to 07:20 UTC on 2026-12-26, 9.0 hours after S1 started. The 39 failed
  calls of S1 were retried just before it, within the 24 hours allowed, and all succeeded.
- **2026-12-26: the `deepinfra/fp8` tag covers three listed endpoints.** Judging by billed cost, the Gemma
  replies of S1 pinned to `deepinfra/fp8` were charged at the prices of `deepinfra/fp8/priority` (about 75%)
  and `deepinfra/fp8/flex` (about 25%), and none at the plain `deepinfra/fp8` price. All three are listed as
  fp8. The main study and the text-only control show similar mixes. The pin stays the same in S2.
  - The planned check, the share billed at the listed price, is therefore 0% for this endpoint. The share
    billed at any of the three fp8 prices is reported next to it.
  - Of the 2,400 B1 replies pinned to `deepinfra/turbo`, 44 (1.8%) were charged at the `deepinfra/fp8/priority`
    price and may have come from an fp8 endpoint. That would make the two sides more alike and B-H1 harder to
    support. B is analysed as planned. A second version without items that have such a reply in B1 or B2 is
    reported as a sensitivity check. Added after S2, before any analysis: in B2 the number is 221 of 2,400
    (9.2%).
- **2026-12-27: 233 judge replies in M were empty, and they are asked for again with a higher limit.** All came
  from Mistral Large 4 (1,350 requests). GPT-6.1 Terra had none. The likely cause is the 512-token reply limit,
  which also covers Mistral's reasoning: successful replies ran up to that limit, and the empty ones were mostly for longer
  answers. Under this plan a pair without a readable label counts as not different, so the gap would push M toward
  "same meaning".
  - Every judge reply that was empty or cut off at the limit is requested once more with a limit of 2,048 tokens. The
    prompt, judge and other settings are unchanged. The new reply replaces the old one. A pair still without a readable
    label counts as not different, as planned.
  - This was decided and written before any judge label was tabulated or compared with the scoring.
- **2026-12-27: 151 Mistral labels in M are still missing after the second try, so two sensitivity checks are added.**
  Of the 237 replies asked for again, 86 came back complete and 151 were empty (OCRBench 77, TextVQA 60, ChartQA 14).
  Mistral has a readable label for 1,199 of 1,350 text pairs and GPT-6.1 Terra for all 1,350. The pairs without one tend
  to have longer answers. There is no third try.
  - The planned analysis stays the main result for M: a pair without a readable label counts as not different, so it may
    undercount differences in meaning.
  - Check 1 uses only items where both judges gave a readable label for every comparison the item needs (between the
    providers, and each provider with its own repeat). It leaves out more items with long or differing answers, so it is
    not a random subset. The excess by the main rule is reported on the same items.
  - Check 2 uses GPT-6.1 Terra's labels alone.
  - M stays exploratory. Both checks were decided and written before any judge label was tabulated or compared with the
    scoring.
- **2026-12-28: a second person labels the 50 rows of N.** A family member of the author labels the same 50 rows, on a blank
  copy of the same page with the same instructions, without seeing the author's labels, the providers or any result.
  - The author's labels were finished first and stay the planned check. SHA-256 of that file:
    `f05ac17c8825349d8969733f47c07b09259592a968207646f8003957a1033b6a`.
  - Reported separately: the second rater's shares, computed as for the author; how often the two raters agree, with
    Cohen's kappa, on all 50 rows (three labels) and on the rows where neither chose cannot tell; and how often the
    second rater and the judges agree. Disagreements are not discussed or resolved, and no label is changed.
  - The paper calls this person a second rater who is a family member of the author, not an independent expert. This
    partly fills the gap named under "Not included".
  - M is analysed after both sets of labels are in. If the second set is not done, the paper says so.
  - Written before the author's labels were scored, before the second rater started and before any judge label was
    tabulated.
