# Pre-registration: text-only control

**Status: FROZEN 2026-12-25 (UTC)** at git tag `vlm-prereg-textonly`, before any text-only
request was sent. Only the Deviations section may change after the tag. This is a follow-up to `prereg/prereg_main.md` (tag `vlm-prereg-main`) and changes nothing in it.

## Question

The main study found that providers of the same vision-language model give different answers
by more than their own repeat noise. Does that provider effect need an image? We ask the same
questions with the image replaced by text that holds the same information.

- If the effect disappears without images, it depends on the image input.
- If it stays the same size, it looks like general serving variation.
- It may also shrink without disappearing.

## What was already known when this was written

This design was written **after** seeing the main study's day 1 results (2026-12-23), and the
day-apart repeat (A2b) came in before it was frozen, so the image-arm numbers below are
known. No text-only request has been sent.

- Image-arm excess on ChartQA: large +5.8 points, mid +6.5 points (500 items each).
- Providers in every pair billed identical prompt tokens for the same image request, which
  argues against different resizing for Qwen3-VL (`results/main/exploratory.json`).
- The first draft of this idea came from a literature and planning review, not from the data.

## Data

**ChartQA (primary).** The 500 ChartQA items of the main study. The ChartQA authors publish a
data table for each chart (`ahmed-masry/ChartQA` on Hugging Face, file
`ChartQA Dataset.zip`, `test/tables/*.csv`).

- Checked 2026-12-23: all 500 items match exactly one chart by question type, question and
  label, and all 500 charts have a table. There are 457 distinct tables.
- Tables have a median of 164.5 characters and a maximum of 842.
- The table is sent as the CSV text of the release. Only the line endings are changed to `\n`
  and whitespace is stripped at both ends.
- The reference answer appears literally in the table for 399 items. Many of the others need
  counting or arithmetic. Some questions ask about colour or layout, which a table cannot
  answer. They are kept, because this study compares providers with each other and does not
  need the model to be right.

**TextVQA (secondary).** The 500 TextVQA items, with the OCR tokens that ship with the dataset
(`ocr_tokens`), joined by spaces in dataset order.

- 8 items have no OCR tokens and are dropped, leaving 492.
- The text is weaker than the image: it is machine-read, loses layout, and contains a
  reference answer for 279 of 500 items. TextVQA is therefore not in any hypothesis.

OCRBench, RefCOCO and MMStar have no equivalent text and are not used.

## Models and endpoints

The same nine endpoints that form pairs in the main study, with the same pins, temperature 0,
seed 2027, reply limits and reasoning setting. The small model has one provider and is left out.

| family | pairs |
|---|---|
| confirmatory | large: DeepInfra vs Parasail; mid: DeepInfra vs SiliconFlow |
| replication | gemma: the 10 pairs among Featherless, Parasail, DeepInfra, PrimeIntellect, SiliconFlow |

## Requests

Each request is one text message with no image. The instruction line is the one used in the
main study.

ChartQA:

```
Here is the data table of a chart:

{table}

{question}
Answer with a single word or number only.
```

TextVQA:

```
Here is the text found in an image:

{ocr_text}

{question}
Answer the question using a single word or phrase.
```

| condition | what | calls |
|---|---|---|
| **T1** | every item on all 9 endpoints | 8,928 |
| **T2** | T1 again, the noise floor, starting 2.5 to 4 hours after T1 starts | 8,928 |

The main study's repeats were about 3 hours apart, so T2 uses a similar gap. The image arm is
the main study's A1 and A2. Its replies are reused and not collected again.

## Outcomes

Scoring, answer agreement, handling of errors and the excess measure are those of the main
study (`src/vpd/scoring.py`, `src/vpd/analysis.py`). For item i and a provider pair:

- `text_excess_i` = excess computed from T1 and T2.
- `image_excess_i` = excess computed from A1 and A2.
- `image_minus_text_i` = `image_excess_i − text_excess_i`, on items with all eight replies.

## Hypotheses (ChartQA, the two Qwen pairs)

One-sided alpha 0.05, 10,000 paired bootstrap resamples over items, Holm correction across the
two pairs within each hypothesis.

- **T-H1 (the effect exists without images):** mean `text_excess` > 0.
- **T-H2 (images add to it):** mean `image_minus_text` > 0.

**Reading the results, per pair, fixed in advance:**

| T-H1 | T-H2 | conclusion |
|---|---|---|
| supported | supported | part of the effect appears without images, and it is larger with them |
| supported | not supported | the effect appears without images; no evidence that images add to it |
| not supported | supported | the effect is larger with images; no evidence of it without them |
| not supported | not supported | inconclusive |

"Not supported" never means "no effect". To claim that the text-only effect is negligible, the
90% CI of `text_excess` must lie within ±2 points (TOST, alpha 0.05).

**Power.** This assumes the text arm varies as much as the image arm and the arms are
uncorrelated. With 500 items, the smallest effects detectable with 80% power, before Holm
correction, are:

| pair | T-H1 | T-H2 |
|---|---|---|
| large | 2.7 points | 3.9 points |
| mid | 3.0 points | 4.2 points |

T-H2 can therefore detect the effect shrinking to about a third of its image-arm size, but not
a modest reduction.

## Secondary analyses (descriptive)

- The same tests for the 10 Gemma pairs, as a separate Holm family.
- TextVQA alone, and ChartQA and TextVQA pooled.
- 2-vs-2 splits that follow the provider, in the text arm.
- Accuracy per endpoint in both arms.
- Bootstrap resampling charts (for TextVQA, photos) instead of items, because some have several
  questions.
- Repetition loops and cut-off replies per endpoint, in particular on gemma@PrimeIntellect.

## Limits on interpretation

- **Difficulty differs between the arms.** Provider disagreements fall on low-confidence
  answers. If the table makes a question easier, disagreement can fall for that reason alone.
  T-H2 supports "larger with image input", not "caused by the vision encoder". Accuracy in
  both arms is reported next to it.
- **The arms were run on different days.** A provider may change its software in between. The
  text arm should run within a week of the main study, and the endpoint list is saved on the
  run day. If a listed quantization changes or an endpoint disappears, its pairs are reported
  separately from the hypotheses.
- **Prompts differ in length and wording**, not only in modality.
- **Listed quantization is self-reported.** Differences are called a provider effect.

## Endpoint health and stopping

- An endpoint with more than 20% errors or provider mismatches over T1 and T2 is unusable, and
  its pairs drop from the hypotheses.
- Failed calls are retried by re-running the same condition within 24 hours. Whatever is still
  missing is dropped pairwise and counted.
- There is one analysis, after T2 finishes, and no early look at `text_excess`.

## Budget

17,856 calls. At the configured prices, with every reply using its full token limit, the
estimate is about $1.15. The author approves each paid stage. The existing guards of 60,000
new calls and $20 per stage apply.

## Before freezing

1. The author read the draft and approved it on 2026-12-25 (UTC).
2. Code: done 2026-12-25. `src/vpd/textonly.py`, `configs/textonly.toml`,
   `pilot_experiments/07_textonly_items.py` and `08_textonly_analyze.py`, and
   `tests/test_textonly.py`. `03_run.py` refuses a real T1 or T2 without the tag, without that
   day's endpoint snapshot, or if T2 is too early. The analysis refuses until T2 is complete.
3. The two new prompt files change `prompts/MANIFEST.json`. The six existing prompts are
   byte-identical, and the addition is recorded under Deviations in `prereg_main.md`.
4. Licence: the dataset card lists GPL-3.0, so no table text is committed.
   `data/items/textonly.jsonl` holds IDs, chart names and hashes, and the texts are rebuilt from
   source and checked against the hashes.
5. Commit, then tag `vlm-prereg-textonly` before the first paid call.

**Decisions made by the author (2026-12-23):**

- **Image arm:** reuse the main study's A1 and A2 replies. The different-days limitation is
  reported.
- **Gemma:** included, as the replication family.
- **Margin** for calling the text-only effect negligible: ±2 points.

## Deviations

- **2026-12-25: eight prompt files added to the manifest.** The files `prompts/tasks/*_r1.txt` and
  `*_r2.txt` are the reworded prompts of the follow-up tests (`prereg/prereg_followup.md`). The
  prompts of this study are byte-identical, and all of its replies were collected before the
  change. Only the manifest digest differs.
- **2026-12-25: one more prompt file, and one reworded prompt changed.** `prompts/tasks/judge.txt`
  belongs to follow-up test M, and `prompts/tasks/vqa_r1.txt` was changed before any use, so that it keeps
  the meaning of the original. The prompts of this study are byte-identical, and all of its replies were
  collected before the change. Only the manifest digest differs.
