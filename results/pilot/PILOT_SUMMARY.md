# Pilot summary: VLM provider divergence (run 2026-12-22)

For whoever analyses these outputs next (a person or an agent). The pre-registered
decision and statistics are in `summary.json` and `gate.json`, and the human-readable
report is in `GATE_REPORT.md`. `diagnostics.json` holds exploratory checks that were
**not** pre-registered. Every number below comes from one of those files: the file is
named next to each table. If this summary and a JSON file disagree, the JSON file is right.

## What was run

- **Pre-registration:** `prereg/prereg_pilot.md`, frozen at git tag `vlm-prereg-pilot`
  (commit `dadea6c`). The run used the tagged config (`configs/pilot.toml`, sha256
  `5eafb5de…`) and the frozen prompts (manifest digest `f81a86a5796b9808`).
- **Question:** for one open-weight VLM served through OpenRouter, do item-level answers
  differ between providers by more than each provider's own run-to-run noise?
- **Models and providers** (each request pinned to one provider, no fallbacks,
  temperature 0, seed 1729):
  - large `qwen/qwen3-vl-235b-a22b-instruct`: DeepInfra (fp8) vs Parasail (fp8)
  - mid `qwen/qwen3-vl-30b-a3b-instruct`: DeepInfra (fp8) vs SiliconFlow (fp8)
  - small `qwen/qwen3-vl-8b-instruct`: Parasail (bf16), as a noise floor and canary
    check only, with no pair
- **Items:** 100 each from OCRBench, TextVQA, ChartQA, RefCOCO and MMStar
  (`data/items/pilot.jsonl`), plus 100 synthetic canaries with 6-digit codes at known
  canvas and font sizes (`data/items/pilot_canaries.jsonl`). Images are resized to a
  1,024 px longest side and sent as PNG; canaries are sent at native size.
- **Conditions:** A1 = every item on every endpoint (repeat 0); A2 = the same again
  (repeat 1, the noise floor); A3 = canaries.
- **Key metric:** for a provider pair (p, q) on item i,
  `excess_i = cross_i − rep_i`. `cross_i` = 1 if p and q disagree on repeat 0.
  `rep_i` = the mean of p's and q's own repeat-0 vs repeat-1 disagreement.
  Errors are dropped pairwise and not imputed.
- **Endpoint snapshots:** `data/endpoints/2026-12-20.json` (used for the prereg) and
  `data/endpoints/2026-12-22.json` (run day). The run day had the same providers,
  quantizations and prices. SiliconFlow had recovered from "degraded" status.
- **Calls and cost:** 5,500 calls (A1 2,500, A2 2,500, A3 500) for $0.731 reported by
  OpenRouter (`summary.json` → `spend_usd_reported`). 5 A1 requests reused cached
  replies from the earlier box-format check, because they were byte-identical requests.

## Pre-registered result: GO

Source: `gate.json` and `summary.json` → `pairs`. Both pairs meet the excess rule
(≥ 2 points on at least one fine-grained benchmark), and no endpoint was unusable.

**H1, fine-grained excess pooled over OCRBench, TextVQA, ChartQA and RefCOCO**
(one-sided paired bootstrap, 10,000 resamples):

| pair | excess | 95% CI | one-sided p | n | TOST ±2 pts equivalent |
|---|---|---|---|---|---|
| large: DeepInfra vs Parasail | +0.040 | [+0.021, +0.061] | 0.0001 | 400 | no (90% CI [+0.024, +0.058]) |
| mid: DeepInfra vs SiliconFlow | +0.029 | [+0.011, +0.049] | 0.0009 | 398 | no (90% CI [+0.014, +0.045]) |

**Excess by benchmark** (`pairs[...].excess_by_benchmark`):

| pair | OCRBench | TextVQA | ChartQA | RefCOCO | MMStar |
|---|---|---|---|---|---|
| large | +0.015 | +0.060 | **+0.090** | −0.005 | +0.085 |
| mid | +0.020 (n=98) | +0.025 | +0.065 | +0.005 | **+0.090** |

- **H2 (fine-grained excess > MMStar excess): not supported.** The fine-grained minus
  MMStar difference is −0.045 for large (95% CI [−0.109, +0.013], p = 0.94) and −0.061
  for mid (95% CI [−0.126, −0.001], p = 0.98). The multiple-choice benchmark shows as
  much provider disagreement as the fine-grained ones.
- **H3 (RefCOCO largest): not supported.** ChartQA has the largest fine-grained excess
  in both pairs, and RefCOCO is about 0. Exact McNemar tests on per-benchmark
  correctness find no difference in any benchmark or pair (all Holm-adjusted p = 1.0).
  Providers give *different* answers on individual items, but about equally many
  *correct* ones.
- **H4 (descriptive):**
  - Billed prompt tokens are identical across providers (median ratio 1.0 in both pairs).
  - The smallest legible font is the same on every endpoint (12, 10 and 16 px on
    512, 1,024 and 2,048 px canvases).
  - One image-pipeline difference was found: SiliconFlow rejects images whose height or
    width is under 28 px ("must be larger than 28 for Qwen 3 VL models"), while DeepInfra
    accepts them. This happened on 2 OCRBench items, once in A1 and once in A2
    (`diagnostics.json` → `errors`).
  - Easy-canary failures exist, but they are model-level, not provider-level (see caveat 1).

**Accuracy on A1** (`summary.json` → `accuracy_A1`):

| endpoint | OCRBench | TextVQA | ChartQA | RefCOCO | MMStar |
|---|---|---|---|---|---|
| large@DeepInfra | 0.91 | 0.86 | 0.85 | 0.94 | 0.62 |
| large@Parasail | 0.91 | 0.86 | 0.86 | 0.95 | 0.63 |
| mid@DeepInfra | 0.93 | 0.88 | 0.80 | 0.96 | 0.44 |
| mid@SiliconFlow | 0.92 (n=98) | 0.85 | 0.78 | 0.97 | 0.48 |
| small@Parasail | 0.84 | 0.82 | 0.79 | 0.93 | 0.56 |

**Endpoint health** (`summary.json` → `health`): every endpoint is usable. The only
errors are mid@SiliconFlow's 4 rejections out of 1,100 calls. No reply was served by a
different provider than requested.

## Caveats an analysis must account for

1. **The "easy" canaries were not easy, and this is a model effect.** The prereg
   defines easy as font ≥ 32 px on a canvas ≤ 1,024 px. Easy-canary accuracy was
   0.17–0.47 on every endpoint, which technically also meets the GO rule. The GO does
   not depend on it.
   - The failures sit at **large** fonts. Accuracy by cell (`diagnostics.json` →
     `canary_accuracy_by_cell`): 512 px canvas / 48 px font 0.10, 1,024 / 64 px 0.02,
     1,024 / 32 px 0.80. Small fonts (10–24 px) score 1.00.
   - Models drop digits, for example reading "127591" as "1201".
   - Both providers of a model fail in the same way, and the 8B model does best. The
     image files were checked: they are clean and legible, and the logged SHA-256 of
     every sent image matches the item list.
   - So the canaries measure a Qwen3-VL weakness with large glyphs, not a provider
     difference. Do not read them as a provider effect.
2. **The 8-token limit truncates multiple-choice replies.** In A1 and A2, 150 MMStar
   replies hit `finish_reason = length`, most often for mid (60 of 200 on DeepInfra,
   54 on SiliconFlow). The models usually began explaining before giving the letter.
   Truncated replies usually fail to parse (counted as wrong) and two unparsed replies
   count as agreeing. This lowers mid's MMStar accuracy. Fewer OCRBench replies were
   truncated (6–8 per endpoint, mostly long LaTeX formulas under a 32-token limit).
   Counts are in `diagnostics.json` → `truncated_A1A2_by_benchmark_endpoint` and
   `unparsed_A1A2_by_benchmark_endpoint`.
3. **H2 does not depend on that truncation** (exploratory). Dropping every item with a
   truncated reply on any endpoint of the model leaves MMStar excess at +0.050 for large
   (n = 90) and +0.079 for mid (n = 70). ChartQA is unchanged at +0.090 and +0.065
   (`diagnostics.json` → `excess_excluding_truncated_items`).
4. **Pilot-sized estimates.** 100 items per benchmark. The effect sizes are estimates for
   planning the main study, not confirmations.
5. **Run metadata says "dirty".** The `git_commit` in `run_A*_run_meta.json` ends in
   `-dirty`. The only uncommitted change at run time was `make pilot` re-taking the
   run-day snapshot: only uptime and latency fields changed, and that file is committed
   with these results. The config hash matches the tagged config.

## Wording rules (from the project)

Call it a **provider effect**, never a "quantization effect": all pairs have the same
listed quantization. Frame the work as **measurement validity of hosted VLM
evaluations**, not "trust calibration".

## Open decisions for the main study (the author decides; not settled here)

- Which pairs are in scope. Both pairs were usable in the pilot.
- Raise the reply limit for multiple-choice (and possibly OCR) answers, given caveat 2.
- Reframe or drop H2 and H3 given the pilot: ChartQA and TextVQA, not RefCOCO, carry
  the fine-grained excess, and MMStar shows excess too.
- Treat canaries as descriptive only, or redefine "easy" given caveat 1.

**Edit on 2026-12-25:** the OpenRouter account ID inside error messages was replaced with
`user_REDACTED` here and in `results/pilot_reanalysis/`. Nothing else in the data changed.

## Files in this folder

| file | contents |
|---|---|
| `responses/A1.jsonl`, `A2.jsonl`, `A3.jsonl` | one row per call: reply text, endpoint, provider requested and served, image SHA-256, usage, cost, error |
| `scored.jsonl` | every reply with its benchmark, parsed answer and correctness |
| `summary.json` | all pre-registered statistics: accuracy, pairs (H1–H4), canaries, health, spend |
| `gate.json`, `GATE_REPORT.md` | the go/no-go decision and its reasons |
| `diagnostics.json` | exploratory checks (caveats 1–3), from `scripts/pilot_diagnostics.py --run pilot` |
| `run_A*_run_meta.json` | per-stage metadata: time, commit, config hash, calls, spend |
| `endpoint_check.json` | stage-0 snapshot check (the small model has a single provider) |

To reproduce without spending: `make analyze` re-scores and re-gates from the responses,
and `python scripts/pilot_diagnostics.py --run pilot` rebuilds `diagnostics.json`.
