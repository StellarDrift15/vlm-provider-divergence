# Serving card for hosted-model evaluations

A short record to publish with any benchmark result obtained through a hosted API. The
model name alone does not say which service produced the answers.

## Template

| field | what to report |
|---|---|
| Model slug | exact slug requested, and the slug returned |
| Provider | provider pinned, and the provider returned with each reply |
| Endpoint | exact endpoint tag, if the provider lists several for one model |
| Listed quantization | as listed on the run date. It is self-reported and unverified |
| Fallbacks | whether other providers were allowed to answer |
| Dates | first and last request, in UTC |
| Decoding | temperature, seed (and whether the endpoint lists seed support), token limit, reasoning setting |
| Image input | format, resizing rule, and a hash of the bytes sent |
| Image tokens | prompt tokens billed for a fixed test image |
| Failures | errors, cut-off replies and broken replies per endpoint, and how they were handled |
| Repeat noise | share of answers that change when the same endpoint is asked again, and the time gap |
| Provider effect | excess disagreement against a second provider with a 95% CI, if one exists |

## Example: the main study's two Qwen pairs

Values from `results/main/summary.json`, `results/main/exploratory.json` and
`data/endpoints/2026-12-23.json`.

| field | large (Qwen3-VL 235B-A22B) | mid (Qwen3-VL 30B-A3B) |
|---|---|---|
| Model slug | `qwen/qwen3-vl-235b-a22b-instruct` | `qwen/qwen3-vl-30b-a3b-instruct` |
| Providers | DeepInfra, Parasail | DeepInfra, SiliconFlow |
| Listed quantization | fp8, fp8 | fp8, fp8 |
| Fallbacks | off | off |
| Dates (UTC) | 2026-12-23 to 2026-12-24 | 2026-12-23 to 2026-12-24 |
| Decoding | temperature 0, seed 2027, 32 or 64 tokens | same; SiliconFlow does not list seed support |
| Image input | PNG, longest side at most 1,024 px, SHA-256 logged | same |
| Image tokens (1,024 px canary, with prompt) | 1,048 on both | 1,048 on both |
| Failures (A1) | none | SiliconFlow: 17 images rejected as too small |
| Repeat noise, about 3 h apart | 1.8%, 1.8% | 2.1%, 4.3% |
| Repeat noise, about 38 h apart | 1.7%, 1.5% | 2.1%, 4.1% |
| Provider effect, 3 h repeats | +4.2 points [3.4, 5.1] | +3.5 points [2.7, 4.3] |
| Provider effect, 38 h repeats | +4.4 points [3.6, 5.3] | +3.6 points [2.7, 4.4] |

Repeat noise and the provider effect are for the fine-grained pool (OCRBench, TextVQA,
ChartQA, RefCOCO).

## How many items are enough?

If a paper compares two models and either could have been served by another provider, that
choice alone moves the measured gap. With `d` the share of items whose right/wrong label
differs between providers, about `1.96^2 * d / target^2` items keep that movement below
`target` in 95% of item samples. In this study `d` was 2.1% to 4.9% for one model, which
gives roughly 800 to 1,900 items for a 1-point target and 200 to 480 for 2 points. Add the
two models' `d` values if both could switch. The rule assumes no systematic accuracy gap
between providers, which more items would not remove. It is exploratory.
