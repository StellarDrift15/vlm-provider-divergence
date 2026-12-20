# Study design

## Question

OpenRouter serves one open-weight model slug through several providers. Providers may
differ in quantization, inference engine and image preprocessing. For vision-language
models, does that change the answers, beyond each provider's own run-to-run noise, and
mostly on fine-grained visual tasks?

## Why it is a gap (to re-check on arXiv in the submission week)

Cross-provider differences have been measured for text-only LLMs: exact-output rates
across providers for open-weight checkpoints (ResearchSquare rs-9776212), repeatability
through OpenRouter (an OSF preprint), operational metrics across providers
(arXiv 2605.02821), per-task accuracy by provider (arXiv 2609.37902) and endpoint
identity checks by text (arXiv 2610.28281). No image-benchmark study was found in
December 2026. These references come from a literature scan and were not all read in
full; read each before citing.

## Design

- Models: Qwen3-VL 235B-A22B, 30B-A3B and 8B, each pinned per request to one provider.
- Benchmarks (auto-scored): OCRBench, TextVQA, ChartQA, RefCOCO, MMStar; canaries.
- Inputs: resized to a longest side of 1,024 px, PNG, identical bytes for every provider.
- Decoding: temperature 0, fixed seed, short answers; reasoning is not requested.
- Conditions: A1 main, A2 repeat, A3 canaries; main study adds A4 blank image,
  A5 JPEG transport and A6 drift rerun.

## Outcome

`excess_i = cross_i - rep_i` per item and provider pair, where `cross_i` marks
disagreement between providers on repeat 0 and `rep_i` is the mean within-provider
disagreement between repeats. Disagreement uses normalised answers (text, number,
option letter, digits) or IoU < 0.5 between predicted boxes.

## Hypotheses

- **H1 (confirmatory, main study):** mean excess > 0, pooled over the four fine-grained
  benchmarks; one-sided paired bootstrap per pair.
- **H2:** excess is larger on fine-grained benchmarks than on MMStar.
- **H3:** RefCOCO grounding is the most provider-sensitive; per-benchmark McNemar, Holm.
- **H4 (descriptive):** image-pipeline anomalies (canary failures, resolution caps,
  billed-token differences).
- For a pair with no divergence, a TOST equivalence check (±2 points) reports
  equivalence rather than a bare null.

## Reporting rules

- Report a "provider effect", never a "quantization effect": quantization is not observed.
- Snapshot provider lists on every run day; report changes as drift.
- Exclude any endpoint with more than 20% errors or provider mismatches from gate decisions.

## Budget

Pilot about $2 (caps: 7,000 calls, $4). Main study about $10-15 (caps: 30,000 calls, $20).
Total stays inside $40 with room for reruns.

## Fallback

If the pilot gate says NO-GO, the same harness runs a cost-matched resolution study:
do rankings of cheap API VLMs change when compared at equal image-token spend?
