# Same slug, different eyes

Does the same open-weight vision-language model give different answers depending on
which API provider serves it?

This repository measures item-level answer disagreement for three Qwen3-VL models
(235B-A22B, 30B-A3B, 8B) when each request is pinned to one OpenRouter provider,
and compares it with each provider's own run-to-run noise. Everything runs through
the OpenRouter API (no GPU) and is scored automatically against benchmark answers
(no human labelling).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+
make setup
make test          # offline tests, no key, no downloads
make pilot-mock    # whole pipeline on fixture items with fake replies (no spend)
```

Real pilot (about $2, asks before each paid stage):

```bash
cp .env.example .env                 # add OPENROUTER_API_KEY
set -a; source .env; set +a
make inspect                         # check benchmark columns (Hugging Face)
make endpoints                       # which providers serve each model today (free)
make items canaries                  # sample benchmarks, render canaries, freeze both lists
python scripts/check_box_format.py --endpoint large@DeepInfra   # ~$0.01
make freeze                          # hash the prompts
git add -A && git commit -m "Freeze pilot pre-registration"
git tag vlm-prereg-pilot && git push && git push origin vlm-prereg-pilot
make pilot
```

The decision is written to `results/pilot/GATE_REPORT.md`.

## What is measured

| Condition | What it does |
|---|---|
| A1 | every item on every pinned endpoint (repeat 0) |
| A2 | the same items again (repeat 1): each endpoint's noise floor |
| A3 | canaries: 6-digit codes drawn at known sizes, to catch silent image drops and resolution caps |
| A4 | blank grey image instead of the real one (main study) |
| A5 | the same image sent as JPEG instead of PNG (main study) |
| A6 | a subset rerun about 3 weeks later: provider drift (main study) |

Benchmarks: OCRBench, TextVQA, ChartQA, RefCOCO (boxes, IoU >= 0.5) and MMStar.
Main outcome: **excess disagreement**, the rate at which two providers disagree on an
item minus the rate at which each provider disagrees with itself.

## Layout

```
configs/            pilot.toml, main.toml: models, providers, prices, sizes, budget caps, gate
prereg/             pre-registration (DRAFT until tagged)
prompts/            task prompt templates + MANIFEST.json (SHA-256 of each)
src/vpd/            the package (client, benchmarks, images, canaries, scoring, analysis, stats)
pilot_experiments/  numbered pipeline stages 00-06 and run_pilot.sh
scripts/            inspect_benchmarks, check_box_format, freeze_prompts
tests/              offline tests, including an end-to-end mock pipeline
data/items/         frozen item and canary lists (committed; images are not)
data/endpoints/     dated snapshots of OpenRouter's provider lists (committed)
docs/               STUDY_DESIGN.md, MIGRATION.md
results/            outputs per run (results/<run>/)
```

## Reproducibility

- Every request is pinned (`provider.order=[name]`, `allow_fallbacks=false`); the
  provider that served it is logged and mismatches are flagged.
- Inputs are byte-identical across providers; each row logs the image SHA-256.
- Responses are cached in SQLite, so reruns are free; deliberate repeats use a new key.
- Hard stops on new calls and dollars (`max_new_calls`, `max_usd`).
- Prompts are frozen by hash; item lists and canaries are frozen by hash.

## Licence

Code: Apache-2.0 (LICENSE). Benchmarks keep their own licences and terms (NOTICE);
this repository stores item IDs and hashes, not benchmark images.
