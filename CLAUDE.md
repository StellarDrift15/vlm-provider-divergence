# CLAUDE.md: project context for vlm-provider-divergence

Read this first. For the exact order of steps (what to run, what to check,
when to stop and ask), read `docs/RUNBOOK.md`. It replaces the earlier provenance-laundering context: that project
was shelved, and its last state is kept in git under the tag `archive/provenance-laundering`
(its frozen pre-registration is also tagged `prereg-pilot`).

## The project

Solo workshop paper by Ritvij Sharma (GitHub: StellarDrift15), target ICLR 2027
workshops (SciEval / Science of Evaluation first, Agents in the Wild second; both due
1 Feb 2027). Working title: "Same slug, different eyes".

**Question.** The same open-weight VLM slug on OpenRouter is served by several providers.
Do the answers differ by provider, beyond each provider's own run-to-run noise, and
mostly on fine-grained tasks (text reading, chart numbers, box grounding)?

**Models.** Qwen3-VL 235B-A22B, 30B-A3B, 8B (`configs/*.toml` [models]), each request
pinned to one provider with `provider.order=[name]`, `allow_fallbacks=false`.

**Benchmarks.** OCRBench, TextVQA, ChartQA, RefCOCO (IoU >= 0.5), MMStar, plus
construction-labelled canaries. All scored automatically from the benchmarks' answers.

**Main outcome.** Excess disagreement per item = cross-provider disagreement minus
same-provider repeat disagreement (see `src/vpd/analysis.py`, `prereg/prereg_pilot.md`).

## Hard constraints (from the author)

- Solo author. No human labelling of any kind.
- No GPU. Everything runs through the OpenRouter API on a laptop.
- Total budget about $40 of OpenRouter credit. Pilot about $2, main study about $10-15.
- No overlap with the author's earlier work (sycophancy, memory gates, steering,
  perturbed-math verification, medical-imaging shortcuts, trust calibration). Do not
  frame this as "trust calibration"; frame it as measurement validity of hosted VLM evaluations.

## Current state

- Code, tests (22 passing) and the mock pipeline run end to end (`make test`, `make pilot-mock`).
- NOT yet done: `make inspect` (benchmark column names were written from dataset cards
  and never checked), `make endpoints` (provider lists come from Dec 2026 pages and may
  have changed; "small" had one provider), `make items`, `make canaries`, the box-format
  check, filling the TODOs in `prereg/prereg_pilot.md`, `make freeze`, the `vlm-prereg-pilot` tag,
  and the real pilot.

## How to work here

```bash
make test         # offline
make pilot-mock   # offline end to end
make inspect      # benchmark columns (Hugging Face)
make endpoints    # providers per model (free)
make items canaries
python scripts/check_box_format.py --endpoint large@DeepInfra   # ~$0.01
make freeze
make pilot        # paid; asks before each stage
```

Layout: `src/vpd/` package, `pilot_experiments/` stages 00-06, `configs/`, `prereg/`,
`prompts/` (frozen by `prompts/MANIFEST.json`), `data/items/` (frozen item lists,
committed), `data/endpoints/` (provider snapshots, committed), `results/<run>/`.

## Rules

- Never commit `.env`, `cache/`, `data/images/` or `data/canaries/`. Never put API keys in
  chat, code, commits or logs.
- No paid call without the author's explicit go-ahead. `03_run.py` asks before spending;
  do not add `--yes` on the author's behalf.
- The pre-registration is frozen once tagged `vlm-prereg-pilot` (the older `prereg-pilot` tag
  belongs to the shelved provenance project; leave it alone). Later changes go in its
  Deviations section with date and reason; prompt edits require `make freeze` and a deviation.
- Keep seeds (pilot 1729, main 2027). Pilot items are excluded from the main sample.
- Report a "provider effect", never a "quantization effect".
- Re-check provider lists (`make endpoints`) on every day with paid calls.
- Literature claims must be checked against the cited papers before they go in the paper.
- Commit messages end with the attribution lines the system asks for.
