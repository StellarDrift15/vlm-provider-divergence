# RUNBOOK: exact steps for the VLM provider-divergence study

Written 2026-12-21 for agents (Cursor, Claude Code, subagents) working in this repo.
Read `CLAUDE.md` first for the project's purpose and rules; this file is the ordered
list of what to run, what to check, and when to stop and ask the author.

Author: Ritvij Sharma (solo). Repo: `StellarDrift15/vlm-provider-divergence`.
Deadline: ICLR 2027 workshops, 1 Feb 2027.

---

## 0. Rules every agent follows

1. **No paid call without the author's explicit "yes" in chat for that step.** Paid
   steps are marked **[PAID]** below. `03_run.py` and the box check ask y/N before
   spending; never pass `--yes`, never pipe `yes |`, never answer the prompt yourself.
2. **Never read, print, log or commit the API key.** It lives only in `.env`
   (gitignored). Load it with `set -a; source .env; set +a`. Never `cat .env`.
3. **Never commit** `.env`, `cache/`, `data/images/`, `data/canaries/`,
   `results/*_mock/`. Do commit `data/items/*.jsonl` (non-mock),
   `data/endpoints/*.json`, and `results/<run>/` after a real run.
4. **The pre-registration is frozen once tagged.** After the tag `vlm-prereg-pilot`
   exists, do not edit `prereg/prereg_pilot.md` except its `## Deviations` section
   (dated entry + reason). Same for `prereg/prereg_main.md` and `vlm-prereg-main`.
   The old tag `prereg-pilot` belongs to the shelved provenance project: leave it alone.
5. **Prompts are frozen by `prompts/MANIFEST.json`.** Editing a prompt needs
   `make freeze` and a Deviations entry. Stages refuse to run if prompts drift.
6. **Seeds:** pilot 1729, main 2027. Never change them. Pilot items are excluded from
   the main sample (`exclude_items_from` in `configs/main.toml`).
7. **Wording:** report a "provider effect", never a "quantization effect". Do not
   frame the paper as "trust calibration"; frame it as measurement validity of hosted
   VLM evaluations.
8. **Python 3.11+.** System python on the author's Mac is 3.9; use `.venv`
   (Python 3.12). Run `source .venv/bin/activate` or prefix `PY=.venv/bin/python`.
9. **Stop and report** (do not improvise a fix) when: a check below fails, a command
   would spend money, git wants to overwrite local changes, or results look odd
   (e.g. an endpoint with >20% errors, accuracy near 0, all answers identical).
10. Commit messages end with the attribution lines the author's tooling requires.

---

## 1. Where things stand (as of 2026-12-21)

Done:
- Code, 24 offline tests, mock pipeline end to end.
- `make inspect`: all five benchmarks load; column mapping matches `src/vpd/benchmarks.py`.
- `make endpoints`: snapshot `data/endpoints/2026-12-20.json` (committed locally, `5f4eeb4`).
  - large: DeepInfra fp8, Parasail fp8
  - mid: DeepInfra fp8, SiliconFlow fp8 (SiliconFlow was degraded: status -5)
  - small: Parasail bf16 only (no cross-provider pair)
- RefCOCO converter confirmed: box prompt uses the referring expression from `answer`.
- `make items` → `data/items/pilot.jsonl` (500 items); `make canaries` →
  `data/items/pilot_canaries.jsonl` (100, 30 easy). Canary font is Pillow's scalable
  default (Pillow ≥ 10.1), so font sizes are honoured.
- Decisions taken by the author (written into the prereg via `prereg-health.patch`):
  - small model = noise floor + canaries only; excluded from H1–H3 and the excess gate.
  - endpoint with >20% errors or provider mismatches over its pilot calls cannot
    support a GO and its pair drops from H1–H3; missing replies are not imputed.
  - code: gate now ignores unusable endpoints; replies served by a different provider
    than requested are dropped from analysis.

Possibly not done yet (check with `git log --oneline -5` and `git status`):
- applying `prereg-health.patch` and committing it with the two item files;
- pushing `vlm-pivot` / `main`.

Open TODO in the prereg: **box format** (`Box convention: rel1000 (TODO ...)`).

---

## 2. Pilot: finish the pre-registration

### 2.1 Sync and verify (free)

```bash
git status                      # must be clean apart from known untracked files
git log --oneline -5
source .venv/bin/activate
make test                       # expect 24 passed
python scripts/freeze_prompts.py --check
```

If `prereg-health.patch` is not applied yet:

```bash
git apply --check prereg-health.patch && git apply prereg-health.patch
make test                       # 24 passed
git add prereg/prereg_pilot.md src/vpd/analysis.py tests/test_pipeline_mock.py \
        data/items/pilot.jsonl data/items/pilot_canaries.jsonl
git commit -m "Prereg: provider roles, endpoint-health rule; gate excludes unusable endpoints"
```

Check: `grep -n "TODO" prereg/prereg_pilot.md` should show only the box-format line.

### 2.2 Box-format check **[PAID, ~$0.01]** — ask the author first

```bash
set -a; source .env; set +a
python scripts/check_box_format.py --endpoint large@DeepInfra
```

It scores 5 RefCOCO items under `rel1000`, `rel1`, `abs_sent`.
- If `rel1000` clearly wins (mean IoU well above the others): keep
  `box_format = "rel1000"` in both configs.
- If another wins: set it in `configs/pilot.toml` and `configs/main.toml` `[run].box_format`.
- If all are near zero: **stop and report** (prompt or parser problem).

Then edit the prereg line to remove the TODO, e.g.
`Box convention: rel1000 (checked 2026-12-XX on 5 items, large@DeepInfra, mean IoU X vs Y vs Z).`
Paste the script's printed table into the commit message or a note.

### 2.3 Freeze and tag (free)

```bash
grep -n "TODO" prereg/prereg_pilot.md      # must print nothing
make freeze
git add -A prereg configs prompts/MANIFEST.json
git status                                 # nothing secret, no images, no cache
git commit -m "Freeze pilot pre-registration"
git tag vlm-prereg-pilot
git push origin HEAD
git push origin vlm-prereg-pilot
```

From here on the pilot prereg is frozen (rule 4).

---

## 3. Pilot run

### 3.1 Same-day endpoint check (free, needs key)

```bash
set -a; source .env; set +a
make endpoints
git add data/endpoints/$(date +%F).json && git commit -m "Endpoint snapshot for pilot run day"
```

Compare with `2026-12-20.json`. If a provider disappeared, a quantization changed,
or a new provider appeared: **stop and report**; any change goes in Deviations
before spending. If mid@SiliconFlow is still degraded, run anyway: the health rule
in the prereg handles it.

### 3.2 Run the pilot **[PAID, ~$2; hard caps 7,000 calls / $4]** — author approves each stage

```bash
make pilot
```

What it does (`pilot_experiments/run_pilot.sh`):
1. prompt-manifest check; endpoint snapshot; rebuild items and canaries
   (deterministic: afterwards `git diff data/items/` must be empty, else stop);
2. `03_run.py --condition A1`, then `A2`, then `A3`: each prints the number of
   uncached calls and an estimated cost and asks y/N;
3. `04_score.py`, `05_analyze.py`, `06_check_gate.py` (free).

Interrupted? Re-run `make pilot`: cached replies are free; only missing calls cost.
To redo only analysis: `make analyze` (free).

Outputs in `results/pilot/`: `responses/A1.jsonl`, `A2.jsonl`, `A3.jsonl`,
`summary.json`, `gate.json`, `GATE_REPORT.md`.

### 3.3 Check the run before believing it (free)

Open `results/pilot/GATE_REPORT.md` and check, reporting each to the author:
- Endpoint health table: errors, provider mismatches, `usable`. Any endpoint unusable?
- Accuracy per endpoint per benchmark (`summary.json` → `accuracy_A1`): roughly
  sensible (not ~0, not identical across very different tasks).
- Spot-read 5 raw replies per benchmark from `responses/A1.jsonl` for parse errors.
- Easy-canary accuracy per endpoint.
- Total spend (sum of reported `cost` in responses).

Then commit:

```bash
git add results/pilot
git commit -m "Pilot results: <GO|NO-GO>"
git push origin HEAD
```

---

## 4. After the pilot

### 4a. If GO → main study

1. **Write `prereg/prereg_main.md`** (agent drafts, author approves every line).
   Base it on `prereg_pilot.md`. It must state:
   - H1 confirmatory: mean excess > 0 pooled over OCRBench, TextVQA, ChartQA, RefCOCO,
     one-sided paired bootstrap (10,000) per usable pair, alpha 0.05, Holm across pairs.
   - H2: fine-grained excess > MMStar excess (difference-in-differences bootstrap).
   - H3: RefCOCO largest; per-benchmark exact McNemar, Holm within pair.
   - H4 descriptive: canaries, smallest legible font per endpoint, billed tokens.
   - Equivalence: TOST ±2 points for pairs without divergence.
   - Controls: A4 blank image (100/benchmark), A5 JPEG q95 vs PNG (150/benchmark),
     A6 drift rerun ~3 weeks later (50/benchmark + 50 canaries) with `--run-tag`.
   - Sample sizes from `configs/main.toml`, seed 2027, pilot items excluded.
   - Which pairs are in scope, based on the pilot's endpoint health (decide with the author).
   - The pilot effect sizes, labelled as estimates, not confirmations.
   - Budget: ~25,000 calls, ~$10–15; caps 30,000 calls / $20.
2. Free prep with the main config:
   ```bash
   CONFIG=configs/main.toml make endpoints
   CONFIG=configs/main.toml make items        # check no item_id overlaps pilot.jsonl
   CONFIG=configs/main.toml make canaries
   ```
   Commit `data/items/main.jsonl`, `data/items/main_canaries.jsonl`, the snapshot.
3. Freeze, commit, `git tag vlm-prereg-main`, push tag.
4. **[PAID, ~$10–15]** with approval of each stage:
   ```bash
   CONFIG=configs/main.toml bash pilot_experiments/run_pilot.sh
   ```
   Runs A1–A5, then scoring, analysis, report. Check as in 3.3; commit `results/main/`.
5. **Drift rerun A6 [PAID, small]**, about 3 weeks after step 4 (target mid-January;
   must finish before ~25 Jan to leave writing time):
   ```bash
   CONFIG=configs/main.toml make endpoints
   python pilot_experiments/03_run.py --config configs/main.toml --condition A6 --run-tag drift-YYYYMMDD
   CONFIG=configs/main.toml make analyze
   ```

### 4b. If NO-GO → fallback study

The prereg's fallback: a **cost-matched resolution study** reusing this harness — do
rankings of cheap API VLMs change when compared at equal image-token spend? This needs
a new config, a new prereg (`prereg_fallback.md`, tag `vlm-prereg-fallback`) and the
author's design decisions (which models, which resolutions, budget). **Stop and ask
the author before writing any of it.** The NO-GO pilot itself is still a reportable
result (with TOST equivalence per pair).

### 4c. Text-only control (after its prereg is tagged `vlm-prereg-textonly`)

**Done 2026-12-25 (UTC).** Results: `results/textonly/SUMMARY.md`. The prereg allows one
analysis, so do not collect T1 or T2 again.

Free, once per machine (rebuilds the texts and checks them against the frozen hashes):

```
python pilot_experiments/07_textonly_items.py --config configs/textonly.toml
```

**[PAID, ~$0.60 each]** The author runs T1, then the same lines with `T2` 2.5 to 4 hours after
T1 started. Take the snapshot before both: the UTC day may have changed.

```
python pilot_experiments/00_snapshot_endpoints.py --config configs/main.toml
caffeinate -i python pilot_experiments/03_run.py --config configs/textonly.toml --condition T1
```

Then redact the account ID from error messages and run the analysis once (free):

```
python pilot_experiments/08_textonly_analyze.py --config configs/textonly.toml
```

### 4d. Follow-up tests J, K, B, L, M and N (after their prereg is tagged `vlm-prereg-followup`)

**[PAID, about $10 in total]** The author runs these. Each stage asks before it spends. Take the
snapshot first on every UTC day with paid calls.

```
[ -f data/endpoints/$(date -u +%F).json ] || python pilot_experiments/00_snapshot_endpoints.py --config configs/main.toml
# session 1 (S1 = K0, K1, K2 and B1 mixed)
for c in S1 L1; do caffeinate -i python pilot_experiments/03_run.py --config configs/followup.toml --condition $c || break; done
# session 2: S2 (K0b and B2 mixed) starts 2.5 to 4 hours after S1 started, and L2 2.5 to 4 hours after L1 started
for c in S2 L2; do caffeinate -i python pilot_experiments/03_run.py --config configs/followup.toml --condition $c || break; done
# any time after the tag
for c in U1 U2; do caffeinate -i python pilot_experiments/03_run.py --config configs/followup.toml --condition $c || break; done
python pilot_experiments/11_judge.py --config configs/followup.toml run
python pilot_experiments/11_judge.py --config configs/followup.toml retry     # empty or cut-off judge replies (Deviations 2026-12-27)
```

Author check (free, optional). Do it before analysing M, and do not open `key.json`:

```
python pilot_experiments/10_handcheck.py --config configs/followup.toml make      # then open data/handcheck/check.html
python pilot_experiments/10_handcheck.py --config configs/followup.toml analyze ~/Downloads/author_labels.csv
python pilot_experiments/10_handcheck.py --config configs/followup.toml make-second   # blank page for the second rater (Deviations 2026-12-28)
python pilot_experiments/10_handcheck.py --config configs/followup.toml analyze-second ~/Downloads/second_labels.csv
```

Then redact the account ID from error messages and analyse each test once (free):

```
python pilot_experiments/09_followup_analyze.py --config configs/followup.toml --test J   # then B, L, K
python pilot_experiments/11_judge.py --config configs/followup.toml analyze               # M; --no-author-check if N was skipped, --no-second-rater if only the author labelled
```

---

## 5. Paper (after results exist)

- Venue: ICLR 2027 workshops (SciEval / Science of Evaluation first, Agents in the Wild
  second), due 1 Feb 2027. Check each workshop's page for page limit and template.
- Literature: `docs/STUDY_DESIGN.md` lists text-only cross-provider studies found in a
  December 2026 scan. **Not all were read in full.** Read each paper before citing it;
  verify every DOI/arXiv ID; re-search arXiv in the submission week for new
  image-benchmark provider studies.
- Every number in the paper must come from `results/*/summary.json` or `gate.json`.
- Report endpoint snapshots and any provider drift between run days.

---

## 6. Budget ledger (keep updated)

| step | est. | actual | date |
|---|---|---|---|
| box check | $0.01 | $0.0005 | 2026-12-22 |
| pilot A1–A3 | ~$2 (cap $4) | $0.731 | 2026-12-22 |
| Gemma probes (reasoning) | <$0.01 | $0.0024 | 2026-12-22 |
| main day 1 (A1–A5, A7) | $10.45 (cap $20 per stage) | $6.91 | 2026-12-23 |
| main A2b (day-apart repeat) | $4.22 | $2.76 | 2026-12-24 |
| retry of gemma@Featherless A3–A5 | ~$0.06 | $0.02 | 2026-12-24/25 |
| text-only T1 + T2 | ~$1.15 | $0.57 | 2026-12-25 |
| drift A6 | dropped | – | |
| test calls to `deepinfra/turbo` | <$0.01 | $0.0001 | 2026-12-25 |
| test calls to the two judges (Mistral's first was rejected) | <$0.01 | $0.0004 | 2026-12-25 |
| follow-up S1 (K0, K1, K2, B1), with 39 retried calls | ~$1.95 | $2.01 | 2026-12-25/26 |
| follow-up S2 (K0b, B2) | ~$0.70 | $0.77 | 2026-12-26 |
| follow-up L1 + L2 | ~$2 | $1.01 | 2026-12-26 |
| follow-up J (U1 + U2) | ~$4.30 | $3.52 | 2026-12-26/27 |
| follow-up M, first run | ~$1 | $0.87 on saved replies; up to $1.35 more for 233 empty ones | 2026-12-27 |
| follow-up M, second try (151 of 237 still empty) | ~$0.40 (cap $1.10) | $0.21 on the 86 good replies; at most $0.88 with the empty ones | 2026-12-27 |
| **total so far** | ≤ $40 | $11.00 | 2026-12-25 |

## 7. Quick reference

| command | cost | purpose |
|---|---|---|
| `make test` | free | offline tests |
| `make pilot-mock` / `make clean-mock` | free | wiring check with fake replies |
| `make endpoints` | free (key) | provider snapshot |
| `make items` / `make canaries` | free | build frozen item lists |
| `make freeze` | free | hash prompts |
| `python scripts/check_box_format.py --endpoint large@DeepInfra` | ~$0.01 | box convention |
| `make pilot` | ~$2 | pilot A1–A3 + gate |
| `make analyze` | free | re-score and re-gate from cached responses |
| `CONFIG=configs/main.toml ...` | see §4a | main study |
