# pilot_experiments/

Numbered stages; `run_pilot.sh` runs them in order. The same scripts run the main
study with `--config configs/main.toml`.

| Stage | Script | API cost |
|---|---|---|
| 0 | `00_snapshot_endpoints.py` — providers per model today | free |
| 1 | `01_build_items.py` — sample benchmarks, freeze item list | free (downloads) |
| 2 | `02_make_canaries.py` — render canaries, freeze list | free |
| 3 | `03_run.py --condition A1` (A2, A3, ...) — pinned requests | paid, asks first |
| 4 | `04_score.py` — score against benchmark answers | free |
| 5 | `05_analyze.py` — excess disagreement, H1-H4, health | free |
| 6 | `06_check_gate.py` — go/no-go vs the pre-registration | free |

Every script takes `--mock` (fixture items, fake replies, separate cache and results)
and `--yes` (skip the spend prompt).
