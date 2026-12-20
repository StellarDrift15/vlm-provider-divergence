#!/usr/bin/env bash
# Whole pilot in order. Usage:
#   bash pilot_experiments/run_pilot.sh --mock   # offline, fixture items, fake replies, no spend
#   bash pilot_experiments/run_pilot.sh          # real; asks before each paid stage
#   CONFIG=configs/main.toml bash pilot_experiments/run_pilot.sh   # main study (after GO)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CONFIG=${CONFIG:-configs/pilot.toml}
FLAGS=("--config" "$CONFIG" "$@")

$PY scripts/freeze_prompts.py --check
$PY pilot_experiments/00_snapshot_endpoints.py "${FLAGS[@]}"
$PY pilot_experiments/01_build_items.py "${FLAGS[@]}"
$PY pilot_experiments/02_make_canaries.py "${FLAGS[@]}"
for COND in $($PY -c "import tomllib,sys; print(' '.join(tomllib.load(open('$CONFIG','rb'))['conditions']['run']))"); do
  $PY pilot_experiments/03_run.py --condition "$COND" "${FLAGS[@]}"
done
$PY pilot_experiments/04_score.py "${FLAGS[@]}"
$PY pilot_experiments/05_analyze.py "${FLAGS[@]}"
$PY pilot_experiments/06_check_gate.py "${FLAGS[@]}"
