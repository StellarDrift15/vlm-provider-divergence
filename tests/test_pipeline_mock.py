"""End to end on fixture items with fake replies: every stage runs, reruns are free."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("OPENROUTER_API_KEY", None)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_mock_pilot_end_to_end():
    flags = ["--config", "configs/pilot.toml", "--mock"]
    for script in ["00_snapshot_endpoints.py", "01_build_items.py", "02_make_canaries.py"]:
        r = _run(f"pilot_experiments/{script}", *flags)
        assert r.returncode == 0, r.stderr
    for cond in ["A1", "A2", "A3"]:
        r = _run("pilot_experiments/03_run.py", "--condition", cond, *flags)
        assert r.returncode == 0, r.stderr
    again = _run("pilot_experiments/03_run.py", "--condition", "A1", *flags)
    assert "0 new calls" in again.stdout
    for script in ["04_score.py", "05_analyze.py", "06_check_gate.py"]:
        r = _run(f"pilot_experiments/{script}", *flags)
        assert r.returncode == 0, r.stderr
    res = ROOT / "results" / "pilot_mock"
    summary = json.loads((res / "summary.json").read_text())
    assert "large: ProvA vs ProvB" in summary["pairs"] and "mid: ProvA vs ProvC" in summary["pairs"]
    h2 = summary["pairs"]["large: ProvA vs ProvB"]["H2_fine_minus_mmstar"]
    assert h2["diff"] == h2["diff"]  # MMStar pairs present, so H2 is defined
    assert (res / "GATE_REPORT.md").read_text().startswith("# Pilot gate:")
