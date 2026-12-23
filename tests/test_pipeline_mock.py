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
    h2 = summary["pairs"]["large: ProvA vs ProvB"]["pilot_H2_fine_minus_mmstar"]
    assert h2["diff"] == h2["diff"]  # MMStar pairs present, so H2 is defined
    assert (res / "GATE_REPORT.md").read_text().startswith("# Pilot gate:")


def _row(ep, item, cond, rep, parsed, served=None):
    prov = ep.split("@", 1)[1]
    return {"endpoint": ep, "item_id": item, "condition": cond, "repeat": rep, "parsed": parsed, "text": parsed,
            "correct": True, "provider_requested": prov, "provider_served": served or prov, "error": None}


def test_mismatched_replies_dropped_and_small_not_paired():
    sys.path.insert(0, str(ROOT / "src"))
    from vpd.analysis import analyse
    items = [{"item_id": "i1", "benchmark": "ocrbench", "task": "ocr"}]
    rows = [_row("large@P", "i1", "A1", 0, "abc"), _row("large@P", "i1", "A2", 1, "abc"),
            _row("large@Q", "i1", "A1", 0, "xyz", served="Other"),  # wrong provider served it
            _row("large@Q", "i1", "A2", 1, "abc"),
            _row("small@P", "i1", "A1", 0, "abc"), _row("small@Q", "i1", "A1", 0, "abc"),
            _row("small@P", "i1", "A2", 1, "abc"), _row("small@Q", "i1", "A2", 1, "abc")]
    s = analyse(rows, items, [], n_boot=200, pair_models=["large", "mid"])
    assert list(s["pairs"]) == ["large: P vs Q"]          # small forms no pair
    assert s["pairs"]["large: P vs Q"]["excess_by_benchmark"] == {}  # mismatched reply dropped, not imputed


def test_gate_ignores_unusable_endpoints():
    sys.path.insert(0, str(ROOT / "src"))
    from vpd.analysis import gate
    fine = {"ocrbench": {"n": 100, "excess": 0.10}}
    summary = {
        "pairs": {"mid: A vs B": {"endpoints": ["mid@A", "mid@B"], "excess_by_benchmark": fine},
                  "large: A vs C": {"endpoints": ["large@A", "large@C"],
                                    "excess_by_benchmark": {"ocrbench": {"n": 100, "excess": 0.0}}}},
        "canaries": {"mid@B": {"n_easy": 30, "easy_acc": 0.10}, "large@A": {"n_easy": 30, "easy_acc": 1.0}},
        "health": {"mid@A": {"usable": True}, "mid@B": {"usable": False},
                   "large@A": {"usable": True}, "large@C": {"usable": True}},
    }
    d = gate(summary, 0.02, 0.90)
    assert d["decision"] == "NO-GO" and d["excluded_pairs"] == ["mid: A vs B"]
    summary["health"]["mid@B"]["usable"] = True
    assert gate(summary, 0.02, 0.90)["decision"] == "GO"
