"""Follow-up tests J, B, L, K and M end to end with fake replies, next to mock earlier studies."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("OPENROUTER_API_KEY", None)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_mock_end_to_end():
    names = {"main": "fumaintest", "textonly": "futexttest", "followup": "futest"}
    cfgs = {k: ROOT / "tests" / f"_{v}_tmp.toml" for k, v in names.items()}
    for k, p in cfgs.items():
        s = (ROOT / "configs" / f"{k}.toml").read_text().replace(f'name = "{k}"', f'name = "{names[k]}"', 1)
        s = s.replace('image_run = "main"', 'image_run = "fumaintest"').replace('text_run = "textonly"', 'text_run = "futexttest"')
        p.write_text(s.replace("n_boot = 10000", "n_boot = 100"))
    flag = {k: ["--config", str(p.relative_to(ROOT)), "--mock"] for k, p in cfgs.items()}
    ex = "pilot_experiments/"

    def ok(script, which, *extra):
        r = _run(ex + script, *extra, *flag[which])
        assert r.returncode == 0, r.stdout + r.stderr
        return r
    try:
        ok("01_build_items.py", "main")
        for c in ("A1", "A2"):
            ok("03_run.py", "main", "--condition", c)
        ok("04_score.py", "main")
        ok("07_textonly_items.py", "textonly")
        for c in ("T1", "T2"):
            ok("03_run.py", "textonly", "--condition", c)
        ok("08_textonly_analyze.py", "textonly")
        assert _run(ex + "03_run.py", "--condition", "S1", *flag["main"]).returncode != 0              # wrong config
        assert _run(ex + "03_run.py", "--condition", "A1", *flag["followup"]).returncode != 0
        for c in ("U1", "S1", "L1", "S2", "L2"):
            ok("03_run.py", "followup", "--condition", c)
        early = _run(ex + "09_followup_analyze.py", "--test", "J", *flag["followup"])
        assert early.returncode != 0 and "U2 is incomplete" in early.stderr
        ok("03_run.py", "followup", "--condition", "U2")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda t: ok("09_followup_analyze.py", "followup", "--test", t), "JBLK"))
        res = ROOT / "results" / "futest_mock"
        J, B, L, K = (json.loads((res / f"{t}.json").read_text()) for t in "JBLK")
        qwen = {"large@ProvA vs ProvB", "mid@ProvA vs ProvC"}
        assert set(J["pairs"]) == qwen < set(L["pairs"]) and len(L["pairs"]) == 5
        assert all(v["chartqa"]["n"] > 0 and "both" in v["chartqa"] and "both" not in v["textvqa"] for v in J["pairs"].values())
        assert B["endpoints"] == ["gemma@ProvA", "gemma@ProvA/turbo"] and B["excess"]["n"] > 0
        assert set(L["L-H1"]["confirmatory"]) == qwen and all(v["lost_to_unread"] == 0 for v in L["pairs"].values())
        assert len(K["pairs"]) == 4 and all(v["reword_excess"]["n"] > 0 for v in K["pairs"].values())
        assert all((res / f"{t}.md").read_text().startswith("# Follow-up test") for t in "JBLK")
        ok("11_judge.py", "followup", "run")
        assert _run(ex + "11_judge.py", "analyze", *flag["followup"]).returncode != 0        # author check not done yet
        ok("11_judge.py", "followup", "analyze", "--no-author-check")
        assert len(json.loads((res / "M.json").read_text())["pairs"]) == 5
    finally:
        for p in cfgs.values():
            p.unlink(missing_ok=True)
        for n in names.values():
            for d in ("results", "data/images/fixture", "data/images", "data/canaries", "data/text"):
                shutil.rmtree(ROOT / d / f"{n}_mock", ignore_errors=True)
            for p in (ROOT / "data" / "items").glob(f"{n}_mock*.jsonl"):
                p.unlink()
