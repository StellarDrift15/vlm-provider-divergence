"""Text-only control: requests without an image, timing and freeze checks, the paired
image-minus-text analysis, and a mock end-to-end run next to a mock image arm."""

import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import conditions, prompts, stats  # noqa: E402
from vpd import textonly as tx  # noqa: E402
from vpd.analysis import pair_excess  # noqa: E402
from vpd.config import load_config  # noqa: E402
from vpd.openrouter import Client  # noqa: E402

CFG = load_config("configs/textonly.toml")
ITEM = {"item_id": "chartqa_1", "benchmark": "chartqa", "task": "chart", "question": "How {many}?",
        "answers": ["14"], "context": "a,b\n1,{x}", "group": "g"}


def test_config_matches_main_study():
    main = load_config("configs/main.toml")
    for k in ("seed", "temperature", "concurrency"):
        assert CFG["run"][k] == main["run"][k]
    assert all(main["run"]["max_tokens"][k] == v for k, v in CFG["run"]["max_tokens"].items())
    assert CFG["models"] == {k: v for k, v in main["models"].items() if k != "small"}
    assert CFG["providers"] == {k: v for k, v in main["providers"].items() if k != "small"}
    assert CFG["provider_tags"] == main["provider_tags"] and CFG["request_extra"] == main["request_extra"]
    for k in ("confirmatory_models", "replication_models"):
        assert CFG["analysis"][k] == main["analysis"][k]
    assert all(main["prices"][k] == v for k, v in CFG["prices"].items())


def test_prompt_ends_like_the_image_prompt():
    for task in ("chart", "vqa"):
        it = {**ITEM, "task": task}
        text = tx.render_prompt(it)
        assert text.endswith("\n\n" + conditions.render_prompt(it)) and it["context"] in text
    assert prompts.verify_all() == []


def test_text_request_has_no_image_and_its_own_key(tmp_path):
    reqs = tx.build(CFG, "T1", [ITEM])
    assert len(reqs) == 9 and {r.repeat for r in reqs} == {0}
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite", seed=2027)
    r = next(r for r in reqs if r.endpoint == "gemma@DeepInfra")
    body = c.build_body(r)
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": tx.render_prompt(ITEM)}]}]
    assert body["provider"] == {"order": ["deepinfra/fp8"], "allow_fallbacks": False}
    assert body["reasoning"] == {"enabled": False} and body["temperature"] == 0.0 and body["max_tokens"] == 32
    keys = {c.key(x) for cond in tx.CONDITIONS for x in tx.build(CFG, cond, [ITEM])}
    assert len(keys) == 18                                  # T2 never reuses a T1 reply
    r.image_format = "png"
    with pytest.raises(ValueError):                         # a lost image path must not pass as text-only
        c.build_body(r)


def test_timing_rules():
    t0 = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
    f = lambda t1, own, h: tx.timing_problems(CFG, "T2", t1, own, t0 + timedelta(hours=h))  # noqa: E731
    assert f([], [], 0)[0] and f([t0], [], 2.4)[0]
    assert f([t0, t0 + timedelta(hours=1)], [], 2.6) == ([], [])        # counted from the first T1 reply
    assert f([t0], [], 4.1)[0] == [] and "Deviations" in f([t0], [], 4.1)[1][0]
    assert f([t0], [t0 + timedelta(hours=3)], 6) == ([], [])            # filling in failed T2 calls
    assert "Deviations" in f([t0], [t0], 25)[1][0]


def test_freeze_check(monkeypatch):
    text = (ROOT / tx.PREREG).read_text()
    monkeypatch.setattr(tx, "_git", lambda *a: None)
    assert "not frozen" in tx.prereg_problem()
    monkeypatch.setattr(tx, "_git", lambda *a: text.split("\n## Deviations")[0] + "\n## Deviations\n\nother")
    assert tx.prereg_problem() is None
    monkeypatch.setattr(tx, "_git", lambda *a: "changed " + text)
    assert "changed after tag" in tx.prereg_problem()


def test_pinned_reads_the_exact_endpoint():
    q = tx.pinned(CFG, json.loads((ROOT / CFG["textonly"]["image_snapshot"]).read_text()))
    assert len(q) == 9 and set(q.values()) == {"fp8"}       # not DeepInfra's fp4 Gemma endpoint


def test_match_chart_needs_exactly_one():
    it = {**ITEM, "meta": {"type": "human_test"}, "question": "q"}
    row = {"imgname": "7.png", "query": "q", "label": "14"}
    assert tx.match_chart(it, {"human_test": [row, dict(row)]}) == "7"
    for ann in ([], [row, {**row, "imgname": "8.png"}]):
        with pytest.raises(ValueError):
            tx.match_chart(it, {"human_test": ann})
    assert tx.clean_text("a,b\r\n1,2\r\n") == "a,b\n1,2"


def _rows(conds, texts):
    """texts: {endpoint: (first replies, second replies)}, one character per item."""
    return [{"condition": c, "run_tag": "", "repeat": rep, "endpoint": ep, "item_id": f"i{k}", "error": None,
             "provider_requested": "x", "provider_served": "x", "text": t, "parsed": t, "correct": int(t == "a")}
            for ep, two in texts.items() for rep, (c, s) in enumerate(zip(conds, two)) for k, t in enumerate(s)]


def test_paired_excess_by_hand():
    items = {f"i{k}": {"item_id": f"i{k}", "benchmark": "textvqa", "task": "vqa", "group": str(k // 2)} for k in range(4)}
    image = tx.arm_index(_rows(("A1", "A2"), {"m@P": ("aaaa", "aaaa"), "m@Q": ("bbba", "abba")}), "A1", "A2")
    text_rows = _rows(("T1", "T2"), {"m@P": ("aaaa", "aaaa"), "m@Q": ("baaa", "baaa")})
    text_rows[-1]["error"] = "HTTP 429"                     # item i3 has no Q repeat: not in the text arm
    text = tx.arm_index(text_rows, "T1", "T2")
    xi, xt = (tx.item_excess(x, items, "m@P", "m@Q") for x in (image, text))
    assert xi == {"i0": 0.5, "i1": 1.0, "i2": 1.0, "i3": 0.0} and xt == {"i0": 1.0, "i1": 0.0, "i2": 0.0}
    assert list(xi.values()) == pair_excess(image, items, "m", "P", "Q", ("textvqa",))["textvqa"]   # same measure
    r = tx.analyse_pair(text, image, items, "m@P", "m@Q", 0.02, 200, 1)["textvqa"]
    assert r["image_minus_text"]["n"] == 3 and math.isclose(r["image_minus_text"]["excess"], 0.5)
    assert r["text_excess_by_group"]["n_groups"] == 2


def test_hypotheses_holm_and_exclusion():
    def pair(m, p, q, p1, p2):
        t = lambda v: {"p_one_sided": v, "n": 5}  # noqa: E731
        return {"endpoints": [f"{m}@{p}", f"{m}@{q}"], "chartqa": {"text_excess": t(p1), "image_minus_text": t(p2),
                                                                   "text_excess_negligible": {"equivalent": False}}}
    pairs = {"large: P vs Q": pair("large", "P", "Q", 0.03, 0.001), "mid: P vs R": pair("mid", "P", "R", 0.04, 0.9)}
    fam = {"confirmatory": ["large", "mid"]}
    h = tx.hypotheses(pairs, fam, {})["confirmatory"]
    assert h["large: P vs Q"]["T-H1_holm_p"] == stats.holm({"a": 0.03, "b": 0.04})["a"] == 0.06
    assert not h["large: P vs Q"]["T-H1_supported"] and h["large: P vs Q"]["T-H2_supported"]
    assert h["large: P vs Q"]["conclusion"] == tx.CONCLUSION[(False, True)]
    assert h["mid: P vs R"]["conclusion"] == "inconclusive"
    alone = tx.hypotheses(pairs, fam, {"mid@R": "unusable"})["confirmatory"]
    assert set(alone) == {"large: P vs Q"} and alone["large: P vs Q"]["T-H1_supported"]


def _run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("OPENROUTER_API_KEY", None)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_mock_end_to_end():
    names = {"main": "txmaintest", "textonly": "txtest"}
    cfgs = {k: ROOT / "tests" / f"_{v}_tmp.toml" for k, v in names.items()}
    for k, p in cfgs.items():
        s = (ROOT / "configs" / f"{k}.toml").read_text().replace(f'name = "{k}"', f'name = "{names[k]}"', 1)
        p.write_text(s.replace('image_run = "main"', 'image_run = "txmaintest"').replace("n_boot = 10000", "n_boot = 200"))
    flag = {k: ["--config", str(p.relative_to(ROOT)), "--mock"] for k, p in cfgs.items()}
    ex = "pilot_experiments/"

    def ok(script, which, *extra):
        r = _run(ex + script, *extra, *flag[which])
        assert r.returncode == 0, r.stderr
        return r
    try:
        ok("01_build_items.py", "main")
        for c in ("A1", "A2"):
            ok("03_run.py", "main", "--condition", c)
        ok("04_score.py", "main")
        ok("07_textonly_items.py", "textonly")
        assert _run(ex + "03_run.py", "--condition", "T1", *flag["main"]).returncode != 0      # wrong config
        assert _run(ex + "03_run.py", "--condition", "A1", *flag["textonly"]).returncode != 0
        ok("03_run.py", "textonly", "--condition", "T1")
        early = _run(ex + "08_textonly_analyze.py", *flag["textonly"])
        assert early.returncode != 0 and "after T2" in early.stderr                            # no early look
        ok("03_run.py", "textonly", "--condition", "T2")
        ok("08_textonly_analyze.py", "textonly")
        res = ROOT / "results" / "txtest_mock"
        s = json.loads((res / "summary.json").read_text())
        assert set(s["hypotheses_chartqa"]["confirmatory"]) == {"large: ProvA vs ProvB", "mid: ProvA vs ProvC"}
        assert len(s["hypotheses_chartqa"]["replication"]) == 3
        assert s["pairs"]["large: ProvA vs ProvB"]["chartqa"]["image_minus_text"]["n"] == s["n_items"]["chartqa"] > 0
        assert "image minus text" in (res / "SUMMARY.md").read_text()
        listed = json.loads((ROOT / "data" / "items" / "txtest_mock.jsonl").read_text().splitlines()[0])
        assert set(listed) == {"item_id", "benchmark", "group", "n_chars", "text_sha256"}      # no source text
    finally:
        for p in cfgs.values():
            p.unlink(missing_ok=True)
        for n in names.values():
            for d in ("results", "data/images/fixture", "data/images", "data/canaries", "data/text"):
                shutil.rmtree(ROOT / d / f"{n}_mock", ignore_errors=True)
            for p in (ROOT / "data" / "items").glob(f"{n}_mock*.jsonl"):
                p.unlink()
