"""Main-study additions (MAIN_STUDY_SPEC section 2): conditions A2 "all", A2b, A7; the new
H2 (provider-aligned splits) and H3 (accuracy TOST) statistics; logprob parsing; and a
mock end-to-end run of the main design with A2b and A7."""

import json
import math
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import conditions, stats  # noqa: E402
from vpd.analysis import _index, split_records, split_test  # noqa: E402
from vpd.config import load_config  # noqa: E402
from vpd.openrouter import Client, first_token_logprobs  # noqa: E402


def _items(n_per=3):
    out = []
    for b, task in [("ocrbench", "ocr"), ("refcoco", "box"), ("mmstar", "mcq")]:
        for i in range(n_per):
            it = {"item_id": f"{b}_{i}", "benchmark": b, "task": task, "question": "q",
                  "image_path": "x.png", "image_sha256": f"sha{b}{i}", "sent_size": [100, 100],
                  "answers": ["A"]}
            if task == "box":
                it["bbox_norm"] = [0.1, 0.1, 0.5, 0.5]
            out.append(it)
    return out


def _cfg(**cond):
    cfg = load_config("configs/main.toml")
    cfg["conditions"] = {**cfg["conditions"], **cond}
    return cfg


# --------------------------------------------------------------------------- 2.1, 2.2, 2.4
def test_a2_all_matches_a1():
    items = _items()
    cfg = _cfg(a2_per_benchmark="all")
    a1 = conditions.build(cfg, "A1", items, [], "t")
    a2 = conditions.build(cfg, "A2", items, [], "t")
    assert len(a2) == len(a1) and {r.repeat for r in a2} == {1}
    assert conditions.per_bench("all", 5) == 10**9 and conditions.per_bench(7, 5) == 7
    assert conditions.per_bench(None, 5) == 5


def test_a2b_needs_tag_repeats_and_fresh_cache_key():
    items = _items()
    cfg = _cfg(a2_per_benchmark="all", a2b_per_benchmark="all")
    try:
        conditions.build(cfg, "A2b", items, [], "t")
        raise AssertionError("A2b without a run tag must refuse")
    except SystemExit:
        pass
    a2 = conditions.build(cfg, "A2", items, [], "t")
    a2b = conditions.build(cfg, "A2b", items, [], "t", run_tag="a2b-20270107")
    assert len(a2b) == len(a2) and {r.repeat for r in a2b} == {2}
    c = Client(mock=True, cache_path=ROOT / "cache" / "test_keys.sqlite")
    assert not {c.key(r) for r in a2} & {c.key(r) for r in a2b}
    (ROOT / "cache" / "test_keys.sqlite").unlink(missing_ok=True)


def test_a2b_24h_rule():
    now = datetime(2027, 1, 7, 12, tzinfo=timezone.utc)
    recent = [{"utc_time": (now - timedelta(hours=23)).isoformat()},
              {"utc_time": (now - timedelta(hours=30)).isoformat()}]
    assert "24 h" in conditions.a2b_gap_problem(recent, now)
    old = [{"utc_time": (now - timedelta(hours=25)).isoformat()}]
    assert conditions.a2b_gap_problem(old, now) is None
    assert "run A2 first" in conditions.a2b_gap_problem([], now)


def test_a7_only_listed_endpoints_fine_items_and_a1_keys_unchanged():
    items = _items()
    cfg = _cfg(a7_endpoints=["large@Parasail"], a7_top_logprobs=5)
    a7 = conditions.build(cfg, "A7", items, [], "t")
    assert {r.endpoint for r in a7} == {"large@Parasail"}
    assert {r.item_id.split("_")[0] for r in a7} == {"ocrbench", "refcoco"}   # no MMStar
    assert {r.top_logprobs for r in a7} == {5}
    a1 = conditions.build(cfg, "A1", items, [], "t")
    assert {r.top_logprobs for r in a1} == {0}
    c = Client(mock=True, cache_path=ROOT / "cache" / "test_keys.sqlite")
    a1_same = [r for r in a1 if r.endpoint == "large@Parasail" and r.item_id.startswith(("ocr", "ref"))]
    assert {c.key(r) for r in a1_same}.isdisjoint({c.key(r) for r in a7})
    assert "top_logprobs" not in a1[0].key_fields(False, 2027)   # earlier cache keys unchanged
    (ROOT / "cache" / "test_keys.sqlite").unlink(missing_ok=True)


def test_first_token_logprobs_parsing():
    choice = {"logprobs": {"content": [{"token": "B", "logprob": -0.1, "top_logprobs": [
        {"token": "C", "logprob": -2.6}, {"token": "B", "logprob": -0.1}, {"token": "A", "logprob": -4.0}]}]}}
    top, margin = first_token_logprobs(choice)
    assert top[0]["token"] == "B" and math.isclose(margin, 2.5)
    assert first_token_logprobs({"message": {}}) == (None, None)


# --------------------------------------------------------------------------- 2.5, 2.6, stats
def _four_rows(item, ep_p, ep_q, answers):
    rows = []
    for (ep, cond, rep), a in zip([(ep_p, "A1", 0), (ep_p, "A2", 1), (ep_q, "A1", 0), (ep_q, "A2", 1)], answers):
        prov = ep.split("@")[1]
        rows.append({"endpoint": ep, "item_id": item, "condition": cond, "repeat": rep, "run_tag": "",
                     "parsed": a, "text": a, "provider_requested": prov, "provider_served": prov, "error": None})
    return rows


def test_h2_split_share_aligned_vs_shuffled():
    rng = random.Random(0)
    n = 600
    items = [{"item_id": f"i{i}", "benchmark": "ocrbench", "task": "ocr"} for i in range(n)]
    aligned, shuffled = [], []
    for i in range(n):
        x, y = f"x{i}", f"y{i}"
        aligned += _four_rows(f"i{i}", "m@P", "m@Q", [x, x, y, y])
        four = [x, x, y, y]
        rng.shuffle(four)
        shuffled += _four_rows(f"i{i}", "m@P", "m@Q", four)
    a = split_test(split_records(_index(aligned), {it["item_id"]: it for it in items}, "m", "P", "Q",
                                 ("ocrbench",)), 500, 1)
    s = split_test(split_records(_index(shuffled), {it["item_id"]: it for it in items}, "m", "P", "Q",
                                 ("ocrbench",)), 500, 1)
    assert a["share"] == 1.0 and a["n_split_2v2"] == n and a["p_binom_one_sided_vs_1_3"] < 1e-10
    assert abs(s["share"] - 1 / 3) < 0.06 and s["n_split_2v2"] == n
    assert a["stable_share_of_cross_disagreements"]["mean"] == 1.0


def test_h2_three_way_and_full_agreement_are_not_splits():
    items = {"i": {"item_id": "i", "benchmark": "ocrbench", "task": "ocr"}}
    for answers, split in [(["a", "a", "a", "a"], False), (["a", "b", "c", "c"], False),
                           (["a", "a", "a", "b"], False), (["a", "b", "a", "b"], True)]:
        rec = split_records(_index(_four_rows("i", "m@P", "m@Q", answers)), items, "m", "P", "Q", ("ocrbench",))
        assert rec[0]["split_2v2"] is split


def test_stats_binom_mwu_tost():
    assert math.isclose(stats.binom_test_greater(15, 15, 1 / 3), (1 / 3) ** 15)
    assert stats.binom_test_greater(0, 10, 0.3) == 1.0
    m = stats.mann_whitney([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert m["u"] == 0 and m["p_two_sided"] < 0.02 and m["median_x"] == 3
    assert stats.mann_whitney([1, 2, 3], [1, 2, 3])["p_two_sided"] > 0.9
    eq = stats.tost_equivalence([0.0] * 2400, margin=0.01, n_boot=1000)
    assert eq["equivalent"] and eq["p_tost"] <= 0.001
    neq = stats.tost_equivalence([1.0] * 5 + [0.0] * 95, margin=0.01, n_boot=1000)
    assert not neq["equivalent"] and neq["p_tost"] > 0.5


# --------------------------------------------------------------------------- mock end to end
def _run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("OPENROUTER_API_KEY", None)
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_mock_main_with_a2b_and_a7():
    name = "maintest"
    cfg_path = ROOT / "tests" / "_maintest_tmp.toml"
    text = (ROOT / "configs" / "main.toml").read_text()
    text = text.replace('name = "main"', f'name = "{name}"', 1)
    # mock runs use fake provider names, so point A7 at a mock endpoint
    assert 'a7_endpoints = ["large@Parasail"]' in text and 'a2b_per_benchmark = "all"' in text
    text = text.replace('a7_endpoints = ["large@Parasail"]', 'a7_endpoints = ["large@ProvA"]', 1)
    cfg_path.write_text(text)
    rel_cfg = str(cfg_path.relative_to(ROOT))
    try:
        flags = ["--config", rel_cfg, "--mock"]
        for script in ["00_snapshot_endpoints.py", "01_build_items.py", "02_make_canaries.py"]:
            r = _run(f"pilot_experiments/{script}", *flags)
            assert r.returncode == 0, r.stderr
        for cond in ["A1", "A2", "A3", "A7"]:
            r = _run("pilot_experiments/03_run.py", "--condition", cond, *flags)
            assert r.returncode == 0, r.stderr
        r = _run("pilot_experiments/03_run.py", "--condition", "A2b", *flags)
        assert r.returncode != 0                                   # needs a run tag
        # mock replies may come from an older cache; date A2 now so that the 24 h rule applies
        a2 = ROOT / "results" / f"{name}_mock" / "responses" / "A2.jsonl"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        a2.write_text("".join(json.dumps({**json.loads(ln), "utc_time": now}) + "\n"
                              for ln in a2.read_text().splitlines()))
        r = _run("pilot_experiments/03_run.py", "--condition", "A2b", "--run-tag", "a2b-test", *flags)
        assert r.returncode == 0 and "24 h rule not enforced" in r.stdout, r.stderr
        for script in ["04_score.py", "05_analyze.py", "06_check_gate.py"]:
            r = _run(f"pilot_experiments/{script}", *flags)
            assert r.returncode == 0, r.stderr
        assert "skipped" in r.stdout                               # no gate outside the pilot
        res = ROOT / "results" / f"{name}_mock"
        s = json.loads((res / "summary.json").read_text())
        pair = s["pairs"]["large: ProvA vs ProvB"]
        assert "H1_excess_fine" in pair and "H1_excess_fine_A2b_floor" in pair     # both excess versions
        assert pair["H1_excess_fine_A2b_floor"]["run_tag"] == "a2b-test"
        assert s["self_disagreement"]["large@ProvA"]["A2b_day_apart"]["fine_pooled"]["n"] > 0
        assert pair["H2_provider_aligned_splits_fine"]["n_items_with_four_replies"] > 0
        assert "p_tost" in pair["H3_accuracy_tost_fine"] and pair["H3_accuracy_tost_fine"]["margin"] == 0.01
        assert set(pair["excess_by_benchmark_test"]) >= {"ocrbench", "refcoco"}
        assert "p_holm_within_pair" in pair["excess_by_benchmark_test"]["ocrbench"]
        assert set(s["holm_across_pairs"]) == {"confirmatory", "replication"}
        assert set(s["holm_across_pairs"]["replication"]["H1"]) == {"gemma: ProvA vs ProvB", "gemma: ProvA vs ProvC",
                                                                    "gemma: ProvB vs ProvC"}
        assert s["conclusions"]["fine_pooled"]["rankings"]["n_assignments"] == 2 * 2 * 1 * 3
        a7 = s["logprobs_A7"]["large@ProvA"]
        assert a7["n_a7"] > 0 and a7["agreement_with_A1"]["rate"] == 1.0
        assert "margin_stable_disagreement_vs_full_agreement" in a7
        assert not (res / "GATE_REPORT.md").exists()
    finally:
        cfg_path.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "results" / f"{name}_mock", ignore_errors=True)
        for p in (ROOT / "data" / "items").glob(f"{name}_mock*.jsonl"):
            p.unlink()
        for d in [ROOT / "data" / "images" / "fixture" / f"{name}_mock", ROOT / "data" / "canaries" / f"{name}_mock",
                  ROOT / "data" / "images" / f"{name}_mock"]:
            shutil.rmtree(d, ignore_errors=True)


def test_health_rule_ignores_exploratory_conditions():
    from vpd.health import endpoint_health
    ok = [{"endpoint": "large@P", "condition": c, "error": None, "provider_requested": "P",
           "provider_served": "P"} for c in ["A1", "A2", "A3"] * 30]
    a7_fail = [{"endpoint": "large@P", "condition": "A7", "error": "HTTP 404", "provider_requested": "P",
                "provider_served": None}] * 60
    h = endpoint_health(ok + a7_fail)
    assert h["large@P"]["usable"] and h["large@P"]["n"] == 90
    assert not endpoint_health(ok + a7_fail, conditions=None)["large@P"]["usable"]


# --------------------------------------------------------------------------- second family, conclusions
def test_endpoint_tags_and_extra_body(tmp_path):
    cfg = load_config("configs/main.toml")
    img = tmp_path / "x.png"
    from PIL import Image
    Image.new("RGB", (40, 40), "white").save(img)
    items = [{"item_id": "o1", "benchmark": "ocrbench", "task": "ocr", "question": "q", "image_path": str(img),
              "image_sha256": "s", "sent_size": [40, 40], "answers": ["a"]}]
    reqs = {r.endpoint: r for r in conditions.build(cfg, "A1", items, [], "t")}
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite")
    g = c.build_body(reqs["gemma@DeepInfra"])
    assert g["provider"]["order"] == ["deepinfra/fp8"] and g["reasoning"] == {"enabled": False}
    q = c.build_body(reqs["large@DeepInfra"])
    assert q["provider"]["order"] == ["DeepInfra"] and "reasoning" not in q
    kf = reqs["large@DeepInfra"].key_fields(False, 2027)
    assert "provider_tag" not in kf and "extra_body" not in kf       # Qwen cache keys unchanged
    assert reqs["gemma@DeepInfra"].key_fields(False, 2027)["provider_tag"] == "deepinfra/fp8"


def test_box_format_per_model():
    from vpd.config import box_format
    cfg = {"run": {"box_format": "rel1000", "box_format_by_model": {"gemma": "rel1"}}}
    assert box_format(cfg, "gemma@Parasail") == "rel1" and box_format(cfg, "large@Parasail") == "rel1000"


def test_conclusions_detects_sign_and_ranking_changes():
    from vpd.analysis import conclusions
    items = {f"i{i}": {"item_id": f"i{i}", "benchmark": "ocrbench", "task": "ocr"} for i in range(100)}
    # m1@P right on 60 items, m1@Q on 40; m2@R right on 50: the m1-vs-m2 sign depends on m1's provider
    right = {"m1@P": 60, "m1@Q": 40, "m2@R": 50}
    rows = []
    for ep, k in right.items():
        for i in range(100):
            rows.append({"endpoint": ep, "item_id": f"i{i}", "condition": "A1", "repeat": 0, "run_tag": "",
                         "correct": int(i < k), "parsed": "x", "text": "x", "error": None,
                         "provider_requested": ep.split("@")[1], "provider_served": ep.split("@")[1]})
    out = conclusions(_index(rows), items, {"m1": ["P", "Q"], "m2": ["R"]})["ocrbench"]
    g = out["model_gaps"]["m1 vs m2"]
    assert g["sign_changes"] and math.isclose(g["gap_min"], -0.1) and math.isclose(g["gap_max"], 0.1)
    assert out["provider_dependent_items"]["m1"]["share"] == 0.2
    assert out["rankings"]["n_distinct"] == 2 and out["rankings"]["modal_share"] == 0.5
