"""Follow-up tests J, B, L, K and I: requests, timing, the letter reader, the statistics on made-up
data with known answers, and the hand-check sample. The mock end-to-end run is in
test_followup_mock.py, so the two files can run side by side."""

import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vpd import conditions, prompts  # noqa: E402
from vpd import followup as fu  # noqa: E402
from vpd import handcheck as hc  # noqa: E402
from vpd import textonly as tx  # noqa: E402
from vpd.config import load_config  # noqa: E402
from vpd.openrouter import Client, Request  # noqa: E402

CFG = load_config("configs/followup.toml")
BASE = {"image_path": "x.png", "image_sha256": "ab", "sent_size": [100, 100], "question": "How many?", "answers": ["14"],
        "bbox_norm": [.1, .1, .5, .5]}
ITEMS = [{**BASE, "item_id": b, "benchmark": b, "task": t} for b, t in
         (("ocrbench", "ocr"), ("textvqa", "vqa"), ("chartqa", "chart"), ("refcoco", "box"), ("mmstar", "mcq"))]
ITEMS[1]["context"], ITEMS[2]["context"], ITEMS[4]["answers"] = "some words", "a,b\n1,2", ["B"]


def test_config_matches_main_study():
    main = load_config("configs/main.toml")
    for k in ("seed", "temperature", "concurrency", "box_format", "box_format_by_model"):
        assert CFG["run"][k] == main["run"][k]
    assert all(main["run"]["max_tokens"][k] == v for k, v in CFG["run"]["max_tokens"].items())
    assert CFG["models"] == {k: v for k, v in main["models"].items() if k != "small"}
    assert CFG["providers"] == {k: v for k, v in main["providers"].items() if k != "small"}
    assert CFG["provider_tags"] == main["provider_tags"] and CFG["request_extra"] == main["request_extra"]
    assert all(main["prices"][k] == v for k, v in CFG["prices"].items() if k != "gemma@DeepInfra/turbo")


def test_requests_per_condition(tmp_path):
    n = {c: len(fu.build(CFG, c, ITEMS)) for c in fu.CONDITIONS}
    assert n == {"K0": 12, "K1": 12, "K2": 12, "K0b": 12, "B1": 4, "B2": 4, "L1": 9, "L2": 9, "U1": 60, "U2": 60}
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite", seed=2027)
    every = [r for cond in fu.CONDITIONS for r in fu.build(CFG, cond, ITEMS)]
    main = conditions.build(load_config("configs/main.toml"), "A1", ITEMS, [], "main")
    assert len({c.key(r) for r in every + main}) == len(every) + len(main)       # nothing is reused
    b = next(r for r in every if r.condition == "B1")
    assert b.endpoint == "gemma@DeepInfra/turbo" and b.provider == "DeepInfra"
    assert c.build_body(_with_image(b, tmp_path))["provider"] == {"order": ["deepinfra/turbo"], "allow_fallbacks": False}
    k = [r for r in every if r.condition == "K0" and r.endpoint == "gemma@DeepInfra"]
    assert {r.provider_tag for r in k} == {"deepinfra/fp8"} and {r.temperature for r in k} == {0.0}
    assert {r.max_tokens for r in every if r.condition[0] == "L"} == {512}


def _with_image(r: Request, tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG")
    r.image_path = str(p)
    return r


def test_draws_have_their_own_seeds_and_earlier_keys_do_not_change(tmp_path):
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite", seed=2027)
    u = [r for r in fu.build(CFG, "U2", ITEMS) if r.endpoint == "mid@DeepInfra" and r.item_id == "chartqa"]
    bodies = [c.build_body(r) for r in u]
    assert [b["seed"] for b in bodies] == list(range(2028, 2038)) and {b["temperature"] for b in bodies} == {1.0}
    assert bodies[0]["messages"][0]["content"] == [{"type": "text", "text": tx.render_prompt(ITEMS[2])}]
    r = fu.build(CFG, "K0", ITEMS)[0]
    assert r.seed is None and r.key_fields(False, 2027)["seed"] == 2027 and "seed" in r.key_fields(False, 1)


def test_rewordings_change_only_the_instruction():
    assert prompts.verify_all() == []
    for it in ITEMS[:4]:
        texts = [fu.render_prompt(it, c) for c in ("K0", "K1", "K2")]
        assert texts[0] == conditions.render_prompt(it) == fu.render_prompt(it, "K0b") and len(set(texts)) == 3
        lines = [t.strip().split("\n") for t in texts]
        assert {len(x) for x in lines} == {2}
        same = 1 if it["task"] == "box" else 0
        assert len({x[same] for x in lines}) == 1 and len({x[1 - same] for x in lines}) == 3
        assert all(it["question"] in t for t in texts)


def test_timing_rules():
    t0 = datetime(2027, 1, 5, 12, tzinfo=timezone.utc)
    f = lambda c, times, h: fu.timing_problems(CFG, c, times, t0 + timedelta(hours=h))  # noqa: E731
    assert f("K0", {}, 0) == f("U1", {}, 0) == f("L1", {}, 0) == ([], [])
    assert f("K0b", {}, 0)[0] and f("K0b", {"K0": [t0]}, 2.4)[0] and f("K0b", {"K0": [t0]}, 2.6) == ([], [])
    assert "Deviations" in f("L2", {"L1": [t0]}, 4.1)[1][0]
    assert f("B1", {}, 0)[0] and f("K1", {"K0": [t0]}, 1) == ([], []) and f("K1", {"K0": [t0]}, 3)[1]
    s2 = {"K0": [t0], "B1": [t0 + timedelta(hours=1)]}
    assert "K0b" in f("B2", s2, 3.6)[0][0]                               # B2 belongs to K0b's session
    assert f("B2", {**s2, "K0b": [t0 + timedelta(hours=3)]}, 3.6) == ([], [])
    assert f("K0b", {"K0b": [t0]}, 20) == ([], []) and f("K0b", {"K0b": [t0]}, 25)[1]


def test_listing_check():
    snap = json.loads((ROOT / "data/endpoints/2026-12-25.json").read_text())
    assert all(fu.listing_problems(CFG, c, snap) == [] for c in fu.CONDITIONS)
    for m in snap["raw"].values():
        for e in m["data"]["endpoints"]:
            if e["tag"] == "deepinfra/turbo":
                e["quantization"] = "fp8"
    assert "assumes fp4" in fu.listing_problems(CFG, "B1", snap)[0] and fu.listing_problems(CFG, "K0", snap) == []
    assert "not in today's" in fu.listing_problems(CFG, "B1", {"raw": {}})[0]


@pytest.mark.parametrize("text,letter", [
    ("B", "B"), ("**C**", "C"), ("(D) 30", "D"), ("A person stands", None), ("The answer is a trapezoid.", None),
    ("The correct option is **B**.\n\nReasoning: D. x", "B"), ("The answer is option C.", "C"), (r"So $\boxed{A}$", "A"),
    (r"$\boxed{\text{C}}$", "C"), ("A. one\nB. two\nSo the answer: **D**", "D"), ("The answer is A because x", "A"),
    ("Answer: B is wrong at first.\nAnswer: C", "C"), ("Working\n\n**B. 30 degrees**", "B"), ("We look at A and B", None), ("", None)])
def test_letter_reader(text, letter):
    assert fu.read_letter(text) == letter


def test_uncertainty_and_bins():
    items = {"i": {"task": "vqa"}, "j": {"task": "vqa"}}
    row = lambda i, k, t, e=None: {"condition": "U1", "run_tag": "", "repeat": k, "endpoint": "m@P", "item_id": i, "error": e,  # noqa: E731
                                   "provider_requested": "P", "provider_served": "P", "parsed": t, "text": t}
    rows = [row("i", k, "a" if k < 10 else "b") for k in range(1, 11)] + [row("j", k, "a", "x" if k > 7 else None) for k in range(1, 11)]
    assert fu.uncertainty(items, rows, 8)["m@P"] == {"i": 9 / 45}          # j has only 7 valid draws
    e = CFG["followup"]["bins"]
    assert [fu.bin_of(u, e) for u in (0, 1 / 45, 9 / 45, 10 / 45, .5, .51)] == [0, 1, 1, 2, 2, 3]
    assert fu.merge_bins([0] * 20 + [1] * 20 + [2] * 20 + [3] * 5, [0] * 20 + [1] * 20 + [2] * 20 + [3] * 30, 4, 10) == [0, 1, 2, 2]
    assert fu.merge_bins([0] * 5 + [1] * 20, [0] * 20 + [1] * 5, 4, 10) == [0, 0, 0, 0]
    assert fu.merge_bins([0] * 5 + [1] * 20 + [2] * 20, [0] * 15 + [1] * 15 + [2] * 15, 4, 10) == [0, 0, 1, 1]


def test_matching_removes_a_difference_that_is_only_uncertainty():
    """Excess depends on u alone, and text is more uncertain: raw difference, no matched one."""
    rng = random.Random(1)
    ids = [f"i{k}" for k in range(2000)]
    ui = {i: rng.choice([0, 0, 0, .1, .4, .8]) for i in ids}
    ut = {i: rng.choice([0, .1, .4, .4, .8, .8]) for i in ids}
    hit = lambda u: float(rng.random() < u / 2)  # noqa: E731
    image, text = {i: hit(ui[i]) for i in ids}, {i: hit(ut[i]) for i in ids}
    r = fu.matched_test(image, text, ui, ut, [0, .2, .5], 10, 500, 1)
    assert r["raw"] < -.05 and r["matched"]["ci_lo"] < 0 < r["matched"]["ci_hi"] and abs(r["matched"]["diff"]) < .03
    assert r["uncertain_minus_certain"]["ci_lo"] > .1
    more = {i: v + .1 for i, v in image.items()}                          # a real image effect survives matching
    r2 = fu.matched_test(more, text, ui, ut, [0, .2, .5], 10, 500, 1)
    assert abs(r2["matched"]["diff"] - r["matched"]["diff"] - .1) < 1e-9 and r2["matched"]["p_one_sided"] < .01


def test_matched_difference_by_hand():
    ids = [f"i{k}" for k in range(4)]
    ui, ut = dict(zip(ids, (0, 0, 0, 1))), dict(zip(ids, (0, 1, 1, 1)))
    image, text = dict(zip(ids, (0, 0, .3, 1))), dict(zip(ids, (0, .5, .5, .5)))
    r = fu.matched_test(image, text, ui, ut, [0], 1, 50, 1)
    # bin 0: image .1, text 0; bin 1: image 1, text .5; both weights (3+1)/8 = 1/2
    assert abs(r["matched"]["diff"] - .3) < 1e-9 and abs(r["uncertain_minus_certain"]["diff"] - .7) < 1e-9


def test_yardstick_verdicts():
    items = {f"i{k}": {"task": "vqa"} for k in range(400)}
    rep = lambda f: {i: {"parsed": f(k), "text": f(k)} for k, i in enumerate(items)}  # noqa: E731
    same, few = rep(lambda k: "a"), rep(lambda k: "b" if k % 10 == 0 else "a")
    f = lambda prov: fu.yardstick(items, same, same, few, same, prov, .02, 300, 1)  # noqa: E731
    r = f({i: 0.0 for i in items})
    assert abs(r["reword_excess"]["mean"] - .05) < 1e-9 and r["verdict"] == "fewer than rewording"
    assert f({i: 1.0 for i in items})["verdict"] == "more than rewording"
    assert f({i: .5 * (k % 10 == 0) for k, i in enumerate(items)})["verdict"] == "about as many as rewording"
    assert f({})["verdict"] == "no data"


def test_billed_price_tells_the_endpoints_apart():
    row = {"endpoint": "gemma@DeepInfra/turbo", "error": None, "prompt_tokens": 313, "completion_tokens": 11}
    turbo, fp8 = (313 * .135 + 11 * .51) / 1e6, (313 * .2 + 11 * .4) / 1e6
    assert fu.billed_like(CFG, [{**row, "cost_usd": turbo}, {**row, "cost_usd": fp8}], row["endpoint"]) == .5


def test_holm_uses_only_the_family():
    t = {"large@A vs B": {"p_one_sided": .03}, "mid@A vs C": {"p_one_sided": .04}, "gemma@A vs B": {"p_one_sided": .001}, "mid@A vs D": {}}
    assert fu.holm_family(t, ["large", "mid"]) == {"large@A vs B": {"holm_p": .06, "supported": False},
                                                   "mid@A vs C": {"holm_p": .06, "supported": False}}


def test_hand_check_sample_page_and_analysis():
    items = {f"i{k:03d}": {"benchmark": "textvqa", "task": "vqa", "question": "<q>?", "image_path": "p"} for k in range(300)}
    pairs = [("large@P", "large@Q"), ("gemma@P", "gemma@Q")]
    f = lambda c: {i: {"parsed": c if k % 2 else "a", "text": c if k % 2 else c + "."} for k, i in enumerate(items)}  # noqa: E731
    a1 = {"large@P": f("a"), "large@Q": f("b"), "gemma@P": f("a"), "gemma@Q": f("b")}
    key = hc.sample(items, a1, pairs, 2027)
    assert len(key) == 72 == len({r["item_id"] for r in key}) and key == hc.sample(items, a1, pairs, 2027)
    assert Counter((r["family"], r["control"]) for r in key) == {("qwen", False): 50, ("qwen", True): 10, ("gemma", False): 10, ("gemma", True): 2}
    assert len({r["left"] for r in key}) == 4
    one, two = (hc.page(key, items, r, 2027, image=lambda p: "AAAA") for r in "12")
    assert one.count("<section") == 72 and "&lt;q&gt;" in one and one != two
    assert not any(w in one for w in ("large", "gemma", "control", "Parasail"))                 # blind
    truth = {r["code"]: "same" if r["control"] else "different" for r in key}
    r = hc.analyse(key, truth, truth)
    assert r["kappa"] == 1 and r["qwen"]["both_different"]["share"] == 1 and not r["qwen"]["report_adjusted_effect"]
    q = [x["code"] for x in key if x["family"] == "qwen" and not x["control"]]
    other = {**truth, **{c: "same" for c in q[:20]}}
    r = hc.analyse(key, truth, other, {c: "different" for c in q[:20]})
    assert r["qwen"]["both_different"]["share"] == .6 and r["qwen"]["report_adjusted_effect"] and len(r["rows_to_discuss"]) == 20
    assert r["qwen"]["different_after_discussion"] == 1 and r["gemma"]["both_different"]["share"] == 1
    with pytest.raises(SystemExit):
        hc.analyse(key, truth, {k: v for k, v in truth.items() if k != q[0]})
