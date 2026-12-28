"""Follow-up tests J, B, L, K, M and N: requests, timing, the letter reader, the statistics on made-up
data with known answers, the AI judges and the author-check sample. The mock end-to-end run is in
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
from vpd import judge as ju  # noqa: E402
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
    assert all(main["prices"][k] == v for k, v in CFG["prices"].items() if k not in ("gemma@DeepInfra/turbo", "terra@OpenAI", "mistral@Mistral"))


def test_requests_per_condition(tmp_path):
    n = {c: len(fu.build(CFG, c, ITEMS)) for c in fu.CONDITIONS}
    assert n == {"K0": 12, "K1": 12, "K2": 12, "K0b": 12, "B1": 4, "B2": 4, "L1": 9, "L2": 9, "U1": 60, "U2": 60}
    u = Counter((r.endpoint, r.item_id) for r in fu.build(CFG, "U1", ITEMS))
    assert u == {**{(f"{e}", "chartqa"): 10 for e in ("large@Parasail", "large@DeepInfra", "mid@DeepInfra", "mid@SiliconFlow")},
                 **{(e, "textvqa"): 10 for e in ("large@DeepInfra", "mid@DeepInfra")}}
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
    assert f("S1", {}, 0) == f("U1", {}, 0) == f("L1", {}, 0) == ([], [])
    assert f("S2", {}, 0)[0] and f("S2", {"S1": [t0]}, 2.4)[0] and f("S2", {"S1": [t0]}, 2.6) == ([], [])
    assert "Deviations" in f("L2", {"L1": [t0]}, 4.1)[1][0]
    assert f("S2", {"S2": [t0]}, 20) == ([], []) and f("S2", {"S2": [t0]}, 25)[1]


def test_stages_mix_conditions_in_one_order():
    items = [{**ITEMS[1], "item_id": f"t{k}"} for k in range(50)]
    s1, s2 = (fu.build_stage(CFG, s, items) for s in ("S1", "S2"))
    assert Counter(r.condition for r in s1) == {"K0": 150, "K1": 150, "K2": 150, "B1": 50} and len(s2) == 200
    half = Counter(r.condition for r in s1[:250])
    assert all(abs(half[c] / n - .5) < .15 for c, n in (("K0", 150), ("K1", 150), ("K2", 150), ("B1", 50)))
    first = [(r.condition, r.endpoint, r.item_id) for r in s1 if r.condition in ("K0", "B1")]
    assert first == [(fu.REPEAT_OF[r.condition], r.endpoint, r.item_id) for r in s2] and {r.repeat for r in s2} == {1}
    assert [(r.condition, r.item_id) for r in fu.build_stage(CFG, "S1", items)] == [(r.condition, r.item_id) for r in s1]


def test_listing_check():
    snap = json.loads((ROOT / "data/endpoints/2026-12-25.json").read_text())
    assert all(fu.listing_problems(CFG, c, snap) == [] for c in fu.STAGES)
    for m in snap["raw"].values():
        for e in m["data"]["endpoints"]:
            if e["tag"] == "deepinfra/turbo":
                e["quantization"] = "fp8"
    assert "assumes fp4" in fu.listing_problems(CFG, "S1", snap)[0] and fu.listing_problems(CFG, "U1", snap) == []
    assert "not in today's" in fu.listing_problems(CFG, "S1", {"raw": {}})[0]


@pytest.mark.parametrize("text,letter", [
    ("B", "B"), ("**C**", "C"), ("(D) 30", "D"), ("A person stands", None), ("The answer is a trapezoid.", None),
    ("The correct option is **B**.\n\nReasoning: D. x", "B"), ("The answer is option C.", "C"), (r"So $\boxed{A}$", "A"),
    (r"$\boxed{\text{C}}$", "C"), ("A. one\nB. two\nSo the answer: **D**", "D"), ("The answer is A because x", "A"),
    ("The answer is A since x", "A"), ("The answer is A as shown", "A"), ("The answer is A, because x", "A"), ("The answer is A so x", "A"),
    ("The answer is A trapezoid", None),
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
    assert [fu.bin_of(u, e) for u in (0, 1 / 45, 9 / 45, 10 / 45, .5, .51)] == [0, 1, 1, 1, 2, 3]
    # one odd answer lands in the same bin however many of the 8 to 10 draws are valid, and so do two
    assert {fu.bin_of(2 * (n - 1) / (n * (n - 1)), e) for n in (8, 9, 10)} == {1}
    assert {fu.bin_of(4 * (n - 2) / (n * (n - 1)), e) for n in (8, 9, 10)} == {2}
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


def _noisy_world(effect, n=3000, seed=3):
    """Excess = 0.5 * true uncertainty (+ effect for images). Images are more uncertain; u is a noisy draw."""
    rng = random.Random(seed)
    e, us = [], []
    for share, add in ((.5, effect), (.1, 0)):
        true = [rng.uniform(.2, .8) if rng.random() < share else 0 for _ in range(n)]
        e.append({str(i): float(rng.random() < t / 2 + add) for i, t in enumerate(true)})
        us.append([{str(i): t + rng.gauss(0, .3) for i, t in enumerate(true)} for _ in range(2)])
    return *e, *us


def test_noise_corrected_estimate_is_not_fooled_by_a_noisy_measure():
    image, text, ui, ut = _noisy_world(0)
    r = fu.image_effect(image, text, ui, ut, [0, .3, .5], 10, 300, 1)
    assert r["matched"]["ci_lo"] > .02                                      # bins alone see an image effect
    assert r["noise_corrected"]["ci_lo"] < 0 < r["noise_corrected"]["ci_hi"] and abs(r["noise_corrected"]["slope"] - .5) < .1
    assert r["both"]["p_one_sided"] == r["noise_corrected"]["p_one_sided"] > .05
    r = fu.image_effect(*_noisy_world(.1), [0, .3, .5], 10, 300, 1)
    assert abs(r["noise_corrected"]["diff"] - .1) < .04 and r["both"]["p_one_sided"] < .05
    one = fu.image_effect(image, text, ui[:1], ut[:1], [0, .3, .5], 10, 50, 1)
    assert "noise_corrected" not in one and "both" not in one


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


def test_author_check_sample_page_and_analysis():
    items = {f"i{k:03d}": {"benchmark": "textvqa", "task": "vqa", "question": "<q>?", "image_path": "p"} for k in range(300)}
    f = lambda c: {i: {"parsed": c if k % 2 else "a", "text": c if k % 2 else c + "."} for k, i in enumerate(items)}  # noqa: E731
    pairs = fu.provider_pairs(CFG)
    a1 = {e: f(f"{n}") for n, e in enumerate(sorted({x for pq in pairs for x in pq}))}
    key = hc.sample(items, a1, pairs, 2027)
    assert len(key) == 50 == len({r["item_id"] for r in key}) and key == hc.sample(items, a1, pairs, 2027)
    assert Counter((r["family"], r["control"]) for r in key) == {("qwen", False): 24, ("qwen", True): 6, ("gemma", False): 20}
    one = hc.page(key, items, image=lambda p: "AAAA")
    assert one.count("<section") == 50 and "&lt;q&gt;" in one and not any(w in one for w in ("large", "gemma", "control", "Parasail", "__"))
    truth = {r["code"]: "same" if r["control"] else "different" for r in key}
    r = hc.analyse(key, truth)
    assert r["qwen"]["different"]["share"] == r["gemma"]["different"]["share"] == r["controls_same"]["share"] == 1
    with pytest.raises(SystemExit):
        hc.analyse(key, dict(list(truth.items())[1:]))


def test_judges_are_blind_and_need_both_votes():
    items = {k: {"benchmark": "textvqa", "task": "vqa", "question": "What {is} it?", "answers": ["SECRET"]} for k in "abc"}
    rep = lambda **k: {i: {"text": t, "parsed": t.lower()} for i, t in k.items()}  # noqa: E731
    a1 = {"large@P": rep(a="Cat", b="Dog", c="x"), "large@Q": rep(a="A cat", b="Fox", c="x")}
    a2 = {"large@P": rep(a="Cat", b="Dog", c="x"), "large@Q": rep(a="Cat", b="Fox", c="x")}
    pairs = ju.unique_pairs(items, a1, a2, [("large@P", "large@Q")])
    assert pairs == [("a", "A cat", "Cat"), ("b", "Dog", "Fox")]             # A1/A2 on Q reuses the first
    reqs = ju.build(CFG, items, pairs)
    names = [j["endpoint"] for j in ju.endpoints(CFG)]
    assert len(reqs) == 4 and {r.endpoint for r in reqs} == {"terra@OpenAI", "mistral@Mistral"} == set(names)
    assert not any(w in r.prompt for r in reqs for w in ("large", "SECRET", "Parasail", "repeat")) and "What {is} it?" in reqs[0].prompt
    assert not any(w in m["model"].lower() for m in ju.endpoints(CFG) for w in ("qwen", "gemma", "google", "claude"))
    assert [ju.verdict(t) for t in ("SAME", "different.", "Same or different", "", None)] == ["same", "different", None, None, None]
    say = {"m00000": ("DIFFERENT", "SAME"), "m00001": ("DIFFERENT", "DIFFERENT")}
    rows = [{"endpoint": e, "item_id": i, "error": None, "text": v[k]} for i, v in say.items() for k, e in enumerate(names)]
    lab = ju.combine(pairs, rows, names)
    d = ju.per_item(items, lab, a1["large@P"], a2["large@P"], a1["large@Q"], a2["large@Q"])
    assert {i: (v["rule"], v["meaning"]) for i, v in d.items()} == {"a": (.5, 0), "b": (1, 1), "c": (0, 0)}
    assert ju.agreement(list(lab.values()))["agree"] == .5


def test_turbo_replies_billed_as_fp8_are_found():
    row = {"error": None, "prompt_tokens": 300, "completion_tokens": 5}
    cost = lambda a, b: {**row, "cost_usd": (300 * a + 5 * b) / 1e6}  # noqa: E731
    assert [fu.billed_as_fp8(CFG, cost(*p)) for p in ((.16, .32), (.20, .40), (.30, .60), (.135, .51))] == [True, True, True, False]
    assert not fu.billed_as_fp8(CFG, {**cost(.135, .51), "cost_usd": 300 * .075 / 1e6})     # turbo with cached input
    assert not fu.billed_as_fp8(CFG, {**row, "cost_usd": None})


def test_judge_second_try_covers_only_empty_or_cut_off_replies():
    items = {"a": {"benchmark": "ocrbench", "question": "q"}}
    pairs = [("a", "x", str(n)) for n in range(4)]
    reqs = ju.build(CFG, items, pairs)
    ep = reqs[0].endpoint
    rows = [{"endpoint": r.endpoint, "item_id": r.item_id, "text": "SAME", "error": None, "finish_reason": "stop"} for r in reqs]
    bad = [r for r in rows if r["endpoint"] == ep][:2]
    bad[0].update(text="", error="empty completion", finish_reason=None)
    bad[1].update(finish_reason="length")
    again = ju.retry_requests(CFG, reqs, rows)
    assert {(r.endpoint, r.item_id) for r in again} == {(r["endpoint"], r["item_id"]) for r in bad}
    first = {(r.endpoint, r.item_id): r for r in reqs}
    for r in again:
        o = first[r.endpoint, r.item_id]
        assert r.max_tokens == 2048 and r.prompt == o.prompt and r.extra_body == o.extra_body and r.temperature == o.temperature and r.est_usd > o.est_usd
    new = [{**bad[0], "text": "DIFFERENT", "error": None}, {**bad[1], "text": "", "error": "empty completion"}]
    merged = ju.merge_retry(rows, new)
    assert len(merged) == len(rows) and sum(r["text"] == "DIFFERENT" for r in merged) == 1 and sum(bool(r["error"]) for r in merged) == 1


def test_judge_sensitivity_checks():
    items = {i: {"benchmark": "textvqa", "task": "vqa", "answers": ["z"]} for i in "abcd"}
    rep = lambda **k: {i: {"text": t, "parsed": t.lower()} for i, t in k.items()}  # noqa: E731
    p0, p1 = rep(a="cat", b="dog", c="x", d="one"), rep(a="cat", b="dog", c="x", d="two")
    q0 = rep(a="fox", b="hen", c="x", d="one")
    lab = {("a", "cat", "fox"): ("different", None), ("b", "dog", "hen"): ("different", "different"), ("d", "one", "two"): ("same", None)}
    get = lambda **k: {i: v["meaning"] for i, v in ju.per_item(items, lab, p0, p1, q0, q0, **k).items()}  # noqa: E731
    assert get() == {"a": 0, "b": 1, "c": 0, "d": 0}                            # planned: no label = not different
    assert get(complete_only=True) == {"b": 1, "c": 0}                         # a missing repeat label also drops the item
    assert get(judges=(0,)) == get(judges=(0,), complete_only=True) == {"a": 1, "b": 1, "c": 0, "d": 0}


def test_second_rater_page_is_blank_and_agreement_is_right():
    page = hc.page([], {})
    two = hc.second_page(page)
    assert "handcheck-author" not in two and "author_labels.csv" not in two
    assert two.replace("handcheck-second", "handcheck-author").replace("second_labels.csv", "author_labels.csv") == page
    with pytest.raises(SystemExit):
        hc.second_page(two)
    key = [{"code": c} for c in "abcd"]
    one = dict(zip("abcd", ("same", "different", "different", "cannot tell")))
    other = dict(zip("abcd", ("same", "different", "same", "different")))
    r = hc.compare(key, one, other)
    assert r["all_rows"]["agree"] == .5 and r["all_rows"]["kappa"] == pytest.approx((.5 - 6 / 16) / (10 / 16))
    assert r["both_decided"]["n"] == 3 and r["both_decided"]["agree"] == pytest.approx(2 / 3) and r["both_decided"]["kappa"] == pytest.approx(.4)
