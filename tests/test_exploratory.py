import math

from vpd import exploratory as ex

ITEMS = {f"i{k}": {"item_id": f"i{k}", "benchmark": "textvqa", "task": "vqa"} for k in range(4)}


def _idx(p0, p1, q0, q1):
    idx = {}
    for ep, cond, rep, texts in (("m@P", "A1", 0, p0), ("m@P", "A2", 1, p1), ("m@Q", "A1", 0, q0), ("m@Q", "A2", 1, q1)):
        for i, t in zip(ITEMS, texts):
            idx[(cond, "", rep, ep, i)] = {"text": t, "parsed": t, "correct": int(t == "a")}
    return idx


def test_loop_detection():
    assert ex.is_loop("5 ze ze ze ze ze ze ze ze ze")
    assert not ex.is_loop("ze ze ze")
    assert not ex.is_loop("bananana 1 1 1 1 2 2 2 2") and not ex.is_loop(None)


def test_strict_floor_uses_noisier_provider():
    # cross: 3 of 4 differ; P repeats itself; Q changes one of its four answers
    idx = _idx("aaaa", "aaaa", "bbba", "abba")
    r = ex.strict_floor_excess(idx, ITEMS, "m@P", "m@Q", n_boot=200)
    assert r["n"] == 4 and math.isclose(r["excess"], 0.75 - 0.25)
    lv = ex.disagreement_levels(idx, ITEMS, "m@P", "m@Q")
    assert math.isclose(lv["answer"]["excess"], 0.75 - 0.125)
    assert lv["correctness"] == {"cross": 0.75, "own_p": 0.0, "own_q": 0.25, "excess": 0.625}


def test_items_needed():
    n = ex.items_needed(0.04, 0.01)
    assert n == math.ceil(1.959963984540054**2 * 0.04 / 0.01**2)
    assert ex.provider_band(0.04, n) <= 0.01 < ex.provider_band(0.04, n - 1)
    assert ex.items_needed(0.04, 0.01, shift=0.01) is None
    assert ex.items_needed(0.04, 0.01, shift=0.005) > n


def test_token_fingerprint_counts_only_shared_items():
    raw = {("A1", "", 0, "m@P", "i0"): {"usage": {"prompt_tokens": 10}},
           ("A1", "", 0, "m@Q", "i0"): {"usage": {"prompt_tokens": 12}},
           ("A1", "", 0, "m@P", "i1"): {"usage": {"prompt_tokens": 9}}}
    assert ex.token_fingerprint(raw, ITEMS, "m@P", "m@Q") == {"n": 1, "n_identical": 0, "max_abs_diff": 2}
