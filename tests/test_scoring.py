from vpd import scoring as s


def test_ocr_substring_and_hme():
    assert s.score_ocr("The sign says STOP here", ["stop"]) == 1
    assert s.score_ocr("go", ["stop"]) == 0
    assert s.score_ocr("x ^ 2 + 1", ["x^2+1"], "HME100k") == 1
    assert s.score_ocr("x ^ 2 + 1", ["x^2+1"], "Regular Text Recognition") == 0


def test_vqa_accuracy():
    gold = ["coca cola"] * 3 + ["coke"] * 7
    assert s.vqa_accuracy("Coca-Cola.", gold) == 0.0  # hyphen kept by normalisation -> no match
    assert s.vqa_accuracy("coke", gold) == 1.0
    assert s.vqa_accuracy("The coca cola", ["coca cola"] * 2) == 2 / 3
    assert s.normalize_text("Two dogs.") == "2 dogs"


def test_chart_relaxed():
    assert s.score_chart("The value is 104", ["100"]) == 1
    assert s.score_chart("106", ["100"]) == 0
    assert s.score_chart("45%", ["45"]) == 1
    assert s.score_chart("Yes", ["yes"]) == 1
    assert s.score_chart("0", ["0"]) == 1


def test_box_parse_and_iou():
    b = s.parse_box('{"bbox_2d": [100, 200, 300, 400]}', "rel1000")
    assert b == [0.1, 0.2, 0.3, 0.4]
    assert s.parse_box("[50, 40, 150, 120]", "abs_sent", [500, 400]) == [0.1, 0.1, 0.3, 0.3]
    assert s.parse_box("no box here", "rel1000") is None
    assert s.iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert abs(s.iou([0, 0, 0.5, 1], [0.25, 0, 0.75, 1]) - 1 / 3) < 1e-9
    item = {"task": "box", "bbox_norm": [0.1, 0.2, 0.3, 0.4], "sent_size": [100, 100]}
    assert s.score(item, "[100, 200, 300, 400]")["correct"] == 1


def test_letter_and_canary():
    assert s.parse_letter("B") == "B"
    assert s.parse_letter("The answer is (C).") == "C"
    assert s.parse_letter("A. a cat") == "A"
    assert s.canary_digits("The number is 042817.") == "042817"
    assert s.score({"task": "canary", "answers": ["042817"]}, "042817")["correct"] == 1


def test_agree():
    assert s.agree("box", [0, 0, 1, 1], [0, 0, 0.9, 0.9])
    assert not s.agree("box", [0, 0, 0.2, 0.2], [0.5, 0.5, 1, 1])
    assert s.agree("box", None, None, "no box", "No box.") and not s.agree("box", None, [0, 0, 1, 1], "?", "[0,0,1000,1000]")
    assert s.agree("mcq", "A", "A") and not s.agree("mcq", "A", "B")


def test_agree_unparsed_compares_raw_text():
    # 2.3: two different truncated replies disagree; two identical ones agree
    a, b = "We are given:\n\n- ABCE is", "In a parallelogram, the diagon"
    assert not s.agree("mcq", None, None, a, b)
    assert s.agree("mcq", None, None, a, "  we are GIVEN: - abce is ")
    assert not s.agree("mcq", "B", None, "B", a)          # parsed vs unparsed
    assert s.normalize_raw("  ...Hello,   World!! ") == "hello, world"
    assert s.normalize_raw("「答案」") == "答案"
    try:
        s.agree("mcq", None, None)
        raise AssertionError("expected ValueError without raw texts")
    except ValueError:
        pass


def test_parse_box_yx_convention():
    # Gemma: [y1, x1, y2, x2] on a 0-1000 grid, often inside a ```json fence
    b = s.parse_box('```json\n{"bbox_2d": [24, 60, 938, 521]}\n```', "rel1000_yx")
    assert b == [0.06, 0.024, 0.521, 0.938]
    assert s.parse_box('{"bbox_2d": [60, 24, 521, 938]}', "rel1000") == b
