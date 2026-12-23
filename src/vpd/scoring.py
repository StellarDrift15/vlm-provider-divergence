"""Automatic scoring and answer normalisation.

Correctness (against the benchmark's own answers):

* ocr     OCRBench rule: a gold answer, lowercased and stripped, appears in the
          lowercased prediction. For handwritten maths (HME100k) spaces and newlines
          are removed from both first.
* vqa     VQA accuracy: min(1, matches / 3) over the 10 reference answers after
          normalisation. Binary correctness for paired tests = accuracy of 1.0
          (at least 3 annotators gave the predicted answer).
* chart   ChartQA relaxed accuracy: numeric answers within 5% of gold; other
          answers by normalised exact match.
* box     IoU >= 0.5 between the predicted and gold boxes (both in [0, 1] coordinates).
* mcq     first option letter A-D in the reply equals the key.
* canary  the reply's digits equal the drawn 6-digit code.

Agreement between two replies on the same item (for disagreement rates):
normalised text equality (ocr, vqa), numeric equality or normalised text (chart),
IoU >= 0.5 between the two predicted boxes (box), same letter (mcq), same digits (canary).
If either reply did not parse, the normalised raw texts are compared instead (main study;
in the pilot two unparsed replies always counted as agreeing).
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

_ARTICLES = {"a", "an", "the"}
_NUMWORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
             "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_PUNCT = re.compile(r"[^\w\s.%-]")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def normalize_text(s: str) -> str:
    s = (s or "").lower().replace("\n", " ").strip()
    s = _PUNCT.sub(" ", s)
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)            # drop full stops that are not decimals
    toks = [_NUMWORDS.get(t, t) for t in s.split() if t not in _ARTICLES]
    return " ".join(toks).strip()


def first_number(s: str) -> float | None:
    m = _NUM.search((s or "").replace("%", " "))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


# ----------------------------------------------------------------------------- correctness
def score_ocr(pred: str, answers: list[str], question_type: str | None = None) -> int:
    p = (pred or "").lower().strip().replace("\n", " ")
    hme = bool(question_type) and "hme" in str(question_type).lower()
    for g in answers:
        g2 = str(g).lower().strip().replace("\n", " ")
        if hme:
            if re.sub(r"\s+", "", g2) in re.sub(r"\s+", "", p):
                return 1
        elif g2 and g2 in p:
            return 1
    return 0


def vqa_accuracy(pred: str, answers: list[str]) -> float:
    p = normalize_text(pred)
    matches = sum(1 for g in answers if normalize_text(str(g)) == p)
    return min(1.0, matches / 3.0)


def score_chart(pred: str, answers: list[str], tol: float = 0.05) -> int:
    gold = str(answers[0]) if answers else ""
    g, p = first_number(gold), first_number(pred)
    if g is not None and re.fullmatch(r"\s*-?[\d,]*\.?\d+\s*%?\s*", gold):
        if p is None:
            return 0
        return int(p == 0) if g == 0 else int(abs(p - g) <= tol * abs(g))
    return int(normalize_text(pred) == normalize_text(gold))


def parse_box(pred: str, fmt: str, sent_size: list[int] | None = None) -> list[float] | None:
    """Four numbers from the reply -> [x1, y1, x2, y2] in [0, 1].
    fmt: 'rel1000' (0-1000 grid, x before y: Qwen3-VL's convention), 'rel1000_yx' (0-1000
    grid, y before x: [y1, x1, y2, x2], Gemma's convention), 'rel1' (0-1), or 'abs_sent'
    (pixels of the image as sent)."""
    nums: list[float] = []
    try:
        obj = json.loads(re.search(r"[\[{].*[\]}]", pred or "", re.S).group(0))
        if isinstance(obj, dict):
            obj = obj.get("bbox_2d") or obj.get("bbox") or obj.get("box") or list(obj.values())[0]
        if isinstance(obj, list) and obj and isinstance(obj[0], (list, dict)):
            obj = obj[0] if isinstance(obj[0], list) else (obj[0].get("bbox_2d") or obj[0].get("bbox"))
        nums = [float(v) for v in obj][:4]
    except Exception:  # noqa: BLE001
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", pred or "")[:4]]
    if len(nums) != 4:
        return None
    if fmt == "rel1000":
        b = [v / 1000.0 for v in nums]
    elif fmt == "rel1000_yx":
        b = [nums[1] / 1000.0, nums[0] / 1000.0, nums[3] / 1000.0, nums[2] / 1000.0]
    elif fmt == "rel1":
        b = nums
    elif fmt == "abs_sent":
        if not sent_size:
            return None
        w, h = sent_size
        b = [nums[0] / w, nums[1] / h, nums[2] / w, nums[3] / h]
    else:
        raise ValueError(f"unknown box format {fmt!r}")
    x1, x2 = sorted((b[0], b[2]))
    y1, y2 = sorted((b[1], b[3]))
    return [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]


def iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


_LETTER_PATTERNS = [re.compile(r"(?i)answer\s*(?:is)?\s*[:\-]?\s*\(?([A-D])\)?\b"),
                    re.compile(r"^\s*\(?([A-D])\)?(?:[.:)\s]|$)"),
                    re.compile(r"\b([A-D])\b")]


def parse_letter(pred: str) -> str | None:
    for pat in _LETTER_PATTERNS:
        m = pat.search(pred or "")
        if m:
            return m.group(1).upper()
    return None


def canary_digits(pred: str) -> str:
    runs = re.findall(r"\d+", pred or "")
    six = [r for r in runs if len(r) == 6]
    return six[0] if six else "".join(runs)


# ----------------------------------------------------------------------------- dispatch
def score(item: dict[str, Any], pred: str, box_format: str = "rel1000") -> dict[str, Any]:
    """Returns {"correct": 0/1, "score": float, "parsed": canonical answer for agreement}."""
    task, ans = item["task"], item.get("answers", [])
    if task == "ocr":
        qt = (item.get("meta") or {}).get("question_type") or (item.get("meta") or {}).get("dataset")
        c = score_ocr(pred, ans, qt)
        return {"correct": c, "score": float(c), "parsed": normalize_text(pred)}
    if task == "vqa":
        acc = vqa_accuracy(pred, ans)
        return {"correct": int(acc >= 1.0), "score": acc, "parsed": normalize_text(pred)}
    if task == "chart":
        c = score_chart(pred, ans)
        num = first_number(pred)
        return {"correct": c, "score": float(c),
                "parsed": f"num:{num:g}" if num is not None else normalize_text(pred)}
    if task == "box":
        box = parse_box(pred, box_format, item.get("sent_size"))
        v = iou(box, item.get("bbox_norm"))
        return {"correct": int(v >= 0.5), "score": v, "parsed": box}
    if task == "mcq":
        letter = parse_letter(pred)
        return {"correct": int(letter is not None and letter == str(ans[0]).strip().upper()[:1]),
                "score": float(letter == str(ans[0]).strip().upper()[:1]), "parsed": letter}
    if task == "canary":
        d = canary_digits(pred)
        return {"correct": int(d == ans[0]), "score": float(d == ans[0]), "parsed": d}
    raise ValueError(f"unknown task {task!r}")


def normalize_raw(s: str | None) -> str:
    """Raw reply text for comparing unparsed replies: lowercase, whitespace collapsed,
    punctuation stripped at both ends."""
    s = re.sub(r"\s+", " ", (s or "").lower()).strip()
    while s and (unicodedata.category(s[0]).startswith("P") or s[0].isspace()):
        s = s[1:]
    while s and (unicodedata.category(s[-1]).startswith("P") or s[-1].isspace()):
        s = s[:-1]
    return s


def _empty(parsed: Any) -> bool:
    return parsed is None or parsed == "" or parsed == []


def agree(task: str, parsed_a: Any, parsed_b: Any, text_a: str | None = None,
          text_b: str | None = None) -> bool:
    """Do two replies to the same item give the same answer?

    If either reply did not parse (parsed answer empty or None), the normalised raw reply
    texts are compared instead: two unparsed replies agree only if those texts are equal,
    and an unparsed reply never agrees with a parsed one unless the texts match."""
    if _empty(parsed_a) or _empty(parsed_b):
        if text_a is None or text_b is None:
            raise ValueError("agree() needs the raw reply texts when a reply did not parse")
        return normalize_raw(text_a) == normalize_raw(text_b)
    if task == "box":
        return iou(parsed_a, parsed_b) >= 0.5
    return parsed_a == parsed_b
