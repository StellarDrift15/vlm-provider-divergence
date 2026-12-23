"""Deterministic fake replies for offline runs (--mock) and tests.

The fake behaviour is built so every analysis path has something to compute:
each (model, item) has a fixed "model answer" (right with a task-dependent
probability), one fake provider ("ProvB") departs from it more often than the
others on fine-grained tasks, and repeats flip rarely. Mock numbers mean nothing.
"""

from __future__ import annotations

import hashlib

P_CORRECT = {"ocr": 0.8, "vqa": 0.7, "chart": 0.65, "box": 0.6, "mcq": 0.6, "canary": 0.97}
PROVIDER_FLIP = {"ProvB": 0.08}
REPEAT_FLIP = 0.01


def _u(*parts: object) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / 16**12


def _task(req) -> str:
    p = req.prompt.lower()
    if "bounding box" in p:
        return "box"
    if "option letter" in p:
        return "mcq"
    if "digits only" in p:
        return "canary"
    if "single word or phrase" in p:
        return "vqa"
    if "word or number" in p:
        return "chart"
    return "ocr"


def _wrong(task: str, gold: str, salt: str) -> str:
    if task == "box":
        nums = [int(v) for v in gold.strip("[]").split(",")]
        shift = 150 + int(_u(salt) * 200)
        return "[" + ", ".join(str(min(1000, v + shift)) for v in nums) + "]"
    if task == "mcq":
        return "ABCD"[("ABCD".index(gold) + 1 + int(_u(salt) * 3)) % 4] if gold in "ABCD" else "A"
    if task in ("chart", "canary") and gold.isdigit():
        return str(int(gold) + 1 + int(_u(salt) * 9)).zfill(len(gold))
    return gold[::-1] + "x"


def mock_reply(req) -> str:
    task = _task(req)
    gold = req.mock_answer
    if gold is None:                      # blank-image control: nothing to read
        return "unknown" if task != "mcq" else "A"
    x = req.image_sha256 + req.prompt          # depend on the input, as a real model does
    ans = gold if _u(req.model, x) < P_CORRECT[task] else _wrong(task, gold, "m" + x)
    fine = task in ("ocr", "vqa", "chart", "box")
    if fine and _u(req.model, req.provider, x) < PROVIDER_FLIP.get(req.provider, 0.01):
        ans = _wrong(task, gold, "p" + req.provider + x)
    if _u(req.model, req.provider, x, req.repeat, req.run_tag, req.image_format) < REPEAT_FLIP:
        ans = _wrong(task, gold, "r" + str(req.repeat) + x)
    if task == "box":
        return '{"bbox_2d": ' + ans + "}"
    return ans


def mock_logprobs(req, text: str):
    """Fake first-token alternatives for A7 in mock runs: the reply's first character on top."""
    first = (text or "?")[0]
    margin = 0.05 + 4 * _u("lp", req.model, req.provider, req.image_sha256, req.prompt)
    top = [{"token": first, "logprob": -0.01}]
    for i, alt in enumerate("abcd"):
        top.append({"token": alt, "logprob": -0.01 - margin - i})
    return top, top[0]["logprob"] - top[1]["logprob"]
