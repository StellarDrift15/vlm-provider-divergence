"""Test I (prereg/prereg_followup.md): two people check whether scored disagreements are real.

A blind sample of A1 answer pairs becomes one self-contained HTML page per rater. The page shows
the image, the question and the two answers, and saves the labels as a CSV. Which providers,
models and rows are controls is written to a separate key file.
"""

from __future__ import annotations

import base64
import html
import json
import random
from io import BytesIO
from typing import Any

from .analysis import _agree
from .stats import wilson

BENCHES = ("ocrbench", "textvqa", "chartqa")
LABELS = ("same", "different", "cannot tell")
QUOTA = {"qwen": (50, 10), "gemma": (10, 2)}    # (disagreements, controls) per provider pair


def sample(items: dict[str, dict[str, Any]], a1: dict[str, dict[str, dict[str, Any]]], pairs: list[tuple[str, str]],
           seed: int, quota: dict[str, tuple[int, int]] = QUOTA) -> list[dict[str, Any]]:
    """a1: {endpoint: {item: reply}}. No item is used twice; the left/right order is random."""
    rng, used, out = random.Random(seed), set(), []
    for control in (False, True):
        for p, q in pairs:
            family = "gemma" if p.startswith("gemma@") else "qwen"
            pool = [i for i in sorted(items) if items[i]["benchmark"] in BENCHES and i not in used
                    and i in a1[p] and i in a1[q] and a1[p][i]["text"] != a1[q][i]["text"]
                    and _agree(items[i], a1[p][i], a1[q][i]) == control]
            n = quota[family][control]
            if len(pool) < n:
                raise SystemExit(f"{p} vs {q}: only {len(pool)} of {n} rows available")
            for i in rng.sample(pool, n):
                used.add(i)
                left, right = rng.sample([p, q], 2)
                out.append({"item_id": i, "family": family, "control": control, "left": left, "right": right,
                            "left_text": a1[left][i]["text"], "right_text": a1[right][i]["text"]})
    rng.shuffle(out)
    return [{"code": f"r{k:03d}", **r} for k, r in enumerate(out, 1)]


def jpeg(path) -> str:
    from PIL import Image

    b = BytesIO()
    with Image.open(path) as im:
        im.convert("RGB").save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Answer check, rater __RATER__</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:0 auto;padding:16px;color:#1a1a1a;background:#fff}
img{max-width:100%;max-height:460px;display:block;margin:8px 0;border:1px solid #ccc}
section{border-top:1px solid #ccc;padding:20px 0}.a{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.a div{border:1px solid #bbb;border-radius:6px;padding:10px;white-space:pre-wrap;overflow-wrap:anywhere}
label{margin-right:20px}header{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #333}
button{font:inherit;padding:6px 14px}</style>
<header><strong>Rater __RATER__</strong> &middot; <span id="n"></span> <button id="save">Download my labels</button></header>
<h1>Do the two answers mean the same thing?</h1>
<p>For each question, choose whether the two answers have the <b>same meaning</b> or a <b>different meaning</b>.
Ignore spelling style, capital letters, punctuation, units left out and extra words that do not change the answer.
It does not matter whether either answer is correct. Work alone, and do not discuss any row until both of you are done.
Your labels are kept in this browser as you go. Download them when you finish.</p>
__ROWS__
<script>const K='handcheck-__RATER__',s=JSON.parse(localStorage.getItem(K)||'{}'),R=[...document.querySelectorAll('section')];
const n=()=>document.getElementById('n').textContent=Object.keys(s).length+' of '+R.length+' done';
for(const r of R)for(const i of r.querySelectorAll('input')){i.checked=s[r.id]===i.value;
i.onchange=()=>{s[r.id]=i.value;localStorage.setItem(K,JSON.stringify(s));n()}}n();
document.getElementById('save').onclick=()=>{const left=R.filter(r=>!s[r.id]);
if(left.length&&!confirm(left.length+' rows have no label yet. Download anyway?')){left[0].scrollIntoView();return}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['code,label\\n'+R.filter(r=>s[r.id]).map(r=>r.id+','+s[r.id]).join('\\n')+'\\n']));
a.download='labels___RATER__.csv';a.click()}</script></html>
"""


def page(rows: list[dict[str, Any]], items: dict[str, dict[str, Any]], rater: str, seed: int, image=jpeg) -> str:
    """One rater's page. Rows come in a different random order for each rater."""
    rows = list(rows)
    random.Random(f"{seed}-{rater}").shuffle(rows)
    e, out = html.escape, []
    for r in rows:
        it = items[r["item_id"]]
        radios = "".join(f'<label><input type="radio" name="{r["code"]}" value="{v}"> {t}</label>' for v, t in
                         zip(LABELS, ("Same meaning", "Different meaning", "Cannot tell")))
        out.append(f'<section id="{r["code"]}"><img alt="" src="data:image/jpeg;base64,{image(it["image_path"])}">'
                   f'<p><b>{e(it["question"])}</b></p><div class="a"><div>{e(r["left_text"])}</div><div>{e(r["right_text"])}</div></div>'
                   f"<p>{radios}</p></section>")
    return PAGE.replace("__RATER__", e(rater)).replace("__ROWS__", "\n".join(out))


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(v) / n) * (b.count(v) / n) for v in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else None


def analyse(key: list[dict[str, Any]], one: dict[str, str], two: dict[str, str],
            agreed: dict[str, str] | None = None, floor: float = 0.80) -> dict[str, Any]:
    codes = [r["code"] for r in key]
    for who, lab in (("rater 1", one), ("rater 2", two)):
        if (bad := [c for c in codes if lab.get(c) not in LABELS]) or set(lab) - set(codes):
            raise SystemExit(f"{who}: {len(bad)} rows without a valid label, {len(set(lab) - set(codes))} unknown rows")
    split = [c for c in codes if one[c] != two[c]]

    def share(rows, want):
        k = sum(one[r["code"]] == two[r["code"]] == want for r in rows)
        lo, hi = wilson(k, len(rows))
        return {"n": len(rows), "k": k, "share": k / len(rows) if rows else None, "wilson95": [lo, hi]}
    out: dict[str, Any] = {"n": len(codes), "kappa": kappa([one[c] for c in codes], [two[c] for c in codes]),
                           "rows_to_discuss": split, "controls_both_same": share([r for r in key if r["control"]], "same")}
    for fam in ("qwen", "gemma"):
        rows = [r for r in key if r["family"] == fam and not r["control"]]
        out[fam] = {"both_different": share(rows, "different")}
        out[fam]["report_adjusted_effect"] = bool(rows) and out[fam]["both_different"]["share"] < floor
        if agreed is not None:
            final = {r["code"]: agreed.get(r["code"]) if r["code"] in split else one[r["code"]] for r in rows}
            if any(v not in LABELS for v in final.values()):
                raise SystemExit("the agreed labels do not cover every row the raters split on")
            out[fam]["different_after_discussion"] = sum(v == "different" for v in final.values()) / len(rows) if rows else None
    return out


def read_labels(path) -> dict[str, str]:
    import csv

    with open(path, newline="") as fh:
        return {r["code"].strip(): r["label"].strip() for r in csv.DictReader(fh)}


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"
