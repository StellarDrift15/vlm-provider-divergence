"""Text-only control (prereg/prereg_textonly.md): the main study's ChartQA and TextVQA
questions with the image replaced by text that ships with the datasets.

T1  every item on every endpoint, no image, repeat 0
T2  the same requests again, repeat 1 (noise floor), starting 2.5-4 h after T1 starts

The image arm is the main study's A1 and A2; nothing is collected again. Both arms use the
same agreement rule and the same excess measure (analysis.py, scoring.py):

    text_excess_i       = excess from T1 and T2
    image_excess_i      = excess from A1 and A2
    image_minus_text_i  = image_excess_i - text_excess_i, on items with all eight replies

T-H1  mean text_excess > 0; T-H2  mean image_minus_text > 0 (one-sided paired bootstrap)

The committed item list holds IDs and SHA-256 hashes; the text itself stays in data/text/.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import subprocess
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import prompts, stats
from .analysis import A2_FLOOR, _agree, _four, _index, split_records, split_test
from .conditions import mock_answer
from .config import DATA, ROOT, endpoint_list, price
from .exploratory import is_loop
from .io import read_jsonl
from .openrouter import Request

CONDITIONS = ("T1", "T2")
TEMPLATE = {"chart": "tasks/chart_text.txt", "vqa": "tasks/vqa_text.txt"}
TAG = "vlm-prereg-textonly"
PREREG = "prereg/prereg_textonly.md"
CHARTQA_ZIP = "https://huggingface.co/datasets/ahmed-masry/ChartQA/resolve/main/ChartQA%20Dataset.zip"
CHARTQA_ETAG = "1f88496e27bb85f3c9abafac2e311e010531e3b55cee69cc9026df158ca8c09e"
POOLS = {"chartqa": ("chartqa",), "textvqa": ("textvqa",), "pooled": ("chartqa", "textvqa")}


# ------------------------------------------------------------------------- source text
class _RemoteFile(io.RawIOBase):
    """A read-only remote file fetched in 1 MB ranges, so a few small files can be taken out
    of a large zip without downloading all of it."""

    BLOCK = 1 << 20

    def __init__(self, url: str, etag: str):
        import requests

        self._get = requests.get
        r = requests.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        found = (r.headers.get("x-linked-etag") or r.headers.get("etag") or "").strip('"')
        if found != etag:
            raise RuntimeError(f"{url} has changed since the design was written (etag {found[:12]}, "
                               f"expected {etag[:12]})")
        self.url, self.size, self.pos = r.url, int(r.headers["content-length"]), 0
        self.blocks: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            end = min(self.size, (i + 1) * self.BLOCK) - 1
            for _ in range(4):
                r = self._get(self.url, headers={"Range": f"bytes={i * self.BLOCK}-{end}"}, timeout=60)
                if r.status_code == 206:
                    break
            else:
                raise RuntimeError(f"range request failed: HTTP {r.status_code}")
            self.blocks[i] = r.content
        return self.blocks[i]

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        start = self.pos % self.BLOCK
        d = self._block(self.pos // self.BLOCK)[start:start + n]
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def chartqa_source() -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """({question type: annotation rows}, {chart name: table text}) of the ChartQA test split."""
    ann, tables = {}, {}
    z = zipfile.ZipFile(io.BufferedReader(_RemoteFile(CHARTQA_ZIP, CHARTQA_ETAG), 1 << 16))
    for name in z.namelist():
        if name.startswith("__MACOSX") or "/test/" not in name:
            continue
        base = name.rsplit("/", 1)[-1]
        if base in ("test_human.json", "test_augmented.json"):
            ann[base.removesuffix(".json").removeprefix("test_") + "_test"] = json.loads(z.read(name))
        elif "/tables/" in name and base.endswith(".csv"):
            tables[base.removesuffix(".csv")] = z.read(name).decode("utf-8")
    return ann, tables


def clean_text(s: str) -> str:
    """The exact text sent: line endings as \\n, whitespace stripped at both ends."""
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def match_chart(item: dict[str, Any], ann: dict[str, list[dict[str, Any]]]) -> str:
    """The chart an item belongs to: the only chart with its question type, question and label."""
    hits = {a["imgname"].rsplit(".", 1)[0] for a in ann[item["meta"]["type"]]
            if a["query"] == item["question"] and str(a["label"]) == item["answers"][0]}
    if len(hits) != 1:
        raise ValueError(f"{item['item_id']}: {len(hits)} matching charts, expected exactly 1")
    return hits.pop()


def textvqa_source(items: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """item_id -> (image ID, OCR tokens joined by spaces in dataset order)."""
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/textvqa", split="validation").select_columns(["image_id", "question", "ocr_tokens"])
    out = {}
    for it in items:
        row = ds[int(it["source_row"])]
        if row["question"] != it["question"]:
            raise ValueError(f"{it['item_id']}: the dataset row holds a different question")
        out[it["item_id"]] = (str(row["image_id"]), " ".join(row["ocr_tokens"] or []))
    return out


# ------------------------------------------------------------------------- item list
def _names(cfg: dict[str, Any], mock: bool) -> tuple[str, str]:
    s = "_mock" if mock else ""
    return cfg["run"]["name"] + s, cfg["textonly"]["image_run"] + s


def text_path(run: str, item_id: str) -> Path:
    return DATA / "text" / run / f"{item_id}.txt"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def item_row(item: dict[str, Any], group: str, text: str) -> dict[str, Any]:
    return {"item_id": item["item_id"], "benchmark": item["benchmark"], "group": group,
            "n_chars": len(text), "text_sha256": sha(text)}


def load_items(cfg: dict[str, Any], mock: bool) -> list[dict[str, Any]]:
    """The frozen list joined with the main study's items; every text is checked against its hash."""
    run, image_run = _names(cfg, mock)
    main = {i["item_id"]: i for i in read_jsonl(DATA / "items" / f"{image_run}.jsonl")}
    out = []
    for r in read_jsonl(DATA / "items" / f"{run}.jsonl"):
        p = text_path(run, r["item_id"])
        if not p.exists():
            raise SystemExit(f"{p.name} is missing: run pilot_experiments/07_textonly_items.py first")
        text = p.read_bytes().decode("utf-8")
        if sha(text) != r["text_sha256"]:
            raise SystemExit(f"{r['item_id']}: the text differs from the frozen SHA-256")
        out.append({**main[r["item_id"]], **r, "context": text})
    return out


# ------------------------------------------------------------------------- requests
def render_prompt(item: dict[str, Any]) -> str:
    return prompts.load(TEMPLATE[item["task"]]).format(context=item["context"], question=item["question"])


def build(cfg: dict[str, Any], condition: str, items: list[dict[str, Any]]) -> list[Request]:
    repeat = CONDITIONS.index(condition)
    reqs = []
    for ep in endpoint_list(cfg):
        pin, pout = price(cfg, ep["endpoint"])
        for it in items:
            prompt, mt = render_prompt(it), int(cfg["run"]["max_tokens"][it["task"]])
            reqs.append(Request(
                endpoint=ep["endpoint"], model=ep["model"], provider=ep["provider"], item_id=it["item_id"],
                condition=condition, prompt=prompt, image_path="", image_sha256="", image_format="none",
                max_tokens=mt, temperature=float(cfg["run"]["temperature"]), repeat=repeat,
                est_usd=((len(prompt) / 2 + 20) * pin + mt * pout) / 1e6,   # numbers are ~2 characters a token
                mock_answer=mock_answer(it), provider_tag=ep["tag"], extra_body=ep["extra"]))
    return reqs


# ------------------------------------------------------------------------- checks before spending
def _times(path: Path) -> list[datetime]:
    return [datetime.fromisoformat(r["utc_time"]) for r in read_jsonl(path) if r.get("utc_time")] if path.exists() else []


def timing_problems(cfg: dict[str, Any], condition: str, t1: list[datetime], own: list[datetime],
                    now: datetime) -> tuple[list[str], list[str]]:
    """(reasons to refuse, notes). `own` holds the condition's replies so far: a condition that
    has already started may be re-run to fill in failed calls."""
    stop, notes = [], []
    lo, hi = (timedelta(hours=h) for h in cfg["textonly"]["t2_gap_hours"])
    if own:
        if now - min(own) > timedelta(hours=24):
            notes.append("more than 24 h since this condition started: a retry now needs a Deviations entry")
    elif condition == "T2":
        if not t1:
            stop.append("no T1 replies yet: run T1 first")
        elif now - min(t1) < lo:
            stop.append(f"T2 may start at {(min(t1) + lo).isoformat(timespec='seconds')} "
                        f"({lo.total_seconds() / 3600:g} h after T1 started)")
        elif now - min(t1) > hi:
            notes.append(f"T1 started more than {hi.total_seconds() / 3600:g} h ago: starting T2 now needs a "
                         "Deviations entry")
    return stop, notes


def _git(*args: str) -> str | None:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def prereg_problem(prereg: str = PREREG, tag: str = TAG) -> str | None:
    """The pre-registration must be tagged, and unchanged since then outside its Deviations."""
    frozen = _git("show", f"{tag}:{prereg}")
    if frozen is None:
        return f"{prereg} is not frozen: tag {tag} does not exist"
    body = lambda s: s.split("\n## Deviations", 1)[0]  # noqa: E731
    if body(frozen) != body((ROOT / prereg).read_text()):
        return f"{prereg} changed after tag {tag} (outside Deviations)"
    return None


def pinned(cfg: dict[str, Any], snap: dict[str, Any]) -> dict[str, str | None]:
    """Listed quantization of every configured endpoint in a snapshot; None if it is not listed."""
    out: dict[str, str | None] = {}
    for ep in endpoint_list(cfg):
        rows = [e for e in ((snap["raw"].get(ep["model"]) or {}).get("data") or {}).get("endpoints") or []
                if (e.get("tag") == ep["tag"] if ep["tag"]
                    else str(e.get("provider_name", "")).lower() == ep["provider"].lower())]
        out[ep["endpoint"]] = str(rows[0].get("quantization")) if rows else None
    return out


def listing_changes(cfg: dict[str, Any], days: list[str]) -> dict[str, str]:
    """Endpoints whose listing on a text-arm run day differs from the image arm's day."""
    ref = pinned(cfg, json.loads((ROOT / cfg["textonly"]["image_snapshot"]).read_text()))
    out = {}
    for day in days:
        p = DATA / "endpoints" / f"{day}.json"
        if not p.exists():
            continue
        for ep, q in pinned(cfg, json.loads(p.read_text())).items():
            if q != ref[ep]:
                out[ep] = f"{day}: listed quantization {q}, was {ref[ep]}"
    return out


def preflight(cfg: dict[str, Any], condition: str, responses: Path, mock: bool) -> tuple[list[str], list[str]]:
    if mock:
        return [], []
    now = datetime.now(timezone.utc)
    stop, notes = timing_problems(cfg, condition, _times(responses / "T1.jsonl"),
                                  _times(responses / f"{condition}.jsonl"), now)
    if (p := prereg_problem()):
        stop.append(p)
    day = now.strftime("%Y-%m-%d")
    if not (DATA / "endpoints" / f"{day}.json").exists():
        stop.append(f"no endpoint snapshot for {day} (UTC): run pilot_experiments/00_snapshot_endpoints.py "
                    "--config configs/main.toml (free; the main config lists every model)")
    notes += [f"{ep} listing changed ({why}); its pairs leave the hypotheses"
              for ep, why in listing_changes(cfg, [day]).items()]
    return stop, notes


# ------------------------------------------------------------------------- analysis
def arm_index(rows: list[dict[str, Any]], first: str, second: str) -> dict[tuple, dict[str, Any]]:
    """Index one arm under the labels analysis.py expects (first = A1, second = A2)."""
    lab = {first: ("A1", 0), second: ("A2", 1)}
    return _index([{**r, "condition": lab[r["condition"]][0], "repeat": lab[r["condition"]][1], "run_tag": ""}
                   for r in rows if r["condition"] in lab])


def item_excess(idx, items: dict[str, dict[str, Any]], ep: str, eq: str) -> dict[str, float]:
    """excess_i by item, on items with all four replies (as analysis.pair_excess, keeping the IDs)."""
    out = {}
    for i, it in items.items():
        p0, p1, q0, q1 = _four(idx, i, ep, eq, A2_FLOOR)
        if all((p0, p1, q0, q1)):
            out[i] = (not _agree(it, p0, q0)) - ((not _agree(it, p0, p1)) + (not _agree(it, q0, q1))) / 2
    return out


def cluster_ci(values: dict[str, float], group: dict[str, str], n_boot: int, seed: int) -> dict[str, Any]:
    """Mean with a 95% percentile interval from resampling groups (charts, photos), not items."""
    g: dict[str, list[float]] = defaultdict(list)
    for i, v in values.items():
        g[group[i]].append(v)
    cells = [(sum(v), len(v)) for _, v in sorted(g.items())]
    if not cells:
        return {"n_groups": 0}
    rng, boot = random.Random(seed), []
    for _ in range(n_boot):
        s = rng.choices(cells, k=len(cells))
        boot.append(sum(a for a, _ in s) / sum(b for _, b in s))
    boot.sort()
    return {"n_groups": len(cells), "mean": sum(values.values()) / len(values),
            "ci_lo": boot[int(math.floor(0.025 * (n_boot - 1)))], "ci_hi": boot[int(math.ceil(0.975 * (n_boot - 1)))]}


def analyse_pair(text_idx, image_idx, items: dict[str, dict[str, Any]], ep: str, eq: str,
                 margin: float, n_boot: int, seed: int) -> dict[str, Any]:
    mk, p = ep.split("@", 1)
    q = eq.split("@", 1)[1]
    out: dict[str, Any] = {"endpoints": [ep, eq]}
    for pool, benches in POOLS.items():
        sub = {i: it for i, it in items.items() if it["benchmark"] in benches}
        text, image = item_excess(text_idx, sub, ep, eq), item_excess(image_idx, sub, ep, eq)
        diff = {i: image[i] - text[i] for i in text if i in image}
        group = {i: it["group"] for i, it in sub.items()}
        out[pool] = {
            "n_items": len(sub),
            "text_excess": stats.excess_test(list(text.values()), n_boot, seed),
            "image_excess": stats.excess_test(list(image.values()), n_boot, seed),
            "image_minus_text": stats.excess_test(list(diff.values()), n_boot, seed),
            "text_excess_negligible": stats.tost_equivalence(list(text.values()), margin, n_boot, seed),
            "text_excess_by_group": cluster_ci(text, group, n_boot, seed),
            "image_minus_text_by_group": cluster_ci(diff, group, n_boot, seed),
            "text_provider_aligned_splits": split_test(
                split_records(text_idx, sub, mk, p, q, benches), min(n_boot, 1000), seed)}
    return out


CONCLUSION = {
    (True, True): "part of the effect appears without images, and it is larger with them",
    (True, False): "the effect appears without images; no evidence that images add to it",
    (False, True): "the effect is larger with images; no evidence of it without them",
    (False, False): "inconclusive"}


def hypotheses(pairs: dict[str, dict[str, Any]], families: dict[str, list[str]],
               excluded: dict[str, str], alpha: float = 0.05) -> dict[str, Any]:
    """T-H1 and T-H2 on ChartQA with Holm inside each family; pairs with an excluded endpoint
    leave the family before the correction."""
    out: dict[str, Any] = {}
    for fam, models in families.items():
        ks = [k for k, v in pairs.items() if k.split(":")[0] in models and not set(v["endpoints"]) & set(excluded)
              and v["chartqa"]["text_excess"]["n"] and v["chartqa"]["image_minus_text"]["n"]]
        h1 = stats.holm({k: pairs[k]["chartqa"]["text_excess"]["p_one_sided"] for k in ks})
        h2 = stats.holm({k: pairs[k]["chartqa"]["image_minus_text"]["p_one_sided"] for k in ks})
        out[fam] = {k: {"T-H1_holm_p": h1[k], "T-H1_supported": h1[k] < alpha,
                        "T-H2_holm_p": h2[k], "T-H2_supported": h2[k] < alpha,
                        "conclusion": CONCLUSION[(h1[k] < alpha, h2[k] < alpha)],
                        "text_effect_negligible": pairs[k]["chartqa"]["text_excess_negligible"]["equivalent"]}
                    for k in ks}
    return out


def endpoint_table(text_rows, text_idx, image_idx, items, endpoints: list[str]) -> dict[str, dict[str, Any]]:
    """Accuracy in both arms on the items answered in both; loops and cut-off replies in T1 and T2."""
    out = {}
    for ep in endpoints:
        acc = {}
        for b in POOLS["pooled"]:
            both = [(text_idx[k], image_idx[k]) for i, it in items.items() if it["benchmark"] == b
                    and (k := ("A1", "", 0, ep, i)) in text_idx and k in image_idx]
            if both:
                acc[b] = {"n": len(both), "text": sum(int(t["correct"]) for t, _ in both) / len(both),
                          "image": sum(int(m["correct"]) for _, m in both) / len(both)}
        ok = [r for r in text_rows if r["endpoint"] == ep and not r["error"]]
        out[ep] = {"accuracy": acc, "n_replies": len(ok), "loops": sum(is_loop(r["text"]) for r in ok),
                   "cut_off": sum(r["finish_reason"] == "length" for r in ok)}
    return out
