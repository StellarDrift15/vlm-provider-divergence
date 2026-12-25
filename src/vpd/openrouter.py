"""OpenRouter client for image + text requests pinned to one provider.

* Provider pinning: every request names exactly one provider with
  `provider.order=[name]` and `allow_fallbacks=false`, so OpenRouter may not
  silently route it elsewhere. The provider that actually served the request
  is logged; a mismatch is flagged in the health report.
* Cache: every successful response is stored in SQLite under a key built from
  (model, provider, image SHA-256, image format, prompt, temperature, max_tokens,
  repeat index, run tag, mock flag). Reruns cost nothing. The repeat index and run
  tag are part of the key, so a deliberate repeat (A2) or a drift rerun (A6) makes
  fresh calls while an accidental rerun does not. Failures are never cached.
* Budget guards: a hard cap on new calls and on dollars. Dollars are taken from
  OpenRouter's reported cost when present (usage accounting), else estimated from
  the configured prices.
* A7 asks the pinned provider for logprobs (require_parameters, no fallback); if the
  provider refuses, the error is recorded and the item skipped.
* Mock mode returns deterministic fake replies (mock.py) from a separate cache file.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT, to_abs
from .images import data_url

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Request:
    endpoint: str              # "<model_key>@<provider>"
    model: str                 # OpenRouter slug
    provider: str              # provider name as OpenRouter spells it
    item_id: str
    condition: str             # A1..A6 (logged; not part of the cache key)
    prompt: str
    image_path: str            # encoded image bytes on disk; "" = text-only request (T1, T2)
    image_sha256: str
    image_format: str = "png"
    max_tokens: int = 48
    temperature: float = 0.0
    repeat: int = 0
    run_tag: str = ""
    est_usd: float = 0.0
    mock_answer: str | None = None   # mock mode only; never sent
    top_logprobs: int = 0            # A7 only: > 0 asks for logprobs of the generated tokens
    provider_tag: str = ""           # pin one endpoint of a provider (e.g. "deepinfra/fp8"); "" = by name
    extra_body: dict[str, Any] = field(default_factory=dict)   # per-model request fields (e.g. reasoning)
    seed: int | None = None          # None = the run's seed; set only for the temperature-1 draws (U1, U2)

    def key_fields(self, mock: bool, seed: int) -> dict[str, Any]:
        k = {"model": self.model, "provider": self.provider, "image_sha256": self.image_sha256,
             "image_format": self.image_format, "prompt": self.prompt,
             "temperature": self.temperature, "max_tokens": self.max_tokens,
             "repeat": self.repeat, "run_tag": self.run_tag,
             "seed": seed if self.seed is None else self.seed, "mock": mock}
        if self.top_logprobs:        # only when set, so every earlier cache key is unchanged
            k["top_logprobs"] = self.top_logprobs
        if self.provider_tag:
            k["provider_tag"] = self.provider_tag
        if self.extra_body:
            k["extra_body"] = self.extra_body
        return k


@dataclass
class Result:
    text: str
    endpoint: str
    item_id: str
    condition: str
    repeat: int
    run_tag: str
    model_requested: str
    provider_requested: str
    image_sha256: str
    image_format: str
    model_served: str | None = None
    provider_served: str | None = None
    response_id: str | None = None
    finish_reason: str | None = None
    utc_time: str | None = None
    latency_s: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    cache_key: str = ""
    cached: bool = False
    error: str | None = None
    first_token_top: list[dict[str, Any]] | None = None   # A7: [{"token", "logprob"}, ...] for token 1
    logprob_margin: float | None = None                   # A7: logprob(top1) - logprob(top2), token 1

    @property
    def ok(self) -> bool:
        return self.error is None


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                             (key, json.dumps(value, ensure_ascii=False)))
            self._db.commit()


class Client:
    def __init__(self, *, mock: bool = False, concurrency: int = 6, max_new_calls: int | None = None,
                 max_usd: float | None = None, seed: int = 1729, cache_path: Path | None = None,
                 max_retries: int = 5, timeout: float = 120.0):
        self.mock = mock
        self.concurrency = concurrency
        self.max_new_calls = max_new_calls
        self.max_usd = max_usd
        self.seed = seed
        self.max_retries = max_retries
        self.timeout = timeout
        default = ROOT / "cache" / ("mock_cache.sqlite" if mock else "openrouter_cache.sqlite")
        self.cache = Cache(cache_path or default)
        self.new_calls = 0
        self.spent_usd = 0.0
        self._lock = threading.Lock()
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not mock and not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env, fill it in, "
                               "run `set -a; source .env; set +a`, or use --mock.")

    # ----------------------------------------------------------------- cache helpers
    def key(self, req: Request) -> str:
        return _sha(req.key_fields(self.mock, self.seed))

    def is_cached(self, req: Request) -> bool:
        return self.cache.get(self.key(req)) is not None

    # ----------------------------------------------------------------- calls
    def call(self, req: Request) -> Result:
        key = self.key(req)
        hit = self.cache.get(key)
        if hit is not None:
            res = Result(**hit)
            res.cached = True
            # The same input bytes + prompt may serve several items or conditions: the
            # reply is shared, the labels come from this request.
            res.item_id, res.condition, res.endpoint = req.item_id, req.condition, req.endpoint
            return res
        with self._lock:
            if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
                raise BudgetExceeded(f"call guard: {self.new_calls} new calls reached max_new_calls")
            if self.max_usd is not None and self.spent_usd + req.est_usd > self.max_usd:
                raise BudgetExceeded(f"dollar guard: spent ${self.spent_usd:.3f}, next call would pass "
                                     f"max_usd=${self.max_usd:.2f}")
            self.new_calls += 1
        res = self._mock(req) if self.mock else self._api(req)
        res.cache_key = key
        with self._lock:
            self.spent_usd += res.cost_usd if res.cost_usd is not None else (0.0 if self.mock else req.est_usd)
        if res.ok:
            self.cache.put(key, asdict(res))
        return res

    def call_many(self, reqs: list[Request], progress_every: int = 200) -> tuple[list[Result], str | None]:
        """Run requests concurrently. Returns (results, stop_reason); stop_reason is set when a
        budget guard stopped the run early (results then hold everything finished so far)."""
        results: list[Result] = []
        stop: str | None = None
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            futs = [ex.submit(self.call, r) for r in reqs]
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    results.append(f.result())
                except BudgetExceeded as e:
                    stop = str(e)
                if progress_every and i % progress_every == 0:
                    print(f"  {i}/{len(reqs)} done, {self.new_calls} new calls, ~${self.spent_usd:.2f}")
            if stop:
                for f in futs:
                    f.cancel()
        return results, stop

    # ----------------------------------------------------------------- backends
    def _base(self, req: Request) -> dict[str, Any]:
        return dict(endpoint=req.endpoint, item_id=req.item_id, condition=req.condition,
                    repeat=req.repeat, run_tag=req.run_tag, model_requested=req.model,
                    provider_requested=req.provider, image_sha256=req.image_sha256,
                    image_format=req.image_format)

    def _mock(self, req: Request) -> Result:
        from .mock import mock_logprobs, mock_reply

        text = mock_reply(req)
        top, margin = mock_logprobs(req, text) if req.top_logprobs else (None, None)
        return Result(text=text, first_token_top=top, logprob_margin=margin, model_served=req.model, provider_served=req.provider,
                      response_id="mock-" + self.key(req)[:16], finish_reason="stop",
                      utc_time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      latency_s=0.0, cost_usd=0.0, **self._base(req))

    def build_body(self, req: Request) -> dict[str, Any]:
        """The JSON body sent to OpenRouter for one request."""
        content: list[dict[str, Any]] = [{"type": "text", "text": req.prompt}]
        if req.image_path:
            img = to_abs(req.image_path).read_bytes()
            content.insert(0, {"type": "image_url", "image_url": {"url": data_url(img, req.image_format)}})
        elif req.image_sha256 or req.image_format != "none":
            raise ValueError(f"{req.item_id}: request has no image path but is not marked text-only")
        body: dict[str, Any] = {
            "model": req.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "seed": self.seed if req.seed is None else req.seed,
            "provider": {"order": [req.provider_tag or req.provider], "allow_fallbacks": False},
            "usage": {"include": True},
        }
        for k, v in req.extra_body.items():   # per-model fields from [request_extra.<model>]
            if k in body:
                raise ValueError(f"request_extra may not override {k!r}")
            body[k] = v
        if req.top_logprobs:
            # A7: the pinned provider must honour the parameters or fail; no other provider is tried.
            body["logprobs"] = True
            body["top_logprobs"] = req.top_logprobs
            body["provider"]["require_parameters"] = True
        return body

    def _api(self, req: Request) -> Result:
        import requests

        body = self.build_body(req)
        last_err = "unknown error"
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                r = requests.post(CHAT_URL, timeout=self.timeout, json=body, headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "HTTP-Referer": "https://github.com/StellarDrift15/vlm-provider-divergence",
                    "X-Title": "vlm-provider-divergence"})
                if r.status_code == 400 and "usage" in body and "usage" in r.text.lower():
                    body.pop("usage")          # provider rejects usage accounting; cost is estimated
                    continue
                if r.status_code in (408, 409, 425, 429) or r.status_code >= 500:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if r.status_code != 200:   # e.g. the pinned provider cannot serve this request
                    return Result(text="", error=f"HTTP {r.status_code}: {r.text[:300]}", **self._base(req))
                data = r.json()
                if "error" in data:
                    last_err = str(data["error"])[:300]
                    time.sleep(min(2 ** attempt, 30))
                    continue
                choice = data["choices"][0]
                text = (choice.get("message", {}).get("content") or "").strip()
                usage = data.get("usage") or {}
                cost = usage.get("cost")
                if not text:
                    last_err = "empty completion"
                    time.sleep(min(2 ** attempt, 10))
                    continue
                top, margin = None, None
                if req.top_logprobs:
                    top, margin = first_token_logprobs(choice)
                    if top is None:
                        return Result(text=text, error="logprobs requested but not returned",
                                      **self._base(req))
                return Result(text=text, model_served=data.get("model"), first_token_top=top,
                              logprob_margin=margin,
                              provider_served=data.get("provider"), response_id=data.get("id"),
                              finish_reason=choice.get("finish_reason"),
                              utc_time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              latency_s=round(time.time() - t0, 3), usage=usage,
                              cost_usd=float(cost) if cost is not None else None, **self._base(req))
            except Exception as e:  # noqa: BLE001  (network errors are retried)
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(min(2 ** attempt, 30))
        return Result(text="", error=last_err, **self._base(req))


def first_token_logprobs(choice: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, float | None]:
    """Top-k alternatives for the first generated token and the top1 - top2 logprob margin."""
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return None, None
    alts = content[0].get("top_logprobs") or [{"token": content[0].get("token"),
                                                "logprob": content[0].get("logprob")}]
    top = sorted(({"token": a.get("token"), "logprob": float(a["logprob"])} for a in alts
                  if a.get("logprob") is not None), key=lambda a: -a["logprob"])
    if not top:
        return None, None
    margin = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else None
    return top, margin


def make_client(cfg: dict[str, Any], mock: bool) -> Client:
    run = cfg["run"]
    return Client(mock=mock, concurrency=int(run.get("concurrency", 6)),
                  max_new_calls=int(run.get("max_new_calls", 10_000)),
                  max_usd=float(run.get("max_usd", 5.0)), seed=int(run.get("seed", 1729)))
