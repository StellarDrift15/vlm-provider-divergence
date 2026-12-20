import pytest
from PIL import Image

from vpd import images
from vpd.openrouter import BudgetExceeded, Client, Request


def _req(tmp_path, **kw):
    p = tmp_path / "x.png"
    b = images.encode(Image.new("RGB", (32, 32)))
    p.write_bytes(b)
    base = dict(endpoint="large@ProvA", model="m", provider="ProvA", item_id="i1", condition="A1",
                prompt="What number is written in this image? Reply with the digits only.",
                image_path=str(p), image_sha256=images.sha256_bytes(b), mock_answer="123456", est_usd=0.001)
    base.update(kw)
    return Request(**base)


def test_cache_hit_and_repeat_key(tmp_path):
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite")
    r1 = c.call(_req(tmp_path))
    r2 = c.call(_req(tmp_path))
    assert not r1.cached and r2.cached and r1.text == r2.text and c.new_calls == 1
    c.call(_req(tmp_path, repeat=1))             # a deliberate repeat is a new call
    c.call(_req(tmp_path, provider="ProvB", endpoint="large@ProvB"))
    c.call(_req(tmp_path, condition="A5"))       # condition label alone does not change the key
    assert c.new_calls == 3


def test_budget_guards(tmp_path):
    c = Client(mock=True, cache_path=tmp_path / "c.sqlite", max_new_calls=1)
    c.call(_req(tmp_path))
    shared = c.call(_req(tmp_path, item_id="i2"))  # identical input bytes + prompt: served from cache
    assert c.new_calls == 1 and shared.cached and shared.item_id == "i2"
    with pytest.raises(BudgetExceeded):
        c.call(_req(tmp_path, item_id="i2", prompt="Another question?"))


def test_dollar_guard_blocks_before_spending(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    c = Client(mock=False, cache_path=tmp_path / "d.sqlite", max_usd=0.0005)
    with pytest.raises(BudgetExceeded):
        c.call(_req(tmp_path, est_usd=0.001))
    assert c.new_calls == 0
