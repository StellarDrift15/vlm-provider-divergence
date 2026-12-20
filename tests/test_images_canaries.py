from PIL import Image

from vpd import benchmarks, canaries, images


def test_resize_keeps_aspect_and_cap():
    img = Image.new("RGB", (4000, 2000), (10, 20, 30))
    out = images.resize_max_side(img, 1024)
    assert out.size == (1024, 512)
    small = Image.new("RGB", (300, 200))
    assert images.resize_max_side(small, 1024).size == (300, 200)


def test_encode_is_deterministic():
    img = Image.new("RGB", (64, 64), (200, 100, 50))
    assert images.sha256_bytes(images.encode(img)) == images.sha256_bytes(images.encode(img))
    assert images.data_url(b"x", "png").startswith("data:image/png;base64,")
    assert images.qwen_image_tokens(1024, 1024) == 32 * 32 + 2


def test_canaries_deterministic(tmp_path):
    cells = [{"canvas": 256, "font_px": 32, "n": 3}]
    a = canaries.make_canaries(tmp_path / "a", cells, seed=1)
    b = canaries.make_canaries(tmp_path / "b", cells, seed=1)
    assert [r["answers"] for r in a] == [r["answers"] for r in b]
    assert [r["image_sha256"] for r in a] == [r["image_sha256"] for r in b]
    assert all(len(r["answers"][0]) == 6 for r in a)


def test_sampling_is_deterministic_and_excludes():
    a = benchmarks.sample_indices(1000, 50, "chartqa", 1729)
    assert a == benchmarks.sample_indices(1000, 50, "chartqa", 1729)
    b = benchmarks.sample_indices(1000, 50, "chartqa", 1729, exclude=set(a))
    assert not set(a) & set(b)


def test_bbox_conversion():
    assert benchmarks._bbox_norm_xyxy([10, 20, 30, 40], 100, 200) == [0.1, 0.1, 0.4, 0.3]


def test_schema_error_names_columns():
    try:
        benchmarks._pick({"img": 1, "q": 2}, ["image"], "ocrbench", "image")
    except benchmarks.SchemaError as e:
        assert "img" in str(e) and "FIELDS" in str(e)
    else:
        raise AssertionError("expected SchemaError")
