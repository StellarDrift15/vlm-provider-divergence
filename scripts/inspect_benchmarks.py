#!/usr/bin/env python3
"""Print each benchmark's columns and its first example (streams one row; small download).

Run this first on your machine. If a column name differs from what
src/vpd/benchmarks.py expects (FIELDS), fix FIELDS before `make items`.
Also read each dataset's Hugging Face card for its licence and terms.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vpd.benchmarks import FIELDS, SPECS  # noqa: E402

try:
    from datasets import load_dataset
except ImportError:
    sys.exit("pip install datasets   (or: make setup)")

for key, spec in SPECS.items():
    print(f"\n== {key}: {spec['hf']} [{spec['split']}]")
    try:
        ds = load_dataset(spec["hf"], split=spec["split"], streaming=True)
        row = next(iter(ds))
    except Exception as e:  # noqa: BLE001
        print(f"   could not load: {type(e).__name__}: {e}")
        continue
    for col, val in row.items():
        shown = f"<image {getattr(val, 'size', '')}>" if hasattr(val, "size") and hasattr(val, "mode") else repr(val)[:120]
        print(f"   {col:20s} {shown}")
    expected = {role: names for role, names in FIELDS[key].items() if role != "meta"}
    for role, names in expected.items():
        hit = [n for n in names if n in row]
        print(f"   -> {role}: {'OK (' + hit[0] + ')' if hit else 'MISSING: expected one of ' + str(names)}")
