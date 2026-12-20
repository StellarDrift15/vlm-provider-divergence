import math

from vpd import stats


def test_wilson_known_values():
    lo, hi = stats.wilson(15, 100)
    assert math.isclose(lo, 0.0930, abs_tol=1e-3)
    assert math.isclose(hi, 0.2328, abs_tol=1e-3)
    assert stats.wilson(0, 0)[0] != stats.wilson(0, 0)[0]  # nan


def test_mcnemar_exact():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(stats.mcnemar_exact(10, 0), 2 * 0.5 ** 10)
    assert stats.mcnemar_exact(5, 5) == 1.0


def test_paired_test():
    r = stats.paired_test([1, 1, 0, 0], [1, 0, 0, 1])
    assert r["b"] == 1 and r["c"] == 1 and r["diff"] == 0


def test_excess_positive_and_null():
    pos = stats.excess_test([1.0] * 30 + [0.0] * 70, n_boot=2000)
    assert pos["excess"] == 0.3 and pos["p_one_sided"] < 0.01 and pos["ci_lo"] > 0
    null = stats.excess_test([0.5, -0.5] * 50, n_boot=2000)
    assert null["p_one_sided"] > 0.2


def test_did_and_tost():
    d = stats.did_test([1.0] * 20 + [0.0] * 80, [0.0] * 100, n_boot=2000)
    assert d["diff"] == 0.2 and d["p_one_sided"] < 0.01
    t = stats.tost_equivalence([0.0] * 200, margin=0.02, n_boot=2000)
    assert t["equivalent"]
    t2 = stats.tost_equivalence([1.0] * 10 + [0.0] * 90, margin=0.02, n_boot=2000)
    assert not t2["equivalent"]


def test_holm_monotone():
    h = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == 0.03 and h["c"] == 0.06 and h["b"] == 0.06
