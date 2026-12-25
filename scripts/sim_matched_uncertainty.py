#!/usr/bin/env python3
"""False-pass rate and power of follow-up test J (prereg/prereg_followup.md) on made-up data. Free.

    python scripts/sim_matched_uncertainty.py [--repeats 400]     (under a minute; uses 4 processes)

Each item has a margin d between its two best answers, separately with the image and with text. A
provider adds a lasting shift, and each temperature-0 call a small one; the sign picks the answer.
Ten temperature-1 draws per provider give the uncertainty u. In the "null" worlds a provider shifts
image and text by the same amount, so images change only how close items are to a tie, and J-H1
should pass at most 5% of the time. In the "real" worlds the shift is larger with the image.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpd.followup import merge_bins  # noqa: E402

N, BOOT, LEAST = 500, 300, 10
# share of near-tie items (image, text), spread of d, provider shift (text), call shift, provider shift (image)
WORLDS = {
    "null, mild gap in uncertainty": (.35, .25, 2.5, .7, .15, .7),
    "null, big gap": (.45, .15, 2.5, .7, .15, .7),
    "null, big gap, near ties": (.30, .10, 1.2, .5, .15, .5),
    "null, almost only images uncertain": (.60, .20, 3., .7, .2, .7),
    "null, large provider shifts": (.18, .06, 2., 2., .15, 2.),
    "null, larger provider shifts": (.14, .045, 2.5, 3.5, .15, 3.5),
    "null, wide margins, large shifts": (.35, .05, 5., 2., .15, 2.),
    "null, noisy repeats": (.35, .10, 2., 1., .6, 1.),
    "null, 8-point gap in excess": (.40, .04, 2., 1.5, .15, 1.5),
    "real, mild gap": (.35, .25, 2.5, .45, .15, 1.2),
    "real, no gap": (.30, .30, 2.5, .4, .15, 1.2),
    "real, smaller effect": (.35, .25, 2.5, .45, .15, .9),
    "real, big gap": (.40, .18, 2.5, .5, .15, 1.1),
}


def version(rng, near, spread, shift, call):
    """(excess, u on each provider) for one version of every item."""
    d = np.where(rng.random(N) < near, np.abs(rng.normal(0, spread, N)), 12.)
    h = rng.normal(0, shift, (2, N))
    a = (d + h + rng.normal(0, call, (2, 2, N))) > 0          # [repeat, provider, item]
    k = rng.binomial(10, 1 / (1 + np.exp(-(d + h))))
    return (a[0, 0] != a[0, 1]) - (a[0] != a[1]).sum(0) / 2, 2 * k * (10 - k) / 90


def matched(ei, et, ui, ut, edges, w):
    bi, bt = (sum((u > e + 1e-9).astype(int) for e in edges) for u in (ui, ut))
    m = np.array(merge_bins(bi.tolist(), bt.tolist(), len(edges) + 1, LEAST))
    out = 0
    for g in set(m.tolist()):
        i, t = m[bi] == g, m[bt] == g
        ni, nt = w @ i, w @ t
        out = out + (ni + nt) / (2 * N) * (w @ (ei * i) / np.maximum(ni, 1) - w @ (et * t) / np.maximum(nt, 1))
    return out


def corrected(ei, et, ui, ut, w):
    num, den, diff, gap = 0, 0, 0, 0
    for e, (a, b), sign in ((ei, ui, 1), (et, ut, -1)):
        me, ma, mb = w @ e / N, w @ a / N, w @ b / N
        num = num + w @ (e * (a + b) / 2) / N - me * (ma + mb) / 2
        den = den + w @ (a * b) / N - ma * mb
        diff, gap = diff + sign * me, gap + sign * (ma + mb) / 2
    return diff - num / den * gap


def run(job):
    name, seed, repeats = job
    fi, ft, spread, shift, call, shift_image = WORLDS[name]
    rng, out = np.random.default_rng(seed), []
    for _ in range(repeats):
        ei, ui = version(rng, fi, spread, shift_image, call)
        et, ut = version(rng, ft, spread, shift, call)
        w = np.vstack([np.ones(N), rng.multinomial(N, np.ones(N) / N, BOOT)]).astype(float)
        ests = (matched(ei, et, ui[0], ut[0], [0, .2, .5], w), matched(ei, et, ui.mean(0), ut.mean(0), [0, .3, .5], w),
                corrected(ei, et, ui, ut, w))
        ok = [np.mean(v[1:] <= 0) < .05 for v in ests]
        out.append([ei.mean(), et.mean(), ui.mean(), ut.mean(), *ok, ok[1] and ok[2]])
    return name, np.array(out, float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=400)
    n = ap.parse_args().repeats // 4
    jobs = [(k, 1000 * i + j, n) for i, k in enumerate(WORLDS) for j in range(4)]
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(run, jobs))
    print(f"{4 * n} simulated studies per world, 500 items, {BOOT} resamples each, one-sided 5% test")
    print(f"{'world':36s} excess img/text   u img/text   first draft*  two providers   noise-corrected   both needed")
    for k in WORLDS:
        m = np.vstack([r for name, r in got if name == k]).mean(0)
        print(f"{k:36s} {100 * m[0]:6.1f} /{100 * m[1]:5.1f}   {m[2]:.2f} / {m[3]:.2f} {m[4]:13.0%} {m[5]:15.0%} {m[6]:17.0%} {m[7]:13.0%}")
    print("* first draft: matching on u from one provider, with a bin edge at 0.2 in place of 0.3")
