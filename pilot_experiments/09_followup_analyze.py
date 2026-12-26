#!/usr/bin/env python3
"""Follow-up tests: score and analyse one test (no API calls).

    python pilot_experiments/09_followup_analyze.py --config configs/followup.toml --test J   (or B, L, K)

Refuses until every condition of that test holds a row for every request: the pre-registration
allows one analysis per test. Writes <test>.json, <test>.md and scored_<test>.jsonl to results/<run>/.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

from _common import setup

from vpd import followup as fu
from vpd import stats
from vpd.analysis import _agree
from vpd.config import ROOT
from vpd.health import endpoint_health
from vpd.io import read_jsonl, rel, stage_args, write_jsonl


def pct(x, key="mean"):
    if not x or x.get(key) is None or x.get("n") == 0:
        return "no data"
    return f"{100 * x[key]:+.1f} [{100 * x['ci_lo']:+.1f}, {100 * x['ci_hi']:+.1f}]"


def load(cfg, test, items, paths):
    rows = []
    for c in fu.NEEDS[test]:
        f = paths["responses"] / f"{c}.jsonl"
        got = read_jsonl(f) if f.exists() else []
        key = lambda r: (r["endpoint"], r["item_id"], r["repeat"])  # noqa: E731
        want = {(r.endpoint, r.item_id, r.repeat) for r in fu.build(cfg, c, items)}
        if {key(r) for r in got} != want or len(got) != len(want):
            sys.exit(f"{c} is incomplete ({len(got)} of {len(want)} rows). Test {test} is analysed once, "
                     f"after {', '.join(fu.NEEDS[test])}.")
        rows += got
    return fu.score_rows(cfg, rows, {i["item_id"]: i for i in items})


def earlier(cfg, mock, name):
    return read_jsonl(ROOT / "results" / (cfg["followup"][name] + ("_mock" if mock else "")) / "scored.jsonl")


def name(p, q):
    return f"{p} vs {q.split('@')[1]}"


def bare(items, keep):
    """The fields the agreement rule needs, for the items a test uses (cheap to send to workers)."""
    return {i["item_id"]: {"benchmark": i["benchmark"], "task": i["task"]} for i in items if keep(i)}


def slim(d):
    return {i: {"parsed": r["parsed"], "text": r["text"]} for i, r in d.items()}


def pool_map(fn, jobs):
    with ProcessPoolExecutor(max_workers=4) as ex:
        return [f.result() for f in [ex.submit(fn, *j) for j in jobs]]


def test_j(cfg, mock, items, rows, n_boot, seed):
    f, main, text = cfg["followup"], earlier(cfg, mock, "image_run"), earlier(cfg, mock, "text_run")
    I = bare(items, lambda i: "context" in i)
    u = {v: fu.uncertainty(I, [r for r in rows if r["condition"] == c], int(f["min_draws"])) for v, c in (("image", "U1"), ("text", "U2"))}
    eps = {e["endpoint"]: e for e in fu.endpoints_for(cfg, "U1")}
    pairs = [(p, q) for p, q in fu.provider_pairs(cfg) if p in eps]
    get = {(c, e): fu.by_item(src, c, e) for src, cs in ((main, ("A1", "A2")), (text, ("T1", "T2"))) for c in cs for e in eps}
    jobs, keys = [], []
    for p, q in pairs:
        for b in ("chartqa", "textvqa"):
            sub = {i: it for i, it in I.items() if it["benchmark"] == b}
            hosts = [e for e in (p, q) if fu.sampled(cfg, eps[e], {"benchmark": b})]
            ei, et = (fu.excess(sub, get[a, p], get[c, p], get[a, q], get[c, q]) for a, c in (("A1", "A2"), ("T1", "T2")))
            ui, ut = ([u[v].get(e, {}) for e in hosts] for v in ("image", "text"))
            jobs.append((ei, et, ui, ut, f["bins"], int(f["min_bin"]), n_boot, seed))
            keys.append((name(p, q), b))
    out = {}
    for (k, b), r in zip(keys, pool_map(fu.image_effect, jobs)):
        out.setdefault(k, {})[b] = r
    unstable = {}
    for s in eps:
        for v, (a, b) in (("image", ("A1", "A2")), ("text", ("T1", "T2"))):
            ids = [i for i in I if i in u[v].get(s, {}) and i in get[a, s] and i in get[b, s]]
            unstable[f"{s}, {v}"] = {"n": len(ids), "mean_u": sum(u[v][s][i] for i in ids) / len(ids) if ids else None,
                                     "r_with_own_change_at_temperature_0": fu.pearson(
                                         [u[v][s][i] for i in ids], [float(not _agree(I[i], get[a, s][i], get[b, s][i])) for i in ids])}
    bad = {e.split("@")[0] for e, h in endpoint_health(rows, conditions=None).items() if not h["usable"]}
    ok = [m for m in cfg["analysis"]["confirmatory_models"] if m not in bad]
    hyp = {h: fu.holm_family({k: v["chartqa"].get(part) or {} for k, v in out.items()}, ok)
           for h, part in (("J-H1", "both"), ("J-H2", "uncertain_minus_certain"))}
    md = ["Image minus text at equal uncertainty, in points, with 95% CIs. J-H1 needs both the matched and the",
          "noise-corrected estimate to be above 0. TextVQA was sampled on one provider and is descriptive.", "",
          "| pair | benchmark | n | raw | matched | noise-corrected | uncertain minus certain |", "|---|---|---|---|---|---|---|"]
    md += [f"| {k} | {b} | {r['n']} | {100 * r['raw']:+.1f} | {pct(r['matched'], 'diff')} | {pct(r.get('noise_corrected'), 'diff')} | "
           f"{pct(r['uncertain_minus_certain'], 'diff')} |" for k, v in out.items() for b, r in v.items() if r["n"]]
    md += ["", *(f"{h}, {k}: {'supported' if x['supported'] else 'not supported'} (Holm p {x['holm_p']:.4f})" for h, t in hyp.items() for k, x in t.items())]
    return {"hypotheses_chartqa": hyp, "pairs": out, "uncertainty": unstable}, md


def b_part(kind, vals, margin, n_boot, seed):
    if kind == "excess":
        return stats.excess_test(vals, n_boot, seed)
    return stats.tost_equivalence(vals, margin, n_boot, seed)


def test_b(cfg, mock, items, rows, n_boot, seed):
    I, margin = bare(items, lambda i: i["benchmark"] in fu.FINE), float(cfg["followup"]["margin"])
    second = fu.second_endpoint(cfg)["endpoint"]
    first = second.rsplit("/", 1)[0]
    p0, p1, q0, q1 = (fu.by_item(rows, c, e) for c, e in (("K0", first), ("K0b", first), ("B1", second), ("B2", second)))
    ex = fu.excess(I, p0, p1, q0, q1)
    acc = [p0[i]["correct"] - q0[i]["correct"] for i in I if i in p0 and i in q0]
    benches = sorted({i["benchmark"] for i in I.values()})
    odd = {i for d in (q0, q1) for i, x in d.items() if fu.billed_as_fp8(cfg, x)}       # Deviations 2026-12-26
    clean = [v for i, v in ex.items() if i not in odd]
    r = pool_map(b_part, [("excess", list(ex.values()), margin, n_boot, seed), ("tost", list(ex.values()), margin, n_boot, seed),
                          ("tost", acc, margin, n_boot, seed)]
                 + [("excess", [v for i, v in ex.items() if I[i]["benchmark"] == b], margin, n_boot, seed) for b in benches]
                 + [("excess", clean, margin, n_boot, seed), ("tost", clean, margin, n_boot, seed)])
    h = endpoint_health([x for x in rows if x["endpoint"] in (first, second) and x["condition"] in fu.NEEDS["B"]], conditions=None)
    main = earlier(cfg, mock, "image_run")
    cross = {}
    for p, q in fu.provider_pairs(cfg):
        if p.startswith("gemma@"):
            v = fu.excess(I, *(fu.by_item(main, c, e) for e in (p, q) for c in ("A1", "A2")))
            cross[name(p, q)] = sum(v.values()) / len(v) if v else None
    usable = all(x["usable"] for x in h.values())
    out = {"endpoints": [first, second], "excess": r[0], "negligible": r[1],
           "B-H1": {"p": r[0]["p_one_sided"], "supported": usable and r[0]["p_one_sided"] < 0.05, "usable": usable},
           "accuracy_first_minus_second": {"diff": sum(acc) / len(acc) if acc else None, **r[2]},
           "excess_by_benchmark": dict(zip(benches, r[3:-2])), "cross_company_excess_2026_12_23": cross, "health": h,
           "billed_at_listed_price": {e: fu.billed_like(cfg, rows, e) for e in (first, second)},
           "billed_at_any_fp8_price": {e: sum(fu.billed_as_fp8(cfg, x) for x in v) / len(v) if (v := [x for x in rows if x["endpoint"] == e and not x["error"]]) else None
                                       for e in (first, second)},
           "sensitivity_without_turbo_items_billed_as_fp8": {"items_left_out": len(odd), "excess": r[-2], "negligible": r[-1]}}
    md = [f"{first} vs {second}: excess {pct(r[0], 'excess')} points, one-sided p = {r[0]['p_one_sided']:.4f}. "
          f"B-H1 {'supported' if out['B-H1']['supported'] else 'not supported'}. "
          f"Negligible within ±{100 * margin:g} points: {'yes' if r[1]['equivalent'] else 'not shown'}.", "",
          "| benchmark | excess |", "|---|---|"] + [f"| {b} | {pct(x, 'excess')} |" for b, x in out["excess_by_benchmark"].items()]
    md += ["", "Replies billed at each endpoint's listed price: " + ", ".join(
        f"{e} {'unknown' if v is None else f'{v:.0%}'}" for e, v in out["billed_at_listed_price"].items()) + ".",
           "Replies billed at any fp8 price: " + ", ".join(f"{e} {'unknown' if v is None else f'{v:.0%}'}" for e, v in out["billed_at_any_fp8_price"].items()) + ".",
           "", f"Sensitivity check (see Deviations): without the {len(odd)} items that have a turbo reply billed at an fp8 price, the excess is "
           f"{pct(r[-2], 'excess')} points, one-sided p = {r[-2]['p_one_sided']:.4f}."]
    return out, md


def test_l(cfg, mock, items, rows, n_boot, seed):
    I, f = bare(items, lambda i: i["benchmark"] == "mmstar"), cfg["followup"]
    main = earlier(cfg, mock, "image_run")
    h = endpoint_health(rows, conditions=None)
    out, jobs = {}, []
    for p, q in fu.provider_pairs(cfg):
        four = [fu.by_item(rows, c, e) for e in (p, q) for c in ("L1", "L2")]
        both = fu.excess(I, *four)
        read = {i: v for i, v in both.items() if all(x[i]["parsed"] for x in four)}
        old = fu.excess(I, *(fu.by_item(main, c, e) for e in (p, q) for c in ("A1", "A2")))
        out[name(p, q)] = {"n_answered": len(both), "lost_to_unread": 1 - len(read) / len(both) if both else 1.0}
        jobs += [(list(v.values()), n_boot, seed) for v in (read, both, old)]
    r = pool_map(stats.excess_test, jobs)
    for j, v in enumerate(out.values()):
        v["excess"], v["excess_unread_as_text"], v["excess_32_tokens"] = r[3 * j:3 * j + 3]
        v["conclusive"] = v["lost_to_unread"] <= float(f["max_unread"])
    fine = {k: v["excess"] for k, v in out.items()
            if v["conclusive"] and all(h[e]["usable"] for e in (k.split(" vs ")[0], k.split("@")[0] + "@" + k.split(" vs ")[1]))}
    hyp = {fam: fu.holm_family(fine, ms) for fam, ms in families(cfg).items()}
    eps = {e: {"n": x["n"], "errors": x["errors"], "cut_off": x["truncated"],
               "unread": sum(r["parsed"] is None and not r["error"] for r in rows if r["endpoint"] == e),
               "accuracy_L1": (lambda d: sum(r["correct"] for r in d.values()) / len(d) if d else None)(fu.by_item(rows, "L1", e))}
           for e, x in h.items()}
    md = ["| pair | excess, all four read | items lost | unread compared as text | 32-token result | L-H1 |", "|---|---|---|---|---|---|"]
    done = {k: v for fam in hyp.values() for k, v in fam.items()}
    for k, v in out.items():
        verdict = ("supported" if done[k]["supported"] else "not supported") + f" (Holm p {done[k]['holm_p']:.4f})" if k in done else "inconclusive"
        md.append(f"| {k} | {pct(v['excess'], 'excess')} | {v['lost_to_unread']:.1%} | {pct(v['excess_unread_as_text'], 'excess')} | "
                  f"{pct(v['excess_32_tokens'], 'excess')} | {verdict} |")
    md += ["", "| endpoint | replies | errors | cut off | unread |", "|---|---|---|---|---|"]
    md += [f"| {e} | {x['n']} | {x['errors']} | {x['cut_off']} | {x['unread']} |" for e, x in eps.items()]
    return {"L-H1": hyp, "pairs": out, "endpoints": eps}, md


def test_k(cfg, mock, items, rows, n_boot, seed):
    I, margin = bare(items, lambda i: i["benchmark"] in fu.FINE), float(cfg["followup"]["margin"])
    main = earlier(cfg, mock, "image_run")
    jobs, keys = [], []
    for ep in (e["endpoint"] for e in fu.single_endpoints(cfg)):
        k = [slim(fu.by_item(rows, c, ep)) for c in ("K0", "K0b", "K1", "K2")]
        for p, q in fu.provider_pairs(cfg):
            if ep in (p, q):
                ex = fu.excess(I, *(fu.by_item(main, c, e) for e in (p, q) for c in ("A1", "A2")))
                jobs.append((I, *k, ex, margin, n_boot, seed))
                keys.append((name(p, q), sum(ex.values()) / len(ex) if ex else None))
    out = {k: {"provider_excess": x, **r} for (k, x), r in zip(keys, pool_map(fu.yardstick, jobs))}
    md = ["| pair | provider excess | rewording excess | provider minus rewording | switching provider changes |", "|---|---|---|---|---|"]
    md += [f"| {k} | {'no data' if v['provider_excess'] is None else format(100 * v['provider_excess'], '+.1f')} | {pct(v['reword_excess'])} | "
           f"{pct(v['provider_minus_reword'])} | {v['verdict']} |" for k, v in out.items()]
    return {"pairs": out, "health": endpoint_health(rows, conditions=None)}, md


def families(cfg):
    return {"confirmatory": cfg["analysis"]["confirmatory_models"], "replication": cfg["analysis"]["replication_models"]}


def main() -> None:
    args = stage_args(__doc__, lambda ap: ap.add_argument("--test", required=True, choices=sorted(fu.NEEDS)))
    cfg, run, paths = setup(args)
    if "followup" not in cfg:
        sys.exit("run this with --config configs/followup.toml")
    items = fu.load_items(cfg, args.mock)
    rows = load(cfg, args.test, items, paths)
    write_jsonl(paths["results"] / f"scored_{args.test}.jsonl", rows)
    fn = {"J": test_j, "B": test_b, "L": test_l, "K": test_k}[args.test]
    out, md = fn(cfg, args.mock, items, rows, int(cfg["analysis"]["n_boot"]), int(cfg["run"]["seed"]))
    out = {"test": args.test, "run": run, "mock": args.mock, "run_days_utc": sorted({r["utc_time"][:10] for r in rows if r["utc_time"]}),
           "spend_usd_reported": round(sum(r["cost_usd"] or 0 for r in rows), 4), **out}
    (paths["results"] / f"{args.test}.json").write_text(json.dumps(out, indent=1) + "\n")
    head = [f"# Follow-up test {args.test}: results of run `{run}`", "",
            f"Generated by `pilot_experiments/09_followup_analyze.py`; all numbers are in `{args.test}.json`.",
            "Design and wording: `prereg/prereg_followup.md`.", ""]
    (paths["results"] / f"{args.test}.md").write_text("\n".join(head + md) + "\n")
    print(f"wrote {rel(paths['results'] / (args.test + '.json'))} and {args.test}.md")


if __name__ == "__main__":
    main()
