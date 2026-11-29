"""Summarize credit, the change in predicted or measured value over a span in one try. Read value_main_*.json and
value_planted_*.json from OUT. Within each file pattern, keep one row per representation, head, planted strength,
budget, draw and fold. For duplicate keys, keep the last row in sorted filename order. Use a separate directory per
layer and split seed. Each per-problem entry holds a within-problem rank correlation and its span count.

In summary.json, scores gives the mean pre-answer change score per representation, readout and budget. change_ci95
uses the 2.5th and 97.5th percentiles of 1,000 problem resamples, shared across rows within each fold. Weight
correlations by span count within a row, then average rows. sign gives half credit for a predicted tie on a nonzero
measured change. down_share is the sign accuracy of always predicting a decrease. fit_below_0.1 counts fits with
within-try training rank below 0.1, excluding position and direct values. The writer can emit bare NaN for unavailable
numeric fields in summary.json. Strict JSON readers reject that spelling.

differences compares each trained encoder with raw states, the random encoder and position at the same budget and
with the same readout. Direct category values have position, belief and count-only comparisons where available.
Within each common fold, compare only problems that every row on both sides scored. An empty intersection gives that
fold a difference of zero. The interval resamples whole problems. A fold also contributes zero in any draw that misses
all its eligible spans. With no common fold, the difference and interval are undefined.
planted compares each signal strength with zero strength using the same held-out outcome half. share_of_ceiling
divides the planted score by the first outcome half's own change score against the second when that score is positive.

Usage: python -m credit_studies.spr.cat_value_summary OUT
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit_studies.spr.cat_value import paired_shared

rng = np.random.default_rng(0)
NB = 1000
KEY = ["rep", "head", "planted", "budget", "draw", "fold"]


def read(pattern):
    fs = sorted(glob.glob(str(OUT / pattern)))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_json(f) for f in fs], ignore_index=True)
    d["planted"] = d.planted.astype(float)
    return d.drop_duplicates(subset=KEY, keep="last")


def boot_factory(d):
    universe = {f: sorted({p for per in d[d.fold == f].before_per_problem for p in per}) for f in d.fold.unique()}
    draws = {f: rng.integers(len(u), size=(NB, len(u))) for f, u in universe.items()}

    def boot(rows):
        out = np.zeros(NB)
        for r in rows:
            per, u = r["before_per_problem"], universe[r["fold"]]
            rho = np.array([per[p][0] if p in per else 0.0 for p in u])
            n = np.array([per[p][1] if p in per else 0.0 for p in u], float)
            k = draws[r["fold"]]
            out += (rho[k] * n[k]).sum(1) / np.maximum(n[k].sum(1), 1)
        return out / len(rows)

    def paired(ra, rb):
        """Average A minus B across common folds, using problems scored by every row in each fold.
        Return the observed difference and differences from shared bootstrap samples.
        """
        folds = sorted({r["fold"] for r in ra} & {r["fold"] for r in rb})
        if not folds:
            return float("nan"), np.full(NB, np.nan)
        obs, out = 0.0, np.zeros(NB)
        for f in folds:
            pa = [r["before_per_problem"] for r in ra if r["fold"] == f]
            pb = [r["before_per_problem"] for r in rb if r["fold"] == f]
            sh = set.intersection(*(set(x) for x in pa + pb))
            res = [paired_shared(x, y, universe[f], draws[f], sh) for x in pa for y in pb]
            obs += float(np.mean([r_[0] for r_ in res]))
            out += np.mean([r_[1] for r_ in res], 0)
        return obs / len(folds), out / len(folds)

    return boot, paired


if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    summary = {}
    m = read("value_main_*.json")
    if len(m):
        boot, paired = boot_factory(m)
        groups, scores, rows_of = {}, {}, {}
        for (rep, head, budget), g in m[m.planted == 0].groupby(["rep", "head", "budget"]):
            b = boot(g.to_dict("records"))
            groups[(rep, head, budget)] = b
            rows_of[(rep, head, budget)] = g.to_dict("records")
            col = lambda c: float(g[c].mean()) if c in g else float("nan")
            scores[f"{rep} | {head} | {budget}"] = {
                "change": col("before_change"), "change_ci95": ci(b), "change_128_512": col("before_change_128_512"),
                "neighbours": col("before_change_neighbours"), "sign": col("before_sign"), "down_share": col("before_down_share"),
                "no_predicted_change": col("before_no_predicted_change"), "rank_within_try": col("before_rank_within_try"),
                "rank_within_problem": col("before_rank"), "calib_gap": col("before_calib_gap"), "mse": col("before_mse"),
                "fit_check": col("fit_check"),
                "fit_below_0.1": int((g.fit_check < 0.1).sum()) if head != "none" and rep != "position" else None,
                "all_points_change": col("all_change"), "runs": len(g),
                "change_512": col("change_512"), "change_1024": col("change_1024")}
        diffs = {}
        for (rep, head, budget), b in groups.items():
            bases = []
            if rep.startswith("z_") and rep != "z_random":
                bases = [(x, head, budget) for x in ("raw", "z_random", "position")]
            if rep.startswith("catvalue_") or rep == "belief":
                bases = [(x, h2, b2) for (x, h2, b2) in groups if x == "position"] + [(x, "none", 0) for x in ("belief", "catvalue_countonly") if x != rep]
            for base in bases:
                if base in groups:
                    d0, x = paired(rows_of[(rep, head, budget)], rows_of[base])
                    diffs[f"{rep} - {base[0]} | {base[1]} | {base[2]}" if rep.startswith(("catvalue_", "belief")) else f"{rep} - {base[0]} | {head} | {budget}"] = {
                        "mean": d0, "ci95": ci(x)}
        summary.update(scores=scores, differences=diffs)
    p = read("value_planted_*.json")
    if len(p):
        boot, paired = boot_factory(p)
        own = p[p.rep == "planted_signal_itself"]
        ceiling = float(own.before_change.mean()) if len(own) else float("nan")
        planted = {}
        for (rep, head, budget), g in p[p.rep != "planted_signal_itself"].groupby(["rep", "head", "budget"]):
            r0 = g[g.planted == 0].to_dict("records")
            for s in sorted(set(g.planted) - {0}):
                gs = g[g.planted == s]
                d0, x = paired(gs.to_dict("records"), r0)
                planted[f"{rep} | {head} | {budget} | x{s:g}"] = {
                    "planted_change": float(gs.before_change.mean()), "unplanted_change": float(g[g.planted == 0].before_change.mean()),
                    "difference": d0, "difference_ci95": ci(x),
                    "share_of_ceiling": float(gs.before_change.mean() / ceiling) if ceiling == ceiling and ceiling > 0 else float("nan")}
        summary.update(planted=planted, planted_ceiling=ceiling)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.get("scores", {}).items():
        print(f"{k:<38} change {v['change']:+.3f} [{v['change_ci95'][0]:+.3f}, {v['change_ci95'][1]:+.3f}]  128-512 {v['change_128_512']:+.3f}  "
              f"sign {v['sign']:.3f} (down {v['down_share']:.3f}, no change {v['no_predicted_change']:.3f})  try-rank {v['rank_within_try']:+.3f}  "
              f"calib {v['calib_gap']:.3f}  fit {v['fit_check']:+.3f} "
              f"({'not applied' if v['fit_below_0.1'] is None else str(v['fit_below_0.1']) + ' below 0.1'})")
    for k, v in summary.get("differences", {}).items():
        print(f"{k:<52} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    for k, v in summary.get("planted", {}).items():
        print(f"planted {k:<40} {v['planted_change']:+.3f} vs {v['unplanted_change']:+.3f}: {v['difference']:+.3f} "
              f"[{v['difference_ci95'][0]:+.3f}, {v['difference_ci95'][1]:+.3f}], share of ceiling {v['share_of_ceiling']:.2f}")
