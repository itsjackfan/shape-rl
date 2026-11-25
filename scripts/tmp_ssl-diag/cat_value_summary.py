"""Summary of cat_value.py results (plan agreed with Kaden on 2026-11-15/16; branch ssl-diag). Exploratory: no pass or
fail line (Kaden, 2026-11-16: "Explore first"); every comparison is a paired difference with a 95% interval from
resampling the scored problems (1,000 resamples, the same resample for every representation in a fold); since
2026-11-18 (Kaden) each difference uses the problems both sides score, with the observed difference as its value.
Main file (value_main_*.json), per representation, head and budget: the change score (points before the first
answer; spans of every fourth measured point) with its interval; the same on spans of 128-512 tokens; neighbouring
points; sign agreement (a predicted change of exactly 0 counts as half a hit) beside the share of measured moves that
go down ("always down" scores that share); the share of spans with no predicted change; the value ranking within each
try and within each problem; calibration gap and mean squared error; the fit check (within-try ranking on the head's
own training problems; below 0.1 = the head did not fit, flagged; learned representations only, not position).
Differences: each encoder z against the raw state, the untrained encoder and position alone (same head and budget);
each category value against position (per head and budget), the untrained belief and the count-only guess.
Planted file (value_planted_*.json): per representation, head, budget and strength (1, 4, 24 times the natural variance
along the planted direction), the planted run's change score minus the unplanted run's (labels = half B), with its
interval, and the planted score as a share of the planted signal's own score against half B.
Usage: python cat_value_summary.py OUT   (reads OUT/value_main_*.json and OUT/value_planted_*.json; writes OUT/summary.json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cat_value import paired_shared

OUT = Path(sys.argv[1])
rng = np.random.default_rng(0)
NB = 1000
KEY = ["rep", "head", "planted", "budget", "draw", "fold"]


def read(pattern):
    fs = sorted(glob.glob(str(OUT / pattern)))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_json(f) for f in fs], ignore_index=True)
    d["planted"] = d.planted.astype(float)  # older files hold False / True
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
        """A minus B fold by fold on the problems every row of both scores (Kaden, 2026-11-18): -> (observed difference,
        resampled differences), the same resample for A and B, averaged over the folds both have."""
        folds = sorted({r["fold"] for r in ra} & {r["fold"] for r in rb})
        if not folds:
            return float("nan"), np.full(NB, np.nan)
        obs, out = 0.0, np.zeros(NB)
        for f in folds:
            pa = [r["before_per_problem"] for r in ra if r["fold"] == f]
            pb = [r["before_per_problem"] for r in rb if r["fold"] == f]
            sh = set.intersection(*(set(x) for x in pa + pb))
            res = [paired_shared(x, y, universe[f], draws[f], sh) for x in pa for y in pb]  # mean over pairs = mean A - mean B
            obs += float(np.mean([r_[0] for r_ in res]))
            out += np.mean([r_[1] for r_ in res], 0)
        return obs / len(folds), out / len(folds)

    return boot, paired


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
            # the fit check applies to learned representations only (Kaden, 2026-11-16): not to position or direct readouts
            "fit_below_0.1": int((g.fit_check < 0.1).sum()) if head != "none" and rep != "position" else None,
            "all_points_change": col("all_change"), "runs": len(g),
            "change_512": col("change_512"), "change_1024": col("change_1024")}  # competition set only (spans of 2 and 4 points)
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
