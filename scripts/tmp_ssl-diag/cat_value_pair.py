"""Cue states against ordinary states on the value test (Kaden, 2026-11-17: "try appending the belief suffix and then
running the hidden state encoder again seeing if it can extract more signal for value there").
Two finished value-test folders on the same problems and points: CUE (states read after the belief's cue,
cat_cue_states.py) and PLAIN (the ordinary states at the same points). For each representation present in both, head
and budget: the change score of each and the paired difference CUE - PLAIN, with a 95% interval from resampling the
scored problems as cat_value_summary.py (1,000 resamples, the same resample for both). Rows that are identical by
construction (position, the belief, the count-only guess when both arms share its rows and batches) must differ by
less than 1e-6, or the script stops: a check of the pairing. Each folder must hold exactly one value_main_*.json.
Usage: python cat_value_pair.py CUE PLAIN [OUT_JSON]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["rep", "head", "planted", "budget", "draw", "fold"]
NB = 1000


def read(d):
    fs = sorted(glob.glob(str(Path(d) / "value_main_*.json")))
    assert len(fs) == 1, f"{d}: expected exactly one value_main_*.json, found {len(fs)} (use a fresh folder)"
    x = pd.concat([pd.read_json(f) for f in fs], ignore_index=True)
    x["planted"] = x.planted.astype(float)
    return x[x.planted == 0].drop_duplicates(subset=KEY, keep="last")


cue, plain = read(sys.argv[1]), read(sys.argv[2])
uni = {}
for f in sorted(set(cue.fold) | set(plain.fold)):
    u = [sorted({p for per in d[d.fold == f].before_per_problem for p in per}) for d in (cue, plain)]
    assert u[0] == u[1], f"fold {f}: the two folders score different problems"
    uni[f] = u[0]
rng = np.random.default_rng(0)
draws = {f: rng.integers(len(u), size=(NB, len(u))) for f, u in uni.items()}


def boot(rows):
    out = np.zeros(NB)
    for r in rows:
        per, u, k = r["before_per_problem"], uni[r["fold"]], draws[r["fold"]]
        rho = np.array([per[p][0] if p in per else 0.0 for p in u])
        n = np.array([per[p][1] if p in per else 0.0 for p in u], float)
        out += (rho[k] * n[k]).sum(1) / np.maximum(n[k].sum(1), 1)
    return out / len(rows)


ci = lambda b: [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
res = {}
for (rep, head, budget), gc in cue.groupby(["rep", "head", "budget"]):
    gp = plain[(plain["rep"] == rep) & (plain["head"] == head) & (plain["budget"] == budget)]  # plain.head is a method
    if not len(gp):
        continue
    kc, kp = sorted(map(tuple, gc[["draw", "fold"]].values)), sorted(map(tuple, gp[["draw", "fold"]].values))
    assert kc == kp, (rep, head, budget, "different draws or folds")
    bc, bp = boot(gc.to_dict("records")), boot(gp.to_dict("records"))
    m = lambda g, c: round(float(g[c].mean()), 4) if c in g and g[c].notna().any() else None
    res[f"{rep} | {head} | {budget}"] = {
        "cue": m(gc, "before_change"), "plain": m(gp, "before_change"), "cue_minus_plain": round(float((bc - bp).mean()), 4),
        "ci95": ci(bc - bp), "cue_128_512": m(gc, "before_change_128_512"), "plain_128_512": m(gp, "before_change_128_512"),
        "cue_512": m(gc, "change_512"), "plain_512": m(gp, "change_512"), "cue_1024": m(gc, "change_1024"), "plain_1024": m(gp, "change_1024")}
same = [k for k in res if k.startswith(("position ", "belief ", "catvalue_countonly "))]  # identical by construction
bad = {k: res[k]["cue_minus_plain"] for k in same if abs(res[k]["cue_minus_plain"]) > 1e-6 or max(map(abs, res[k]["ci95"])) > 1e-6}
assert not bad, f"rows that must be identical in both folders differ: {bad}"
print(f"pairing check passed: {len(same)} rows identical by construction differ by less than 1e-6")
for k, v in res.items():
    extra = "".join(f"  {s}: {v['cue_' + s]:+.3f} vs {v['plain_' + s]:+.3f}" for s in ("128_512", "512", "1024")
                    if v["cue_" + s] is not None and v["plain_" + s] is not None)
    print(f"{k:<28} cue {v['cue']:+.3f}  plain {v['plain']:+.3f}  cue - plain {v['cue_minus_plain']:+.3f} "
          f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{extra}")
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
