"""Diagnostic (2026-11-20): why do the SPR arm's value CHANGES rank better than the main arm's far from the answer while its
checking LOSS is the same? A change's error is the later point's error minus the earlier one's: dv - dy = e_b - e_a, with
e = reader value - measured value (8 continuations). So the change error is small when errors are small OR when the two
points' errors are alike (they cancel). Per arm, far from the answer (span ends > 1,024 tokens before the answer), competition
set: spread of the errors (problem-centred, minus the continuation noise y(1-y)/7), correlation of the two ends' errors
(continuations at different points are independent, so no noise bias in the covariance), spread of the change errors,
correlation of value change with measured change. Problems resampled for intervals of SPR minus main.
Usage: python cat_spr_errors.py MAIN_VALUES_NPZ SPR_VALUES_NPZ OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np

from cat_far import BINS, comp_points, kind_of
from cat_value import spans

P = comp_points()
y = P.v.values
prob = P.prompt_id.values
tt = P.t.values.astype(int)
Z = {k: np.load(f, allow_pickle=True) for k, f in (("main", sys.argv[1]), ("spr", sys.argv[2]))}
for z in Z.values():
    assert np.array_equal(z["keys"].astype(str), P.trace_id.values.astype(str)) and np.array_equal(z["t"], tt)
V = {"adapter off": Z["main"]["off"], "main arm": Z["main"]["on"], "SPR arm": Z["spr"]["on"]}
noise = y * (1 - y) / 7


def stats(v, a, b):
    e = v - y
    ea, eb = e[a], e[b]
    pa = prob[a]
    # problem-centre each end's errors (a problem-wide bias cancels in within-problem change ranks)
    def pc(x):
        out = x.copy()
        for p in np.unique(pa):
            m = pa == p
            out[m] = x[m] - x[m].mean()
        return out
    ca, cb = pc(ea), pc(eb)
    var_a = ca.var() - noise[a].mean()
    var_b = cb.var() - noise[b].mean()
    cov = (ca * cb).mean()
    dv, dy = v[b] - v[a], y[b] - y[a]
    cdv, cdy = pc(dv), pc(dy)
    return {"error spread (sd, noise removed)": float(np.sqrt(max((var_a + var_b) / 2, 0))),
            "error correlation of the two ends": float(cov / np.sqrt(max(var_a, 1e-12) * max(var_b, 1e-12))),
            "change error spread (sd)": float(np.sqrt(((cdv - cdy) ** 2).mean() - (noise[a] + noise[b]).mean())),
            "value change spread (sd)": float(cdv.std()),
            "correlation of value change with measured change": float(np.corrcoef(cdv, cdy)[0, 1])}


out = {}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    kind = kind_of(tt[a], tt[b], P["first"].values[a])
    ok = (kind == BINS[2]) & np.all([np.isfinite(v[a]) & np.isfinite(v[b]) for v in V.values()], 0)
    a, b = a[ok], b[ok]
    cell = {"spans": int(len(a)), "problems": int(len(np.unique(prob[a])))}
    for nm, v in V.items():
        cell[nm] = {k: round(x, 4) for k, x in stats(v, a, b).items()}
    probs = np.unique(prob[a])
    pi = {p: np.flatnonzero(prob[a] == p) for p in probs}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(500):
        ix = np.concatenate([pi[p] for p in rng.choice(probs, len(probs))])
        s1, s0 = stats(V["SPR arm"], a[ix], b[ix]), stats(V["main arm"], a[ix], b[ix])
        diffs.append({k: s1[k] - s0[k] for k in s1})
    cell["SPR minus main (95% interval, problems resampled)"] = {
        k: [round(cell["SPR arm"][k] - cell["main arm"][k], 4), [round(float(np.percentile([d[k] for d in diffs], q)), 4) for q in (2.5, 97.5)]]
        for k in diffs[0]}
    out[lab] = cell
    print(lab, json.dumps(cell, indent=1), flush=True)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
