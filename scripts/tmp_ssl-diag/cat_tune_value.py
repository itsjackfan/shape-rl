"""Step 1 value scoring (Kaden, 2026-11-18: "Yes to both, go ahead with step 1."): the value-change score on the
competition set for the maps of cat_tune.py (FOLDER/*.values.parquet: V_trained, V_trained_ro, V_untrained per run), the
belief and the clean comparison readouts (cue and ordinary state, layer 32; ctrl_loo3_comp.parquet no_stage_50), all on
the SAME spans: spans whose two ends have a value from every method. Spans of 1,024 tokens (primary far from the answer)
and of 256 tokens, by distance bin before the answer's first appearance (cat_far.py); labels = the mean of all 8
continuations (cat_far.comp_points); 95% intervals from resampling problems (seed 0, as cat_far.py); paired differences on
the problems both score (cat_value.paired_shared): each trained map minus the belief, minus its own run's untrained readout,
and window minus single point for the same input and ridge choice. Half-against-half figures from far_power.json beside.
Size-aware scores (Kaden, 2026-11-18: "Yes, go ahead with all three as recommended"), beside the rank score:
  size gain = mean over spans of dy^2 - (dy - dp)^2 = 2 dy dp - dp^2 (dy = measured change from all 8 continuations, dp =
    the method's change): how much the method's changes reduce the squared error of 'no change'; continuation noise adds
    the same amount for every method, so methods are ranked fairly; 95% interval from resampling problems;
  size gain, scaled (DIAGNOSTIC ONLY: the scale is fitted on measured values): dp times s, s = sum dy dp / sum dp^2 fitted
    on the other half of the problems (two folds, seed 0) within the same bin and span length;
  most possible size gain = the estimated variance of the true change, mean over spans of dyA * dyB (continuations 1-4
    against 5-8; their noise is independent), i.e. the gain of a method that knew the true value.
Usage: python cat_tune_value.py FOLDER OUT_JSON
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, paired_shared, spans

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
P = comp_points()
key = pd.MultiIndex.from_arrays([P.trace_id.values, P.t.values])
V = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief.reindex(key).values.astype(float)}
ctrl = pd.read_parquet(A / "readout/ctrl_loo3_comp.parquet").set_index(["trace_id", "t"])
for c, nm in (("readout_cue_32_no_stage_50", "readout cue 32 (clean)"), ("readout_plain_32_no_stage_50", "readout ordinary 32 (clean)")):
    V[nm] = ctrl[c].reindex(key).values.astype(float)
runs = []
for f in sorted(glob.glob(str(D / "*_p0.values.parquet"))):
    run = Path(f).name.replace("_p0.values.parquet", "")  # LT32_{loc}{li}_loo_w{1,4}
    v = pd.read_parquet(f).set_index(["trace_id", "t"])
    for col, lab in (("V_trained", "trained map"), ("V_trained_ro", "trained map, ridge by readout loss"), ("V_untrained", "untrained readout")):
        V[f"{run} | {lab}"] = v[col].reindex(key).values.astype(float)
    runs.append(run)
fin = np.all([np.isfinite(x) for x in V.values()], 0)
y, prob = P.v.values, P.prompt_id.values
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
power = json.loads((A / "readout/far_power.json").read_text())


def boot(per):
    r = np.array([per.get(p, (0.0, 0))[0] for p in probs])
    n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
    return (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)


vo = np.stack(P.v_out.values) == 1
yA, yB = vo[:, :4].mean(1), vo[:, 4:].mean(1)
pidx = np.searchsorted(probs, prob)
fo = (np.random.default_rng(0).permutation(len(probs)) % 2)[pidx]  # problem folds for the diagnostic scale


def boot_mean(x, a_):
    s_ = np.bincount(pidx[a_], weights=x, minlength=len(probs))
    c_ = np.bincount(pidx[a_], minlength=len(probs)).astype(float)
    m_ = s_[Bt].sum(1) / np.maximum(c_[Bt].sum(1), 1)
    return {"mean": round(float(x.mean()), 5), "ci95": [round(float(np.percentile(m_, 2.5)), 5), round(float(np.percentile(m_, 97.5)), 5)]}


def size_scores(v, a_, b_):
    dp, dy = v[b_] - v[a_], y[b_] - y[a_]
    gs, sc = np.zeros(len(dp)), []
    for k in (0, 1):
        tr, te = fo[a_] != k, fo[a_] == k
        s_ = float((dy[tr] * dp[tr]).sum() / max(float((dp[tr] ** 2).sum()), 1e-12))
        gs[te] = 2 * dy[te] * s_ * dp[te] - (s_ * dp[te]) ** 2
        sc.append(round(s_, 3))
    return {"size gain": boot_mean(2 * dy * dp - dp ** 2, a_),
            "size gain, scaled two-fold (diagnostic)": dict(boot_mean(gs, a_), scales=sc)}


q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
out = {"points": int(len(P)), "points valued by every method": int(fin.sum()), "methods": list(V), "spans": {}}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    ok = fin[a] & fin[b]
    kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
    res = {}
    for k in BINS + ["all spans"]:
        m = ok & ((kind == k) if k in BINS else True)
        per = {nm: change_score(v, y, prob, a[m], b[m])[2] for nm, v in V.items()}
        cell = {"spans": int(m.sum()), "spans before the same-span rule": int(((kind == k) if k in BINS else np.ones(len(a), bool)).sum()),
                "problems": len(set(prob[a[m]])), "half against half (all spans of the bin)": power[f"competition set, {lab}"].get(k if k in BINS else "all spans")}
        cell["most possible size gain (estimated true change variance)"] = boot_mean((yA[b[m]] - yA[a[m]]) * (yB[b[m]] - yB[a[m]]), a[m])
        for nm, v in V.items():
            cell[nm] = {"score": round(float(change_score(v, y, prob, a[m], b[m])[0]), 4), "ci95": q(boot(per[nm])), **size_scores(v, a[m], b[m])}
        for run in runs:
            for lab_t in ("trained map", "trained map, ridge by readout loss"):
                x = f"{run} | {lab_t}"
                for yn in ("belief", f"{run} | untrained readout"):
                    d0, d, nsh = paired_shared(per[x], per[yn], probs, Bt)
                    cell[f"{x} minus {yn}"] = {"mean": round(d0, 4), "ci95": q(d), "shared_problems": nsh}
                if run.endswith("_w4") and run[:-1] + "1" in runs:
                    x1 = f"{run[:-1]}1 | {lab_t}"
                    d0, d, nsh = paired_shared(per[x], per[x1], probs, Bt)
                    cell[f"{x} minus {x1}"] = {"mean": round(d0, 4), "ci95": q(d), "shared_problems": nsh}
        res[k] = cell
        print(f"== {lab} | {k} ({cell['spans']} spans, {cell['problems']} problems): " + "  ".join(
            f"{nm} {cell[nm]['score']:+.3f}{cell[nm]['ci95']}" for nm in V), flush=True)
    out["spans"][lab] = res
OUT.write_text(json.dumps(out, indent=1))
