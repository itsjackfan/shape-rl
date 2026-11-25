"""Audit of the size-aware score (Kaden, 2026-11-19: "Yes, go ahead. Evaluate as well if there are any confounds, configs,
or parameters we have set that may have affected this lack of signal."). Re-scores SAVED values only; builds no reader.
Spans, labels, bins, folds and resampling are cat_size_both.py's (old set: every fourth point before the answer;
competition: 1,024- and 256-token spans; seed 0).
  1. positive control of the score: reader = mean of continuations 1-4, label = mean of 5-8, and the reverse (averaged);
     its raw gain should be (true change variance) - (its own noise variance), its scaled gain (squared correlation with the
     true change) x (true change variance);
  2. planted readers of known strength: the control reader plus Gaussian noise of sd sigma on each point's value, 10 noise
     seeds; scaled two-fold gain scored on the other half of the continuations only; detection = 95% interval above zero;
     the planted reader's correlation with the true change = sqrt(true variance / mean squared change). Scored against
     half the continuations, so its detection floor is conservative for a reader scored against all 8;
  3. for every reader: raw and scaled gain, scaled / most possible, the within-problem rank score (cat_value.change_score)
     and its value corrected for label noise (rank / sqrt(within-problem label reliability)), its square, the pooled
     correlation with the true change, mean change against measured mean change, and the reader's change size against the
     true change size (root mean square);
  4. forecast encoders (fc_values_{old,comp}.parquet, forecast columns only; their readout_* columns are superseded):
     primary column fc_cue_both_L32_c0 (best by rank on the old set, 2026-11-17), the other 35 as a family (interval counts);
  4b. paired differences (same spans, problem resampling): the primary forecast column minus the clean cue readout and
     minus the belief, raw and scaled;
  2c. null row: 50 pure-noise readers per cell through both scores (false-detection rates, nominal 2.5%);
  2b. the rank score's own floor: the same planted readers through cat_value.change_score in the same cells (per-problem
     mean of the two directions, problem resampling); bins also report spans containing or after the first appearance;
  5. jitter (competition, 256-token spans; both spans valid): correlation of a reader's consecutive changes within a try (-0.5 = pure
     position-to-position noise in its values) against the true changes' (continuations 1-4 x 5-8 across the two spans).
Usage: python cat_size_audit.py OUT_JSON
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anscat_common import CF
from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, spans

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
O = A / "readout/tune"
OUT = Path(sys.argv[1])
SIGMAS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
NSEED = 10
NNULL = 50
PRIMARY = "fc_cue_both_L32_c0"
KEY = ["belief", "cue 32 (clean)", "plain 32 (clean)", "plain32_w4 untrained", PRIMARY]  # rank scores for these only
r5 = lambda x: round(float(x), 5)


def setup(prob):
    probs = np.unique(prob)
    pidx = np.searchsorted(probs, prob)
    Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
    fo = (np.random.default_rng(0).permutation(len(probs)) % 2)[pidx]
    return len(probs), pidx, Bt, fo


def ci(x, pa, nP, Bt):
    s_ = np.bincount(pa, weights=x, minlength=nP)
    c_ = np.bincount(pa, minlength=nP).astype(float)
    m = s_[Bt].sum(1) / np.maximum(c_[Bt].sum(1), 1)
    return {"mean": r5(x.mean()), "ci95": [r5(np.percentile(m, 2.5)), r5(np.percentile(m, 97.5))]}


def scaled(dp, lab, fo_):
    gs, sc = np.zeros(len(dp)), []
    for k in (0, 1):
        tr, te = fo_ != k, fo_ == k
        s = float((lab[tr] * dp[tr]).sum() / max(float((dp[tr] ** 2).sum()), 1e-12))
        sc.append(round(s, 3))
        gs[te] = 2 * lab[te] * s * dp[te] - (s * dp[te]) ** 2
    return gs, sc


def wdemean(x, pa, nP):
    s_ = np.bincount(pa, weights=x, minlength=nP)
    c_ = np.bincount(pa, minlength=nP)
    return x - (s_ / np.maximum(c_, 1))[pa]


def score_cell(V, y, yA, yB, prob, nP, pidx, Bt, fo, a, b, seed):
    pa, fo_ = pidx[a], fo[a]
    dy, dA, dB = y[b] - y[a], yA[b] - yA[a], yB[b] - yB[a]
    mp = float((dA * dB).mean())
    dyw, dAw, dBw = (wdemean(x, pa, nP) for x in (dy, dA, dB))
    rel, relw = mp / float((dy ** 2).mean()), float((dAw * dBw).mean()) / float((dyw ** 2).mean())
    cell = {"spans": int(len(a)), "problems": int(len(np.unique(pa))), "most possible": ci(dA * dB, pa, nP, Bt),
            "label reliability": {"pooled": r5(rel), "within problem": r5(relw)},
            "measured mean change": r5(dy.mean())}
    # 1. control
    g1, s1 = scaled(dA, dB, fo_)
    g2, s2 = scaled(dB, dA, fo_)
    msq = float(((dA ** 2 + dB ** 2) / 2).mean())
    cell["control: half the continuations as reader"] = {
        "raw": ci(2 * dA * dB - (dA ** 2 + dB ** 2) / 2, pa, nP, Bt), "scaled": ci((g1 + g2) / 2, pa, nP, Bt),
        "scales": [s1, s2], "corr with true change": r5(np.sqrt(max(mp, 0) / msq)),
        "expected raw (true variance - own noise variance)": r5(mp - (msq - mp))}
    # 2. planted readers
    rng = np.random.default_rng(seed)
    pl = []
    probs_ = np.unique(prob)
    for sg in SIGMAS:
        det, gm, rho, rdet, rk = [], [], [], [], []
        for _ in range(NSEED):
            nA, nB = rng.normal(0, sg, len(y)), rng.normal(0, sg, len(y))
            pA, pB = dA + nA[b] - nA[a], dB + nB[b] - nB[a]
            g = (scaled(pA, dB, fo_)[0] + scaled(pB, dA, fo_)[0]) / 2
            c = ci(g, pa, nP, Bt)
            det.append(c["ci95"][0] > 0)
            gm.append(g.mean())
            rho.append(np.sqrt(max(mp, 0) / float(((pA ** 2 + pB ** 2) / 2).mean())))
            # rank score of the same planted readers (each direction against the other half), per-problem mean of the two
            p1, p2 = change_score(yA + nA, yB, prob, a, b)[2], change_score(yB + nB, yA, prob, a, b)[2]
            r_ = np.array([(p1.get(q, (0.0, 0))[0] + p2.get(q, (0.0, 0))[0]) / 2 for q in probs_])
            n_ = np.array([max(p1.get(q, (0.0, 0))[1], p2.get(q, (0.0, 0))[1]) for q in probs_], float)
            bs = (r_[Bt] * n_[Bt]).sum(1) / np.maximum(n_[Bt].sum(1), 1)
            rdet.append(np.percentile(bs, 2.5) > 0)
            rk.append((r_ * n_).sum() / max(n_.sum(), 1))
        pl.append({"sigma": sg, "corr with true change": r5(np.mean(rho)), "scaled gain (mean over seeds)": r5(np.mean(gm)),
                   "detection rate": round(float(np.mean(det)), 2), "rank score (mean over seeds)": r5(np.mean(rk)),
                   "rank detection rate": round(float(np.mean(rdet)), 2)})
    # null row: pure-noise readers (no signal), same two-direction scoring; false-detection rates of both scores
    fd, frd = [], []
    for _ in range(NNULL):
        nA, nB = rng.normal(0, 1, len(y)), rng.normal(0, 1, len(y))
        g = (scaled(nA[b] - nA[a], dB, fo_)[0] + scaled(nB[b] - nB[a], dA, fo_)[0]) / 2
        fd.append(ci(g, pa, nP, Bt)["ci95"][0] > 0)
        p1, p2 = change_score(nA, yB, prob, a, b)[2], change_score(nB, yA, prob, a, b)[2]
        r_ = np.array([(p1.get(q, (0.0, 0))[0] + p2.get(q, (0.0, 0))[0]) / 2 for q in probs_])
        n_ = np.array([max(p1.get(q, (0.0, 0))[1], p2.get(q, (0.0, 0))[1]) for q in probs_], float)
        frd.append(np.percentile((r_[Bt] * n_[Bt]).sum(1) / np.maximum(n_[Bt].sum(1), 1), 2.5) > 0)
    cell["null readers (pure noise)"] = {"draws": NNULL, "size false-detection rate": round(float(np.mean(fd)), 3),
                                        "rank false-detection rate": round(float(np.mean(frd)), 3)}
    cell["planted readers"] = pl
    det80 = [p["corr with true change"] for p in pl if p["detection rate"] >= 0.8]
    cell["detection floor (smallest corr detected in >= 80% of seeds)"] = min(det80) if det80 else None
    rdet80 = [p["corr with true change"] for p in pl if p["rank detection rate"] >= 0.8]
    cell["rank detection floor (smallest corr detected in >= 80% of seeds)"] = min(rdet80) if rdet80 else None
    # 3./4. readers
    for nm, v in V.items():
        dp = v[b] - v[a]
        gs, sc = scaled(dp, dy, fo_)
        msp = float((dp ** 2).mean())
        r_pool = float((dp * dy).sum() / np.sqrt(max(float((dp ** 2).sum() * (dy ** 2).sum()), 1e-24)))
        rec = {"raw": ci(2 * dy * dp - dp ** 2, pa, nP, Bt), "scaled": ci(gs, pa, nP, Bt), "scales": sc,
               "stable scale": bool(sc[0] * sc[1] > 0), "scaled / most possible": r5(gs.mean() / mp) if mp > 0 else None,
               "pooled corr with true change": r5(r_pool / np.sqrt(rel)) if rel > 0 else None,
               "mean change": r5(dp.mean()), "change size / true change size": r5(np.sqrt(msp / mp)) if mp > 0 else None,
               "in-sample best scale": round(float((dp * dy).sum() / max(float((dp ** 2).sum()), 1e-12)), 3)}
        if nm in KEY:
            rk = change_score(v, y, prob, a, b)[0]
            rec["rank score"] = r5(rk)
            if relw > 0:
                rec["rank corrected for label noise"] = r5(rk / np.sqrt(relw))
                rec["rank corrected, squared"] = r5((rk / np.sqrt(relw)) ** 2)
        cell[nm] = rec
    if PRIMARY in V:  # paired differences on the same spans (per-span gains, problem resampling)
        gp = {nm: (2 * dy * (V[nm][b] - V[nm][a]) - (V[nm][b] - V[nm][a]) ** 2, scaled(V[nm][b] - V[nm][a], dy, fo_)[0])
              for nm in (PRIMARY, "cue 32 (clean)", "belief")}
        for nm in ("cue 32 (clean)", "belief"):
            cell[f"{PRIMARY} minus {nm}"] = {"raw": ci(gp[PRIMARY][0] - gp[nm][0], pa, nP, Bt), "scaled": ci(gp[PRIMARY][1] - gp[nm][1], pa, nP, Bt)}
    fam = [nm for nm in V if nm.startswith("fc_")]
    if fam:
        cell["forecast family (36 columns)"] = {
            "raw interval above zero": sum(cell[n]["raw"]["ci95"][0] > 0 for n in fam),
            "scaled interval above zero": sum(cell[n]["scaled"]["ci95"][0] > 0 for n in fam),
            "scaled interval below zero": sum(cell[n]["scaled"]["ci95"][1] < 0 for n in fam),
            "best scaled": max(fam, key=lambda n: cell[n]["scaled"]["mean"]),
            "best scaled value": max(cell[n]["scaled"]["mean"] for n in fam),
            "median change size / true": r5(np.median([cell[n]["change size / true change size"] or np.nan for n in fam]))}
    return cell


def jitter(V, yA, yB, a, b, sel, valid):
    """consecutive spans j (a->b) and k (b->c) of one try, j in sel, k valid (same-span rule)."""
    start = {int(x): i for i, x in enumerate(a)}
    j = np.array([i for i in np.flatnonzero(sel) if int(b[i]) in start and valid[start[int(b[i])]]], int)
    k = np.array([start[int(b[i])] for i in j], int)
    dA, dB = yA[b] - yA[a], yB[b] - yB[a]
    mp = float((dA[j] * dB[j]).mean() + (dA[k] * dB[k]).mean()) / 2
    res = {"pairs": int(len(j)), "true changes (cross halves)": r5(((dA[j] * dB[k]).mean() + (dB[j] * dA[k]).mean()) / 2 / mp)}
    for nm, v in V.items():
        if nm in KEY:
            dp = v[b] - v[a]
            res[nm] = r5(np.corrcoef(dp[j], dp[k])[0, 1])
    return res


def add_fc(V, fc):
    for c in fc.columns:
        if c.startswith("fc_"):
            V[c] = fc[c].values.astype(float)


out = {}
# ---- old set (cat_size_both.py construction)
idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out"])
pts = pd.read_parquet(A / "bench/bench_points.parquet")
P = pts[pts.row.values >= 0].reset_index(drop=True)
I = idx.loc[P.row.values].reset_index(drop=True)
prob = I.prompt_id.values
vo = np.stack(I.v_out.values) == 1
fl = pd.read_parquet(A / "flags.parquet")
fb = fl[fl["where"] == "bench"]
fl_ = fb.set_index(fb.prompt_id + "-" + fb.g.astype(str)).T1_new
T1 = np.array([fl_.get(tid, x) for tid, x in zip(P.trace_id.values, P.T1.values)])
before = P.t.values <= T1
V = {"belief": pd.read_parquet(A / "bench/belief.parquet").set_index("row").V_belief.reindex(P.row.values).values.astype(float)}
ctrl = pd.read_parquet(A / "readout/ctrl_loo3_old.parquet").set_index("row")
for c, nm in (("readout_cue_32_no_stage_50", "cue 32 (clean)"), ("readout_cue_24+32_no_stage_50", "cue 24+32 (clean)"),
              ("readout_plain_32_no_stage_50", "plain 32 (clean)"), ("readout_plain_24+32_no_stage_50", "plain 24+32 (clean)")):
    V[nm] = ctrl[c].reindex(P.row.values).values.astype(float)
add_fc(V, pd.read_parquet(A / "readout/fc_values_old.parquet").set_index("row").reindex(P.row.values))
fr = pd.read_parquet(A / "readout/bench_first.parquet").set_index("trace_id")
a4, b4 = spans(P)
ok = before[a4] & before[b4]
a, b = a4[ok], b4[ok]
f_ = fr["first"].reindex(P.trace_id.values[a]).values
tb = P.t.values[b]
gap = f_ - tb
fin = np.all([np.isfinite(v[a]) & np.isfinite(v[b]) for v in V.values()], 0)
bins = {"<=256": (tb <= f_) & (gap <= 256), "257-1,024": (tb <= f_) & (gap > 256) & (gap <= 1024),
        "far (>1,024)": (tb <= f_) & (gap > 1024), "containing the first appearance": (tb > f_) & (P.t.values[a] < f_),
        "after the first appearance": (tb > f_) & (P.t.values[a] >= f_), "all spans": np.ones(len(a), bool)}
y, yA, yB = vo.mean(1), vo[:, :4].mean(1), vo[:, 4:].mean(1)
nP, pidx, Bt, fo = setup(prob)
out["old set"] = {}
for i, (bn, m) in enumerate(bins.items()):
    m = m & fin
    out["old set"][bn] = score_cell(V, y, yA, yB, prob, nP, pidx, Bt, fo, a[m], b[m], seed=100 + i)
    print(f"[audit] old set {bn} done", flush=True)

# ---- competition (cat_size_both.py construction) + forecast columns
P2 = comp_points()
key = pd.MultiIndex.from_arrays([P2.trace_id.values, P2.t.values])
V2 = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief.reindex(key).values.astype(float)}
c2 = pd.read_parquet(A / "readout/ctrl_loo3_comp.parquet").set_index(["trace_id", "t"])
V2["cue 32 (clean)"] = c2["readout_cue_32_no_stage_50"].reindex(key).values.astype(float)
V2["plain 32 (clean)"] = c2["readout_plain_32_no_stage_50"].reindex(key).values.astype(float)
for f in sorted(glob.glob(str(O / "*_p0.values.parquet"))):
    run = Path(f).name.replace("_p0.values.parquet", "").replace("LT32_", "").replace("_loo", "")
    v = pd.read_parquet(f).set_index(["trace_id", "t"])
    for c in ("V_trained", "V_untrained"):
        V2[f"{run} {c[2:]}"] = v[c].reindex(key).values.astype(float)
add_fc(V2, pd.read_parquet(A / "readout/fc_values_comp.parquet").set_index(["trace_id", "t"]).reindex(key))
fin2 = np.all([np.isfinite(x) for x in V2.values()], 0)
vo2 = np.stack(P2.v_out.values) == 1
y2, yA2, yB2 = vo2.mean(1), vo2[:, :4].mean(1), vo2[:, 4:].mean(1)
prob2 = P2.prompt_id.values
nP2, pidx2, Bt2, fo2 = setup(prob2)
for step, lab in ((4, "1,024"), (1, "256")):
    a, b = spans(P2, step)
    ok = fin2[a] & fin2[b]
    kind = kind_of(P2.t.values[a], P2.t.values[b], P2["first"].values[a])
    bins = {"<=256": ok & (kind == BINS[0]), "257-1,024": ok & (kind == BINS[1]), "far (>1,024)": ok & (kind == BINS[2]),
            "containing the first appearance": ok & (kind == BINS[3]), "after the first appearance": ok & (kind == BINS[4]), "all spans": ok}
    res = {}
    for i, (bn, m) in enumerate(bins.items()):
        res[bn] = score_cell(V2, y2, yA2, yB2, prob2, nP2, pidx2, Bt2, fo2, a[m], b[m], seed=200 + 10 * step + i)
        if step == 1:
            res[bn]["jitter"] = jitter(V2, yA2, yB2, a, b, m, ok)
        print(f"[audit] competition {lab} {bn} done", flush=True)
    out[f"competition {lab}"] = res
OUT.write_text(json.dumps(out, indent=1))

# ---- compact print
for sname, s in out.items():
    for bn, c in s.items():
        cc = c["control: half the continuations as reader"]
        print(f"== {sname} | {bn} | {c['spans']} spans, {c['problems']} problems | most possible {c['most possible']['mean']:+.5f} "
              f"| reliability {c['label reliability']['within problem']:.3f} | control raw {cc['raw']['mean']:+.5f} (expected "
              f"{cc['expected raw (true variance - own noise variance)']:+.5f}) scaled {cc['scaled']['mean']:+.5f} {cc['scaled']['ci95']} "
              f"corr {cc['corr with true change']:.3f} | detection floor {c['detection floor (smallest corr detected in >= 80% of seeds)']} | rank floor {c['rank detection floor (smallest corr detected in >= 80% of seeds)']} | null false detection size {c['null readers (pure noise)']['size false-detection rate']} rank {c['null readers (pure noise)']['rank false-detection rate']}")
        print("   planted (corr: size / rank detection): " + "  ".join(f"r={p['corr with true change']:.3f}:{p['detection rate']:.1f}/{p['rank detection rate']:.1f}" for p in c["planted readers"]))
        for nm in KEY + ["cue 24+32 (clean)"]:
            if nm in c:
                r = c[nm]
                print(f"   {nm:24s} raw {r['raw']['mean']:+.5f} {r['raw']['ci95']} scaled {r['scaled']['mean']:+.5f} {r['scaled']['ci95']}"
                      f"{'' if r['stable scale'] else ' NO STABLE SCALE'} share {r['scaled / most possible']} | rank {r.get('rank score')} "
                      f"corrected^2 {r.get('rank corrected, squared')} | pooled corr {r['pooled corr with true change']} | size ratio "
                      f"{r['change size / true change size']} best scale {r['in-sample best scale']} | mean change {r['mean change']:+.4f} vs {c['measured mean change']:+.4f}")
        for nm in ("cue 32 (clean)", "belief"):
            k = f"{PRIMARY} minus {nm}"
            if k in c:
                print(f"   {k}: raw {c[k]['raw']['mean']:+.5f} {c[k]['raw']['ci95']} scaled {c[k]['scaled']['mean']:+.5f} {c[k]['scaled']['ci95']}")
        if "forecast family (36 columns)" in c:
            print("   forecast family:", c["forecast family (36 columns)"])
        if "jitter" in c:
            print("   jitter (corr of consecutive changes):", c["jitter"])
