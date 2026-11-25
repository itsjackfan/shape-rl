"""Size-aware scores on both sets with both weightings (span mean; equal weight per problem), and old-set peer coverage."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from anscat_common import CF
from cat_value import spans
from cat_far import BINS, comp_points, kind_of
A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat"); O = A / "readout/tune"
R = np.random.default_rng(0)
out = {}

def table(name, V, vo, prob, a, b, bins):
    y, yA, yB = vo.mean(1), vo[:, :4].mean(1), vo[:, 4:].mean(1)
    probs = np.unique(prob); pidx = np.searchsorted(probs, prob)
    Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
    fo = (np.random.default_rng(0).permutation(len(probs)) % 2)[pidx]
    res = {}
    for bn, m in bins.items():
        aa, bb = a[m], b[m]; pa = pidx[aa]
        def both(x):
            s_ = np.bincount(pa, weights=x, minlength=len(probs)); c_ = np.bincount(pa, minlength=len(probs)).astype(float)
            span = s_[Bt].sum(1) / np.maximum(c_[Bt].sum(1), 1)
            has = c_ > 0; pm = np.where(has, s_ / np.maximum(c_, 1), 0.0)
            prob_eq = (pm[Bt] * has[Bt]).sum(1) / np.maximum(has[Bt].sum(1), 1)
            return {"span mean": round(float(x.mean()), 5), "span ci": [round(float(np.percentile(span, q)), 5) for q in (2.5, 97.5)],
                    "problem mean": round(float(pm[has].mean()), 5), "problem ci": [round(float(np.percentile(prob_eq, q)), 5) for q in (2.5, 97.5)]}
        cell = {"spans": int(m.sum()), "problems": int(len(np.unique(pa))),
                "most possible": both((yA[bb] - yA[aa]) * (yB[bb] - yB[aa]))}
        dy = y[bb] - y[aa]
        for nm, v in V.items():
            dp = v[bb] - v[aa]
            gs, sc = np.zeros(len(dp)), []
            for k in (0, 1):
                tr, te = fo[aa] != k, fo[aa] == k
                s_ = float((dy[tr] * dp[tr]).sum() / max(float((dp[tr] ** 2).sum()), 1e-12)); sc.append(round(s_, 3))
                gs[te] = 2 * dy[te] * s_ * dp[te] - (s_ * dp[te]) ** 2
            cell[nm] = {"raw": both(2 * dy * dp - dp ** 2), "scaled (diagnostic)": both(gs), "scales": sc,
                        "stable scale": bool(sc[0] * sc[1] > 0), "sd of change": round(float(dp.std()), 4)}
        res[bn] = cell
        print(f"== {name} | {bn} | {cell['spans']} spans, {cell['problems']} problems | most possible {cell['most possible']['span mean']:+.5f} / per problem {cell['most possible']['problem mean']:+.5f}", flush=True)
        for nm in V:
            c = cell[nm]
            print(f"   {nm:34s} raw {c['raw']['span mean']:+.5f} {c['raw']['span ci']} | per problem {c['raw']['problem mean']:+.5f} {c['raw']['problem ci']} | scaled {c['scaled (diagnostic)']['span mean']:+.5f} {c['scaled (diagnostic)']['span ci']} scales {c['scales']}{'' if c['stable scale'] else ' NO STABLE SCALE'}", flush=True)
    return res

# ---- old set (cat_distance_split.py construction)
idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out"])
pts = pd.read_parquet(A / "bench/bench_points.parquet"); P = pts[pts.row.values >= 0].reset_index(drop=True)
I = idx.loc[P.row.values].reset_index(drop=True); prob = I.prompt_id.values
vo = np.stack(I.v_out.values) == 1
T1 = P.T1.values.copy()
fl = pd.read_parquet(A / "flags.parquet"); fb = fl[fl["where"] == "bench"]
fl_ = fb.set_index(fb.prompt_id + "-" + fb.g.astype(str)).T1_new
T1 = np.array([fl_.get(tid, x) for tid, x in zip(P.trace_id.values, T1)])
before = P.t.values <= T1
V = {"belief": pd.read_parquet(A / "bench/belief.parquet").set_index("row").V_belief.reindex(P.row.values).values.astype(float)}
ctrl = pd.read_parquet(A / "readout/ctrl_loo3_old.parquet").set_index("row")
for c in ("readout_cue_32_no_stage_50", "readout_cue_24+32_no_stage_50", "readout_plain_32_no_stage_50", "readout_plain_24+32_no_stage_50"):
    V[c.replace("_no_stage_50", " (clean)").replace("readout_", "")] = ctrl[c].reindex(P.row.values).values.astype(float)
fr = pd.read_parquet(A / "readout/bench_first.parquet").set_index("trace_id")
a4, b4 = spans(P); ok = before[a4] & before[b4]; a, b = a4[ok], b4[ok]
f_ = fr["first"].reindex(P.trace_id.values[a]).values; ta, tb = P.t.values[a], P.t.values[b]; gap = f_ - tb
fin = np.all([np.isfinite(v[a]) & np.isfinite(v[b]) for v in V.values()], 0)
bins = {"<=256": (tb <= f_) & (gap <= 256), "257-1,024": (tb <= f_) & (gap > 256) & (gap <= 1024), "far (>1,024)": (tb <= f_) & (gap > 1024),
        "all spans": np.ones(len(a), bool)}
bins = {k: m & fin for k, m in bins.items()}
print("old set span lengths in tokens (median, 10-90%):", np.median(tb - ta), np.percentile(tb - ta, [10, 90]).tolist())
out["old set"] = table("old set", V, vo, prob, a, b, bins)

# ---- old set peer coverage at far-range points (another answered try's point within 128 tokens)
meta = pd.read_parquet(A / "bench/bench_meta.parquet"); ans = {f"{p}-{g}": (isinstance(x, str) and x != "") for p, g, x in zip(meta.prompt_id, meta.g, meta.ans)}
P["answered"] = [ans.get(t, False) for t in P.trace_id]; P["first"] = fr["first"].reindex(P.trace_id.values).values; P["prob"] = prob
farpt = (P.t.values <= P["first"].values - 1024) & before & (P.t.values > 0)
npeer = []
for p, g in P[farpt | P.answered].groupby("prob"):
    pass
G = {p: g for p, g in P.groupby("prob")}
for i in np.flatnonzero(farpt):
    g = G[prob[i]]; o = g[(g.trace_id != P.trace_id[i]) & g.answered & (g.t > 0)]
    npeer.append(int(o[np.abs(o.t.values - P.t[i]) <= 128].trace_id.nunique()))
npeer = np.array(npeer)
cov = {"far points": int(farpt.sum()), "share with 0 peers": round(float(np.mean(npeer == 0)), 3), "share with 1": round(float(np.mean(npeer == 1)), 3),
       "share with 2+": round(float(np.mean(npeer >= 2)), 3), "measured tries per problem": round(P.groupby('prob').trace_id.nunique().mean(), 2)}
print("old set peer coverage (far points, another answered try's point within 128 tokens):", cov)
out["old set peer coverage"] = cov

# ---- competition: same, from step 1 values
P2 = comp_points(); key = pd.MultiIndex.from_arrays([P2.trace_id.values, P2.t.values])
V2 = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief.reindex(key).values.astype(float)}
c2 = pd.read_parquet(A / "readout/ctrl_loo3_comp.parquet").set_index(["trace_id", "t"])
V2["cue 32 (clean)"] = c2["readout_cue_32_no_stage_50"].reindex(key).values.astype(float)
V2["plain 32 (clean)"] = c2["readout_plain_32_no_stage_50"].reindex(key).values.astype(float)
for f in sorted(glob.glob(str(O / "*_p0.values.parquet"))):
    run = Path(f).name.replace("_p0.values.parquet", "").replace("LT32_", "").replace("_loo", "")
    v = pd.read_parquet(f).set_index(["trace_id", "t"])
    for c in ("V_trained", "V_untrained"):
        V2[f"{run} {c[2:]}"] = v[c].reindex(key).values.astype(float)
fin2 = np.all([np.isfinite(x) for x in V2.values()], 0)
vo2 = np.stack(P2.v_out.values) == 1
for step, lab in ((4, "1,024"), (1, "256")):
    a, b = spans(P2, step); ok = fin2[a] & fin2[b]
    kind = kind_of(P2.t.values[a], P2.t.values[b], P2["first"].values[a])
    bins = {"<=256": ok & (kind == BINS[0]), "257-1,024": ok & (kind == BINS[1]), "far (>1,024)": ok & (kind == BINS[2]), "all spans": ok}
    out[f"competition {lab}"] = table(f"competition {lab}", V2, vo2, P2.prompt_id.values, a, b, bins)
(O / "size_both.json").write_text(json.dumps(out, indent=1))
