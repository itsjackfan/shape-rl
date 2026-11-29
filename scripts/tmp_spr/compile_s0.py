"""spr: compile the three original ablations (belief lens, token loo, token shapley). Generative p_correct and belief
features only; the teacher-forced b waits for spr-rescore-*. Prints the numbers and writes <root>/spr-compile/results.json.
  python scripts/tmp_spr/compile_s0.py"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from shape_rl.attr import kept

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
BINS = np.linspace(0, 1, 6)
R = {}


def chunks(abl, kind, cols=None):
    return pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{ROOT}/{abl}/{kind}/s*_c*.parquet"))], ignore_index=True)


def drops(df):
    ref = df[df.starts.map(len) == 0].set_index("trace_id")
    d = df[df.starts.map(len) > 0].copy()
    d["dp"] = ref.p_correct.reindex(d.trace_id).values - d.p_correct
    return ref, d


def credit(d, BLK=8):
    """trace_id -> per-token credit (ridge on the fraction of each BLK-token block removed), and cross-validated-free R2."""
    out = {}
    for tid, g in d.groupby("trace_id"):
        T = int(g["T"].iloc[0]); nb = -(-T // BLK)
        X = np.stack([np.pad(~kept(T, s, w), (0, nb * BLK - T)) for s, w in zip(g.starts, g.sizes)]).reshape(len(g), nb, BLK).mean(-1)
        out[tid] = np.repeat(Ridge(alpha=1.0).fit(X, g.dp.values).coef_ if g.dp.std() > 0 else np.zeros(nb), BLK)[:T]
    return out


def wstat(pairs):
    """median and count of within-trace Spearman correlations (NaN-free)."""
    r = [x for x in pairs if np.isfinite(x)]
    return {"median": float(np.median(r)) if r else None, "frac_positive": float(np.mean(np.array(r) > 0)) if r else None, "n_traces": len(r)}


# --- belief lens (spr-attr-entropy) ---
B = chunks("spr-attr-entropy", "belief", ["prompt_id", "trace_id", "reward", "t", "T", "finished", "entropy", "logprob", "ent_gold",
                                          "greedy_correct", "attn_entropy", "attn_received", "attn_recent", "attn_prompt"])
B = B[B.finished]
for c in ("attn_entropy", "attn_received", "attn_recent", "attn_prompt"):
    B[c] = B[c].map(lambda a: float(a[-1]))  # last full-attention layer
B["rel"] = B.t / B["T"]
B["bin"] = np.clip(np.digitize(B.rel, BINS) - 1, 0, 4)
g = B.groupby(["bin", "reward"])
R["belief"] = {
    "n_traces": int(B.trace_id.nunique()), "n_anchors": len(B),
    "greedy_correct_by_bin": {f"{int(b)}": {f"reward{int(r)}": float(v) for (bb, r), v in g.greedy_correct.mean().items() if bb == b} for b in range(5)},
    "ent_gold_by_bin": {f"{int(b)}": {f"reward{int(r)}": float(v) for (bb, r), v in g.ent_gold.median().items() if bb == b} for b in range(5)},
}
auc = {}
for b in range(5):
    x = B[B.bin == b].groupby("trace_id").agg(y=("reward", "first"), gc=("greedy_correct", "mean"), eg=("ent_gold", "mean"),
                                              ent=("entropy", "mean"), ae=("attn_entropy", "mean"))
    auc[b] = {k: float(roc_auc_score(x.y, s * x[k])) for k, s in (("gc", 1), ("eg", -1), ("ent", -1), ("ae", -1))}
R["belief"]["auroc_trace_success_by_bin"] = auc  # gc = greedy answer correct; eg/ent/ae: lower = more likely correct

# --- token loo and shapley ---
ref_l, L = drops(chunks("spr-chunkattr-counterfactual-loo", "attr"))
ref_s, S = drops(chunks("spr-chunkattr-counterfactual-shapley", "attr"))
L["w"] = L.sizes.map(lambda s: s[0]); L["rel"] = L.starts.map(lambda s: s[0]) / L["T"]
R["loo"] = {"n_traces": int(ref_l.shape[0]), "n_sets": len(L), "reference_p_correct_mean": float(ref_l.p_correct.mean()),
            "frac_sets_drop_ge_0.5_by_window": L.groupby("w").dp.apply(lambda x: float((x >= .5).mean())).to_dict(),
            "mean_drop_by_rel_position": L.groupby(np.clip(np.digitize(L.rel, BINS) - 1, 0, 4)).dp.mean().round(4).tolist(),
            "frac_traces_any_drop_ge_0.5": float(L.groupby("trace_id").dp.max().ge(.5).mean())}
S["frac"] = S.sizes.map(sum) / S["T"]
R["shapley"] = {"n_traces": int(ref_s.shape[0]), "n_sets": len(S), "reference_p_correct_mean": float(ref_s.p_correct.mean()),
                "frac_sets_drop_ge_0.5": float((S.dp >= .5).mean()), "frac_sets_drop_ge_0.25": float((S.dp >= .25).mean()),
                "frac_traces_any_drop_ge_0.5": float(S.groupby("trace_id").dp.max().ge(.5).mean()),
                "mean_drop_by_fraction_removed": S.groupby(pd.cut(S.frac, [0, .05, .1, .2, .4, 1])).dp.mean().round(4).astype(float).tolist()}
cs, cl = credit(S), credit(L)
prof = np.mean([np.histogram(np.arange(len(c)) / len(c), np.linspace(0, 1, 11), weights=c)[0] / np.maximum(np.histogram(np.arange(len(c)) / len(c), np.linspace(0, 1, 11))[0], 1) for c in cs.values()], 0)
R["shapley"]["mean_credit_by_rel_position_decile"] = prof.round(4).tolist()
R["agreement_loo_vs_shapley_credit"] = wstat(spearmanr(cl[t], cs[t]).statistic for t in set(cl) & set(cs) if cl[t].std() > 0 and cs[t].std() > 0)

# --- join: shapley credit vs belief features at anchors of the same (correct) trace; response index t is shared ---
J = {}
for f in ("entropy", "logprob", "attn_entropy", "attn_received", "attn_recent", "attn_prompt", "ent_gold", "greedy_correct"):
    rs = []
    for tid, g in B[B.trace_id.isin(cs.keys())].groupby("trace_id"):
        c = cs[tid]; g = g[g.t < len(c)]
        if len(g) > 5 and c[g.t.values].std() > 0 and g[f].std() > 0:
            rs.append(spearmanr(c[g.t.values], g[f]).statistic)
    J[f] = wstat(rs)
R["credit_vs_belief_features"] = J  # within-trace Spearman over anchors (credit of the token at anchor t vs feature at t)

out = ROOT / "spr-compile"
out.mkdir(exist_ok=True)
(out / "results.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
