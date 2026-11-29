"""spr: one comparison over every attribution run (finished chunks) and the belief lens, with the fixed gold log-prob
(rescored for the token runs). Prints one line per run and writes <root>/spr-compile/all.json.
  python scripts/tmp_spr/compile_all.py"""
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
RUNS = {"loo-tokens": ("spr-chunkattr-counterfactual-loo", "spr-rescore-loo"), "loo-paragraphs": ("spr-chunkattr-loo-paragraphs", None),
        "loo-lines": ("spr-chunkattr-loo-lines", None), "shapley-tokens": ("spr-chunkattr-counterfactual-shapley", "spr-rescore-shapley"),
        "shapley-paragraphs": ("spr-chunkattr-shapley-paragraphs", None), "shapley-lines": ("spr-chunkattr-shapley-lines", None)}


def load(abl, resc, kind="attr"):
    parts = []
    for f in sorted(glob.glob(f"{ROOT}/{abl}/{kind}/s*_c*.parquet")):
        df = pd.read_parquet(f)
        if resc:
            r = Path(f"{ROOT}/{resc}/rescore/{Path(f).name}")
            if not r.exists():
                continue
            df[["b", "ent_gold"]] = pd.read_parquet(r)[["b", "ent_gold"]].values
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def late_share(c):
    """share of positive credit in the last 10% of the trace"""
    p = np.clip(c, 0, None)
    return p[int(.9 * len(c)):].sum() / p.sum() if p.sum() > 0 else np.nan


out = {}
for name, (abl, resc) in RUNS.items():
    df = load(abl, resc)
    ref = df[df.starts.map(len) == 0].set_index("trace_id")
    d = df[df.starts.map(len) > 0].copy()
    d["dp"] = ref.p_correct.reindex(d.trace_id).values - d.p_correct
    d["db"] = ref.b.reindex(d.trace_id).values - d.b
    shares, rs = [], []
    for tid, g in d.groupby("trace_id"):
        T = int(g["T"].iloc[0])
        if g.dp.std() > 0 and g.db.std() > 0:
            rs.append(spearmanr(g.db, g.dp).statistic)
        if name.startswith("loo"):  # credit of a token = mean drop of the windows that hold it
            M = np.stack([~kept(T, s, w) for s, w in zip(g.starts, g.sizes)])
            c = (M * g.dp.values[:, None]).sum(0) / np.maximum(M.sum(0), 1)
        else:  # ridge on the fraction of each 8-token block removed
            nb = -(-T // 8)
            X = np.stack([np.pad(~kept(T, s, w), (0, nb * 8 - T)) for s, w in zip(g.starts, g.sizes)]).reshape(len(g), nb, 8).mean(-1)
            c = np.repeat(Ridge(alpha=1.0).fit(X, g.dp.values).coef_ if g.dp.std() > 0 else np.zeros(nb), 8)[:T]
        shares.append(late_share(c))
    out[name] = dict(traces=len(ref), sets=len(d), ref_p=ref.p_correct.mean(), ref_b_median=ref.b.median(),
                     sets_drop_half=(d.dp >= .5).mean(), traces_any_drop_half=d.groupby("trace_id").dp.max().ge(.5).mean(),
                     mean_drop=d.dp.mean(), sets_logprob_drop_1nat=(d.db > 1).mean(), late10_credit_share=np.nanmedian(shares),
                     spearman_logprob_vs_answer=np.median(rs) if rs else np.nan)
    o = out[name]
    print(f"{name:20s} traces {o['traces']:3d} sets {o['sets']:6d} | ref p {o['ref_p']:.2f} b {o['ref_b_median']:.2f} | "
          f"sets drop>=.5 {o['sets_drop_half']:.3f} traces {o['traces_any_drop_half']:.2f} mean {o['mean_drop']:.4f} | "
          f"logprob drop>1nat {o['sets_logprob_drop_1nat']:.3f} | last-10% credit {o['late10_credit_share']:.2f} | rho(b,p) {o['spearman_logprob_vs_answer']:.2f}")

B = load("spr-attr-entropy", "spr-rescore-entropy", "belief")
B = B[B.finished].copy()
B["bin"] = np.clip((B.t / B["T"] * 5).astype(int), 0, 4)
B["b0"] = B.groupby("trace_id").b.transform(lambda s: s.iloc[0])
au = {}
for b in range(5):
    x = B[B.bin == b].groupby("trace_id").agg(y=("reward", "first"), b=("b", "mean"), db=("b", lambda s: 0), gc=("greedy_correct", "mean"))
    x["db"] = B[B.bin == b].assign(db=lambda z: z.b - z.b0).groupby("trace_id").db.mean()
    au[b] = {k: roc_auc_score(x.y, x[k]) for k in ("b", "db", "gc")}
out["belief"] = {"auroc_by_fifth": au, "b_median_by_fifth_and_reward": {f"{k[0]}_{k[1]}": v for k, v in B.groupby(["bin", "reward"]).b.median().round(2).items()}}
print("\nbelief lens AUROC for trace success, by fifth of the trace (fixed log-prob b, gain since t=0 db, greedy answer gc):")
for b in range(5):
    print(f"  fifth {b + 1}: b {au[b]['b']:.2f}  db {au[b]['db']:.2f}  gc {au[b]['gc']:.2f}")
print("median b by fifth (incorrect / correct traces):", [(round(B[(B.bin == b) & (B.reward == 0)].b.median(), 2), round(B[(B.bin == b) & (B.reward == 1)].b.median(), 2)) for b in range(5)])
(ROOT / "spr-compile").mkdir(exist_ok=True)
(ROOT / "spr-compile" / "all.json").write_text(json.dumps(out, indent=1, default=lambda v: float(v) if np.isscalar(v) else str(v)))
