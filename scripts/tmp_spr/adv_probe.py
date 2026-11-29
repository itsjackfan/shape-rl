"""chunkattr-adv-probe: classify paragraph chunks as positive / neutral / negative by their causal advantage
A_i = P(correct | through chunk i) - P(correct | through chunk i - 1) (chunkattr-causal-advantage, generative probe).
positive: A >= POS; negative: A <= -POS; neutral: |A| <= NEU; the rest left out.
Features from spr-attr-entropy (same traces: first correct + first incorrect trace per mixed prompt; last-layer state every 8
response tokens, anchor t = state after r_{t-1}): state before the chunk, after it, their difference, mean inside it.
Baselines: position + length, P(correct) before the chunk (from the advantage run), lens b before the chunk (spr-rescore-entropy).
Multinomial logistic regression, 5 folds grouped by prompt; macro one-vs-rest AUROC and per-class AUROC.
  python scripts/tmp_spr/adv_probe.py   -> spr-compile/adv_probe.json, adv_probe_labels.parquet"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors import safe_open
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box, text_units
from shape_rl.belief import load_traces

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
D, BEL = ROOT / "chunkattr-causal-advantage" / "paragraphs", ROOT / "spr-attr-entropy"
POS, NEU = 0.25, 0.05
CLASSES = ["negative", "neutral", "positive"]

cfg = OmegaConf.load(D / "config.yaml")
tok = AutoTokenizer.from_pretrained(cfg.model.path)
tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{D}/attr/s*_c*.parquet"))), ignore_index=True)
rows = []
for tid, g in df.groupby("trace_id"):
    t = tr[tid]
    U = text_units(tok, cut_before_box(tok, t.ids), "\n\n"); ends = np.cumsum([n for _, n in U]); T = int(ends[-1])
    at = {T: g[g.starts.map(len) == 0].iloc[0]} | {int(s[0]): r for s, (_, r) in zip(g.starts, g.iterrows()) if len(s)}
    bpos = {-1: 0, **{b: int(e) for b, e in enumerate(ends)}}
    for i, (a, w) in enumerate(U):
        if bpos[i] in at and bpos[i - 1] in at:
            rows.append(dict(trace_id=tid, prompt_id=t.prompt_id, reward=t.reward, i=i, a=a, w=w, T=T,
                             A=at[bpos[i]].p_correct - at[bpos[i - 1]].p_correct, p_before=at[bpos[i - 1]].p_correct))
C = pd.DataFrame(rows)
C["y"] = np.select([C.A <= -POS, C.A.abs() <= NEU, C.A >= POS], [0, 1, 2], -1)
C = C[C.y >= 0].reset_index(drop=True)

feat, want = {}, set(C.trace_id)
for f in sorted(glob.glob(f"{BEL}/belief/s*_c*.parquet")):
    b = pd.read_parquet(f, columns=["trace_id", "t", "row"])
    b["b"] = pd.read_parquet(ROOT / "spr-rescore-entropy" / "rescore" / Path(f).name).b.values
    b = b[b.trace_id.isin(want)]
    if b.empty:
        continue
    with safe_open(f.replace(".parquet", ".safetensors"), "pt") as st:  # bf16: numpy cannot read it
        h = st.get_tensor("h32_w1").float().numpy()
    for tid, g in b.groupby("trace_id"):
        g = g.sort_values("t"); t_, r_, b_ = g.t.values, g.row.values, g.b.values
        for c in C[C.trace_id == tid].itertuples():
            i0, i1 = np.searchsorted(t_, c.a, "right") - 1, np.searchsorted(t_, c.a + c.w, "right") - 1
            inside = r_[(t_ > c.a) & (t_ <= c.a + c.w)]
            feat[tid, c.i] = (h[r_[i0]], h[r_[i1]], h[inside].mean(0) if len(inside) else h[r_[i1]], b_[i0])
keys = list(zip(C.trace_id, C.i))
C = C[[k in feat for k in keys]].reset_index(drop=True); keys = list(zip(C.trace_id, C.i))
h0, h1, hm = (np.stack([feat[k][j] for k in keys]) for j in range(3))
C["b_before"] = [feat[k][3] for k in keys]
pos = np.c_[C.a / C["T"], (C.a + C.w) / C["T"], np.log(C.w), np.log(C["T"])]
X = {"position + length": pos, "P(correct) before": C[["p_before"]].values, "lens b before": C[["b_before"]].values,
     "position + length + P(correct) before": np.c_[pos, C.p_before],
     "state before the chunk": h0, "state after the chunk": h1, "state change across the chunk": h1 - h0, "mean state in the chunk": hm,
}
y, grp = C.y.values, C.prompt_id.values
R = {"counts": {f"{CLASSES[k]} ({'correct' if r else 'incorrect'} traces)": int(n) for (k, r), n in C.groupby(["y", "reward"]).size().items()}}
print(json.dumps(R["counts"], indent=1))
for name, Xn in X.items():
    m = (lambda: make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))) if Xn.shape[1] > 64 else \
        (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")))
    P = np.zeros((len(y), 3))
    for a, b in GroupKFold(5).split(Xn, y, grp):
        P[b] = m().fit(Xn[a], y[a]).predict_proba(Xn[b])
    per = {CLASSES[k]: roc_auc_score(y == k, P[:, k]) for k in range(3)}
    R[name] = {"macro_auroc": float(np.mean(list(per.values()))), **{k: float(v) for k, v in per.items()},
               "balanced_accuracy": float(balanced_accuracy_score(y, P.argmax(1)))}
    print(f"{name:45s} macro AUROC {R[name]['macro_auroc']:.3f} | neg {per['negative']:.3f} neu {per['neutral']:.3f} "
          f"pos {per['positive']:.3f} | balanced acc {R[name]['balanced_accuracy']:.3f}")
base = np.c_[pos, C.p_before]
for name, Xn in (("mean state in the chunk", hm), ("state after the chunk", h1)):  # out-of-fold state probabilities, stacked on the baseline
    S3 = np.zeros((len(y), 3))
    for a, b in GroupKFold(5).split(Xn, y, grp):
        S3[b] = make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")).fit(Xn[a], y[a]).predict_proba(Xn[b])
    Xs, P = np.c_[base, S3], np.zeros((len(y), 3))
    for a, b in GroupKFold(5).split(Xs, y, grp):
        P[b] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(Xs[a], y[a]).predict_proba(Xs[b])
    per = {CLASSES[k]: roc_auc_score(y == k, P[:, k]) for k in range(3)}
    k = f"{name} stacked on position + length + P(correct) before"
    R[k] = {"macro_auroc": float(np.mean(list(per.values()))), **{c: float(v) for c, v in per.items()}, "balanced_accuracy": float(balanced_accuracy_score(y, P.argmax(1)))}
    print(f"{k:45s} macro AUROC {R[k]['macro_auroc']:.3f} | neg {per['negative']:.3f} neu {per['neutral']:.3f} pos {per['positive']:.3f} | balanced acc {R[k]['balanced_accuracy']:.3f}")
(ROOT / "spr-compile" / "adv_probe.json").write_text(json.dumps(R, indent=1))
C.to_parquet(ROOT / "spr-compile" / "adv_probe_labels.parquet")
