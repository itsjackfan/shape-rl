"""chunkattr-adv-probe at scale: linear probes on the exact frozen last-layer states around paragraph chunks.
Labels: causal advantage A_i = P(correct | through chunk i) - P(correct | through chunk i - 1) from an advantage run (--adv);
classes negative (A <= -0.25) / neutral (|A| <= 0.05) / positive (A >= 0.25). States: an entropy run with states=true (--states),
h[t] = state after response token t. Features of chunk i = [a, a + w): h[a - 1] (before), h[a + w - 1] (its last token).
Targets: the class of chunk i itself (current) and of chunk i + 1 (next). Baselines: position + length, P(correct) before chunk i.
Balanced multinomial logistic regression, 5 folds grouped by prompt; macro one-vs-rest AUROC, per class, balanced accuracy.
  python scripts/tmp_spr/adv_probe_states.py [--adv chunkattr-causal-advantage/paragraphs-all] [--states chunkattr-adv-probe/all-mixed]"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box, text_units
from shape_rl.belief import load_traces

p = argparse.ArgumentParser()
p.add_argument("--adv", default="chunkattr-causal-advantage/paragraphs-all")
p.add_argument("--states", default="chunkattr-adv-probe/all-mixed")
args = p.parse_args()
ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
CL = ["negative", "neutral", "positive"]
cls = lambda A: -1 if np.isnan(A) else 0 if A <= -.25 else 1 if abs(A) <= .05 else 2 if A >= .25 else -1

cfg = OmegaConf.load(ROOT / args.adv / "config.yaml")
tok = AutoTokenizer.from_pretrained(cfg.model.path)
tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
H = {}
for fp in sorted(glob.glob(f"{ROOT / args.states}/entropy/s*_c*.parquet")):
    d = pd.read_parquet(fp, columns=["trace_id", "T", "s_offset"])
    h = load_file(ROOT / args.states / "states" / f"{Path(fp).stem}.safetensors")["h"]
    H |= {r.trace_id: h[r.s_offset:r.s_offset + r.T] for r in d.itertuples()}
df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT / args.adv}/attr/s*_c*.parquet"))), ignore_index=True)
rows, X0, X1 = [], [], []
for tid, g in df.groupby("trace_id"):
    if tid not in H:
        continue
    t = tr[tid]
    U = text_units(tok, cut_before_box(tok, t.ids), "\n\n"); ends = np.cumsum([n for _, n in U]); T = int(ends[-1])
    at = {T: g[g.starts.map(len) == 0].iloc[0].p_correct} | {int(s[0]): pc for s, pc in zip(g.starts, g.p_correct) if len(s)}
    bpos = {-1: 0, **{b: int(e) for b, e in enumerate(ends)}}
    adv = lambda i: at[bpos[i]] - at[bpos[i - 1]] if 0 <= i < len(U) and bpos[i] in at and bpos[i - 1] in at else np.nan
    for i, (a, w) in enumerate(U):
        if a < 1:
            continue
        rows.append(dict(trace_id=tid, prompt_id=t.prompt_id, reward=t.reward, rel0=a / T, rel1=(a + w) / T, logw=np.log(w), logT=np.log(T),
                         p_before=at.get(bpos[i - 1], np.nan), y_cur=cls(adv(i)), y_next=cls(adv(i + 1))))
        X0.append(H[tid][a - 1]); X1.append(H[tid][a + w - 1])
C = pd.DataFrame(rows)
X = np.c_[np.stack(X0), np.stack(X1)].astype(np.float32)
pos = C[["rel0", "rel1", "logw", "logT"]].values
pb = C[["p_before"]].fillna(C.p_before.mean()).values
R = {"traces": int(C.trace_id.nunique()), "prompts": int(C.prompt_id.nunique())}
wide = lambda: make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
narrow = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


def oof(F, m, y, g):
    P = np.zeros((len(y), 3))
    for a, b in GroupKFold(5).split(F, y, g):
        P[b] = m().fit(F[a], y[a]).predict_proba(F[b])
    return P


def score(P, y):
    auc = {c: float(roc_auc_score(y == k, P[:, k])) for k, c in enumerate(CL)}
    return {"macro_auroc": float(np.mean(list(auc.values()))), **auc, "balanced_accuracy": float(balanced_accuracy_score(y, P.argmax(1)))}


for target in ("y_cur", "y_next"):
    m = C[target].values >= 0
    y, g = C[target].values[m], C.prompt_id.values[m]
    R[target] = {"counts": {CL[k]: int((y == k).sum()) for k in range(3)}}
    print(f"\n{target}: {R[target]['counts']} in {len(set(g))} prompts")
    Pst = oof(X[m], wide, y, g)
    for name, P in {"position + length": oof(pos[m], narrow, y, g), "P(correct) before": oof(pb[m], narrow, y, g),
                    "position + length + P(correct) before": oof(np.c_[pos, pb][m], narrow, y, g),
                    "states before + end": Pst, "states stacked on position + length + P(correct) before": oof(np.c_[pos[m], pb[m], Pst], narrow, y, g)}.items():
        R[target][name] = score(P, y)
        s = R[target][name]
        print(f"  {name:55s} macro AUROC {s['macro_auroc']:.3f} | neg {s['negative']:.3f} neu {s['neutral']:.3f} pos {s['positive']:.3f} | bal acc {s['balanced_accuracy']:.3f}")
(ROOT / "spr-compile" / "adv_probe_states.json").write_text(json.dumps(R, indent=1))
