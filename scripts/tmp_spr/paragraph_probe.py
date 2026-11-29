"""spr: can frozen hidden states tell decisive paragraphs from never-decisive ones? CPU only.
Labels from spr-chunkattr-shapley-paragraphs (ridge credit on paragraph membership + max drop of any set holding the paragraph);
features from spr-attr-entropy (last-layer states every 8 tokens, cue states, fixed lens b from spr-rescore-entropy).
Same traces in both runs (first correct trace per mixed prompt); response index t is shared.
  python scripts/tmp_spr/paragraph_probe.py   -> prints metrics, writes <root>/spr-compile/paragraph_probe.json"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors import safe_open
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box, text_units
from shape_rl.belief import load_traces

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
SRC = "spr-chunkattr-shapley-paragraphs"
POS_CREDIT, POS_DROP = 0.05, 0.5

# --- labels: per-paragraph credit from the shapley-on-paragraphs sets ---
cfg = OmegaConf.load(ROOT / SRC / "config.yaml")
tok = AutoTokenizer.from_pretrained(cfg.model.path)
traces = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
A = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT}/{SRC}/attr/s*_c*.parquet"))), ignore_index=True)
paras = []
for tid, g in A.groupby("trace_id"):
    tr = traces[tid]
    U = text_units(tok, cut_before_box(tok, tr.ids), "\n\n")
    p0 = g[g.starts.map(len) == 0].p_correct.iloc[0]
    s = g[g.starts.map(len) > 0]
    dp = p0 - s.p_correct.values
    start_U = np.array([a for a, _ in U])
    M = np.zeros((len(s), len(U)), bool)  # set k removes paragraph j (windows are runs of whole paragraphs)
    for k, (st, sz) in enumerate(zip(s.starts, s.sizes)):
        for a, w in zip(st, sz):
            M[k, (start_U >= a) & (start_U < a + w)] = True
    credit = Ridge(alpha=1.0).fit(M.astype(float), dp).coef_ if dp.std() > 0 else np.zeros(len(U))
    T = sum(w for _, w in U)
    for j, (a, w) in enumerate(U):
        mx = dp[M[:, j]].max() if M[:, j].any() else np.nan
        paras.append(dict(trace_id=tid, prompt_id=tr.prompt_id, j=j, n_par=len(U), a=a, w=w, T=T, credit=credit[j], max_drop=mx,
                          rel_start=a / T, rel_end=(a + w) / T, is_last=j == len(U) - 1, log_len=np.log(w)))
P = pd.DataFrame(paras)
P["label"] = np.where((P.credit >= POS_CREDIT) & (P.max_drop >= POS_DROP), 1, np.where(P.max_drop <= 0, 0, -1))

# --- features from the belief run, chunk by chunk (a trace never spans two chunks) ---
H, C, D, L = {}, {}, {}, {}  # mean state in paragraph; cue state at paragraph end; cue-state movement; lens gain over the paragraph
want = set(P.trace_id)
for f in sorted(glob.glob(f"{ROOT}/spr-attr-entropy/belief/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "t", "row"])
    df["b"] = pd.read_parquet(ROOT / "spr-rescore-entropy" / "rescore" / Path(f).name).b.values
    df = df[df.trace_id.isin(want)]
    if df.empty:
        continue
    with safe_open(f.replace(".parquet", ".safetensors"), "pt") as st:
        h = st.get_tensor("h32_w1").float().numpy(); hc = st.get_tensor("h_cue").float().numpy()
    for tid, g in df.groupby("trace_id"):
        g = g.sort_values("t")
        t, rows, b = g.t.values, g.row.values, g.b.values
        for p in P[P.trace_id == tid].itertuples():
            inside = rows[(t > p.a) & (t <= p.a + p.w)]  # states of tokens a .. a+w-1
            e = rows[t <= p.a + p.w][-1]; s0 = rows[t <= p.a][-1]
            k = (tid, p.j)
            H[k] = h[inside].mean(0) if len(inside) else h[e]
            C[k] = hc[e]; D[k] = hc[e] - hc[s0]
            L[k] = b[t <= p.a + p.w][-1] - b[t <= p.a][-1]
keys = list(zip(P.trace_id, P.j))
P["lens_gain"] = [L[k] for k in keys]
feats = {"mean state": np.stack([H[k] for k in keys]), "cue state at end": np.stack([C[k] for k in keys]),
         "cue-state movement": np.stack([D[k] for k in keys])}
base = {"position+length": P[["rel_start", "rel_end", "is_last", "log_len"]].astype(float).values,
        "lens gain": P[["lens_gain"]].values}

# --- probes: prompt-grouped 5-fold; logistic for the labeled subset, ridge for continuous credit on all paragraphs ---
lab = P.label.values >= 0
y, grp = P.label.values[lab], P.prompt_id.values[lab]
nonlast = ~P.is_last.values[lab]


def oof(X, model):
    out = np.zeros(len(y))
    for tr_i, te_i in GroupKFold(5).split(X, y, grp):
        out[te_i] = model().fit(X[tr_i], y[tr_i]).predict_proba(X[te_i])[:, 1]
    return out


def ridge_oof(X):
    out = np.zeros(len(P))
    for tr_i, te_i in GroupKFold(5).split(X, P.credit, P.prompt_id):
        out[te_i] = make_pipeline(StandardScaler(), PCA(64), Ridge(alpha=10.0)).fit(X[tr_i], P.credit.values[tr_i]).predict(X[te_i])
    return out


hi = lambda: make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=2000))
lo = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
R = {"n_paragraphs": len(P), "n_traces": P.trace_id.nunique(), "n_pos": int((P.label == 1).sum()), "n_neg": int((P.label == 0).sum()),
     "n_pos_nonlast": int(((P.label == 1) & ~P.is_last).sum()), "pos_rate_last": float((P[P.is_last].label == 1).mean()),
     "auroc": {}, "spearman_credit": {}}
print(f"{R['n_paragraphs']} paragraphs in {R['n_traces']} traces; positives {R['n_pos']} ({R['n_pos_nonlast']} not last), negatives {R['n_neg']}, "
      f"ambiguous {(P.label == -1).sum()}; share of last paragraphs that are positive {R['pos_rate_last']:.2f}")
runs = [(n, X[lab], lo) for n, X in base.items()] + [(n, X[lab], hi) for n, X in feats.items()] + \
       [(f"{n} + position+length", np.hstack([X, base['position+length']])[lab], hi) for n, X in feats.items()]
for name, X, m in runs:
    s = oof(X, m)
    R["auroc"][name] = {"all": roc_auc_score(y, s), "not_last": roc_auc_score(y[nonlast], s[nonlast])}
    print(f"  AUROC {name:40s} all {R['auroc'][name]['all']:.3f}   not-last paragraphs {R['auroc'][name]['not_last']:.3f}")
for name, X in list(feats.items()) + [("position+length", base["position+length"])]:
    pred = ridge_oof(X if X.shape[1] > 64 else np.hstack([X] * 17))
    R["spearman_credit"][name] = spearmanr(pred, P.credit).statistic
    print(f"  Spearman(predicted, credit) all paragraphs, {name}: {R['spearman_credit'][name]:.3f}")
# --- does the state add anything beyond position and length? (1) residual credit, (2) stacked out-of-fold score ---
pos = base["position+length"]
res = np.zeros(len(P))
for tr_i, te_i in GroupKFold(5).split(pos, P.credit, P.prompt_id):
    res[te_i] = P.credit.values[te_i] - Ridge(alpha=1.0).fit(pos[tr_i], P.credit.values[tr_i]).predict(pos[te_i])
R["spearman_residual_credit"], R["auroc_stacked"] = {}, {}
for name, X in feats.items():
    pred = np.zeros(len(P))
    for tr_i, te_i in GroupKFold(5).split(X, res, P.prompt_id):
        pred[te_i] = make_pipeline(StandardScaler(), PCA(64), Ridge(alpha=10.0)).fit(X[tr_i], res[tr_i]).predict(X[te_i])
    R["spearman_residual_credit"][name] = spearmanr(pred, res).statistic
    sc = oof(X[lab], hi)  # out-of-fold state score, then one logistic on [position+length, state score]
    st = oof(np.hstack([pos[lab], sc[:, None]]), lo)
    R["auroc_stacked"][name] = {"all": roc_auc_score(y, st), "not_last": roc_auc_score(y[nonlast], st[nonlast])}
    print(f"  {name:20s} Spearman with credit left after position+length {R['spearman_residual_credit'][name]:.3f}; "
          f"stacked AUROC all {R['auroc_stacked'][name]['all']:.3f}, not-last {R['auroc_stacked'][name]['not_last']:.3f}")
q = P[lab]
R["label_means"] = {k: {"pos": float(q[q.label == 1][k].mean()), "neg": float(q[q.label == 0][k].mean())} for k in ("w", "rel_start", "rel_end")}
print("  label means (positives / negatives): tokens", R["label_means"]["w"], "relative end", R["label_means"]["rel_end"])
(ROOT / "spr-compile").mkdir(exist_ok=True)
np.savez(ROOT / "spr-compile" / "paragraph_feats.npz", **{k.replace(" ", "_"): v for k, v in feats.items()})
(ROOT / "spr-compile" / "paragraph_probe.json").write_text(json.dumps(R, indent=1, default=float))
P.drop(columns=[]).to_parquet(ROOT / "spr-compile" / "paragraph_labels.parquet")
