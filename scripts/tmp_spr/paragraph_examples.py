"""spr: paragraph examples for a manual check of the probe: matched decisive / never-decisive pairs, and the paragraphs
whose state-predicted residual credit (beyond position + length) is highest and lowest. Reads spr-compile/paragraph_*.
  python scripts/tmp_spr/paragraph_examples.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box
from shape_rl.belief import load_traces

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
P = pd.read_parquet(ROOT / "spr-compile" / "paragraph_labels.parquet")
X = np.load(ROOT / "spr-compile" / "paragraph_feats.npz")["mean_state"]
cfg = OmegaConf.load(ROOT / "spr-chunkattr-shapley-paragraphs" / "config.yaml")
tok = AutoTokenizer.from_pretrained(cfg.model.path)
tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
cut = {}
text = lambda p: tok.decode(cut.setdefault(p.trace_id, cut_before_box(tok, tr[p.trace_id].ids))[p.a:p.a + p.w]).strip().replace("\n", " | ")

pos = P[["rel_start", "rel_end", "is_last", "log_len"]].astype(float).values
res, pred = np.zeros(len(P)), np.zeros(len(P))
for a, b in GroupKFold(5).split(pos, P.credit, P.prompt_id):
    res[b] = P.credit.values[b] - Ridge(alpha=1.0).fit(pos[a], P.credit.values[a]).predict(pos[b])
for a, b in GroupKFold(5).split(X, res, P.prompt_id):
    pred[b] = make_pipeline(StandardScaler(), PCA(64), Ridge(alpha=10.0)).fit(X[a], res[a]).predict(X[b])
P["state_pred"] = pred

rng = np.random.default_rng(0)
print("=== MATCHED PAIRS (same trace, neither is the last paragraph, relative end within 0.15) ===")
pairs = []
for tid, g in P[~P.is_last].groupby("trace_id"):
    for p in g[g.label == 1].itertuples():
        n = g[(g.label == 0) & ((g.rel_end - p.rel_end).abs() < .15)]
        if len(n):
            pairs.append((p, n.iloc[(n.rel_end - p.rel_end).abs().argmin()]))
for k in rng.choice(len(pairs), min(8, len(pairs)), replace=False):
    p, n = pairs[k]
    q = tr[p.trace_id]
    print(f"\n# trace {p.trace_id} (gold {q.answer})")
    for tag, x in (("DECISIVE", p), ("NEVER   ", n)):
        print(f"  {tag} par {x.j + 1}/{x.n_par} end {x.rel_end:.2f} len {x.w} credit {x.credit:+.2f} maxdrop {x.max_drop:.2f} statepred {x.state_pred:+.3f}: {text(x)[:330]}")

print(f"\n=== pairs: state probe ranks DECISIVE above NEVER in {np.mean([p.state_pred > n.state_pred for p, n in pairs]):.2f} of {len(pairs)} matched pairs ===")
nl = P[~P.is_last]
for name, sel in (("HIGHEST", nl.nlargest(6, "state_pred")), ("LOWEST", nl.nsmallest(6, "state_pred"))):
    print(f"\n=== {name} state-predicted residual credit (not last paragraph) ===")
    for x in sel.itertuples():
        print(f"  [{x.trace_id[:8]} par {x.j + 1}/{x.n_par} end {x.rel_end:.2f} len {x.w} label {x.label:+d} credit {x.credit:+.2f}] {text(x)[:260]}")
