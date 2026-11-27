"""chunkattr-adv-probe, SPR-style: from the frozen last-layer state before paragraph chunk i (= end of chunk i - 1) and at the end
of chunk i, predict the next chunk: its latent (self-predictive) and its causal advantage class.
  z_i = f([h_end(i-1), h_end(i)])          online encoder (two states: past and current)
  u_i = g(z_i)                             transition: the predicted next latent
  SPR loss  = 2 - 2 cos(q(u_i), stopgrad f_ema([h_end(i), h_end(i+1)]))     (BYOL target, EMA tau_ema)
  head loss = cross-entropy(c(u_i), class of A_{i+1})   (class-balanced; only chunks whose advantage was scored)
A_i = P(correct | through chunk i) - P(correct | through chunk i - 1) (chunkattr-causal-advantage, paragraphs); classes
negative (A <= -0.25) / neutral (|A| <= 0.05) / positive (A >= 0.25). States: entropy run with states=true (chunkattr-adv-probe).
Held-out test = 20% of prompts. Each epoch: one-vs-rest AUROC and balanced accuracy of the head on test, and of a logistic readout
on test u_i. Baselines (logistic, same split): raw [h_end(i-1), h_end(i)] (PCA 64); position + P(correct) after chunk i.
  python scripts/tmp_spr/spr_chunk.py [--lam 1.0] [--epochs 30]      (GPU)
  python scripts/tmp_spr/spr_chunk.py --smoke                         (random data: checks the loop)
Shapes: N examples, D hidden size, Z latent, B batch."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--lam", type=float, default=1.0)       # weight of the advantage head
p.add_argument("--Z", type=int, default=256)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--ema", type=float, default=0.99)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
CL = ["negative", "neutral", "positive"]
torch.manual_seed(0)


def data():
    """-> X [N, 3, D] = (h_end(i-1), h_end(i), h_end(i+1)), y [N] next-chunk class (-1 = not scored), position + P(after) [N, 2], groups."""
    if args.smoke:
        rng = np.random.default_rng(0)
        N, D = 3000, 32
        y = rng.integers(-1, 3, N)
        X = rng.normal(size=(N, 3, D)).astype(np.float32)
        X[:, 1, :3] += 2 * np.eye(3)[y.clip(0)] * (y >= 0)[:, None]   # the current state hints at the next class
        return X, y, rng.normal(size=(N, 2)), rng.integers(0, 100, N).astype(str)
    from omegaconf import OmegaConf
    from safetensors.numpy import load_file
    from transformers import AutoTokenizer

    from shape_rl.attr import cut_before_box, text_units
    from shape_rl.belief import load_traces

    D_ = ROOT / "chunkattr-causal-advantage" / "paragraphs"
    cfg = OmegaConf.load(D_ / "config.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
    H = {}
    sd = ROOT / "chunkattr-adv-probe"
    for fp in sorted(glob.glob(f"{sd}/entropy/s*_c*.parquet")):
        d = pd.read_parquet(fp, columns=["trace_id", "T", "s_offset"])
        h = load_file(sd / "states" / f"{Path(fp).stem}.safetensors")["h"]
        H |= {r.trace_id: h[r.s_offset:r.s_offset + r.T] for r in d.itertuples()}
    df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{D_}/attr/s*_c*.parquet"))), ignore_index=True)
    X, Y, B, G = [], [], [], []
    for tid, g in df.groupby("trace_id"):
        if tid not in H:
            continue
        t = tr[tid]
        U = text_units(tok, cut_before_box(tok, t.ids), "\n\n"); ends = np.cumsum([n for _, n in U]); T = int(ends[-1])
        at = {T: g[g.starts.map(len) == 0].iloc[0].p_correct} | {int(s[0]): pc for s, pc in zip(g.starts, g.p_correct) if len(s)}
        bpos = {-1: 0, **{b: int(e) for b, e in enumerate(ends)}}
        h = H[tid]
        for i in range(1, len(U) - 1):  # chunk i has a predecessor and a successor
            nxt = i + 1
            A = at[bpos[nxt]] - at[bpos[i]] if bpos[nxt] in at and bpos[i] in at else np.nan
            y = -1 if np.isnan(A) else 0 if A <= -.25 else 1 if abs(A) <= .05 else 2 if A >= .25 else -1
            X.append(np.stack([h[ends[i - 1] - 1], h[ends[i] - 1], h[ends[nxt] - 1]]))
            Y.append(y); B.append([(i + 1) / len(U), at.get(bpos[i], np.nan)]); G.append(t.prompt_id)
    return np.stack(X).astype(np.float32), np.array(Y), np.array(B, float), np.array(G)


X, y, base, grp = data()
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(y, y, grp))
mu, sd = X[tr_i].reshape(-1, X.shape[-1]).mean(0), X[tr_i].reshape(-1, X.shape[-1]).std(0) + 1e-6
X = (X - mu) / sd
lab_tr, lab_te = tr_i[y[tr_i] >= 0], te_i[y[te_i] >= 0]
print(f"examples {len(y)} (labelled train {len(lab_tr)}, test {len(lab_te)}); test classes {np.bincount(y[lab_te], minlength=3).tolist()}", flush=True)


def score(P, yt):
    auc = {c: float(roc_auc_score(yt == k, P[:, k])) for k, c in enumerate(CL)}
    return {"macro_auroc": float(np.mean(list(auc.values()))), **{f"auroc_{c}": v for c, v in auc.items()},
            "balanced_accuracy": float(balanced_accuracy_score(yt, P.argmax(1)))}


def logistic(Ftr, Fte, wide):
    m = make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")) if wide else \
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return score(m.fit(Ftr, y[lab_tr]).predict_proba(Fte), y[lab_te])


R = {"baseline_raw_states": logistic(X[lab_tr, :2].reshape(len(lab_tr), -1), X[lab_te, :2].reshape(len(lab_te), -1), True)}
bb = np.nan_to_num(base, nan=np.nanmean(base[:, 1]))
R["baseline_position_P_after"] = logistic(bb[lab_tr], bb[lab_te], False)
print("baseline raw states:", json.dumps(R["baseline_raw_states"]), "\nbaseline position + P(after):", json.dumps(R["baseline_position_P_after"]), flush=True)

D, Z = X.shape[-1], args.Z
mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, o))
f, g, q, c = mlp(2 * D, Z).to(dev), mlp(Z, Z).to(dev), mlp(Z, Z).to(dev), torch.nn.Linear(Z, 3).to(dev)
f_ema = mlp(2 * D, Z).to(dev); f_ema.load_state_dict(f.state_dict()); f_ema.requires_grad_(False)
opt = torch.optim.AdamW([*f.parameters(), *g.parameters(), *q.parameters(), *c.parameters()], lr=3e-4, weight_decay=0.01)
w = torch.tensor(len(lab_tr) / (3 * np.bincount(y[lab_tr], minlength=3).clip(1)), dtype=torch.float32, device=dev)
Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
past_cur = lambda idx: Xt[idx, :2].flatten(1)   # [B, 2D]
cur_next = lambda idx: Xt[idx, 1:].flatten(1)
rng = np.random.default_rng(0)
R["epochs"] = []
for ep in range(args.epochs):
    f.train(); g.train(); q.train()
    tot_s, tot_h, n = 0.0, 0.0, 0
    for k in range(0, len(tr_i), args.bs):
        idx = torch.tensor(rng.permutation(tr_i)[:args.bs], device=dev)
        u_BZ = g(f(past_cur(idx)))
        with torch.no_grad():
            tgt_BZ = f_ema(cur_next(idx))
        l_spr = (2 - 2 * F.cosine_similarity(q(u_BZ), tgt_BZ, -1)).mean()
        m = yt[idx] >= 0
        l_head = F.cross_entropy(c(u_BZ[m]), yt[idx][m], weight=w) if m.any() else torch.zeros((), device=dev)
        loss = l_spr + args.lam * l_head
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for a, b in zip(f_ema.parameters(), f.parameters()):
                a.mul_(args.ema).add_(b, alpha=1 - args.ema)
        tot_s, tot_h, n = tot_s + l_spr.item(), tot_h + l_head.item(), n + 1
    f.eval(); g.eval()
    with torch.no_grad():
        U = lambda ix: g(f(past_cur(torch.tensor(ix, device=dev))))
        head = score(c(U(lab_te)).softmax(-1).cpu().numpy(), y[lab_te])
        rd = logistic(U(lab_tr).cpu().numpy(), U(lab_te).cpu().numpy(), False)
    R["epochs"].append({"epoch": ep + 1, "spr_loss": tot_s / n, "head_loss": tot_h / n, "head": head, "readout": rd})
    print(f"epoch {ep + 1}: spr {tot_s / n:.4f} head {tot_h / n:.4f} | head: macro AUROC {head['macro_auroc']:.3f} (neg {head['auroc_negative']:.3f} "
          f"neu {head['auroc_neutral']:.3f} pos {head['auroc_positive']:.3f}) bal acc {head['balanced_accuracy']:.3f} | readout on u: "
          f"macro AUROC {rd['macro_auroc']:.3f}", flush=True)
if not args.smoke:
    (ROOT / "spr-compile" / f"spr_chunk_lam{args.lam}.json").write_text(json.dumps(R, indent=1))
