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
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--wd", type=float, default=0.01)
p.add_argument("--adv", default="chunkattr-causal-advantage/paragraphs-all")
p.add_argument("--states", default="chunkattr-adv-probe/all-mixed")
p.add_argument("--tag", default="all-mixed")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
CL = ["negative", "neutral", "positive"]
torch.manual_seed(0)


def data():
    """-> X [N, 3, D] = (h_end(i-1), h_end(i), h_end(i+1)), y [N] next-chunk class (-1 = not scored), position + P(before) [N, 2], groups."""
    if args.smoke:
        rng = np.random.default_rng(0)
        N, D = 3000, 32
        y = rng.integers(-1, 3, N)
        X = rng.normal(size=(N, 3, D)).astype(np.float32)
        X[:, 1, :3] += 2 * np.eye(3)[y.clip(0)] * (y >= 0)[:, None]   # the current state hints at the next class
        return X, y, rng.normal(size=(N, 2)), rng.integers(0, 100, N).astype(str)
    import sys

    sys.path.insert(0, "scripts/tmp_spr")
    from chunkdata import load

    C, hb, he, hn = load(args.adv, args.states)
    m = C.has_next.values
    return np.stack([hb, he, hn], 1)[m], C.y_next.values[m], C[["rel1", "p_before"]].values[m], C.prompt_id.values[m]

X, y, base, grp = data()
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(y, y, grp))
fi, vi = next(GroupShuffleSplit(1, test_size=0.15, random_state=1).split(tr_i, y[tr_i], grp[tr_i]))
fit_i, val_i = tr_i[fi], tr_i[vi]  # the encoder trains on fit_i; the best epoch is chosen on val_i; test_i is reported
mu, sd = X[tr_i].reshape(-1, X.shape[-1]).mean(0), X[tr_i].reshape(-1, X.shape[-1]).std(0) + 1e-6
X = (X - mu) / sd
lab_tr, lab_te = tr_i[y[tr_i] >= 0], te_i[y[te_i] >= 0]
lab_fit, lab_val = fit_i[y[fit_i] >= 0], val_i[y[val_i] >= 0]
print(f"examples {len(y)} (labelled train {len(lab_tr)}, test {len(lab_te)}); test classes {np.bincount(y[lab_te], minlength=3).tolist()}", flush=True)


def score(P, yt):
    auc = {c: float(roc_auc_score(yt == k, P[:, k])) for k, c in enumerate(CL)}
    return {"macro_auroc": float(np.mean(list(auc.values()))), **{f"auroc_{c}": v for c, v in auc.items()},
            "balanced_accuracy": float(balanced_accuracy_score(yt, P.argmax(1)))}


def logistic(Ftr, Fte, wide, ytr=None, yte=None):
    m = make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")) if wide else \
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return score(m.fit(Ftr, y[lab_tr] if ytr is None else ytr).predict_proba(Fte), y[lab_te] if yte is None else yte)


R = {"baseline_raw_states": logistic(X[lab_tr, :2].reshape(len(lab_tr), -1), X[lab_te, :2].reshape(len(lab_te), -1), True)}
bb = np.nan_to_num(base, nan=np.nanmean(base[:, 1]))
R["baseline_position_P_before"] = logistic(bb[lab_tr], bb[lab_te], False)
print("baseline raw states:", json.dumps(R["baseline_raw_states"]), "\nbaseline position + P(before):", json.dumps(R["baseline_position_P_before"]), flush=True)

D, Z = X.shape[-1], args.Z
mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, o))
f, g, q, c = mlp(2 * D, Z).to(dev), mlp(Z, Z).to(dev), mlp(Z, Z).to(dev), torch.nn.Linear(Z, 3).to(dev)
f_ema = mlp(2 * D, Z).to(dev); f_ema.load_state_dict(f.state_dict()); f_ema.requires_grad_(False)
opt = torch.optim.AdamW([*f.parameters(), *g.parameters(), *q.parameters(), *c.parameters()], lr=args.lr, weight_decay=args.wd)
w = torch.tensor(len(lab_fit) / (3 * np.bincount(y[lab_fit], minlength=3).clip(1)), dtype=torch.float32, device=dev)
Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
past_cur = lambda idx: Xt[idx, :2].flatten(1)   # [B, 2D]
cur_next = lambda idx: Xt[idx, 1:].flatten(1)
rng = np.random.default_rng(0)
R["epochs"] = []
for ep in range(args.epochs):
    f.train(); g.train(); q.train()
    tot_s, tot_h, n = 0.0, 0.0, 0
    for k in range(0, len(fit_i), args.bs):
        idx = torch.tensor(rng.permutation(fit_i)[:args.bs], device=dev)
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
        head_val = score(c(U(lab_val)).softmax(-1).cpu().numpy(), y[lab_val])
        uf = U(lab_fit).cpu().numpy()
        rd = logistic(uf, U(lab_te).cpu().numpy(), False, y[lab_fit], y[lab_te])
        rd_val = logistic(uf, U(lab_val).cpu().numpy(), False, y[lab_fit], y[lab_val])
    R["epochs"].append({"epoch": ep + 1, "spr_loss": tot_s / n, "head_loss": tot_h / n, "head": head, "readout": rd,
                        "head_val": head_val, "readout_val": rd_val})
    print(f"epoch {ep + 1}: spr {tot_s / n:.4f} head {tot_h / n:.4f} | head: macro AUROC {head['macro_auroc']:.3f} (neg {head['auroc_negative']:.3f} "
          f"neu {head['auroc_neutral']:.3f} pos {head['auroc_positive']:.3f}) bal acc {head['balanced_accuracy']:.3f} | readout on u: "
          f"macro AUROC {rd['macro_auroc']:.3f} | val: head {head_val['macro_auroc']:.3f} readout {rd_val['macro_auroc']:.3f}", flush=True)
key = "head" if args.lam > 0 else "readout"  # the untrained head is meaningless at lam = 0
best = max(R["epochs"], key=lambda e: e[f"{key}_val"]["macro_auroc"])
R["selected"] = {"by": f"{key}_val", "epoch": best["epoch"], "test": best[key], "val": best[f"{key}_val"]}
print(f"selected epoch {best['epoch']} by validation {key}: test macro AUROC {best[key]['macro_auroc']:.3f} "
      f"(neg {best[key]['auroc_negative']:.3f} neu {best[key]['auroc_neutral']:.3f} pos {best[key]['auroc_positive']:.3f})", flush=True)
if not args.smoke:
    (ROOT / "spr-compile" / f"spr_chunk_{args.tag}_lam{args.lam}_lr{args.lr}.json").write_text(json.dumps(R, indent=1))
