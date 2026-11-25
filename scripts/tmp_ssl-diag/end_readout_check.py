"""End-condition check for the martingale-basis bet (branch ssl-diag, exploratory, CPU; registered in STATE.md 2026-11-11
before it ran; the adviser's check). A value built from self-predicted features f(s_t) ~ E[f(s_T) | s_t] returns the
outcome only if the reward is readable from the features at the END of the try. Question: can one global linear map read
the reward from the final state, within a problem?

Features (ft_target.py outputs, ssl-diag/final_state/): the layer-24 state at the last token of the capped response
(8,192 tokens) of the unadapted model, (a) in the 256-dim target space (standardized, top principal directions of the
training problems), (b) the full 2,560-dim standardized state.
Fit: ridge from within-problem-centred features to the within-problem-centred reward on the 2,000 training problems.
Primary: finished tries only (finished = a boxed answer within the cap), centred over the problem's finished tries;
secondary: all tries centred over all 8 (cut-offs included), scored on finished tries alike. Ridge strength by 5-fold
problem-grouped cross-validation on the training problems (the same AUROC).
Score on held-out problems (val, 2,117; test = the 272 Monte Carlo problems): within-problem AUROC of solved against
failed finished tries, pooled over within-problem pairs; 1,000 problem bootstraps. Context: the same AUROC of minus the
try's length (shorter scores higher).
Bars (registered): PASS = val lower bound >= 0.70; DROP = val point <= 0.60; between = weak.
Usage: python end_readout_check.py FS   (FS = ssl-diag/final_state; writes FS/end_readout_check.json)
Shapes: P = problems, G = 8 tries, D = feature size.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

FS = Path(sys.argv[1])
rng = np.random.default_rng(0)
space = torch.load(FS / "target_space.pt", weights_only=False)
mu, sd = space["mu"].numpy(), space["sd"].numpy()
data = {}
for s in ("train", "val", "test"):
    t = torch.load(FS / f"targets_{s}.pt", weights_only=False)
    raw = torch.cat([torch.load(f, weights_only=False) for f in sorted(FS.glob(f"final_{s}_*.pt"))]).float().numpy()
    assert raw.shape[:2] == tuple(t["y"].shape), (s, raw.shape)
    data[s] = {"z256": t["z"].float().numpy(), "full": (raw - mu) / sd, "y": t["y"].numpy(), "fin": t["fin"].numpy(),
               "L": t["L"].numpy().astype(float)}
    print(f"[end] {s}: {raw.shape[0]} problems, finished tries {data[s]['fin'].mean():.1%}, solved {data[s]['y'].mean():.1%}", flush=True)


def centred(x, y, m):
    """[P, G, D], [P, G], mask [P, G] -> rows of the masked tries, centred within the problem over the masked tries."""
    n = m.sum(1, keepdims=True)
    ok = (n[:, 0] >= 2)
    xm = (x * m[..., None]).sum(1) / np.maximum(n, 1)
    ym = (y * m).sum(1) / np.maximum(n[:, 0], 1)
    sel = m & ok[:, None]
    return (x - xm[:, None])[sel], (y - ym[:, None])[sel]


def pair_counts(score, y, fin):
    """per problem: (#solved-finished > failed-finished pairs, with ties as 1/2; #pairs) -> [P, 2]."""
    out = np.zeros((len(y), 2))
    for p in range(len(y)):
        a, b = score[p][fin[p] & (y[p] == 1)], score[p][fin[p] & (y[p] == 0)]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            out[p] = ((d > 0).sum() + 0.5 * (d == 0).sum(), d.size)
    return out


def auroc(score, y, fin, boot=0):
    c = pair_counts(score, y, fin)
    est = c[:, 0].sum() / c[:, 1].sum()
    if not boot:
        return est
    w = np.stack([np.bincount(rng.integers(len(c), size=len(c)), minlength=len(c)) for _ in range(boot)])
    b = (w @ c[:, 0]) / (w @ c[:, 1])
    return {"auroc": float(est), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "problems_with_pairs": int((c[:, 1] > 0).sum()), "pairs": int(c[:, 1].sum())}


def ridge(XX, XY, lam):
    return np.linalg.solve(XX + lam * np.eye(len(XX)), XY)


res = {"length_only": {s: auroc(-data[s]["L"], data[s]["y"], data[s]["fin"], 1000) for s in ("val", "test")}, "fits": {}}
folds = rng.permutation(len(data["train"]["y"])) % 5
for feat in ("z256", "full"):
    for mode in ("finished", "all"):
        tr = data["train"]
        mask = tr["fin"] if mode == "finished" else np.ones_like(tr["fin"])
        X, Y = centred(tr[feat], tr["y"], mask)
        XX, XY = X.T @ X, X.T @ Y
        scale = np.trace(XX) / len(XX)
        gram = []
        for k in range(5):  # each fold's Gram matrix once
            a = folds != k
            Xk, Yk = centred(tr[feat][a], tr["y"][a], mask[a])
            gram.append((Xk.T @ Xk, Xk.T @ Yk))
        cv = {}
        for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            sc = np.zeros_like(tr["y"])
            for k in range(5):
                sc[folds == k] = tr[feat][folds == k] @ ridge(*gram[k], c * scale)
            cv[c] = auroc(sc, tr["y"], tr["fin"])
        best = max(cv, key=cv.get)
        w = ridge(XX, XY, best * scale)
        out = {"cv_auroc": {f"{c:g}": float(v) for c, v in cv.items()}, "ridge_rel": best,
               "train_in_sample": float(auroc(tr[feat] @ w, tr["y"], tr["fin"]))}
        for s in ("val", "test"):
            out[s] = auroc(data[s][feat] @ w, data[s]["y"], data[s]["fin"], 1000)
        res["fits"][f"{feat}_{mode}"] = out
        print(f"[end] {feat:>4} {mode:>8}: ridge {best:g}, cv {cv[best]:.3f}, in-sample {out['train_in_sample']:.3f}; "
              f"val {out['val']['auroc']:.3f} {np.round(out['val']['ci95'], 3).tolist()}; test {out['test']['auroc']:.3f} "
              f"{np.round(out['test']['ci95'], 3).tolist()}", flush=True)
for s in ("val", "test"):
    print(f"[end] length only, {s}: {res['length_only'][s]['auroc']:.3f} {np.round(res['length_only'][s]['ci95'], 3).tolist()} "
          f"({res['length_only'][s]['pairs']} pairs in {res['length_only'][s]['problems_with_pairs']} problems)", flush=True)
v = res["fits"]["full_finished"]["val"]
res["reading"] = "PASS" if v["ci95"][0] >= 0.70 else ("DROP" if v["auroc"] <= 0.60 else "WEAK")
print(f"[end] registered reading (full state, finished tries, val): {res['reading']}", flush=True)
(FS / "end_readout_check.json").write_text(json.dumps(res, indent=1))
