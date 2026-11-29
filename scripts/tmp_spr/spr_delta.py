"""chunkattr-adv-probe: regress the causal advantage (delta) of paragraph chunk i itself with an SPR-style model.
  z_i = f([h_end(i-1), h_end(i)])   online encoder on the frozen last-layer states before and at the end of chunk i
  SPR loss  = 2 - 2 cos(q(g(z_i)), stopgrad f_ema([h_end(i), h_end(i+1)]))   (BYOL next-latent target, EMA decay --ema)
  head loss = Huber(r(z_i), delta_i)   (--lam > 0; --lam 0: SPR only, then a ridge readout from z to the delta)
delta (--target): p = P(correct | through chunk i) - P(correct | through chunk i - 1) from sampled answers (generate.n);
b = the same change of the gold-answer log-prob (no sampling noise). Targets are standardised on the fit split.
Splits by prompt: test 20%; validation 15% of the rest chooses the epoch (validation Spearman). Metrics on test: Spearman,
Pearson, R^2, sign AUROC (delta > 0 vs < 0 among |delta| >= 0.05 for p), median within-trace Spearman (traces with >= 4 chunks).
Baselines (ridge, same splits): raw states (PCA 64); position + length + P(correct) before.
  python scripts/tmp_spr/spr_delta.py --adv chunkattr-causal-advantage/paragraphs-2500-n64 --states chunkattr-adv-probe/all-2500 --tag n64
  python scripts/tmp_spr/spr_delta.py --smoke
Shapes: N chunks, D hidden size, Z latent, B batch."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true")
p.add_argument("--adv", default="chunkattr-causal-advantage/paragraphs-2500-n64")
p.add_argument("--states", default="chunkattr-adv-probe/all-2500")
p.add_argument("--tag", default="n64")
p.add_argument("--target", choices=["p", "b"], default="p")
p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--Z", type=int, default=256)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--ema", type=float, default=0.99)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
torch.manual_seed(0)

if args.smoke:
    rng = np.random.default_rng(0)
    N, D = 3000, 32
    X = rng.normal(size=(N, 3, D)).astype(np.float32)
    y = np.tanh(X[:, 1, 0] - X[:, 0, 0] + 0.3 * rng.normal(size=N))
    y[rng.random(N) < 0.2] = np.nan
    C = pd.DataFrame({"prompt_id": rng.integers(0, 100, N).astype(str), "trace_id": rng.integers(0, 600, N).astype(str),
                      "rel0": rng.random(N), "rel1": rng.random(N), "logw": rng.random(N), "logT": rng.random(N), "p_before": rng.random(N)})
else:
    import sys

    sys.path.insert(0, "scripts/tmp_spr")
    from chunkdata import load

    C, hb, he, hn = load(args.adv, args.states)
    m = C.has_next.values
    C, X = C[m].reset_index(drop=True), np.stack([hb, he, hn], 1)[m]
    y = C["A_cur" if args.target == "p" else "Ab_cur"].values.astype(float)
grp = C.prompt_id.values
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(y, y, grp))
fi, vi = next(GroupShuffleSplit(1, test_size=0.15, random_state=1).split(tr_i, y[tr_i], grp[tr_i]))
fit_i, val_i = tr_i[fi], tr_i[vi]
mu, sd = X[fit_i].reshape(-1, X.shape[-1]).mean(0), X[fit_i].reshape(-1, X.shape[-1]).std(0) + 1e-6
X = ((X - mu) / sd).astype(np.float32)
lab = lambda ix: ix[np.isfinite(y[ix])]
lf, lv, lt = lab(fit_i), lab(val_i), lab(te_i)
ym, ys = y[lf].mean(), y[lf].std() + 1e-8
print(f"chunks {len(y)}; with a {args.target}-delta: fit {len(lf)} val {len(lv)} test {len(lt)}; delta mean {ym:.3f} sd {ys:.3f}", flush=True)


def metrics(pred, ix):
    t = y[ix]
    big = np.abs(t) >= (0.05 if args.target == "p" else 0.25)
    w = [spearmanr(pred[g], t[g]).statistic for g in pd.Series(np.arange(len(ix))).groupby(C.trace_id.values[ix]).indices.values()
         if len(g) >= 4 and np.std(t[g]) > 0 and np.std(pred[g]) > 0]
    return {"spearman": float(spearmanr(pred, t).statistic), "pearson": float(pearsonr(pred, t).statistic), "r2": float(r2_score(t, pred)),
            "sign_auroc": float(roc_auc_score(t[big] > 0, pred[big])) if len(set(t[big] > 0)) == 2 else float("nan"),
            "within_trace_spearman": float(np.median(w)) if w else float("nan")}


def ridge(Ftr, ytr, Fte, wide):
    m = make_pipeline(StandardScaler(), PCA(64), Ridge(alpha=10.0)) if wide else make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return m.fit(Ftr, ytr).predict(Fte)


pos = np.nan_to_num(C[["rel0", "rel1", "logw", "logT", "p_before"]].values.astype(float), nan=0.0)
R = {"args": vars(args), "baseline_raw_states": metrics(ridge(X[lf, :2].reshape(len(lf), -1), y[lf], X[lt, :2].reshape(len(lt), -1), True), lt),
     "baseline_position_P_before": metrics(ridge(pos[lf], y[lf], pos[lt], False), lt)}
print("baseline raw states:", json.dumps(R["baseline_raw_states"]), "\nbaseline position + P(before):", json.dumps(R["baseline_position_P_before"]), flush=True)

D, Z = X.shape[-1], args.Z
mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, o))
f, g, q, r = mlp(2 * D, Z).to(dev), mlp(Z, Z).to(dev), mlp(Z, Z).to(dev), torch.nn.Linear(Z, 1).to(dev)
f_ema = mlp(2 * D, Z).to(dev); f_ema.load_state_dict(f.state_dict()); f_ema.requires_grad_(False)
opt = torch.optim.AdamW([*f.parameters(), *g.parameters(), *q.parameters(), *r.parameters()], lr=args.lr, weight_decay=args.wd)
Xt = torch.tensor(X, device=dev)
yt = torch.tensor(np.nan_to_num((y - ym) / ys, nan=np.nan), dtype=torch.float32, device=dev)
rng = np.random.default_rng(0)
R["epochs"] = []
for ep in range(args.epochs):
    f.train(); g.train(); q.train()
    tot_s, tot_h, n = 0.0, 0.0, 0
    for _ in range(0, len(fit_i), args.bs):
        idx = torch.tensor(rng.permutation(fit_i)[:args.bs], device=dev)
        z_BZ = f(Xt[idx, :2].flatten(1))
        with torch.no_grad():
            tgt_BZ = f_ema(Xt[idx, 1:].flatten(1))
        l_spr = (2 - 2 * F.cosine_similarity(q(g(z_BZ)), tgt_BZ, -1)).mean()
        m = torch.isfinite(yt[idx])
        l_head = F.huber_loss(r(z_BZ[m])[:, 0], yt[idx][m]) if m.any() else torch.zeros((), device=dev)
        loss = l_spr + args.lam * l_head
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for a, b in zip(f_ema.parameters(), f.parameters()):
                a.mul_(args.ema).add_(b, alpha=1 - args.ema)
        tot_s, tot_h, n = tot_s + l_spr.item(), tot_h + l_head.item(), n + 1
    f.eval()
    with torch.no_grad():
        enc = lambda ix: f(Xt[torch.tensor(ix, device=dev), :2].flatten(1))
        zf, zv, zt = (enc(ix) for ix in (lf, lv, lt))
        if args.lam > 0:
            pv, pt = (r(z)[:, 0].cpu().numpy() * ys + ym for z in (zv, zt))
        else:
            zf_ = zf.cpu().numpy()
            pv, pt = (ridge(zf_, y[lf], z.cpu().numpy(), False) for z in (zv, zt))
    mv, mt = metrics(pv, lv), metrics(pt, lt)
    R["epochs"].append({"epoch": ep + 1, "spr_loss": tot_s / n, "head_loss": tot_h / n, "val": mv, "test": mt})
    print(f"epoch {ep + 1}: spr {tot_s / n:.4f} head {tot_h / n:.4f} | test spearman {mt['spearman']:.3f} r2 {mt['r2']:.3f} "
          f"sign AUROC {mt['sign_auroc']:.3f} within-trace {mt['within_trace_spearman']:.3f} | val spearman {mv['spearman']:.3f}", flush=True)
best = max(R["epochs"], key=lambda e: e["val"]["spearman"])
R["selected"] = {"epoch": best["epoch"], "test": best["test"], "val": best["val"]}
print(f"selected epoch {best['epoch']} by validation: test {json.dumps(best['test'])}", flush=True)
if not args.smoke:
    (ROOT / "spr-compile" / f"spr_delta_{args.tag}_{args.target}_lam{args.lam}.json").write_text(json.dumps(R, indent=1))
