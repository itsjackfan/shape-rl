"""How much within-problem credit exists along a response, and can the hidden state read it? (branch ssl-diag,
exploratory; uses the saved branch data of cf-data/full, no new sampling.)

Data: index.parquet branch rows: 272 mixed problems, up to 2 solved + 2 failed tries each (chosen on the 8 stage-A
outcomes), 16 states per try (8 at high-entropy positions, 8 uniform at random). V_hat(s_t) = mean outcome of the M = 8
continuations from s_t; truncated continuations are unknown (dropped) or, as a second variant, failures. Outcomes are
graded at the rollout cap of 16,384 tokens (the RL runs cap at 8,192; continuation lengths are not saved, so no rescoring).
h_v = the post-norm last-layer state that reads V(s_t).
(1) Ceiling ladder by relative position t / T (random-kind states, averaged per try inside a bin). Weights: inside a
    problem, the solved tries total p and the failed tries total 1 - p (p = its 8-try pass rate), each problem counts once;
    a problem without both classes in a bin is left out of that bin. Rungs (advantage variance):
      loo        (y - p_LOO)^2, p_LOO = (8 p - y) / 7: the 8-try leave-one-out mean; exactly 8/7 x prob (a check)
      prob       p (1 - p) 8/7: a perfect problem read
      state      (y - V_hat)^2 - V_hat (1 - V_hat) / (n - 1): a perfect state value, unbiased
      state_yfree  V_hat (1 - V_hat) n / (n - 1): the same rung without y (the two must agree)
    The problems and tries were chosen on the outcomes that define p, while V_hat is fresh, so the first bin's state
    rung already differs from prob by selection: later bins are read against the first bin's state rung (anchor,
    matched problems).
(2) Oracle within-problem AUROC of V_hat (solved vs failed tries of a problem, same bin).
(3) Linear read of V_hat from h_v (closed-form ridge on the GPU, 5 folds grouped by problem, the ridge strength chosen
    on an inner grouped split): problem-centered (which try and where) and try-centered (where inside a try: what value
    differences use); R2 against the noise ceiling; position t alone as the control. All kinds of states.
Shapes: N = branch rows, D = hidden size.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.model_selection import GroupKFold

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
LAMS = np.logspace(-4, 2, 13)  # in units of the mean squared standardized feature

ix = pd.read_parquet(D / "index.parquet")
v = ix.v_out.map(np.asarray)
for tag, f in (("unk", lambda x: x[x >= 0]), ("fail", lambda x: np.where(x >= 0, x, 0))):
    ix[f"n_{tag}"] = v.map(lambda x: len(f(x)))
    ix[f"V_{tag}"] = v.map(lambda x: float(f(x).mean()) if len(f(x)) else np.nan)
ix["y"] = ix.reward.astype(float)
ix["rel"] = ix.t / ix.trace_len
ix = ix[ix.n_unk >= 2].reset_index(drop=True)
p, y = ix.pass_rate.values, ix.y.values
ix["loo"] = (y - (8 * p - y) / 7) ** 2
ix["prob"] = p * (1 - p) * 8 / 7
for tag in ("unk", "fail"):
    V, n = ix[f"V_{tag}"].values, ix[f"n_{tag}"].values
    ix[f"state_{tag}"] = (y - V) ** 2 - V * (1 - V) / (n - 1)
    ix[f"state_yfree_{tag}"] = V * (1 - V) * n / (n - 1)
RUNGS = ["loo", "prob", "state_unk", "state_yfree_unk", "state_fail", "state_yfree_fail"]
res = {"rows": len(ix), "problems": int(ix.prompt_id.nunique()), "tries": int(ix.trace_id.nunique()), "ladder": {}}


def per_problem(b):
    """-> DataFrame indexed by problem: class-weighted rungs, mean V by class, within-problem AUROC of V_unk."""
    t = b.groupby("trace_id").agg(pid=("prompt_id", "first"), y=("y", "first"), p=("pass_rate", "first"),
                                  V=("V_unk", "mean"), **{k: (k, "mean") for k in RUNGS})
    rows = {}
    for pid, g in t.groupby("pid"):
        s, f = g[g.y == 1], g[g.y == 0]
        if len(s) and len(f):
            q = g.p.iloc[0]
            au = ((s.V.values[:, None] > f.V.values[None]) + 0.5 * (s.V.values[:, None] == f.V.values[None])).mean()
            rows[pid] = {**{k: q * s[k].mean() + (1 - q) * f[k].mean() for k in RUNGS},
                         "V_solved": s.V.mean(), "V_failed": f.V.mean(), "auroc": au}
    return pd.DataFrame.from_dict(rows, orient="index")


rnd = ix[ix.kind == "random"]
bins = [(lo, hi) for lo, hi in zip(BINS[:-1], BINS[1:])]
pp = {b: per_problem(rnd[(rnd.rel >= b[0]) & (rnd.rel < b[1])]) for b in bins}
anchor = pp[bins[0]]
for b in bins:
    d = pp[b]
    m = d.index.intersection(anchor.index)
    row = {"n_problems": len(d), **{k: float(d[k].mean()) for k in d.columns}, "loo_over_prob": float(d.loo.mean() / d.prob.mean()),
           "n_anchor_matched": len(m), "state_unk_vs_anchor": float(d.loc[m, "state_unk"].mean() / anchor.loc[m, "state_unk"].mean()),
           "state_fail_vs_anchor": float(d.loc[m, "state_fail"].mean() / anchor.loc[m, "state_fail"].mean())}
    res["ladder"][f"{b[0]:.2f}-{b[1]:.2f}"] = row
    print(f"[mc] rel {b[0]:.2f}-{b[1]:.2f}: problems {len(d)} | loo {row['loo']:.4f} prob {row['prob']:.4f} (ratio {row['loo_over_prob']:.4f}) "
          f"| state {row['state_unk']:.4f} y-free {row['state_yfree_unk']:.4f} | trunc-as-fail state {row['state_fail']:.4f} y-free "
          f"{row['state_yfree_fail']:.4f} | vs anchor {row['state_unk_vs_anchor']:.3f} / {row['state_fail_vs_anchor']:.3f} (n {len(m)}) "
          f"| V solved {row['V_solved']:.3f} failed {row['V_failed']:.3f} | AUROC {row['auroc']:.3f}", flush=True)

# (3) linear read
files = ix.states.unique()
X = np.empty((len(ix), 2560), np.float32)
for f in files:
    sel = np.where(ix.states.values == f)[0]
    X[sel] = load_file(str(D / f))["h_v"][torch.as_tensor(ix.row.values[sel])].float().numpy()
V, n = ix.V_unk.values, ix.n_unk.values
noise = V * (1 - V) / (n - 1)


def ridge_fit(Z, t, lam):
    Z, t = torch.as_tensor(Z, device="cuda", dtype=torch.float64), torch.as_tensor(t, device="cuda", dtype=torch.float64)
    return torch.linalg.solve(Z.T @ Z + lam * len(Z) * torch.eye(Z.shape[1], device="cuda", dtype=torch.float64), Z.T @ t)


def cv_r2(Z, target, groups):
    pred, lams = np.zeros(len(target)), []
    for tr, te in GroupKFold(5).split(Z, target, groups):
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        Ztr, Zte = (Z[tr] - mu) / sd, (Z[te] - mu) / sd
        a, b = next(GroupKFold(5).split(Ztr, target[tr], groups[tr]))
        Zb = torch.as_tensor(Ztr[b], device="cuda", dtype=torch.float64)
        lam = min(LAMS, key=lambda l: float((((Zb @ ridge_fit(Ztr[a], target[tr][a], l)).cpu().numpy() - target[tr][b]) ** 2).mean()))
        lams.append(float(lam))
        pred[te] = (torch.as_tensor(Zte, device="cuda", dtype=torch.float64) @ ridge_fit(Ztr, target[tr], lam)).cpu().numpy()
    return 1 - np.mean((target - pred) ** 2) / np.mean(target ** 2), lams


res["linear_read"] = {}
for level, key in (("problem", ix.prompt_id.values), ("try", ix.trace_id.values)):
    Xc = X - pd.DataFrame(X).groupby(key).transform("mean").values
    Vc = V - pd.Series(V).groupby(key).transform("mean").values
    k = pd.Series(key).map(pd.Series(key).value_counts()).values  # centering keeps (1 - 1/k) of each row's noise
    obs = float(np.mean(Vc ** 2))
    ceil = (obs - float(np.mean(noise * (1 - 1 / k)))) / obs
    tt = np.c_[ix.t.values, np.log1p(ix.t.values)].astype(float)
    tt = tt - pd.DataFrame(tt).groupby(key).transform("mean").values
    out = {"obs_var": obs, "noise_ceiling_r2": ceil}
    for name, Z in (("t", tt), ("h_v", Xc), ("h_v+t", np.c_[Xc, tt])):
        r2, lams = cv_r2(Z, Vc, ix.prompt_id.values)
        out[name] = {"r2": float(r2), "lams": lams, "lam_at_edge": bool(min(lams) == LAMS[0] or max(lams) == LAMS[-1])}
        print(f"[mc] linear read, {level}-centered, {name}: R2 {r2:.3f} (noise ceiling {ceil:.3f}); ridge strengths {lams}", flush=True)
    res["linear_read"][level] = out
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "mc_oracle.json").write_text(json.dumps(res, indent=1))
