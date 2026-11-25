"""Can any layer's state read the within-problem Monte Carlo value, and how small a signal would this pipeline find?
(branch ssl-diag, exploratory; the saved cf-data branch data, no new sampling.)

Data: as mc_oracle.py (272 mixed problems, 925 tries, 16 states per try; V_hat from 8 continuations, truncated ones
unknown; outcomes at the 16,384-token rollout cap).
States: one unpadded forward pass per try; h(s_t) = the state at pos - 1 after layers 8, 16, 24, and the post-norm
last-layer state (hidden_states[32]), which is checked against the stored h_v.
Reads (closed-form ridge on the GPU, 5 folds grouped by problem, the ridge strength chosen on an inner grouped split),
with features and target centered per problem, and per try:
  value     target V_hat
  position  target log(1 + t): the positive control through the same pipeline (position is known to be encoded)
  planted_r target V_hat plus a signal along one random direction of the standardized features, sized to a share r of
            the target variance (post-norm state): the smallest share this pipeline recovers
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

from shape_rl.hidden import load_model

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LAYERS = [8, 16, 24, 32]
LAMS = np.logspace(-4, 2, 13)  # in units of the mean squared standardized feature

ix = pd.read_parquet(D / "index.parquet")
v = ix.v_out.map(np.asarray)
ix["n"] = v.map(lambda x: int((x >= 0).sum()))
ix["V"] = v.map(lambda x: float(x[x >= 0].mean()) if (x >= 0).any() else np.nan)
ix = ix[ix.n >= 2].reset_index(drop=True)

model = load_model("Qwen/Qwen3.5-4B").cuda()
H = {l: np.empty((len(ix), 2560), np.float32) for l in LAYERS}
stored = np.empty((len(ix), 2560), np.float32)
for k, f in enumerate(ix.states.unique()):
    sel = np.where(ix.states.values == f)[0]
    stored[sel] = load_file(str(D / f))["h_v"][torch.as_tensor(ix.row.values[sel])].float().numpy()
    traces = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seq = dict(zip(traces.trace_id, traces.token_ids))
    for tid in pd.unique(ix.trace_id.values[sel]):
        rows = sel[ix.trace_id.values[sel] == tid]
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([list(seq[tid])], device="cuda"), use_cache=False, output_hidden_states=True,
                       logits_to_keep=1).hidden_states
        pos = torch.as_tensor(ix.pos.values[rows] - 1, device="cuda")
        for l in LAYERS:
            H[l][rows] = hs[l][0, pos].float().cpu().numpy()
    print(f"[read] states {k + 1}/{ix.states.nunique()} files", flush=True)
cos = (H[32] * stored).sum(1) / (np.linalg.norm(H[32], axis=1) * np.linalg.norm(stored, axis=1))
res = {"rows": len(ix), "alignment_cos": {"mean": float(cos.mean()), "min": float(cos.min())}, "reads": {}}
print(f"[read] recomputed post-norm vs stored h_v: cosine mean {cos.mean():.5f} min {cos.min():.5f}", flush=True)


def cv_r2(Z, target, groups):
    pred, lams = np.zeros(len(target)), []
    I = torch.eye(Z.shape[1], device="cuda", dtype=torch.float64)
    for tr, te in GroupKFold(5).split(Z, target, groups):
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        Ztr = torch.as_tensor((Z[tr] - mu) / sd, device="cuda", dtype=torch.float64)
        Zte = torch.as_tensor((Z[te] - mu) / sd, device="cuda", dtype=torch.float64)
        ytr = torch.as_tensor(target[tr], device="cuda", dtype=torch.float64)
        a, b = (torch.as_tensor(x, device="cuda") for x in next(GroupKFold(5).split(tr, tr, groups[tr])))
        Ga, ca = Ztr[a].T @ Ztr[a], Ztr[a].T @ ytr[a]
        errs = [float(((Ztr[b] @ torch.linalg.solve(Ga + l * len(a) * I, ca) - ytr[b]) ** 2).mean()) for l in LAMS]
        lam = float(LAMS[int(np.argmin(errs))])
        lams.append(lam)
        pred[te] = (Zte @ torch.linalg.solve(Ztr.T @ Ztr + lam * len(tr) * I, Ztr.T @ ytr)).cpu().numpy()
    return float(1 - np.mean((target - pred) ** 2) / np.mean(target ** 2)), lams


g = ix.prompt_id.values
logt = np.log1p(ix.t.values.astype(float))
rng = np.random.default_rng(0)
for level, key in (("problem", ix.prompt_id.values), ("try", ix.trace_id.values)):
    center = lambda A: A - pd.DataFrame(A).groupby(key).transform("mean").values
    Vc, Tc = center(ix.V.values[:, None])[:, 0], center(logt[:, None])[:, 0]
    for l in LAYERS:
        Xc = center(H[l])
        out = {}
        for name, target in (("value", Vc), ("position", Tc)):
            r2, lams = cv_r2(Xc, target, g)
            out[name] = {"r2": r2, "lams": lams}
        if l == 32:
            u = rng.standard_normal(Xc.shape[1])
            s = ((Xc - Xc.mean(0)) / (Xc.std(0) + 1e-6)) @ (u / np.linalg.norm(u))
            s = (s - s.mean()) / s.std()
            for r in (0.01, 0.02, 0.05, 0.1, 0.2):
                r2, lams = cv_r2(Xc, Vc + np.sqrt(r / (1 - r)) * Vc.std() * s, g)
                out[f"planted_{r}"] = {"r2": r2, "lams": lams}
        res["reads"][f"{level}/layer{l}"] = out
        print(f"[read] {level}-centered layer {l}: " + " ".join(f"{k} R2 {x['r2']:.3f} (lam {min(x['lams']):.0e}-{max(x['lams']):.0e})"
                                                          for k, x in out.items()), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "branch_read.json").write_text(json.dumps(res, indent=1))
