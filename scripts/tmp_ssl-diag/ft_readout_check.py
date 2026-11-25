"""Readout capacity check before step 2 of the final-state study (branch ssl-diag, exploratory; CPU; registered in
STATE.md 2026-11-11 before it ran). The parsed answers are used to build a perfect answer forecast; this is a check of
the readout, not a method.

Prediction given to the readout: p_i = the mean final state of try i's answer group among the problem's 8 tries (the
supervised ceiling's target), i.e. a perfect forecast of which answer the try reaches. Readouts of the peers' rewards
(j != i), each scored by the class-weighted variance over loo on finished tries of mixed problems:
  residual  w = softmax_j(-|p_i - z_j|^2 / tau), tau = mean |p_i - z_i|^2 (the scale ft_train.py would use)
  likelihood  the same with tau fitted by the label-free likelihood of each try's own ending among its problem's 8 endings
  oracle    the mean reward of the peers with the same parsed answer, 0 if none (the best any readout of answers can do)
plus, per readout, the effective number of peers 1 / sum w^2 and the scale-free same-answer AUROC of -|p_i - z_j|^2.
If the residual readout is far from the oracle while the AUROC is high, the scale hides the forecast and must change.
Usage: python ft_readout_check.py OUT   (OUT = the final_state folder; writes OUT/ft_readout_check.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

G = 8
OUT = Path(sys.argv[1])
res = {}
for s in ("val", "test"):
    T = torch.load(OUT / f"targets_{s}.pt")
    z, y, fin, ans = T["z"].float(), T["y"].numpy(), T["fin"].numpy(), np.array(T["ans"], dtype=object)
    mixed = np.nonzero((y.mean(1) > 0) & (y.mean(1) < 1))[0]
    p = torch.empty_like(z)
    for i in range(len(z)):
        for a in set(ans[i]):
            m = torch.as_tensor(ans[i] == a)
            p[i, m] = z[i, m].mean(0)
    d2 = ((p[:, :, None, :] - z[:, None, :, :]) ** 2).sum(-1)  # [P, G(i), G(j)]
    own = torch.diagonal(d2, dim1=1, dim2=2)
    tau_res = float(own[mixed].mean())
    taus = np.geomspace(tau_res / 1000, tau_res * 10, 61)  # the own ending's likelihood among the 8, label-free
    ll = [float(torch.log_softmax(-d2[mixed] / t, -1).diagonal(dim1=1, dim2=2).mean()) for t in taus]
    tau_ll = float(taus[int(np.argmax(ll))])
    peer = ~np.eye(G, dtype=bool)
    out = {"tau_residual": tau_res, "tau_likelihood": tau_ll}
    for name, tau in (("residual", tau_res), ("likelihood", tau_ll), ("oracle", None)):
        E = E0 = 0.0
        neff, au = [], []
        for i in mixed:
            q = y[i].mean()
            e = {1: [], 0: []}
            e0 = {1: [], 0: []}
            for g in range(G):
                if not fin[i, g]:
                    continue
                pj = peer[g]
                yj = y[i, pj]
                if tau is None:
                    same = ans[i, pj] == ans[i, g]
                    V = yj[same].mean() if same.any() else 0.0
                else:
                    w = torch.softmax(-d2[i, g, torch.as_tensor(pj)] / tau, 0).numpy()
                    V = float((w * yj).sum())
                    neff.append(1 / float((w ** 2).sum()))
                e[int(y[i, g])].append((y[i, g] - V) ** 2)
                e0[int(y[i, g])].append((y[i, g] - yj.mean()) ** 2)
                fj = fin[i, pj]
                same = (ans[i, pj] == ans[i, g]) & fj
                diff = (ans[i, pj] != ans[i, g]) & fj
                if same.any() and diff.any():
                    sc = -d2[i, g, torch.as_tensor(pj)].numpy()
                    au.append(((sc[same][:, None] > sc[diff][None]) + 0.5 * (sc[same][:, None] == sc[diff][None])).mean())
            if e[1] and e[0]:
                E += q * np.mean(e[1]) + (1 - q) * np.mean(e[0])
                E0 += q * np.mean(e0[1]) + (1 - q) * np.mean(e0[0])
        out[name] = {"ratio": E / E0, "effective_peers": float(np.mean(neff)) if neff else None, "same_answer_auroc": float(np.mean(au))}
    res[s] = out
    print(f"[readout] {s}: tau residual {tau_res:.1f}, likelihood {tau_ll:.2f}; " + " | ".join(
        f"{k} ratio {v['ratio']:.3f} peers {v['effective_peers'] if v['effective_peers'] is None else round(v['effective_peers'], 2)} AUROC {v['same_answer_auroc']:.3f}"
        for k, v in out.items() if isinstance(v, dict)), flush=True)
(OUT / "ft_readout_check.json").write_text(json.dumps(res, indent=1))
