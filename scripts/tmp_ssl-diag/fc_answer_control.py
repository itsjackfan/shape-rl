"""Positive controls for fc_answer.py (branch ssl-diag, exploratory; registered in STATE.md 2026-11-10 before it ran;
cached 16,384-token states; training and validation problems only).
(i) learned same-answer critic on ending against ending: alpha * cos(W e_i, W e_j) + b, W = I + U V^T (rank 64, U = 0
    at the start), C2-centered endings (each minus the mean of its peers' endings), binary cross-entropy on the
    same-answer label over finished training pairs, validation every 25 steps; held-out AUROC per anchor ending.
(ii) late anchors: the last-eighth prefix state of try i against the last-eighth prefix states of its peers (cosine of
    standardized states, and C2-centered), same-answer AUROC.
Usage: python fc_answer_control.py D OUT  (writes OUT/fc_answer_control.json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from shape_rl.rewards import last_boxed

DD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LAYERS, K, G, H, R, CAP = [16, 24, 32], 8, 8, 2560, 64, 8192
rng = np.random.default_rng(0)
torch.manual_seed(0)
pick = json.loads((OUT / "problems.json").read_text())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
norm = lambda text: (lambda a: "<none>" if a is None else a.replace(" ", "").replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", ""))(last_boxed(text))
df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                for f in sorted(glob.glob(f"{DD}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
meta = {}
for s in ("train", "val"):
    Rw = np.stack([np.asarray(df.loc[p].sample_rewards) for p in pick[s]])
    L = np.stack([[len(x) for x in df.loc[p].sample_ids] for p in pick[s]])
    ans = np.array([[norm(tok.decode(x)) for x in df.loc[p].sample_ids] for p in pick[s]], dtype=object)
    fin = (Rw != -1) & (L <= CAP) & (ans != "<none>")
    meta[s] = {"S": torch.tensor(ans[:, :, None] == ans[:, None, :]),
               "Q": torch.tensor(fin[:, :, None] & fin[:, None, :]) & ~torch.eye(G, dtype=torch.bool)}
del df
sh = {s: [torch.load(p) for p in sorted(OUT.glob(f"states_{s}_*.pt"))] for s in ("train", "val")}
A = {s: torch.cat([x["A"] for x in v]) for s, v in sh.items()}  # [P, G, K, L, D]
T = {s: torch.cat([x["T"] for x in v]) for s, v in sh.items()}  # [P, G, L, D]
del sh


def auroc(score, s):
    """score [P, G, G] -> per anchor try AUROC over scorable peers, same vs different answer: [P, G] (nan if undefined)."""
    Q, Sm = meta[s]["Q"], meta[s]["S"]
    pos, neg = Q & Sm, Q & ~Sm
    gt = (score[..., :, None] > score[..., None, :]).float() + 0.5 * (score[..., :, None] == score[..., None, :]).float()
    num = (gt * (pos[..., :, None] & neg[..., None, :])).sum((-2, -1))
    den = pos.sum(-1) * neg.sum(-1)
    return torch.where(den > 0, num / den.clamp_min(1), torch.tensor(float("nan")))


def summ(au):
    x = au.numpy()
    per_p = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in x])
    per_p = per_p[np.isfinite(per_p)]
    boot = [per_p[rng.integers(len(per_p), size=len(per_p))].mean() for _ in range(1000)]
    return {"mean": float(per_p.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n_problems": len(per_p)}


def cen(e):  # [P, G, D]: each minus the mean of its peers
    return e - (e.sum(1, keepdim=True) - e) / (G - 1)


res = {}
for li, l in enumerate(LAYERS):
    x = torch.cat([A["train"][..., li, :].flatten(0, 2), T["train"][..., li, :].flatten(0, 1)]).float()
    mu, sd = x.mean(0), x.std(0).add(1e-3)
    del x
    st = lambda v: (v.float() - mu) / sd
    E = {s: cen(st(T[s][:, :, li])) for s in ("train", "val")}
    cosg = lambda a, b: torch.einsum("pgd,phd->pgh", F.normalize(a, dim=-1), F.normalize(b, dim=-1))
    # (ii) late anchors
    for s in ("val",):
        late = st(A[s][:, :, K - 1, li])
        res[f"layer{l}/late_raw"] = summ(auroc(cosg(late, late), s))
        res[f"layer{l}/late_c2"] = summ(auroc(cosg(cen(late), cen(late)), s))
        res[f"layer{l}/ending_c2_untrained"] = summ(auroc(cosg(E[s], E[s]), s))
    # (i) learned ending-vs-ending critic
    U = torch.zeros(H, R, requires_grad=True)
    Vm = (torch.randn(H, R) / H ** 0.5).requires_grad_()
    alpha, b = torch.tensor(5.0, requires_grad=True), torch.tensor(0.0, requires_grad=True)
    W = lambda v: v + (v @ Vm) @ U.T
    score = lambda s, sel=slice(None): alpha * cosg(W(E[s][sel]), W(E[s][sel])) + b
    Qt, St = meta["train"]["Q"], meta["train"]["S"].float()
    Qv, Sv = meta["val"]["Q"], meta["val"]["S"].float()
    vl = lambda: float(F.binary_cross_entropy_with_logits(score("val")[Qv], Sv[Qv]))
    ab = torch.tensor([5.0, 0.5], requires_grad=True)  # the two-number fit at U = 0 first (cosine scale and bias)
    c0 = cosg(E["train"], E["train"])
    lb = torch.optim.LBFGS([ab], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        loss = F.binary_cross_entropy_with_logits((ab[0] * c0 + ab[1])[Qt], St[Qt])
        loss.backward()
        return loss

    lb.step(closure)
    with torch.no_grad():
        alpha.fill_(float(ab[0])), b.fill_(float(ab[1]))
    opt = torch.optim.Adam([U, Vm, alpha, b], lr=1e-3)
    with torch.no_grad():
        best = (vl(), 0, U.clone(), Vm.clone(), float(alpha), float(b))
    Pt = len(pick["train"])
    for step in range(1, 3001):
        sel = torch.as_tensor(rng.choice(Pt, min(64, Pt), replace=False))
        f = score("train", sel)
        loss = F.binary_cross_entropy_with_logits(f[Qt[sel]], St[sel][Qt[sel]])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            with torch.no_grad():
                v = vl()
            if v < best[0]:
                best = (v, step, U.detach().clone(), Vm.detach().clone(), float(alpha), float(b))
    with torch.no_grad():
        U.copy_(best[2]), Vm.copy_(best[3]), alpha.fill_(best[4]), b.fill_(best[5])
        res[f"layer{l}/ending_learned"] = {**summ(auroc(score("val"), "val")), "best_step": best[1], "val_loss": best[0]}
    print(f"[control] layer {l}: ending untrained {res[f'layer{l}/ending_c2_untrained']['mean']:.3f}; ending learned "
          f"{res[f'layer{l}/ending_learned']['mean']:.3f} [{res[f'layer{l}/ending_learned']['ci95'][0]:.3f},{res[f'layer{l}/ending_learned']['ci95'][1]:.3f}] "
          f"(best step {best[1]}, val loss {best[0]:.4f}); late anchors raw {res[f'layer{l}/late_raw']['mean']:.3f} c2 {res[f'layer{l}/late_c2']['mean']:.3f}", flush=True)
(OUT / "fc_answer_control.json").write_text(json.dumps(res, indent=1))
