"""Same-answer AUROC with a learned map, with the shared wrong-answer split and the anchor-swap null (branch ssl-diag,
exploratory; registered in STATE.md 2026-11-10 before it ran; cached 16,384-token states; training and validation only).
Views (anchor state of try i against the same kind of state of peer j; finished pairs within 8,192 tokens; label = same
normalized final answer): late = the last-eighth prefix states (mostly before the answer is written: it sits a median of
7 tokens before the end); ending = the 32-token mean ending states (the control). Score = alpha * cos(W x_i, W x_j) + b,
W = I + U V^T (rank 64, U = 0 at the start), C2-centered inputs (each minus the mean of its peers), the two-number fit
first, then Adam with validation every 25 steps and early stopping.
Held-out AUROC: all anchors; anchors in a shared wrong-answer cluster (wrong answer shared with a finished peer: a score
that only rates peers as majority-like cannot pass there); anchor-swap null (the anchor's state replaced by a
different-answer peer's state, that peer dropped from the comparison; a score that uses the anchor falls below 0.5).
Usage: python fc_answer_late.py D OUT  (writes OUT/fc_answer_late.json)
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
    S = torch.tensor(ans[:, :, None] == ans[:, None, :])
    Q = torch.tensor(fin[:, :, None] & fin[:, None, :]) & ~torch.eye(G, dtype=torch.bool)
    wrong_shared = torch.tensor((Rw != 1) & fin) & (S & Q).any(-1)  # [P, G]: a wrong answer shared with a finished peer
    meta[s] = {"S": S, "Q": Q, "ws": wrong_shared}
del df
sh = {s: [torch.load(p) for p in sorted(OUT.glob(f"states_{s}_*.pt"))] for s in ("train", "val")}
A = {s: torch.cat([x["A"][:, :, K - 1] for x in v]) for s, v in sh.items()}  # [P, G, L, D] last-eighth states
T = {s: torch.cat([x["T"] for x in v]) for s, v in sh.items()}  # [P, G, L, D]
del sh


def auroc(score, s, anchors=None):
    """score [P, G, G] -> per anchor AUROC over scorable peers -> [P, G] (nan if undefined); anchors [P, G] bool mask."""
    Q, Sm = meta[s]["Q"], meta[s]["S"]
    pos, neg = Q & Sm, Q & ~Sm
    gt = (score[..., :, None] > score[..., None, :]).float() + 0.5 * (score[..., :, None] == score[..., None, :]).float()
    num = (gt * (pos[..., :, None] & neg[..., None, :])).sum((-2, -1))
    den = pos.sum(-1) * neg.sum(-1)
    au = torch.where(den > 0, num / den.clamp_min(1), torch.tensor(float("nan")))
    return au if anchors is None else torch.where(anchors, au, torch.tensor(float("nan")))


def summ(au):
    x = au.numpy()
    per_p = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in x])
    per_p = per_p[np.isfinite(per_p)]
    boot = [per_p[rng.integers(len(per_p), size=len(per_p))].mean() for _ in range(1000)]
    return {"mean": float(per_p.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n_problems": len(per_p)}


cen = lambda e: e - (e.sum(1, keepdim=True) - e) / (G - 1)
cosg = lambda a, b: torch.einsum("pgd,phd->pgh", F.normalize(a, dim=-1), F.normalize(b, dim=-1))
res = {}
for li, l in enumerate(LAYERS):
    x = torch.cat([torch.cat([A["train"][..., li, :].flatten(0, 1), T["train"][..., li, :].flatten(0, 1)])]).float()
    mu, sd = x.mean(0), x.std(0).add(1e-3)
    del x
    for view, src in (("late", A), ("ending", T)):
        X = {s: cen((src[s][:, :, li].float() - mu) / sd) for s in ("train", "val")}
        U = torch.zeros(H, R, requires_grad=True)
        Vm = (torch.randn(H, R) / H ** 0.5).requires_grad_()
        Qt, St = meta["train"]["Q"], meta["train"]["S"].float()
        Qv, Sv = meta["val"]["Q"], meta["val"]["S"].float()
        ab = torch.tensor([5.0, 0.5], requires_grad=True)
        c0 = cosg(X["train"], X["train"])
        lb = torch.optim.LBFGS([ab], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            loss = F.binary_cross_entropy_with_logits((ab[0] * c0 + ab[1])[Qt], St[Qt])
            loss.backward()
            return loss

        lb.step(closure)
        alpha, b = torch.tensor(float(ab[0]), requires_grad=True), torch.tensor(float(ab[1]), requires_grad=True)
        W = lambda v: v + (v @ Vm) @ U.T
        score = lambda Xa, Xb: alpha * cosg(W(Xa), W(Xb)) + b
        vl = lambda: float(F.binary_cross_entropy_with_logits(score(X["val"], X["val"])[Qv], Sv[Qv]))
        opt = torch.optim.Adam([U, Vm, alpha, b], lr=1e-3)
        with torch.no_grad():
            best = (vl(), 0, U.clone(), Vm.clone(), float(alpha), float(b))
        Pt = len(pick["train"])
        for step in range(1, 3001):
            sel = torch.as_tensor(rng.choice(Pt, min(64, Pt), replace=False))
            f = score(X["train"][sel], X["train"][sel])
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
            sc = score(X["val"], X["val"])  # [P, G(i), G(j)]
            # anchor-swap null: row i scored with the state of a random different-answer finished peer m, m dropped
            P = sc.shape[0]
            Qv_, Sv_ = meta["val"]["Q"], meta["val"]["S"]
            swap = torch.full((P, G), -1, dtype=torch.long)
            for p in range(P):
                for i in range(G):
                    cand = [m for m in range(G) if Qv_[p, i, m] and not Sv_[p, i, m]]
                    if cand:
                        swap[p, i] = int(rng.choice(cand))
            Wx = W(X["val"])
            sw = torch.where(swap[..., None] >= 0, torch.gather(Wx, 1, swap.clamp_min(0)[..., None].expand(-1, -1, H)), Wx)
            nul = alpha * cosg(sw, Wx) + b
            drop = F.one_hot(swap.clamp_min(0), G).bool() & (swap >= 0)[..., None]
            saveQ = meta["val"]["Q"]
            meta["val"]["Q"] = saveQ & ~drop & (swap >= 0)[..., None]
            null_au = summ(auroc(nul, "val"))
            meta["val"]["Q"] = saveQ
            res[f"layer{l}/{view}"] = {"all": summ(auroc(sc, "val")), "wrong_shared": summ(auroc(sc, "val", meta["val"]["ws"])),
                                       "swap_null": null_au, "untrained": summ(auroc(c0[:0].new_tensor(cosg(X['val'], X['val'])), "val")),
                                       "best_step": best[1], "val_loss": best[0]}
        r = res[f"layer{l}/{view}"]
        print(f"[late] layer {l} {view}: learned all {r['all']['mean']:.3f} [{r['all']['ci95'][0]:.3f},{r['all']['ci95'][1]:.3f}] | "
              f"wrong-shared {r['wrong_shared']['mean']:.3f} [{r['wrong_shared']['ci95'][0]:.3f},{r['wrong_shared']['ci95'][1]:.3f}] n{r['wrong_shared']['n_problems']} | "
              f"swap null {r['swap_null']['mean']:.3f} | untrained {r['untrained']['mean']:.3f} | best step {best[1]}", flush=True)
(OUT / "fc_answer_late.json").write_text(json.dumps(res, indent=1))
