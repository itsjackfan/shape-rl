"""Do the frozen prefix states show which final answer a try will reach? (branch ssl-diag, exploratory; registered in
STATE.md 2026-11-10 before it ran; cached 16,384-token states of ssl-diag/future_contrast/; training and validation
problems only, no test problems, no RL.)

Why: the reward sees a try only through its final answer (same normalized answer -> same reward in 99.9-100% of
pairs), so the part of the future a value needs is the answer; the own-ending objective counted same-answer tries as
negatives (false negatives).
Pairs: anchor try i (its state at anchor index k) and peer j != i of the same problem, both finished with a boxed answer
within 8,192 tokens (the same tries under both caps); label S_ij = same normalized final answer (the try's own output;
no reward, no reference answer).
Scores of a pair:
  c2        untrained cosine of the C2-centered states (fc_cos.py loo_all: anchors minus the peers' anchors at all
            indices, endings minus the peers' endings), the anchor's prefix state against peer j's ending
  raw       cosine of the standardized states
  learned   alpha * cos(W a, W e) + b on the C2-centered inputs, W = I + U V^T (rank R, U = 0 at the start, so it starts
            at c2), trained by binary cross-entropy on S over training pairs (b at the base rate, alpha from the
            two-number fit); validation every 25 steps, early stopping on the validation loss
  run, gap  untrained length scores: peer j still running at t_i; -|log L_j - log t_i|
Positive control: the anchor try's own ending (C2-centered) in place of its prefix state; must reach AUROC >= 0.90.
Primary: held-out AUROC of S per anchor (over its scorable peers; anchors with a same- and a different-answer peer),
mean per anchor index with a bootstrap over problems. Reading at anchor indices 2-5: >= 0.65 with the interval above
0.60 -> the states carry the eventual answer mid-response; <= 0.58 -> no more than before; the hidden-state AUROC must
exceed the best length score by >= 0.05.
Secondary: finished-tries readout V_i = clip(sum_j c_ij y_j / m_j), c_ij = sigmoid(score) from a fitted scale and bias,
m_j = peers (finished) sharing peer j's answer; class-weighted ladder against loo over the same peers, on held-out
problems.
Usage: python fc_answer.py D OUT  (writes OUT/fc_answer.json)
Shapes: P = problems, K = anchor indices, G = tries (8), D = hidden size, R = map rank.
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
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
rng = np.random.default_rng(0)
torch.manual_seed(0)
pick = json.loads((OUT / "problems.json").read_text())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def norm_answer(text):
    a = last_boxed(text)
    return "<none>" if a is None else a.replace(" ", "").replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", "")


df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                for f in sorted(glob.glob(f"{DD}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
meta = {}
for s in ("train", "val"):
    Rw = np.stack([np.asarray(df.loc[p].sample_rewards) for p in pick[s]])
    L = np.stack([[len(x) for x in df.loc[p].sample_ids] for p in pick[s]])
    ans = np.array([[norm_answer(tok.decode(x)) for x in df.loc[p].sample_ids] for p in pick[s]], dtype=object)
    fin = (Rw != -1) & (L <= CAP) & (ans != "<none>")  # [P, G]: finished with a boxed answer within the cap
    S = torch.tensor(ans[:, :, None] == ans[:, None, :])  # [P, G, G]
    Q = torch.tensor(fin[:, :, None] & fin[:, None, :]) & ~torch.eye(G, dtype=torch.bool)  # scorable pairs
    meta[s] = {"S": S, "Q": Q, "y": torch.tensor((Rw == 1) & (L <= CAP), dtype=torch.float32), "L": torch.tensor(np.minimum(L, CAP), dtype=torch.float32),
               "fin": torch.tensor(fin)}
del df
sh = {s: [torch.load(p) for p in sorted(OUT.glob(f"states_{s}_*.pt"))] for s in ("train", "val")}
A = {s: torch.cat([x["A"] for x in v]) for s, v in sh.items()}  # [P, G, K, L, D] float16
T = {s: torch.cat([x["T"] for x in v]) for s, v in sh.items()}  # [P, G, L, D]
t = {s: torch.cat([x["t"] for x in v]).permute(0, 2, 1).float() for s, v in sh.items()}  # [P, K, G]
del sh


def loo_cos(a, e):
    """[P, K, G(i), G(j)] cosine of a_i with e_j - mean_{h != i} e_h (fc_cos.loo_cos)."""
    M = torch.einsum("pkgd,phd->pkgh", a, e)
    Gz = torch.einsum("pgd,phd->pgh", e, e)
    rM, rG, sG = M.sum(-1), Gz.sum(-1), Gz.sum((-2, -1))
    num = M - ((rM - torch.diagonal(M, dim1=-2, dim2=-1)) / (G - 1))[..., None]
    zz = Gz.diagonal(dim1=-2, dim2=-1)
    den2 = zz[:, None, :] - 2 * (rG[:, None, :] - Gz.transpose(-2, -1)) / (G - 1) + ((sG[:, None] - 2 * rG + zz) / (G - 1) ** 2)[:, :, None]
    return num / (a.norm(dim=-1)[..., None] * den2.clamp_min(1e-12).sqrt()[:, None])


def center_anchors(a):  # a [P, K, G, D]: minus the mean of the peers' anchors at all indices (C2)
    return a - (a.sum((1, 2), keepdim=True) - a.sum(1, keepdim=True)) / ((G - 1) * K)


def auroc(score, s):
    """per anchor (p, k, i): AUROC of score over scorable peers, same vs different answer -> [P, K, G] (nan if undefined)."""
    Q = meta[s]["Q"][:, None].expand(-1, K, -1, -1)
    Sm = meta[s]["S"][:, None].expand(-1, K, -1, -1)
    pos, neg = Q & Sm, Q & ~Sm
    gt = (score[..., :, None] > score[..., None, :]).float() + 0.5 * (score[..., :, None] == score[..., None, :]).float()  # [P,K,G,j,j']
    num = (gt * (pos[..., :, None] & neg[..., None, :])).sum((-2, -1))
    den = pos.sum(-1) * neg.sum(-1)
    return torch.where(den > 0, num / den.clamp_min(1), torch.tensor(float("nan")))


def summarize(au):
    """mean AUROC per anchor index, bootstrap over problems; and over indices 2-5."""
    x = au.numpy()  # [P, K, G]
    out = {}
    for name, ks in [(f"k{k}", [k]) for k in range(K)] + [("k2-5", [2, 3, 4, 5])]:
        per_p = np.array([np.nanmean(x[p][ks]) if np.isfinite(x[p][ks]).any() else np.nan for p in range(len(x))])
        per_p = per_p[np.isfinite(per_p)]
        boot = [per_p[rng.integers(len(per_p), size=len(per_p))].mean() for _ in range(1000)]
        out[name] = {"mean": float(per_p.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n_problems": len(per_p)}
    return out


res = {"pairs": {s: int(meta[s]["Q"].sum()) for s in meta}, "same_share": {s: float(meta[s]["S"][meta[s]["Q"]].float().mean()) for s in meta}}
print(f"[answer] scorable pairs {res['pairs']}, same-answer share {res['same_share']}", flush=True)
for s in ("val", "train"):  # untrained length scores
    run = (meta[s]["L"][:, None, None, :] > t[s][..., None]).float()  # [P, K, G, G]
    gap = -(meta[s]["L"][:, None, None, :].log() - t[s][..., None].clamp_min(1).log()).abs()
    res[f"{s}/len_run"], res[f"{s}/len_gap"] = summarize(auroc(run, s)), summarize(auroc(gap, s))
for li, l in enumerate(LAYERS):
    x = torch.cat([A["train"][..., li, :].flatten(0, 2), T["train"][..., li, :].flatten(0, 1)]).float()
    mu, sd = x.mean(0), x.std(0).add(1e-3)
    del x
    st = lambda v: (v.float() - mu) / sd
    inp = {s: (center_anchors(torch.stack([st(A[s][:, :, k, li]) for k in range(K)], 1)), st(T[s][:, :, li])) for s in ("train", "val")}
    for s in ("val", "train"):
        a, e = inp[s]
        res[f"{s}/layer{l}/c2"] = summarize(auroc(loo_cos(a, e), s))
        res[f"{s}/layer{l}/raw"] = summarize(auroc(torch.einsum("pkgd,phd->pkgh", F.normalize(st(A[s][:, :, :, li].permute(0, 2, 1, 3)), dim=-1), F.normalize(e, dim=-1)), s))
        e_c = e - (e.sum(1, keepdim=True) - e) / (G - 1)  # own ending minus the peers' endings (the C2 centering of an anchor)
        ec = loo_cos(e_c[:, None], e)  # positive control: own ending (as a one-index anchor) against the peers' endings
        res[f"{s}/layer{l}/control_ending"] = summarize(auroc(ec.expand(-1, K, -1, -1).contiguous(), s))["k0"]
    # learned same-answer critic on the C2-centered inputs
    U = torch.zeros(H, R, requires_grad=True)
    Vm = (torch.randn(H, R) / H ** 0.5).requires_grad_()
    c0 = loo_cos(*inp["train"])
    Qt, St = meta["train"]["Q"][:, None].expand(-1, K, -1, -1), meta["train"]["S"][:, None].expand(-1, K, -1, -1).float()
    ab = torch.tensor([1.0, float(np.log(res["same_share"]["train"] / (1 - res["same_share"]["train"])))], requires_grad=True)
    opt = torch.optim.LBFGS([ab], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits((ab[0] * c0 + ab[1])[Qt], St[Qt])
        loss.backward()
        return loss

    opt.step(closure)
    alpha, b = (torch.tensor(float(ab[0]), requires_grad=True), torch.tensor(float(ab[1]), requires_grad=True))
    res[f"layer{l}/two_number_fit"] = {"alpha": float(alpha), "b": float(b)}
    W = lambda v: v + (v @ Vm) @ U.T
    score = lambda s: alpha * loo_cos(W(inp[s][0]), W(inp[s][1])) + b
    Qv, Sv = meta["val"]["Q"][:, None].expand(-1, K, -1, -1), meta["val"]["S"][:, None].expand(-1, K, -1, -1).float()
    vloss = lambda: float(F.binary_cross_entropy_with_logits(score("val")[Qv], Sv[Qv]))
    opt = torch.optim.Adam([U, Vm, alpha, b], lr=1e-3)
    with torch.no_grad():
        v0 = vloss()
        best = (v0, 0, U.detach().clone(), Vm.detach().clone(), float(alpha), float(b))
    Pt = len(pick["train"])
    for step in range(1, 1501):
        sel = torch.as_tensor(rng.choice(Pt, min(32, Pt), replace=False))
        a, e = inp["train"][0][sel], inp["train"][1][sel]
        f = alpha * loo_cos(W(a), W(e)) + b
        q, y_ = Qt[sel], St[sel]
        loss = F.binary_cross_entropy_with_logits(f[q], y_[q])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            with torch.no_grad():
                v = vloss()
            if v < best[0]:
                best = (v, step, U.detach().clone(), Vm.detach().clone(), float(alpha), float(b))
    with torch.no_grad():
        U.copy_(best[2]), Vm.copy_(best[3]), alpha.fill_(best[4]), b.fill_(best[5])
        res[f"layer{l}/learned_fit"] = {"val_loss_start": v0, "val_loss_best": best[0], "best_step": best[1]}
        for s in ("val", "train"):
            res[f"{s}/layer{l}/learned"] = summarize(auroc(score(s), s))
        # secondary: finished-tries readout on held-out problems, c = sigmoid(score)
        fin, y, S = meta["val"]["fin"], meta["val"]["y"], meta["val"]["S"]
        peer = fin[:, None, :] & ~torch.eye(G, dtype=torch.bool)  # [P, G(i), G(j)] finished peers
        c2s = torch.sigmoid(alpha.new_tensor(res[f"layer{l}/two_number_fit"]["alpha"]) * loo_cos(*inp["val"]) + res[f"layer{l}/two_number_fit"]["b"])
        flat = lambda c: ((c * peer[:, None]).sum(-1, keepdim=True) / peer[:, None].sum(-1, keepdim=True).clamp_min(1)).expand_as(c)  # null: the anchor's mean c
        for name, c in (("c2", c2s), ("learned", torch.sigmoid(score("val"))), ("null_c2", flat(c2s))):
            mj = torch.einsum("pij,pjh->pih", peer.float(), S.float())  # [P, i, j]: finished peers of i that share peer j's answer
            Vr = ((c * peer[:, None] * y[:, None, None, :]) / mj[:, None].clamp_min(1)).sum(-1).clamp(0, 1)  # [P, K, G]
            loo = (y[:, None, :] * peer).sum(-1) / peer.sum(-1).clamp_min(1)  # [P, G]
            rows = []
            for p in range(len(y)):
                for k in range(K):
                    for i in range(G):
                        if fin[p, i] and peer[p, i].any():
                            rows.append((p, i, k, float(y[p, i]), float(t["val"][p, k, i] / meta["val"]["L"][p, i]), float(Vr[p, k, i]), float(loo[p, i]),
                                         float(y[p][fin[p]].mean())))
            d = pd.DataFrame(rows, columns=["p", "i", "k", "y", "rel", "V", "loo", "q"])
            out = {}
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                bb = d[(d.rel >= lo) & (d.rel < hi)].assign(e=lambda z: (z.y - z.V) ** 2, e0=lambda z: (z.y - z.loo) ** 2)
                tr = bb.groupby(["p", "i"]).agg(y=("y", "first"), q=("q", "first"), e=("e", "mean"), e0=("e0", "mean")).reset_index()
                E, E0 = [], []
                for p, g in tr.groupby("p"):
                    s_, f_ = g[g.y == 1], g[g.y == 0]
                    if len(s_) and len(f_):
                        qq = g.q.iloc[0]
                        E.append(qq * s_.e.mean() + (1 - qq) * f_.e.mean())
                        E0.append(qq * s_.e0.mean() + (1 - qq) * f_.e0.mean())
                E, E0 = np.array(E), np.array(E0)
                boot = [E[i].sum() / E0[i].sum() for i in (rng.integers(len(E), size=len(E)) for _ in range(1000))]
                out[f"{lo:.2f}-{hi:.2f}"] = {"ratio": float(E.sum() / E0.sum()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n": len(E)}
            res[f"val/layer{l}/readout_{name}"] = out
    show = lambda key: " ".join(f"{k}:{v['mean']:.3f}" for k, v in res[key].items() if k != "k2-5") + f" | 2-5 {res[key]['k2-5']['mean']:.3f} [{res[key]['k2-5']['ci95'][0]:.3f},{res[key]['k2-5']['ci95'][1]:.3f}]"
    for name in ("c2", "raw", "learned"):
        print(f"[answer] val layer {l} {name}: {show(f'val/layer{l}/{name}')}", flush=True)
    print(f"[answer] layer {l}: positive control (own ending) val {res[f'val/layer{l}/control_ending']['mean']:.3f}; learned best step {best[1]} val loss {best[0]:.4f}; "
          + " ".join(f"readout {n} " + " ".join(f"{bk} {bv['ratio']:.3f}" for bk, bv in res[f'val/layer{l}/readout_{n}'].items() if bk in ('0.25-0.50', '0.50-0.75'))
                     for n in ("c2", "learned", "null_c2")), flush=True)
for name in ("len_run", "len_gap"):
    print(f"[answer] val {name}: {show(f'val/{name}')}", flush=True)
(OUT / "fc_answer.json").write_text(json.dumps(res, indent=1))
