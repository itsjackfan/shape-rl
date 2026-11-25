"""Untrained-cosine critic on cached future-contrast states (branch ssl-diag, exploratory; registered in STATE.md
2026-11-10 15:43 EST before it ran; train and validation problems only, the 272 test problems stay out).

f(a, z) = alpha * cos(std a, std z) + b, with only alpha and b fitted by the binary NCE of future_contrast.fit_nce on all
anchors of the training problems (std: the training mean and standard deviation, as in future_contrast.standardize).
Held-out loss per anchor index for
  self  the anchor is the try's own terminal summary (its cosine with itself is 1): are the endings separable?
  task  the anchor is the prefix state, the real objective: what two fitted numbers reach against the trained critic.
Also the within-problem cosines of the terminal summaries (mean over peers, nearest peer). Variant centered (registered
2026-11-10 15:45 EST): the same after subtracting the group mean over the G tries (anchors at the same index; endings
separately), which removes the component that the tries of a problem share.
Leak-free variants (registered 2026-11-10 15:49 EST): the plain centered variant leaks the anchor try's own future (the
ending group mean contains its own ending; the anchor index is a relative position, so it uses the own final length).
loo_idx (C1): endings centered by the mean of the peers' endings only (per anchor try), anchors by the 8 anchors at the
same index. loo_all (C2, the valid baseline): endings as C1, anchors centered by the peers' anchors at all indices.
Readout (with D, the cf-data dir; validation only): the readout ratio to loo of sn (softmax over the peers of
alpha * cos) and is (clip of sum exp f y) per anchor index, over the anchors of mixed validation problems (all G tries,
as future_contrast.val_ratio), with each row's logits permuted among its peer slots as the null.
Usage: python fc_cos.py OUT [D]  (writes OUT/fc_cos.json)
Shapes: P = problems, G = tries per problem (8), K = anchors per try, D = hidden size.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(sys.argv[1])
Y = None
if len(sys.argv) > 2:  # validation outcomes (graded as stored; capped at 8,192 tokens for an 8k run)
    import glob
    import pandas as pd
    pv = json.loads((OUT / "problems.json").read_text())["val"]
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{sys.argv[2]}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
    cap = 8192 if "8k" in OUT.name else 10 ** 9
    Y = torch.tensor(np.stack([(np.asarray(df.loc[p].sample_rewards) == 1) & (np.array([len(x) for x in df.loc[p].sample_ids]) <= cap)
                               for p in pv]), dtype=torch.float32)  # [Pv, G]
    del df
LAYERS, K, G = [16, 24, 32], 8, 8
sh = {s: [torch.load(p) for p in sorted(OUT.glob(f"states_{s}_*.pt"))] for s in ("train", "val")}
A = {s: torch.cat([x["A"] for x in v]) for s, v in sh.items()}  # [P, G, K, L, D] float16
T = {s: torch.cat([x["T"] for x in v]) for s, v in sh.items()}  # [P, G, L, D] float16
del sh
eye = torch.eye(G)
nce = lambda f: F.binary_cross_entropy_with_logits(f, eye.expand_as(f), reduction="none").sum((-2, -1)) / G
res = {"no_information": float(np.log(G) - (G - 1) * np.log((G - 1) / G)), "train_problems": len(A["train"]),
       "val_problems": len(A["val"])}
def loo_cos(a, e):
    """a [P, K, G, D] centered anchors, e [P, G, D] standardized endings -> [P, K, G(anchor i), G(ending j)]: cosine of
    a_i with e_j - mean of e over h != i (the peers of anchor try i; for j = i it is the own ending's deviation)."""
    M = torch.einsum("pkgd,phd->pkgh", a, e)  # a_i . e_j
    Gz = torch.einsum("pgd,phd->pgh", e, e)
    rM, rG, sG = M.sum(-1), Gz.sum(-1), Gz.sum((-2, -1))  # a_i . S, e_j . S, S . S (S = sum_h e_h)
    Mii = torch.diagonal(M, dim1=-2, dim2=-1)
    num = M - ((rM - Mii) / (G - 1))[..., None]  # a_i . (e_j - mean_{h != i} e_h)
    zz = Gz.diagonal(dim1=-2, dim2=-1)  # |e_j|^2
    ej_m = (rG[:, None, :] - Gz.transpose(-2, -1)) / (G - 1)  # [P, i, j]: e_j . mean_{h != i} e_h
    mm = (sG[:, None] - 2 * rG + zz) / (G - 1) ** 2  # [P, i]: |mean_{h != i} e_h|^2
    den2 = zz[:, None, :] - 2 * ej_m + mm[:, :, None]  # [P, i, j]
    return num / (a.norm(dim=-1)[..., None] * den2.clamp_min(1e-12).sqrt()[:, None])


for (li, l), centered in [(x, c) for c in (False, True, "loo_idx", "loo_all") for x in enumerate(LAYERS)]:
    x = torch.cat([A["train"][..., li, :].flatten(0, 2), T["train"][..., li, :].flatten(0, 1)]).float()
    mu, sd = x.mean(0), x.std(0).add(1e-3)
    del x
    cen = (lambda v: v - v.mean(1, keepdim=True)) if centered is True else (lambda v: v)  # v [P, G, D]: group mean over tries
    nz = lambda v: F.normalize(cen((v.float() - mu) / sd), dim=-1)
    cos = {}
    for s in ("train", "val"):
        if centered in ("loo_idx", "loo_all"):
            e = (T[s][:, :, li].float() - mu) / sd
            a = torch.stack([(A[s][:, :, k, li].float() - mu) / sd for k in range(K)], 1)  # [P, K, G, D]
            if centered == "loo_idx":
                a = a - a.mean(2, keepdim=True)  # the 8 anchors at the same index
            else:
                tot, own = a.sum((1, 2), keepdim=True), a.sum(1, keepdim=True)  # peers' anchors at all indices
                a = a - (tot - own) / ((G - 1) * K)
            cos[s, "self"] = torch.ones(len(e), 1, G, G)  # not used for these variants
            cos[s, "task"] = loo_cos(a, e)
            del a, e
            continue
        e = nz(T[s][:, :, li])  # [P, G, D]
        cos[s, "self"] = torch.einsum("pgd,phd->pgh", e, e)[:, None]  # [P, 1, G, G]
        cos[s, "task"] = torch.stack([torch.einsum("pgd,phd->pgh", nz(A[s][:, :, k, li]), e) for k in range(K)], 1)  # [P, K, G, G]
    r = {}
    for kind in (("task",) if centered in ("loo_idx", "loo_all") else ("self", "task")):
        ab = torch.tensor([1.0, -float(np.log(G - 1))], requires_grad=True)
        opt = torch.optim.LBFGS([ab], max_iter=500, line_search_fn="strong_wolfe")
        c = cos["train", kind]

        def closure():
            opt.zero_grad()
            loss = nce(ab[0] * c + ab[1]).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            lv = nce(ab[0] * cos["val", kind] + ab[1])  # [P, K]
        r[kind] = {"alpha": float(ab[0]), "b": float(ab[1]), "val_loss": float(lv.mean()), "per_anchor": lv.mean(0).tolist()}
    if Y is not None:
        al, b = r["task"]["alpha"], r["task"]["b"]
        f = al * cos["val", "task"] + b  # [Pv, K, G(anchor), G(peer)]
        peer = ~torch.eye(G, dtype=torch.bool)
        mixed = (Y.mean(1) > 0) & (Y.mean(1) < 1)
        gen = torch.Generator().manual_seed(0)

        def ratio(fm):  # fm [Pv, K, G, G]: logits of each anchor try (row) against every try's ending (column)
            out = {}
            loo = (Y[:, None, None, :] * peer).sum(-1) / (G - 1)  # [Pv, 1, G]
            for kind in ("sn", "is"):
                w = torch.softmax(fm.masked_fill(~peer, float("-inf")), -1) if kind == "sn" else fm.exp() * peer
                V = (w * Y[:, None, None, :]).sum(-1).clamp(0, 1)  # [Pv, K, G]
                e, e0 = ((Y[:, None] - V) ** 2)[mixed], ((Y[:, None] - loo) ** 2)[mixed].expand(-1, K, -1)
                out[kind] = {"all": float(e.sum() / e0.sum()), "per_anchor": (e.sum((0, 2)) / e0.sum((0, 2))).tolist()}
            return out

        idx = torch.arange(G).expand(*f.shape).clone()  # null: each row's logits permuted among its peer slots
        for g_ in range(G):
            pe = torch.tensor([h for h in range(G) if h != g_])
            idx[:, :, g_, pe] = pe[torch.argsort(torch.rand(f.shape[0], K, G - 1, generator=gen), -1)]
        r["readout"], r["readout_null"] = ratio(f), ratio(f.gather(-1, idx))
    if centered in ("loo_idx", "loo_all"):
        r["self"], r["ending_cos"] = {"val_loss": float("nan"), "alpha": float("nan")}, {"mean_peer": float("nan"), "nearest_peer": float("nan"), "share_nearest_above_0.99": float("nan")}
    cv = cos["val", "self"][:, 0]
    peer = cv.masked_fill(torch.eye(G, dtype=torch.bool), -2.0)
    r["ending_cos"] = r.get("ending_cos") or {"mean_peer": float(cv[:, ~torch.eye(G, dtype=torch.bool)].mean()), "nearest_peer": float(peer.amax(-1).mean()),
                       "share_nearest_above_0.99": float((peer.amax(-1) > 0.99).float().mean())}
    tag = {False: "", True: "/centered", "loo_idx": "/loo_idx", "loo_all": "/loo_all"}[centered]
    res[f"layer{l}" + tag] = r
    print(f"[cos] layer {l}{tag}: self val {r['self']['val_loss']:.3f} (alpha {r['self']['alpha']:.1f}); task val {r['task']['val_loss']:.3f} "
          f"(alpha {r['task']['alpha']:.2f} b {r['task']['b']:.2f}) by anchor " + " ".join(f"{v:.3f}" for v in r["task"]["per_anchor"])
          + f"; ending cosine to peers mean {r['ending_cos']['mean_peer']:.3f} nearest {r['ending_cos']['nearest_peer']:.3f} "
          f"(share > 0.99: {r['ending_cos']['share_nearest_above_0.99']:.3f})", flush=True)
    if Y is not None:
        for kind in ("sn", "is"):
            x, n = r["readout"][kind], r["readout_null"][kind]
            print(f"[cos]   readout {kind}: ratio to loo {x['all']:.3f} (null {n['all']:.3f}) by anchor "
                  + " ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(x["per_anchor"], n["per_anchor"])), flush=True)
(OUT / "fc_cos.json").write_text(json.dumps(res, indent=1))
