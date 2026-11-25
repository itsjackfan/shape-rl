"""Shared pieces of the last test of the bet (branch ssl-diag; registered in STATE.md on 2026-11-12 before it ran).

The test: train the representation itself, then read the fate chart again on problems the training never saw.
  bet   (no rewards, no answer key): at each position, tries of one problem that will write the same first answer are
        pulled together and tries that will end differently are pushed apart, in a learned linear projection of the
        adapted layer-24 state. Readout: the chart's same-problem vote with the compared pair left out.
  twin  (rewards; the control): a scalar head on the adapted layer-24 state, trained to rank the tries of one problem
        whose first answer is correct above those whose first answer is wrong, at the same position. Readout: the score.
Both arms: the first 24 decoder layers with rank-16 adapters on every linear layer (ft_common.build_trunk), one
problem per step (its 8 tries, one forward each, the response cut at min(T1, CAPT) tokens: the same forward as the
scoring cache of bet_cache.py), at the positions of GRID where the try has not started its first answer (T1 >= t).
Data (bet_prep.py): the problems whose tries end differently (mixed first answers, or none correct with at least two
different endings) of the two fate caches (MATH train, competition math), split in two folds by near-duplicate
component; a model trained on one fold is read on the other.
Shapes: G = 8 tries, K = positions of GRID, D = hidden size, d = projection size, P = problems.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

G, CAPT, TAU, DPROJ = 8, 1024, 0.1, 256
GRID = (16, 32) + tuple(range(64, CAPT + 1, 64))  # the fate cache's grid up to CAPT (18 positions)
GRID_A = np.array(GRID)
SETS = {"math": ("ssl-diag/fate", ("cf-data/full",)), "dapo": ("ssl-diag/fate_dapo", ("ssl-diag/hard-pilot-dapo", "ssl-diag/hard16c-dapo"))}
norm_answer = lambda a: "".join(str(a).split()).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "").rstrip(".")


def problems_of(tries):
    """tries (rows of tries.parquet, any subset of problems) -> {pid: dict(seq [G] int arrays, plen, T1 [G], y [G],
    boxed [G], same [G, G] (both boxed, same normalized first answer), set, level)}."""
    out = {}
    for pid, d in tries.groupby("pid", sort=False):
        d = d.sort_values("g")
        assert len(d) == G and (d.g.values == np.arange(G)).all(), pid
        ans, boxed = d.ans.to_numpy(dtype=object), d.has_box.to_numpy(dtype=bool)
        out[pid] = {"seq": [np.concatenate([p, r]).astype(np.int64) for p, r in zip(d.prompt_ids, d.resp_ids)], "plen": int(d.plen.iloc[0]),
                    "T1": d.T1.values.astype(int), "y": d.y1.values.astype(np.float32), "boxed": boxed,
                    "same": (ans[:, None] == ans[None, :]) & boxed[:, None] & boxed[None, :], "set": d["set"].iloc[0], "level": d["level"].iloc[0]}
    return out


def problem_states(states_fn, pr, dev):
    """states_fn(ids) -> [L, D] layer-24 states of one sequence. -> Hs [G, K, D] float32 (zero where the try is not
    present), M [G, K] present (T1 >= t). The state at response position t has read response tokens [0, t)."""
    M = pr["T1"][:, None] >= GRID_A[None, :]
    Hs = []
    for g in range(G):
        k = int(M[g].sum())  # GRID is ascending, so the positions present are its first k
        if k == 0:
            Hs.append(None)
            continue
        h = states_fn(pr["seq"][g])
        Hs.append(h[torch.as_tensor(GRID_A[:k] + pr["plen"] - 1, device=dev)].float())
    D = next(h.shape[1] for h in Hs if h is not None)
    Hs = torch.stack([torch.zeros(len(GRID), D, device=dev) if h is None else torch.cat([h, torch.zeros(len(GRID) - len(h), D, device=dev)]) for h in Hs])
    return Hs, torch.as_tensor(M, device=dev)


def bet_loss(Z, M, same, boxed, tau=TAU):
    """Z [G, K, d] projections, M [G, K] present, same [G, G] (both boxed and the same first answer), boxed [G]
    -> (loss, number of positions that count). Per position the tries present are centred and normalized (as the chart
    does before its vote). An anchor is a boxed try with a same-answer peer and a peer that ends differently, both
    present, among at least 3 present tries. Its loss is the mean over its same-answer peers of -log softmax, over
    all other present tries, of cosine / tau. No reward and no answer key enter."""
    Zt, Mt = Z.transpose(0, 1), M.T  # [K, G, d], [K, G]
    n = Mt.sum(1, keepdim=True).clamp(min=1)
    zn = F.normalize((Zt - (Zt * Mt[..., None]).sum(1, keepdim=True) / n[..., None]) * Mt[..., None], dim=-1)
    S = zn @ zn.transpose(1, 2) / tau  # [K, G, G]
    eye = torch.eye(Z.shape[0], dtype=torch.bool, device=Z.device)
    C = Mt[:, :, None] & Mt[:, None, :] & ~eye  # the other present tries
    Pm = C & same[None]
    logp = S - torch.logsumexp(S.masked_fill(~C, -1e9), dim=2, keepdim=True)
    npos = Pm.sum(2)
    anchor = (npos > 0) & ((C & ~Pm).sum(2) > 0) & (Mt.sum(1, keepdim=True) >= 3) & boxed[None, :]
    la = -(logp * Pm).sum(2) / npos.clamp(min=1)  # [K, G]
    cnt = anchor.sum(1)
    ok = cnt > 0
    per_pos = (la * anchor).sum(1) / cnt.clamp(min=1)
    return (per_pos[ok].mean() if ok.any() else Z.sum() * 0.0), int(ok.sum())


def twin_loss(s, M, y):
    """s [G, K] scores, M [G, K] present, y [G] (first answer correct) -> (loss, number of positions that count): the mean,
    over the positions where a correct and a wrong try are both present, of the mean over such pairs of
    softplus(score of the wrong try - score of the correct try)."""
    pos, neg = (M & (y > 0.5)[:, None]).T, (M & (y < 0.5)[:, None]).T  # [K, G]
    pair = pos[:, :, None] & neg[:, None, :]  # [K, correct i, wrong j]
    d = s.T[:, None, :] - s.T[:, :, None]  # [K, i, j] = s_j - s_i
    cnt = pair.sum((1, 2))
    ok = cnt > 0
    per_pos = (F.softplus(d) * pair).sum((1, 2)) / cnt.clamp(min=1)
    return (per_pos[ok].mean() if ok.any() else s.sum() * 0.0), int(ok.sum())


def vote(S, Mref, Y, standardize=True):
    """fate_chart.vote with the outcomes passed in: the same-problem vote with the compared pair left out.
    S [P, a, j] similarity of try a to try j, Mref [P, G] the tries that may vote, Y [P, G] outcomes
    -> d [P, a, b] (score of a minus score of b), info [P, a, b] (the voters hold both outcomes)."""
    n_g = S.shape[1]
    S = S[:, :, None, :]
    eye = torch.eye(n_g, dtype=torch.bool, device=S.device)
    W = (Mref[:, None, None, :] & ~eye[None, :, None, :] & ~eye[None, None, :, :]).float()  # [P, a, b, j]: j may vote, not a, not b
    n = W.sum(-1, keepdim=True).clamp(min=1)
    dy = (Y[:, None, None, :] - (W * Y[:, None, None, :]).sum(-1, keepdim=True) / n) * W
    sc = (S * dy).sum(-1)
    if standardize:
        sd = ((((S - (S * W).sum(-1, keepdim=True) / n) ** 2) * W).sum(-1) / n[..., 0]).sqrt()
        sc = torch.where(sd > 1e-6, sc / sd.clamp(min=1e-6), torch.zeros_like(sc))
    return sc - sc.transpose(1, 2), dy.abs().sum(-1) > 0


def pair_auroc(d, M, Y, pm=None):
    """d [P, G, G] score differences, M [P, G] present, Y [P, G], pm [P, G, G] pairs to keep -> (AUROC, pairs): the chance
    that a correct try outscores a wrong try of its problem (ties 1/2), pairs pooled."""
    pair = (M & (Y > 0.5)).float()[:, :, None] * (M & (Y < 0.5)).float()[:, None, :]
    if pm is not None:
        pair = pair * pm.float()
    n = float(pair.sum())
    return (float((((d > 0).float() + 0.5 * (d == 0).float()) * pair).sum()) / n if n else float("nan")), int(n)


def readout(arm, X, M, Y, Mall):
    """The arm's readout at one position, on the pairs whose other tries hold both outcomes ("voted" pairs).
    bet: X [P, G, d] projections -> the vote of the centred, normalized projections. twin: X [P, G] scores.
    M [P, G] present, Y [P, G], Mall [P, G] (every try of the problem) -> (AUROC, pairs)."""
    voted = vote(torch.zeros(len(Y), Y.shape[1], Y.shape[1], device=Y.device), Mall, Y, False)[1]
    if arm == "twin":
        d = X[:, :, None] - X[:, None, :]
    else:
        n = M.sum(1, keepdim=True).clamp(min=1)
        Xn = F.normalize((X - (X * M[..., None]).sum(1, keepdim=True) / n[..., None]) * M[..., None], dim=-1)
        d = vote(Xn @ Xn.transpose(1, 2), M, Y)[0]
    return pair_auroc(d, M, Y, voted)


def load_tries(out, columns=None):
    return pd.read_parquet(f"{out}/tries.parquet", columns=columns)
