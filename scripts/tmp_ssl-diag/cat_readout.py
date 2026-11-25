"""SUPERSEDED 2026-11-18 (Kaden: "Yes, go ahead with all eight"): its A centred readout centres by a problem mean that
includes the scored try's own state; use the clean sweep (cat_readout_sweep.py, readout/sweep_loo_*.json, set T1).
Kept unchanged for the record.
Where does the hidden state show which answer a try is heading to? Readouts that cannot memorize, on the cue states
against the ordinary states at the same points (Kaden, 2026-11-17: "1. Yes" to running the design reviewer's readouts on
the cue states at layers 16, 24 and 32; framed as a map of where the signal shows, not a stop rule).
The readouts and their scoring are the design reviewer's (anscat/reviews/review3_design_2026-11-16/q5.py), unchanged:
  A   mean cosine between the try's state and the other tries' states of each candidate answer (uncentred, and centred
      by the problem's mean state);
  B1  cosine between the try's state (centred by the problem's mean) and each candidate's description state (centred
      over the try's candidates);
  B2  a rank-16 or rank-64 linear map from the try's state to the description of its own answer, fit by ridge on
      training problems (principal directions from 5,000 training rows; penalty 0.01 per row).
Rows: the state just before the first answer (t = T1) of every try in the cue cache (train and checking problems whose
tries reached 2+ answers; flagged tries are not in the caches, so the ordinary numbers can differ slightly from the
reviewer's). Scored tries: the try's own answer was reached by another try and 2+ real candidates. Reported on the
checking problems: accuracy of picking the try's own answer among the real candidates, chance, the majority of the other
tries, and the loss when the readout is combined with the counts (two numbers fit on training problems) against counts
alone, with a 95% interval from resampling problem groups. Each readout's cue-minus-ordinary difference is paired by
row, with the same group resampling.
Usage: python cat_readout.py CUE_CACHE PLAIN_CACHE OUT_JSON [LAYERS=16,24,32]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cat_train import K, load

torch.set_num_threads(4)
CUE, PLAIN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LAY = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "16,24,32").split(",")]
NB = 1000
res = {}
for L_ in LAY:
    got = {a: load(p, L_, keep_t=lambda t, T1: t == T1) for a, p in (("cue", CUE), ("plain", PLAIN))}
    meta, D_rows, mask, target, grade, lcount, unmatched, index, _, Dsc = got["cue"]
    assert got["plain"][7].equals(index) and got["plain"][0].prompt_id.equals(meta.prompt_id), "the two caches differ in rows"
    tri = index["try"].values
    T = meta.iloc[tri][["prompt_id", "g", "split", "cat", "group"]].reset_index(drop=True)
    tgt, MK, LC, DRa = target[tri], mask[tri, :K], lcount[tri, :K], D_rows[tri]
    nc = MK.sum(1)
    elig = (tgt < K) & (nc >= 2)
    tr_, va_ = T.split.values == "train", T.split.values == "val"
    pidx = pd.factorize(T.prompt_id)[0]
    grp_va = T.group.values[elig & va_]
    real_of = {p: sorted(set(c) - {-1}) for p, c in meta.groupby("prompt_id").cat}  # candidate slot k = k-th real answer

    def majority_acc(sel):
        x = np.where(MK[sel], LC[sel], -1)
        top = x == x.max(1, keepdims=True)
        return float((top[np.arange(sel.sum()), tgt[sel]] / top.sum(1)).mean())

    def acc_rows(score, sel):
        return np.where(MK, score, -np.inf)[sel].argmax(1) == tgt[sel]

    def two_param(score, use=True):
        """a * score + beta * log count, fit on training rows, per-row loss on checking rows (real candidates only)."""
        s = torch.tensor(np.nan_to_num(score, neginf=0.0), dtype=torch.float32)
        lcT, mk, y = torch.tensor(LC), torch.tensor(MK), torch.tensor(tgt)
        par = torch.tensor([0.0, 1.0], requires_grad=True)
        opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")
        f = lambda rows, p: torch.nn.functional.cross_entropy(((p[0] * s if use else 0 * s) + p[1] * lcT)[rows].masked_fill(~mk[rows], -1e9), y[rows], reduction="none")
        a, b = torch.tensor(np.flatnonzero(elig & tr_)), torch.tensor(np.flatnonzero(elig & va_))

        def cl():
            opt.zero_grad()
            l = f(a, par).mean()
            l.backward()
            return l

        opt.step(cl)
        return f(b, par.detach()).detach().numpy(), par.detach().numpy().round(3).tolist()

    ug = np.unique(grp_va)
    gi = np.searchsorted(ug, grp_va)
    boots = np.random.default_rng(0).integers(len(ug), size=(NB, len(ug)))

    def boot_mean(x):
        """95% interval of the mean of per-row x, resampling problem groups."""
        sums, cnt = np.bincount(gi, weights=x, minlength=len(ug)), np.bincount(gi, minlength=len(ug)).astype(float)
        m = (sums[boots].sum(1) / cnt[boots].sum(1))
        return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

    L0, p0 = two_param(np.zeros_like(LC), False)
    out = {"rows": int(len(T)), "scored_train": int((elig & tr_).sum()), "scored_val": int((elig & va_).sum()),
           "val_problems": int(T.prompt_id[elig & va_].nunique()), "chance_val": round(float(np.mean(1 / nc[elig & va_])), 4),
           "majority_val": round(majority_acc(elig & va_), 4), "counts_only_val_loss": round(float(L0.mean()), 4), "readouts": {}}
    per_row = {}
    for arm, H in (("cue", got["cue"][8]), ("plain", got["plain"][8])):
        X = H.astype(np.float32)
        X = (X - X[tr_].mean(0)) / (X[tr_].std(0) + 1e-3)
        has = T.cat.values >= 0
        n = np.bincount(pidx, weights=has.astype(float))
        mu = np.zeros((pidx.max() + 1, X.shape[1]), np.float32)
        np.add.at(mu, pidx[has], X[has])
        mu /= np.maximum(n, 1)[:, None]
        scores = {}
        for cen in (False, True):  # A
            Xc = X - mu[pidx] if cen else X
            Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
            sc = np.full((len(T), K), -np.inf, np.float32)
            for p, ix in T.groupby("prompt_id", sort=False).indices.items():
                cat, gg = T.cat.values[ix], T.g.values[ix]
                S = Xn[ix] @ Xn[ix].T
                S[gg[:, None] == gg[None, :]] = np.nan  # never compare a try with itself
                for k, c in enumerate(real_of[p]):
                    with np.errstate(all="ignore"):
                        v = np.nanmean(np.where((cat == c)[None, :], S, np.nan), 1)
                    sc[ix, k] = np.where(np.isnan(v), -np.inf, v)
            scores[f"A {'centred' if cen else 'uncentred'}"] = sc
        Dd = Dsc[:, :].astype(np.float32)
        dtr = np.unique(DRa[tr_])
        dtr = dtr[dtr >= 0]
        Dd = (Dd - Dd[dtr].mean(0)) / (Dd[dtr].std(0) + 1e-3)
        Xc = X - mu[pidx]

        def dchunks(bs=1024):
            for b0 in range(0, len(T), bs):
                sl = slice(b0, b0 + bs)
                mk = MK[sl][:, :, None]
                dc = np.where(mk, Dd[np.maximum(DRa[sl], 0)], 0.0).astype(np.float32)
                yield sl, np.where(mk, dc - dc.sum(1, keepdims=True) / np.maximum(MK[sl].sum(1), 1)[:, None, None], 0.0).astype(np.float32)

        cosd, Dt = np.zeros((len(T), K), np.float32), np.zeros((len(T), X.shape[1]), np.float32)
        for sl, dc in dchunks():
            xx = Xc[sl]
            cosd[sl] = np.einsum("nd,nkd->nk", xx / (np.linalg.norm(xx, axis=1, keepdims=True) + 1e-9), dc / (np.linalg.norm(dc, axis=2, keepdims=True) + 1e-9))
            Dt[sl] = dc[np.arange(len(dc)), np.minimum(tgt[sl], K - 1)]
        scores["B1 cosine to descriptions"] = cosd
        fitrows = np.flatnonzero(elig & tr_)
        sub_ = np.random.default_rng(0).choice(fitrows, min(5000, len(fitrows)), replace=False)
        _, _, Vh = np.linalg.svd(Xc[sub_], full_matrices=False)
        _, _, Vd = np.linalg.svd(Dt[sub_], full_matrices=False)
        for r_ in (16, 64):
            Ph, Pd = Vh[:r_].T, Vd[:r_].T
            a, b = Xc[fitrows] @ Ph, Dt[fitrows] @ Pd
            a_sd = a.std(0)
            Mx = np.linalg.solve((a / a_sd).T @ (a / a_sd) + 0.01 * len(a) * np.eye(r_), (a / a_sd).T @ b)
            q = ((Xc @ Ph) / a_sd) @ Mx
            sc = np.zeros((len(T), K), np.float32)
            for sl, dc in dchunks():
                sc[sl] = np.einsum("nr,nkr->nk", q[sl], dc @ Pd)
            scores[f"B2 rank-{r_} map"] = sc
        for name, sc in scores.items():
            Lr, p = two_param(sc)
            ok = acc_rows(sc, elig & va_).astype(float)
            per_row[(arm, name)] = (ok, Lr)
            out["readouts"].setdefault(name, {})[arm] = {
                "accuracy_val": round(float(ok.mean()), 4), "accuracy_val_ci95": boot_mean(ok),
                "accuracy_train": round(float(acc_rows(sc, elig & tr_).mean()), 4),
                "with_counts_val_loss": round(float(Lr.mean()), 4), "change_vs_counts": round(float((Lr - L0).mean()), 4),
                "change_ci95": boot_mean(Lr - L0), "params": p}
    for name in out["readouts"]:
        (oc, lc_), (op, lp) = per_row[("cue", name)], per_row[("plain", name)]
        out["readouts"][name]["cue_minus_plain"] = {
            "accuracy": round(float((oc - op).mean()), 4), "accuracy_ci95": boot_mean(oc - op),
            "with_counts_loss": round(float((lc_ - lp).mean()), 4), "with_counts_loss_ci95": boot_mean(lc_ - lp)}
    res[f"layer {L_}"] = out
    print(f"== layer {L_}: {out['scored_val']} scored checking tries in {out['val_problems']} problems; chance {out['chance_val']}, "
          f"majority {out['majority_val']}, counts-only loss {out['counts_only_val_loss']}", flush=True)
    for name, v in out["readouts"].items():
        c, p_, d = v["cue"], v["plain"], v["cue_minus_plain"]
        print(f"  {name:<28} accuracy cue {c['accuracy_val']:.3f} plain {p_['accuracy_val']:.3f} (difference {d['accuracy']:+.3f} "
              f"[{d['accuracy_ci95'][0]:+.3f}, {d['accuracy_ci95'][1]:+.3f}]); with counts, change against counts alone: "
              f"cue {c['change_vs_counts']:+.4f} plain {p_['change_vs_counts']:+.4f}", flush=True)
OUT.write_text(json.dumps(res, indent=1))
