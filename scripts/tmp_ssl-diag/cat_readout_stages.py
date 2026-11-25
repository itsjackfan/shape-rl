"""SUPERSEDED 2026-11-18 (Kaden: "Yes, go ahead with all eight"): its A centred anchors are centred by a mean that
includes the scored try's own T1 state; use the clean sweep (cat_readout_sweep.py, readout/sweep_loo_*.json), which
covers the same sets. Kept unchanged for the record.
cat_readout.py extended to earlier points of each try (Kaden, 2026-11-17: "Approved the four choices. Go ahead."):
  1. sets: the state just before the first answer (t = T1, the replication of the design reviewer's q5.py) and four
     stages of the way to it, t / T1 in [0, 0.25) (t = 0 included), [0.25, 0.5), [0.5, 0.75), [0.75, 1);
  2. readout A at a stage compares the try's state with the OTHER tries' states just before their answers (T1 anchors);
  3. standardization, per-problem centring, the rank maps (B2) and the count combination are fit within each set, on
     training problems;
  4. every saved point counts once; scored on the checking problems.
A side agent's note, agreed with Kaden: the T1 set checks that the readouts find the answer when it is there; the stages,
mostly 25-50% and 50-75%, are the measurement that bears on credit.
Within a set: each set's rows are standardized with that set's training rows and centred by the problem's mean over
that set's rows (tries with an answer), as q5.py did at T1; A's anchors stay in the T1 frame. At T1 this script must
reproduce cat_readout.py exactly.
Usage: python cat_readout_stages.py CUE_CACHE PLAIN_CACHE OUT_JSON [LAYERS=16,24,32]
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
STAGES = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.0)]
res = {}
for L_ in LAY:
    got = {a: load(p, L_, keep_t=lambda t, T1: np.ones(len(t), bool)) for a, p in (("cue", CUE), ("plain", PLAIN))}
    meta, D_rows, mask, target, grade, lcount, unmatched, index, _, Dsc = got["cue"]
    assert got["plain"][7].equals(index) and got["plain"][0].prompt_id.equals(meta.prompt_id), "the two caches differ in rows"
    tri, tt = index["try"].values, index.t.values
    T1v = meta.T1.values[tri]
    Tall = meta.iloc[tri][["prompt_id", "g", "split", "cat", "group"]].reset_index(drop=True)
    is_T1 = tt == T1v
    rel = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
    sets = [("T1", np.flatnonzero(is_T1))] + [(nm, np.flatnonzero(~is_T1 & (rel >= lo) & (rel < hi))) for nm, lo, hi in STAGES]
    anchors = np.flatnonzero(is_T1)
    real_of = {p: sorted(set(c) - {-1}) for p, c in meta.groupby("prompt_id").cat}  # candidate slot k = k-th real answer
    Dd0 = Dsc.astype(np.float32)
    out_layer = {}
    for set_name, rows in sets:
        T = Tall.iloc[rows].reset_index(drop=True)
        tgt, MK, LC, DRa = target[tri[rows]], mask[tri[rows], :K], lcount[tri[rows], :K], D_rows[tri[rows]]
        nc = MK.sum(1)
        elig = (tgt < K) & (nc >= 2)
        tr_, va_ = T.split.values == "train", T.split.values == "val"
        pidx = pd.factorize(T.prompt_id)[0]
        grp_va = T.group.values[elig & va_]
        ug = np.unique(grp_va)
        gi = np.searchsorted(ug, grp_va)
        boots = np.random.default_rng(0).integers(len(ug), size=(NB, len(ug)))

        def boot_mean(x):
            sums, cnt = np.bincount(gi, weights=x, minlength=len(ug)), np.bincount(gi, minlength=len(ug)).astype(float)
            m = sums[boots].sum(1) / cnt[boots].sum(1)
            return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

        def majority_acc(sel):
            x = np.where(MK[sel], LC[sel], -1)
            top = x == x.max(1, keepdims=True)
            return float((top[np.arange(sel.sum()), tgt[sel]] / top.sum(1)).mean())

        def acc_rows(score, sel):
            return np.where(MK, score, -np.inf)[sel].argmax(1) == tgt[sel]

        def two_param(score, use=True):
            s = torch.tensor(np.nan_to_num(score, neginf=0.0), dtype=torch.float32)
            lcT, mk, y = torch.tensor(LC), torch.tensor(MK), torch.tensor(tgt)
            par = torch.tensor([0.0, 1.0], requires_grad=True)
            opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")
            f = lambda r_, p: torch.nn.functional.cross_entropy(((p[0] * s if use else 0 * s) + p[1] * lcT)[r_].masked_fill(~mk[r_], -1e9), y[r_], reduction="none")
            a, b = torch.tensor(np.flatnonzero(elig & tr_)), torch.tensor(np.flatnonzero(elig & va_))

            def cl():
                opt.zero_grad()
                l = f(a, par).mean()
                l.backward()
                return l

            opt.step(cl)
            return f(b, par.detach()).detach().numpy(), par.detach().numpy().round(3).tolist()

        L0, p0 = two_param(np.zeros_like(LC), False)
        out = {"rows": int(len(T)), "scored_train": int((elig & tr_).sum()), "scored_val": int((elig & va_).sum()),
               "val_problems": int(T.prompt_id[elig & va_].nunique()), "chance_val": round(float(np.mean(1 / nc[elig & va_])), 4),
               "majority_val": round(majority_acc(elig & va_), 4), "counts_only_val_loss": round(float(L0.mean()), 4), "readouts": {}}
        per_row = {}
        for arm in ("cue", "plain"):
            H = got[arm][8]

            def frame(r_):
                """standardized states of rows r_ (training rows of r_ give the statistics) and their problem means."""
                X = H[r_].astype(np.float32)
                trr = Tall.split.values[r_] == "train"
                X = (X - X[trr].mean(0)) / (X[trr].std(0) + 1e-3)
                pi = pd.factorize(Tall.prompt_id.values[r_])[0]
                has = Tall.cat.values[r_] >= 0
                n = np.bincount(pi, weights=has.astype(float))
                mu = np.zeros((pi.max() + 1, X.shape[1]), np.float32)
                np.add.at(mu, pi[has], X[has])
                return X, mu[pi] / np.maximum(n, 1)[pi][:, None]

            X, MU = frame(rows)
            Xa, MUa = frame(anchors)
            a_by_p = pd.Series(np.arange(len(anchors))).groupby(Tall.prompt_id.values[anchors]).indices
            scores = {}
            for cen in (False, True):  # A: against the other tries' states just before their answers
                Xs = X - MU if cen else X
                Xan = Xa - MUa if cen else Xa
                Xs = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
                Xan = Xan / (np.linalg.norm(Xan, axis=1, keepdims=True) + 1e-9)
                sc = np.full((len(T), K), -np.inf, np.float32)
                for p, ix in T.groupby("prompt_id", sort=False).indices.items():
                    ai = a_by_p[p]
                    S = Xs[ix] @ Xan[ai].T
                    S[T.g.values[ix][:, None] == Tall.g.values[anchors[ai]][None, :]] = np.nan  # never the try itself
                    acat = Tall.cat.values[anchors[ai]]
                    for k, c in enumerate(real_of[p]):
                        with np.errstate(all="ignore"):
                            v = np.nanmean(np.where((acat == c)[None, :], S, np.nan), 1)
                        sc[ix, k] = np.where(np.isnan(v), -np.inf, v)
                scores[f"A {'centred' if cen else 'uncentred'}"] = sc
            dtr = np.unique(DRa[tr_])
            dtr = dtr[dtr >= 0]
            Dd = (Dd0 - Dd0[dtr].mean(0)) / (Dd0[dtr].std(0) + 1e-3)
            Xc = X - MU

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
        out_layer[set_name] = out
        print(f"== layer {L_}, {set_name}: {out['rows']} rows, {out['scored_val']} scored checking rows in {out['val_problems']} problems; "
              f"chance {out['chance_val']}, majority {out['majority_val']}, counts-only loss {out['counts_only_val_loss']}", flush=True)
        for name, v in out["readouts"].items():
            c, p_, d = v["cue"], v["plain"], v["cue_minus_plain"]
            print(f"  {name:<26} accuracy cue {c['accuracy_val']:.3f} plain {p_['accuracy_val']:.3f} (difference {d['accuracy']:+.3f} "
                  f"[{d['accuracy_ci95'][0]:+.3f}, {d['accuracy_ci95'][1]:+.3f}]); with counts against counts alone: "
                  f"cue {c['change_vs_counts']:+.4f} plain {p_['change_vs_counts']:+.4f} (difference {d['with_counts_loss']:+.4f} "
                  f"[{d['with_counts_loss_ci95'][0]:+.4f}, {d['with_counts_loss_ci95'][1]:+.4f}])", flush=True)
    res[f"layer {L_}"] = out_layer
    OUT.write_text(json.dumps(res, indent=1))
