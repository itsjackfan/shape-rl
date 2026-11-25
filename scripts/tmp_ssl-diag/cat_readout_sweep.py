"""Step 1 of the sweep Kaden approved on 2026-11-17 ("Yes"): the readouts of cat_readout_stages.py over layer sets, with
the split by whether the try's answer is already written in its text.
Layer sets: given as e.g. "8;16;24+32" (one set per ';', layers joined by '+'). Combining layers for these untrained
readouts (approved): each layer standardized separately within the set, then placed side by side, so similarities
average over the layers; the description states are combined the same way. Everything else as cat_readout_stages.py:
sets T1 and the stages 0-25% (t = 0 included), 25-50%, 50-75%, 75-100% of the way to T1; readout A against the other
tries' T1 states (each set in its own standardization frame; a target whose only peer was flagged has no anchor and
counts as wrong); rank maps and the count combination fit within each set on training problems; each saved point counts
once; checking problems; cue minus ordinary paired by row.
Written split (approved): WRITTEN (cat_written.py) gives each try's t_written; a scored row counts as "written" if
t_written >= 0 and t >= t_written; reported separately for answers of 1-2 characters and longer. The pre-chosen readout
for reporting is A centred (all readouts are in the JSON).
Leak fix (Kaden, 2026-11-18: "Agreed" / "Yes, go ahead with all eight"; outputs before this date used the old rule): a
row is centred by the mean of the OTHER answered tries' rows of its problem in the set (it used to include the row's own
try, i.e. its other, partly later, points in the stage); a row with no such row (149 of about 400,000 stage rows) takes the
other answered tries' points from all stages, in the set's standardization. The anchors of a scored try are centred by
the mean of the OTHER answered tries' T1 states (the mean used to include the scored try's own T1 state). Accuracy gives
an exact tie that includes the right answer 1 / (number tied) (the first slot used to win ties; slot order depends on the
scored try's own answer string).
Usage: python cat_readout_sweep.py CUE_CACHE PLAIN_CACHE WRITTEN OUT_JSON "8;16;24+32"
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from cat_train import K, load

torch.set_num_threads(4)
CUE, PLAIN, WR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
SETS = [[int(x) for x in s.split("+")] for s in sys.argv[5].split(";")]
NB = 1000
STAGES = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.0)]
res = json.loads(OUT.read_text()) if OUT.exists() else {}
wr = pd.read_parquet(WR).set_index(["prompt_id", "g"])
cache = {}  # (arm, layer) -> loaded
for LS in SETS:
    key = "+".join(map(str, LS))
    if key in res:
        print(f"layer set {key}: already done", flush=True)
        continue
    for L_ in LS:
        for a, p in (("cue", CUE), ("plain", PLAIN)):
            if (a, L_) not in cache:
                cache[(a, L_)] = load(p, L_, keep_t=lambda t, T1: np.ones(len(t), bool))
    for k_ in [k for k in cache if k[1] not in LS]:  # free layers no longer needed
        del cache[k_]
    meta, D_rows, mask, target, grade, lcount, unmatched, index = cache[("cue", LS[0])][:8]
    for a in ("cue", "plain"):
        for L_ in LS:
            assert cache[(a, L_)][7].equals(index) and cache[(a, L_)][0].prompt_id.equals(meta.prompt_id), "caches differ in rows"
    tri, tt = index["try"].values, index.t.values
    T1v = meta.T1.values[tri]
    Tall = meta.iloc[tri][["prompt_id", "g", "split", "cat", "group"]].reset_index(drop=True)
    w = wr.reindex(pd.MultiIndex.from_arrays([Tall.prompt_id, Tall.g]))
    written_all = ((w.t_written.values >= 0) & (tt >= w.t_written.values))
    short_all = w.ans_len.values <= 2
    is_T1 = tt == T1v
    rel = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
    sets = [("T1", np.flatnonzero(is_T1))] + [(nm, np.flatnonzero(~is_T1 & (rel >= lo) & (rel < hi))) for nm, lo, hi in STAGES]
    anchors = np.flatnonzero(is_T1)
    real_of = {p: sorted(set(c) - {-1}) for p, c in meta.groupby("prompt_id").cat}
    Dd0 = np.concatenate([cache[("cue", L_)][9].astype(np.float32) for L_ in LS], 1)  # descriptions, layers side by side
    out_set = {}
    for set_name, rows in sets:
        T = Tall.iloc[rows].reset_index(drop=True)
        tgt, MK, LC, DRa = target[tri[rows]], mask[tri[rows], :K], lcount[tri[rows], :K], D_rows[tri[rows]]
        nc = MK.sum(1)
        elig = (tgt < K) & (nc >= 2)
        tr_, va_ = T.split.values == "train", T.split.values == "val"
        sv = elig & va_
        grp_va = T.group.values[sv]
        ug = np.unique(grp_va)
        gi = np.searchsorted(ug, grp_va)
        boots = np.random.default_rng(0).integers(len(ug), size=(NB, len(ug)))
        subgroups = {"written, 1-2 characters": written_all[rows][sv] & short_all[rows][sv],
                     "written, longer": written_all[rows][sv] & ~short_all[rows][sv],
                     "not written, 1-2 characters": ~written_all[rows][sv] & short_all[rows][sv],
                     "not written, longer": ~written_all[rows][sv] & ~short_all[rows][sv]}

        def boot_mean(x, sel=None):
            sel = np.ones(len(x), bool) if sel is None else sel
            sums = np.bincount(gi[sel], weights=x[sel], minlength=len(ug))
            cnt = np.bincount(gi[sel], minlength=len(ug)).astype(float)
            m = sums[boots].sum(1) / np.maximum(cnt[boots].sum(1), 1)
            return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

        def majority_acc(sel):
            x = np.where(MK[sel], LC[sel], -1)
            top = x == x.max(1, keepdims=True)
            return float((top[np.arange(sel.sum()), tgt[sel]] / top.sum(1)).mean())

        def acc_rows(score, sel):
            s = np.where(MK, score, -np.inf)[sel]
            ar_ = np.arange(len(s))
            top = (s == s.max(1, keepdims=True)) & np.isfinite(s)
            return np.where(top[ar_, tgt[sel]], 1.0 / np.maximum(top.sum(1), 1), 0.0)

        def two_param(score, use=True):
            s = torch.tensor(np.nan_to_num(score, neginf=0.0), dtype=torch.float32)
            lcT, mk, y = torch.tensor(LC), torch.tensor(MK), torch.tensor(tgt)
            par = torch.tensor([0.0, 1.0], requires_grad=True)
            opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")
            f = lambda r_, p: torch.nn.functional.cross_entropy(((p[0] * s if use else 0 * s) + p[1] * lcT)[r_].masked_fill(~mk[r_], -1e9), y[r_], reduction="none")
            a, b = torch.tensor(np.flatnonzero(elig & tr_)), torch.tensor(np.flatnonzero(sv))

            def cl():
                opt.zero_grad()
                l = f(a, par).mean()
                l.backward()
                return l

            opt.step(cl)
            return f(b, par.detach()).detach().numpy(), par.detach().numpy().round(3).tolist()

        L0, p0 = two_param(np.zeros_like(LC), False)
        out = {"rows": int(len(T)), "scored_val": int(sv.sum()), "val_problems": int(T.prompt_id[sv].nunique()),
               "chance_val": round(float(np.mean(1 / nc[sv])), 4), "majority_val": round(majority_acc(sv), 4),
               "counts_only_val_loss": round(float(L0.mean()), 4),
               "subgroup_rows": {k: int(v.sum()) for k, v in subgroups.items()}, "readouts": {}}
        per_row = {}
        for arm in ("cue", "plain"):
            Hs = [cache[(arm, L_)][8] for L_ in LS]

            def frame(r_):
                """-> rows r_ standardized with their training rows, and each row's centre: the mean of the OTHER
                answered tries' rows of its problem in r_ (fallback: their points from all stages)."""
                X = np.concatenate([h[r_].astype(np.float32) for h in Hs], 1)
                trr = Tall.split.values[r_] == "train"
                mu_, sd_ = X[trr].mean(0), X[trr].std(0) + 1e-3  # per column = each layer standardized separately
                X = (X - mu_) / sd_
                pi = pd.factorize(Tall.prompt_id.values[r_])[0]
                ti = pd.factorize(tri[r_])[0]
                has = (Tall.cat.values[r_] >= 0).astype(np.float32)
                Sp = sparse.csr_matrix((has, (pi, np.arange(len(r_)))), shape=(pi.max() + 1, len(r_))) @ X
                St = sparse.csr_matrix((has, (ti, np.arange(len(r_)))), shape=(ti.max() + 1, len(r_))) @ X
                n_o = np.bincount(pi, weights=has)[pi] - np.bincount(ti, weights=has)[ti]
                C = ((Sp[pi] - St[ti]) / np.maximum(n_o, 1)[:, None]).astype(np.float32)
                del Sp, St
                for n_ in np.flatnonzero(n_o == 0):
                    q = np.flatnonzero((Tall.prompt_id.values == Tall.prompt_id.values[r_[n_]]) & (Tall.cat.values >= 0) & ~is_T1 & (tri != tri[r_[n_]]))
                    if len(q):
                        C[n_] = (np.concatenate([h[q].astype(np.float32) for h in Hs], 1).mean(0) - mu_) / sd_
                return X, C

            X, MU = frame(rows)
            Xa, Ca = frame(anchors)  # Ca[k]: the mean of the OTHER answered tries' T1 states of anchor k's problem
            a_of_try = dict(zip(tri[anchors], range(len(anchors))))
            a_by_p = pd.Series(np.arange(len(anchors))).groupby(Tall.prompt_id.values[anchors]).indices
            unit = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
            scores = {}
            for cen in (False, True):
                Xs = unit(X - MU if cen else X)
                sc = np.full((len(T), K), -np.inf, np.float32)
                for p, ix in T.groupby("prompt_id", sort=False).indices.items():
                    ai = a_by_p[p]
                    acat, atry = Tall.cat.values[anchors[ai]], tri[anchors[ai]]
                    full = Xa[ai][acat >= 0].mean(0) if (acat >= 0).any() else np.zeros(Xa.shape[1], np.float32)
                    tr_of = tri[rows[ix]]
                    for tr_i in np.unique(tr_of):  # anchors centred without the scored try's own T1 state
                        jx = ix[tr_of == tr_i]
                        k_ = a_of_try.get(tr_i)
                        An = unit(Xa[ai] - (Ca[k_] if k_ is not None else full)) if cen else unit(Xa[ai])
                        S = Xs[jx] @ An.T
                        S[:, atry == tr_i] = np.nan  # never compare a try with itself
                        for k, c in enumerate(real_of[p]):
                            with np.errstate(all="ignore"):
                                v = np.nanmean(np.where((acat == c)[None, :], S, np.nan), 1)
                            sc[jx, k] = np.where(np.isnan(v), -np.inf, v)
                scores[f"A {'centred' if cen else 'uncentred'}"] = sc
            del Xa, Ca
            dtr = np.unique(DRa[tr_])
            dtr = dtr[dtr >= 0]
            Dd = (Dd0 - Dd0[dtr].mean(0)) / (Dd0[dtr].std(0) + 1e-3)
            Xc = X - MU
            del X, MU

            def dchunks(bs=512):
                for b0 in range(0, len(T), bs):
                    sl = slice(b0, b0 + bs)
                    mk = MK[sl][:, :, None]
                    dc = np.where(mk, Dd[np.maximum(DRa[sl], 0)], 0.0).astype(np.float32)
                    yield sl, np.where(mk, dc - dc.sum(1, keepdims=True) / np.maximum(MK[sl].sum(1), 1)[:, None, None], 0.0).astype(np.float32)

            cosd, Dt = np.zeros((len(T), K), np.float32), np.zeros((len(T), Xc.shape[1]), np.float32)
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
            del Xc, Dt
            for name, sc in scores.items():
                Lr, p = two_param(sc)
                ok = acc_rows(sc, sv).astype(float)
                per_row[(arm, name)] = (ok, Lr)
                out["readouts"].setdefault(name, {})[arm] = {
                    "accuracy_val": round(float(ok.mean()), 4), "accuracy_val_ci95": boot_mean(ok),
                    "with_counts_val_loss": round(float(Lr.mean()), 4), "change_vs_counts": round(float((Lr - L0).mean()), 4),
                    "change_ci95": boot_mean(Lr - L0), "params": p,
                    "by_written": {k: {"accuracy": round(float(ok[m].mean()), 4) if m.any() else None,
                                       "change_vs_counts": round(float((Lr - L0)[m].mean()), 4) if m.any() else None,
                                       "change_ci95": boot_mean(Lr - L0, m) if m.any() else None} for k, m in subgroups.items()}}
        for name in out["readouts"]:
            (oc, lc_), (op, lp) = per_row[("cue", name)], per_row[("plain", name)]
            out["readouts"][name]["cue_minus_plain"] = {
                "accuracy": round(float((oc - op).mean()), 4), "accuracy_ci95": boot_mean(oc - op),
                "with_counts_loss": round(float((lc_ - lp).mean()), 4), "with_counts_loss_ci95": boot_mean(lc_ - lp)}
        out_set[set_name] = out
        v = out["readouts"]["A centred"]
        print(f"== layers {key}, {set_name}: {out['scored_val']} scored rows; chance {out['chance_val']}; A centred accuracy cue "
              f"{v['cue']['accuracy_val']:.3f} plain {v['plain']['accuracy_val']:.3f}; change vs counts cue {v['cue']['change_vs_counts']:+.4f} "
              f"{v['cue']['change_ci95']} plain {v['plain']['change_vs_counts']:+.4f}; cue by written: "
              + "; ".join(f"{k} ({out['subgroup_rows'][k]}) {x['change_vs_counts']}" for k, x in v['cue']['by_written'].items()), flush=True)
    res[key] = out_set
    OUT.write_text(json.dumps(res, indent=1))
print("done", flush=True)
