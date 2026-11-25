"""Controls for the comparison readout's value (Kaden, 2026-11-17: "Yes. Do confirm these are real confounds first." The
three were confirmed in code and data first: the readout picks its two numbers, standardization and centring by stage =
t / T1, which uses when the try answers; its centring group holds 13% later points of the same try).
Variants of cat_fc_values.py's readout (A centred), cue and ordinary states, layer sets 32 and 24+32:
  base        as cat_fc_values.py, except the anchor centring fixed on 2026-11-18 (so it no longer reproduces its column);
  zero_state  the state's weight a = 0: counts, stage count weight and special options only;
  own_out     centring without the try's own points (the mean of the OTHER measured tries' points in the stage);
  no_stage    no stage knowledge: one standardization from all training points, one pair (a, beta) for every point (the
              pair fitted at the 50-75% stage; also the 25-50% pair as a second version), centring over all the
              problem's measured points of the other tries; since 2026-11-18 the pair is refit leak-free (clean_pair);
              base and own_out use the per-stage pairs of the clean sweep (readout/sweep_loo_*.json, 2026-11-18);
Anchors (the other tries' states before their answers) are centred by the mean of the problem's answered tries other
than the scored try (2026-11-18; earlier outputs used a mean that included it).
Fixes of 2026-11-18 (Kaden: "Yes, go ahead with all eight"): the special options' offsets (UNMATCHED, NO_ANSWER) come
from the count-only guess refit on the pool's TRAINING problems here (the saved model's scalars had been refit on the
pool's checking problems); own_out centres a try with no other measured try in its stage by the other measured tries'
points from all stages (it used the try's own mean, i.e. its later points; 4 old-set and 2 competition points).
Writes OUT_PARQUET with one column per variant (keyed as cat_fc_values.py) for the unchanged value tests.
Usage: python cat_readout_ctrl.py old|comp OUT_PARQUET
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anscat_common import CF, LAYERS
from cat_train import K, load

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
which, OUT = sys.argv[1], Path(sys.argv[2])
STAGES = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.0)]
from cat_fc_values import load_test_points

globals().update(load_test_points(which))  # P, meta, cats, desc, S, key_cols, an, AN, arow, crow, stage
mt = {p: g for p, g in meta.groupby("prompt_id")}
CAND = []
for p, g in zip(P.prompt_id, P.g):
    m = mt[p]
    cat, y, gg = m.cat.values, m.y1.values.astype(float), m.g.values
    real = sorted(set(cat) - {-1})
    me = gg == int(g)
    CAND.append([(c, int(((cat == c) & ~me).sum()), float(y[(cat == c) & ~me].mean()) if ((cat == c) & ~me).any() else 0.0,
                  [arow[(p, int(j))] for j in gg[(cat == c) & ~me]]) for c in real])
cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
sweep = {}
for f in glob.glob(str(A / "readout/sweep_loo_*.json")):
    sweep.update(json.loads(Path(f).read_text()))
u_grade = torch.load(A / "sweep/cue_desc_L24/model_c0.pt", weights_only=False, map_location="cpu")["unmatched_grade"]
def count_offsets(mask, target, lcount, index, pm):
    """the count-only guess (beta * log count for a real answer, one number each for UNMATCHED and NO_ANSWER; CountOnly
    of cat_train.py) fit by full-batch L-BFGS on the pool's training tries, each weighted by its number of state rows
    (as its training) -> (beta, b_unm, b_no)."""
    w = np.bincount(index["try"].values, minlength=len(pm)).astype(np.float32)
    tr = np.flatnonzero((pm.split.values == "train") & (w > 0))
    lc, mk, y, w_ = (torch.tensor(v[tr]) for v in (lcount, mask, target, w))
    par = torch.tensor([1.0, 0.0, 0.0], requires_grad=True)
    opt = torch.optim.LBFGS([par], max_iter=500, line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad()
        lg = torch.cat([par[0] * lc[:, :K], par[1:].expand(len(lc), 2)], 1).masked_fill(~mk, -1e9)
        l = (torch.nn.functional.cross_entropy(lg, y, reduction="none") * w_).sum() / w_.sum()
        l.backward()
        return l

    opt.step(cl)
    return [float(v) for v in par.detach()]


def clean_pair(Hs, pm, index, pooled, amu_, asd_, lo, hi):
    """(a, beta) of the clean readout (no_stage) refit leak-free on the pool's training rows of one stage (2026-11-18; the
    sweep's pairs were fitted with anchors centred by a mean that included the scored try), in the frame the readout is
    applied in: one standardization from all training points, a row centred by the mean of the OTHER tries' points of its
    problem, anchors (training-standardized T1 states) centred by the mean of the OTHER answered tries; real candidates
    only, as the sweep."""
    tri, tt = index["try"].values, index.t.values
    isT1 = tt == pm.T1.values[tri]
    cat, pc, D_ = pm.cat.values, pd.factorize(pm.prompt_id.values)[0], Hs.shape[1]
    t1 = np.full(len(pm), -1)
    t1[tri[isT1]] = np.flatnonzero(isT1)
    keep = (t1 >= 0) & (cat >= 0)
    Za = np.zeros((len(pm), D_), np.float32)
    Za[keep] = (Hs[t1[keep]].astype(np.float32) - amu_) / asd_
    St, nt = np.zeros((len(pm), D_)), np.bincount(tri[~isT1], minlength=len(pm)).astype(float)
    nonT1 = np.flatnonzero(~isT1)
    for b in range(0, len(nonT1), 50000):
        r = nonT1[b: b + 50000]
        np.add.at(St, tri[r], Hs[r].astype(np.float32))
    Sp = np.zeros((pc.max() + 1, D_))
    np.add.at(Sp, pc, St)
    np_ = np.bincount(pc, weights=nt)
    T1v = pm.T1.values[tri]
    rel = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
    rows = np.flatnonzero(~isT1 & (pm.split.values[tri] == "train") & (rel >= lo) & (rel < hi) & keep[tri])
    S_, LC_, MK_, Y_ = [], [], [], []
    for i, ix in pd.Series(rows).groupby(tri[rows]):
        o = np.flatnonzero(keep & (pc == pc[i]))
        o = o[o != i]
        cs = sorted(set(cat[o]))
        if cat[i] not in cs or len(cs) < 2 or np_[pc[i]] - nt[i] < 1:
            continue
        x = Hs[ix.values].astype(np.float32) - ((Sp[pc[i]] - St[i]) / (np_[pc[i]] - nt[i])).astype(np.float32)
        x /= pooled[1]
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        an = Za[o] - Za[o].mean(0)
        an /= np.linalg.norm(an, axis=1, keepdims=True) + 1e-9
        sim = x @ an.T
        sc, lc, mk = np.zeros((len(x), K), np.float32), np.zeros(K, np.float32), np.zeros(K, bool)
        for k, c in enumerate(cs):
            sc[:, k], lc[k], mk[k] = sim[:, cat[o] == c].mean(1), np.log((cat[o] == c).sum()), True
        S_.append(sc), LC_.append(np.tile(lc, (len(x), 1))), MK_.append(np.tile(mk, (len(x), 1))), Y_.append(np.full(len(x), cs.index(cat[i])))
    s, lc, mk, y = (torch.tensor(np.concatenate(v)) for v in (S_, LC_, MK_, Y_))
    par = torch.tensor([0.0, 1.0], requires_grad=True)
    opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy((par[0] * s + par[1] * lc).masked_fill(~mk, -1e9), y)
        l.backward()
        return l

    opt.step(cl)
    return [round(float(v), 3) for v in par.detach()], int(len(y))

LI = {L: LAYERS.index(L) for L in LAYERS}
trace = P.trace_id.values
out = P[key_cols].copy()
REFIT = {}
for arm, cache in (("cue", A / "cache_cue"), ("plain", A / "cache_plain")):
    for LS in ([32], [24, 32]):
        key = "+".join(map(str, LS))
        got = [load(cache, L, keep_t=lambda t, T1: np.ones(len(t), bool)) for L in LS]
        pm, index = got[0][0], got[0][7]
        if "count-only offsets (training problems)" not in REFIT:
            beta_k, b_unm, b_no = count_offsets(got[0][2], got[0][3], got[0][5], index, pm)
            REFIT["count-only offsets (training problems)"] = {"beta": round(beta_k, 4), "b_unmatched": round(b_unm, 4), "b_no_answer": round(b_no, 4)}
            k0 = torch.load(A / "sweep/cue_desc_L24/model_k0.pt", weights_only=False, map_location="cpu")["state"]  # for the record
            REFIT["count-only offsets (saved model, scalars refit on checking problems)"] = {"beta": round(float(k0["beta"]), 4), "b": [round(float(x), 4) for x in k0["b"]]}
            print(f"[ctrl] count-only refit on training problems: {REFIT['count-only offsets (training problems)']}", flush=True)
        tri, tt = index["try"].values, index.t.values
        T1v = pm.T1.values[tri]
        rr = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
        trn = pm.split.values[tri] == "train"
        isT1 = tt == T1v
        Hs = np.concatenate([g_[8] for g_ in got], 1) if len(LS) > 1 else got[0][8]
        stats = {nm: (lambda x: (x.mean(0), x.std(0) + 1e-3))(Hs[trn & ~isT1 & (rr >= lo) & (rr < hi)].astype(np.float32)) for nm, lo, hi in STAGES}
        x = Hs[trn & ~isT1]
        sub = np.random.default_rng(0).choice(len(x), min(300_000, len(x)), replace=False)
        x = x[np.sort(sub)].astype(np.float32)
        pooled = (x.mean(0), x.std(0) + 1e-3)
        x = Hs[trn & isT1].astype(np.float32)
        amu_, asd_ = x.mean(0), x.std(0) + 1e-3
        del got, x
        li = [LI[L] for L in LS]
        raw = S[arm][:, li].reshape(len(P), -1).astype(np.float32)
        Xa = (AN[:, 1 if arm == "cue" else 0][:, li].reshape(len(AN), -1).astype(np.float32) - amu_) / asd_
        has_a = np.array([cat_of.get((p, int(g)), -1) >= 0 for p, g in zip(an.prompt_id, an.g)])
        # anchors centred by the mean of the problem's answered tries OTHER than the scored try (fix of 2026-11-18: the
        # mean used to include the scored try's own state before its answer, with weight about 1/8)
        cen = {}
        for p, g in set(zip(P.prompt_id, P.g.astype(int))):
            q = (an.prompt_id.values == p) & has_a & (an.g.values.astype(int) != g)
            cen[(p, g)] = Xa[q].mean(0)

        def frame(by_stage, own_out):
            X = np.zeros_like(raw)
            for nm, _, _ in STAGES:
                m_ = stage == nm
                mu_, sd_ = stats[nm] if by_stage else pooled
                X[m_] = (raw[m_] - mu_) / sd_
            Xc = X.copy()
            for nm, _, _ in (STAGES if by_stage else [("all", 0, 0)]):
                m_ = (stage == nm) if by_stage else np.ones(len(P), bool)
                for p in np.unique(P.prompt_id.values[m_]):
                    q = m_ & (P.prompt_id.values == p)
                    if not own_out:
                        Xc[q] -= X[q].mean(0)
                        continue
                    mu_, sd_ = stats[nm] if by_stage else pooled
                    for tid in np.unique(trace[q]):  # the mean of the OTHER measured tries' points
                        mine = q & (trace == tid)
                        others = q & (trace != tid)
                        if not others.any():  # none in this stage: their points from all stages, in this stage's frame
                            others = (P.prompt_id.values == p) & (trace != tid)
                            Xc[mine] -= (raw[others].mean(0) - mu_) / sd_
                            continue
                        Xc[mine] -= X[others].mean(0)
            return Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)

        def value(Xp, pair_of, zero_state=False):
            V = np.zeros(len(P))
            for n, slots in enumerate(CAND):
                a_, beta_ = pair_of(n)
                if zero_state:
                    a_ = 0.0
                lg = torch.full((K + 2,), float("-inf"))
                for k, (c, n_o, gr, ar) in enumerate(slots):
                    if n_o and ar:
                        a = Xa[ar] - cen[(P.prompt_id.values[n], int(P.g.values[n]))]
                        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
                        lg[k] = a_ * float((a @ Xp[n]).mean()) + beta_ * np.log(n_o)
                lg[K], lg[K + 1] = b_unm, b_no
                pr = torch.softmax(lg, -1).numpy()
                gr_ = np.array([s[2] for s in slots] + [0.0] * (K - len(slots)) + [u_grade, 0.0])
                V[n] = float((pr * gr_).sum())
            return V

        by_stage_pair = lambda n: sweep[key][stage[n]]["readouts"]["A centred"][arm]["params"]
        fixed = {}
        for s_, lo, hi in (("50-75%", 0.5, 0.75), ("25-50%", 0.25, 0.5)):
            fixed[s_], n_fit = clean_pair(Hs, pm, index, pooled, amu_, asd_, lo, hi)
            REFIT[f"{arm} {key} {s_}"] = {"refit": fixed[s_], "sweep (clean, 2026-11-18)": sweep[key][s_]["readouts"]["A centred"][arm]["params"], "rows": n_fit}
            print(f"[ctrl] {arm} {key} {s_}: pair refit {REFIT[f'{arm} {key} {s_}']}", flush=True)
        Xb = frame(True, False)
        out[f"readout_{arm}_{key}_base"] = value(Xb, by_stage_pair)
        out[f"readout_{arm}_{key}_zero_state"] = value(Xb, by_stage_pair, zero_state=True)
        out[f"readout_{arm}_{key}_own_out"] = value(frame(True, True), by_stage_pair)
        Xn = frame(False, True)
        for s_, pr_ in fixed.items():
            out[f"readout_{arm}_{key}_no_stage_{s_[:2]}"] = value(Xn, lambda n, pr_=pr_: pr_)
        print(f"[ctrl] {arm} {key} done", flush=True)
out.to_parquet(OUT)
OUT.with_suffix('.pairs.json').write_text(json.dumps(REFIT, indent=1))
print(f"[ctrl] wrote {OUT}: {out.shape}", flush=True)
