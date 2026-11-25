"""Premise check (Kaden, 2026-11-17/18): can a linear map from a try's state at an earlier point predict the try's own
answer-bearing state (its cue state just before its first answer, T1) well enough that the comparison readout on the
PREDICTED state picks the try's eventual answer far before the answer is written?
Decisions (Kaden): multiple layers and token / cue locations; remove the problem mean; leave out tries with no answer;
the untrained comparison's input centred in both arms; the readout reported in two versions; split by answer length;
points at the start of the try reported apart; points with no other try at the same position left out; plus a check for
another confound in the fit. Fixes from the review of 2026-11-18 (anscat/reviews/review5_premise/) applied.

Tries: the problem's tries with a cue state at T1 (flagged tries, which have none, are dropped before anything is built)
  and an answer. Candidates of try i = the answers of its problem's OTHER kept tries; i is scored when its own answer is
  among them and there are 2+ candidates.
Target (layer LT): z_i = cue state at T1, standardized with the training tries; y_i = z_i - m_-i, m_-i = mean z of the
  problem's OTHER kept tries (the try never enters a mean that is used for it).
Input (location LOC plain / cue, layer LI): x_i(t) at points 0 < t < T1 that have another kept try at the same t,
  standardized with all training points (no stage knowledge); CENTRE none or loo (minus the mean of the OTHER kept tries'
  inputs at the same t). Points at t = 0 (one shared state per problem) are reported apart and never fitted.
Map: ridge x -> y, strength from 1e2..1e8 by 5-fold cross-validation over training problem groups on squared error (no
  grades; stops if the best strength is at an end of the grid); out-of-fold predictions for training points.
Readout of a prediction p against try i's anchors a_j = z_j - m_-i of the other kept tries j (untrained readout: the
  centred input against the other tries' T1 states in the input's own space, centred by their leave-one-out mean):
  version "cosine, numbers per range": score_c = mean over j in c of cos(p, a_j); (a, beta) of a * score + beta * log
    count fit per distance range on training points (a diagnostic: the ranges use the answer's future first appearance);
  version "length-aware, one pair": score_c = mean over j in c of <p, a_j / |a_j|> (keeps the prediction's length);
    one (a, beta) for every point (usable as an estimator: no stage knowledge).
  Counts alone: beta fit the same way (per range, or one). All fits use the try's own answer category (parsed answers).
Rows reported: the trained map; the untrained readout; the true target (the most a perfect map could reach); the map
  on targets shuffled among each training problem's tries (3 shuffles averaged, each with its own fitted numbers: should
  gain nothing); and the CONFOUND CHECK: maps fitted separately on the training points of each distance range (the
  global fit is dominated by points near the answer, which are easy), scored in their range.
Measures on scored checking points, by range (start of the try; answer already written; not written and ending <= 256,
  257-1,024, > 1,024 tokens before its first appearance) and answer length (all; 3+ characters): loss change against
  counts among real candidates (negative = better), accuracy of the combined pick with the majority and chance
  baselines, accuracy of the score alone; 95% intervals from resampling problem groups; trained minus untrained, paired.
  An exact tie that includes the right answer counts 1 / (number tied) (Kaden, 2026-11-18; the first slot used to win,
  and slot order depends on the scored try's own answer string).
Planted positive control (Kaden, 2026-11-18: "Yes, go ahead with all eight as recommended"), optional PLANT = share of
  the input's total variance: alpha * R y_i is added to the standardized input (before centring) at points more than
  1,024 tokens before the answer's first appearance, training and checking points alike; R = a fixed random rotation from
  its own generator (folds, shuffles and sampled rows stay as without the plant; a rotation because the untrained readout
  of the cue state at the target layer works in the target's own space); alpha sets the plant's total variance to PLANT
  times the input's on training far points. With PLANT given (0 included), per-point losses are saved (OUT_JSON .npz), the
  held-out R2 of each prediction is reported per range, and a plant that drives the ridge strength to the low end of the
  grid extends the grid downward (the guard stays).
Usage: python cat_premise.py LT LI LOC CENTRE OUT_JSON [PLANT]
"""
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one process per job: BLAS uses every core
    os.environ[v] = os.environ.get("PREMISE_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK", "1")  # PREMISE_THREADS: packed runs
import numpy as np
import pandas as pd
import torch

from cat_train import K, load

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
LT, LI, LOC, CENTRE, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
PLANT = float(sys.argv[6]) if len(sys.argv) > 6 else None
LAMBDAS = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
RANGES = ["written", "<=256", "257-1024", ">1024"]
rng = np.random.default_rng(0)
log = lambda *a: print(f"[premise LT{LT} {LOC}{LI} {CENTRE}]", *a, flush=True)
everything = lambda t, T1: np.ones(len(t), bool)
f32 = np.float32

# ---- tries kept, targets with leave-one-out problem means
meta, _, _, _, _, _, _, index, Zall, _ = load(A / "cache_cue", LT, keep_t=everything)
tri, tt = index["try"].values, index.t.values
T1 = meta.T1.values
is_T1 = tt == T1[tri]
t1_row = np.full(len(meta), -1)
t1_row[tri[is_T1]] = np.flatnonzero(is_T1)
cat, pid, split = meta.cat.values, meta.prompt_id.values, meta.split.values
keep = (t1_row >= 0) & (cat >= 0)  # a state at T1 (not flagged) and an answer
trn_try = keep & (split == "train")
pcode = pd.factorize(pid)[0]


def loo_mean(V):
    """per try: the mean of V over the OTHER kept tries of its problem (zeros when there is none)."""
    s = np.zeros((pcode.max() + 1, V.shape[1]), np.float64)
    np.add.at(s, pcode[keep], V[keep])
    n = np.bincount(pcode[keep], minlength=pcode.max() + 1).astype(f32)
    own = np.where(keep[:, None], V, 0.0)
    return ((s[pcode] - own) / np.maximum(n[pcode] - keep, 1)[:, None]).astype(f32)


def t1_states(St):
    V = np.zeros((len(meta), St.shape[1]), f32)
    V[keep] = St[t1_row[keep]].astype(f32)
    mu, sd = V[trn_try].mean(0), V[trn_try].std(0) + 1e-3
    return np.where(keep[:, None], (V - mu) / sd, 0.0).astype(f32)


Z = t1_states(Zall)
M = loo_mean(Z)
Y = Z - M
del Zall

# ---- candidates rebuilt from the kept tries only
others_of, cands_of, slot_of = {}, {}, np.full(len(meta), -1)
for p, rows in pd.Series(np.arange(len(meta))).groupby(pcode):
    rows = rows.values[keep[rows.values]]
    real = sorted(set(cat[rows]))
    for i in rows:
        o = rows[rows != i]
        cs = [c for c in real if (cat[o] == c).any()]
        others_of[i], cands_of[i] = o, cs
        if cat[i] in cs:
            slot_of[i] = cs.index(cat[i])
scored_try = keep & (slot_of >= 0) & np.array([len(cands_of.get(i, [])) >= 2 for i in range(len(meta))])

# ---- inputs
_, _, _, _, _, _, _, index2, Xall, _ = load(A / f"cache_{LOC}", LI, keep_t=everything)
assert index2.equals(index)
U = t1_states(Xall)  # the untrained readout's anchors live in the input's own space
UM = loo_mean(U)
cand = np.flatnonzero(~is_T1 & keep[tri])
key = pcode[tri[cand]].astype(np.int64) * 100000 + tt[cand]
uk, kinv, kcnt = np.unique(key, return_inverse=True, return_counts=True)
has_peer = kcnt[kinv] > 1
start = tt[cand] == 0
pts = cand[has_peer & ~start]  # fitted and scored
pts0 = cand[has_peer & start]  # the start of the try: scored apart, never fitted
allp = np.concatenate([pts, pts0])
pt_try, pt_t = tri[allp], tt[allp]
X = Xall[allp].astype(f32)
del Xall
trn_pt = split[pt_try] == "train"
fit_mask = trn_pt & (pt_t > 0)
xmu, xsd = X[fit_mask].mean(0), X[fit_mask].std(0) + 1e-3
X = (X - xmu) / xsd

# ---- distance range of every point (the answer's first appearance: reporting and the per-range diagnostics only)
wr = pd.read_parquet(A / "readout/written.parquet").set_index(["prompt_id", "g"])
w = wr.reindex(pd.MultiIndex.from_arrays([pid[pt_try], meta.g.values[pt_try]]))
first = np.where(w.t_written.values >= 0, w.t_written.values, T1[pt_try])
gap = first - pt_t
rng_of = np.select([pt_t == 0, gap <= 0, gap <= 256, gap <= 1024], ["start", "written", "<=256", "257-1024"], ">1024")
longans = w.ans_len.values >= 3

# ---- planted positive control (optional)
plant = None
if PLANT is not None:
    far = rng_of == ">1024"
    alpha = 0.0
    if PLANT > 0:
        assert Y.shape[1] == X.shape[1]
        R = np.linalg.qr(np.random.default_rng(12345).standard_normal((X.shape[1], X.shape[1])))[0].astype(f32)
        S_ = Y[pt_try[far]] @ R.T
        ftr = fit_mask[far]
        alpha = float(np.sqrt(PLANT * X[far][ftr].var(0).sum() / S_[ftr].var(0).sum()))
        X[far] += alpha * S_
        del S_, R
    plant = {"share_of_input_variance": PLANT, "alpha": alpha, "rotation_seed": 12345, "points_planted": int(far.sum()),
             "training_points_planted": int((far & fit_mask).sum())}
    log(f"plant {PLANT:g} of the input variance at {int(far.sum())} far points (alpha {alpha:.4f})")
k2 = pcode[pt_try].astype(np.int64) * 100000 + pt_t
uk2, kinv2 = np.unique(k2, return_inverse=True)
s2 = np.zeros((len(uk2), X.shape[1]), np.float64)
np.add.at(s2, kinv2, X)
n2 = np.bincount(kinv2).astype(f32)
Xc = (X - (s2[kinv2] - X) / np.maximum(n2[kinv2] - 1, 1)[:, None]).astype(f32)  # every point here has a peer
del s2
Xin = Xc if CENTRE == "loo" else X
log(f"{int(keep.sum())} kept tries, {int(scored_try.sum())} scored; {len(pts)} points (+{len(pts0)} at the start); training {int(fit_mask.sum())}")

# ---- ridge: grams per (fold, range), cross terms for the target and 3 within-problem shuffles
tr_idx = np.flatnonzero(fit_mask)
grp = meta.group.values[pt_try]
ug = np.unique(grp[tr_idx])
fold_of = dict(zip(ug, rng.permutation(len(ug)) % 5))
fold = np.full(len(allp), -1)
fold[tr_idx] = [fold_of[g] for g in grp[tr_idx]]
perms = []
for d in range(3):
    perm = np.arange(len(meta))
    for p, rows in pd.Series(np.arange(len(meta))).groupby(pcode):
        r_ = rows.values[keep[rows.values] & (split[rows.values] == "train")]
        perm[r_] = rng.permutation(r_)
    perms.append(perm)
TGT = [Y] + [Y[p_] for p_ in perms]  # 0 = the true target; 1-3 = shuffles
D = X.shape[1]
G = {(f, r): np.zeros((D, D)) for f in range(5) for r in RANGES}
C = {(f, r, k): np.zeros((D, D)) for f in range(5) for r in RANGES for k in range(4)}
for f in range(5):
    for r in RANGES:
        rows = tr_idx[(fold[tr_idx] == f) & (rng_of[tr_idx] == r)]
        for b in range(0, len(rows), 20000):
            rb = rows[b: b + 20000]
            x = Xin[rb].astype(np.float64)
            G[(f, r)] += x.T @ x
            for k in range(4):
                C[(f, r, k)] += x.T @ TGT[k][pt_try[rb]].astype(np.float64)


def gsum(fs, rs, k=None):
    return sum((G[(f, r)] if k is None else C[(f, r, k)]) for f in fs for r in rs)


grid_extended = []


def choose(rs):
    """strength by 5-fold held-out squared error over the given ranges; refuses an end of the grid. The error is
    computed from the grams without the constant sum |y|^2: -2 tr(W'C_f) + tr(W'G_f W). With a plant, a best strength at
    the low end extends the grid downward to 1e-2 (the guard then applies to the extended grid)."""

    def cv_err(lams):
        e = dict.fromkeys(lams, 0.0)
        for f in range(5):
            o = [g for g in range(5) if g != f]
            Go, Co, Gf, Cf = gsum(o, rs), gsum(o, rs, 0), gsum([f], rs), gsum([f], rs, 0)
            for lam in lams:
                W = np.linalg.solve(Go + lam * np.eye(D), Co)
                e[lam] += float(-2 * np.sum(W * Cf) + np.sum(W * (Gf @ W)))
        return e

    err = cv_err(LAMBDAS)
    best = min(err, key=err.get)
    if best == LAMBDAS[0] and PLANT:
        err.update(cv_err([1e1, 1e0, 1e-1, 1e-2]))
        best = min(err, key=err.get)
        grid_extended.append(rs)
        assert best != 1e-2, f"ridge strength at the end of the extended grid for {rs}: {err}"
    else:
        assert best not in (LAMBDAS[0], LAMBDAS[-1]), f"ridge strength at the end of the grid for {rs}: {err}"
    return best, {f"{k:g}": v for k, v in err.items()}


lam, cv = choose(RANGES)
lam_r = {r: choose([r]) for r in RANGES}
log(f"ridge strength {lam:g}; per range {{ {', '.join(f'{r}: {v[0]:g}' for r, v in lam_r.items())} }}")

# ---- predictions: out-of-fold for a sample of scored training points, final maps for checking points
sc_pt = scored_try[pt_try]
fit_rows = rng.choice(np.flatnonzero(fit_mask & sc_pt), min(80000, int((fit_mask & sc_pt).sum())), replace=False)
ev_rows = np.flatnonzero(~trn_pt & sc_pt)


def predict(rows, k, ranges, lam_):
    """[len(rows), D]: target k (0 true, 1-3 shuffles); out-of-fold for training rows."""
    P = np.zeros((len(rows), D), f32)
    for f in [-1] + list(range(5)):
        m = fold[rows] == f
        if not m.any():
            continue
        fs = list(range(5)) if f < 0 else [g for g in range(5) if g != f]
        W = np.linalg.solve(gsum(fs, ranges) + lam_ * np.eye(D), gsum(fs, ranges, k)).astype(f32)
        P[m] = Xin[rows[m]] @ W
    return P


def predictions():
    """(name, out-of-fold predictions for fit_rows, predictions for ev_rows), one row at a time (each is ~2 GB)."""
    yield "trained map", predict(fit_rows, 0, RANGES, lam), predict(ev_rows, 0, RANGES, lam)
    for d in range(3):
        yield f"shuffled targets {d}", predict(fit_rows, d + 1, RANGES, lam), predict(ev_rows, d + 1, RANGES, lam)
    pf, pe = np.zeros((len(fit_rows), D), f32), np.zeros((len(ev_rows), D), f32)
    for r in RANGES:  # the confound check: one map per distance range
        mf, me = rng_of[fit_rows] == r, rng_of[ev_rows] == r
        pf[mf], pe[me] = predict(fit_rows[mf], 0, [r], lam_r[r][0]), predict(ev_rows[me], 0, [r], lam_r[r][0])
    me = rng_of[ev_rows] == "start"  # never fitted: the global map
    pe[me] = predict(ev_rows[me], 0, RANGES, lam)
    yield "map per distance range", pf, pe
    # length check (2026-11-18): the mean training target of each range, no input (out-of-fold for training rows); a
    # gain here comes from which tries reach a range (long tries), not from what their states say
    pf, pe = np.zeros((len(fit_rows), D), f32), np.zeros((len(ev_rows), D), f32)
    for r in RANGES:
        tr_r = tr_idx[rng_of[tr_idx] == r]
        for f in range(5):
            pf[(rng_of[fit_rows] == r) & (fold[fit_rows] == f)] = Y[pt_try[tr_r[fold[tr_r] != f]]].mean(0)
        pe[rng_of[ev_rows] == r] = Y[pt_try[tr_r]].mean(0)
    yield "constant per distance range", pf, pe
    yield "true target", Y[pt_try[fit_rows]], Y[pt_try[ev_rows]]
    yield "untrained readout", Xc[fit_rows], Xc[ev_rows]


# ---- readout scores, both versions
def scores(P, rows, untrained):
    """-> (cosine scores, length-aware scores), each [len(rows), K] (-inf where no candidate)."""
    space, mean = (U, UM) if untrained else (Z, M)
    cs = np.full((len(rows), K), -np.inf, f32)
    ls = np.full((len(rows), K), -np.inf, f32)
    pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
    for i, ix in pd.Series(np.arange(len(rows))).groupby(pt_try[rows]):
        ix = ix.values
        o = others_of[i]
        an = space[o] - mean[i]
        an /= np.linalg.norm(an, axis=1, keepdims=True) + 1e-9
        simc, siml = pn[ix] @ an.T, P[ix] @ an.T
        for k, c in enumerate(cands_of[i]):
            m = cat[o] == c
            cs[ix, k], ls[ix, k] = simc[:, m].mean(1), siml[:, m].mean(1)
    return cs, ls


def arrays(rows):
    i = pt_try[rows]
    lc = np.zeros((len(rows), K), f32)
    mk = np.zeros((len(rows), K), bool)
    for n_, ii in enumerate(i):
        for k, c in enumerate(cands_of[ii]):
            lc[n_, k], mk[n_, k] = np.log((cat[others_of[ii]] == c).sum()), True
    return lc, mk, slot_of[i]


LCf, MKf, Yf = arrays(fit_rows)
LCe, MKe, Ye = arrays(ev_rows)


def fit_pair(S, lc, mk, y, use=True):
    s = torch.tensor(np.where(np.isfinite(S), S, 0.0))
    lc_, mk_, y_ = torch.tensor(lc), torch.tensor(mk), torch.tensor(y)
    par = torch.tensor([0.0, 1.0], requires_grad=True)
    opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")
    f = lambda q: torch.nn.functional.cross_entropy(((q[0] * s if use else 0 * s) + q[1] * lc_).masked_fill(~mk_, -1e9), y_)

    def cl():
        opt.zero_grad()
        l = f(par)
        l.backward()
        return l

    opt.step(cl)
    return par.detach().numpy()


def evaluate(S, par, use=True):
    lg = (par[0] * np.where(np.isfinite(S), S, 0.0) if use else 0.0) + par[1] * LCe
    lg = np.where(MKe, lg, -1e9)
    lg = lg - lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    ar = np.arange(len(ev_rows))
    credit = lambda x: ((x == x.max(1, keepdims=True))[ar, Ye] / (x == x.max(1, keepdims=True)).sum(1)).astype(f32)  # a tie: 1 / (number tied)
    return -lp[ar, Ye], credit(lg), credit(np.where(MKe, np.where(np.isfinite(S), S, -1e9), -1e9))


rf, re_ = rng_of[fit_rows], rng_of[ev_rows]
results, r2 = {}, {}
Yev = Y[pt_try[ev_rows]] if PLANT is not None else None
for name, pf, pe in predictions():
    u = name == "untrained readout"
    if PLANT is not None and not u:  # held-out R2 of the prediction of the target, per range and answer set
        for ln, lm in (("all answers", np.ones(len(ev_rows), bool)), ("answers of 3+ characters", longans[ev_rows])):
            for r in ["start"] + RANGES:
                sel = lm & (re_ == r)
                if sel.sum() >= 30:
                    yy = Yev[sel]
                    r2.setdefault(name, {})[f"{ln} | {r}"] = round(1 - float(((pe[sel] - yy) ** 2).sum() / ((yy - yy.mean(0)) ** 2).sum()), 5)
    cf, lf = scores(pf, fit_rows, u)
    ce, le = scores(pe, ev_rows, u)
    del pf, pe
    # version 1: cosine score, numbers per range (start points are never fitted: their numbers come from all ranges)
    L1, A1, S1, C1 = (np.zeros(len(ev_rows), f32) for _ in range(4))
    pairs = {}
    for r in ["start"] + RANGES:
        mf, me = (np.isin(rf, RANGES) if r == "start" else rf == r), re_ == r
        par, pc = fit_pair(cf[mf], LCf[mf], MKf[mf], Yf[mf]), fit_pair(cf[mf], LCf[mf], MKf[mf], Yf[mf], use=False)
        l_, a_, s_ = evaluate(ce, par)
        lc_, ac_, _ = evaluate(ce, pc, use=False)
        L1[me], A1[me], S1[me], C1[me] = (l_ - lc_)[me], a_[me], s_[me], ac_[me]
        pairs[r] = par.tolist()
    # version 2: length-aware score, one pair for every point
    par2, pc2 = fit_pair(lf, LCf, MKf, Yf), fit_pair(lf, LCf, MKf, Yf, use=False)
    l2, a2, s2_ = evaluate(le, par2)
    lc2, ac2, _ = evaluate(le, pc2, use=False)
    results[name] = {"cosine, numbers per range": (L1, A1, S1, C1), "length-aware, one pair": (l2 - lc2, a2, s2_, ac2),
                     "pairs": {"cosine, numbers per range": pairs, "length-aware, one pair": par2.tolist()}}
    log(f"scored: {name}")
sh = [results.pop(f"shuffled targets {d}") for d in range(3)]
results["shuffled targets (3 averaged)"] = {v: tuple(np.mean([s_[v][j] for s_ in sh], 0) for j in range(4)) for v in ("cosine, numbers per range", "length-aware, one pair")}
results["shuffled targets (3 averaged)"]["pairs"] = [x["pairs"] for x in sh]

# ---- report
eg = meta.group.values[pt_try[ev_rows]]
ugr = np.unique(eg)
gi = np.searchsorted(ugr, eg)
B = rng.integers(len(ugr), size=(1000, len(ugr)))
chance = 1.0 / MKe.sum(1)


def ci(x, sel):
    s_ = np.bincount(gi[sel], weights=x[sel], minlength=len(ugr))
    c_ = np.bincount(gi[sel], minlength=len(ugr)).astype(float)
    m = s_[B].sum(1) / np.maximum(c_[B].sum(1), 1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


report = {"target_layer": LT, "input": f"{LOC} layer {LI}", "centre": CENTRE, "ridge": {"strength": lam, "cv_error": cv,
          "per_range": {r: v[0] for r, v in lam_r.items()}}, "fitted_numbers": {k: v["pairs"] for k, v in results.items()}, "rows": {}}
if PLANT is not None:
    report.update(plant=plant, r2_heldout=r2, ridge_grid_extended=[list(x) for x in grid_extended])
    np.savez(OUT.with_suffix(".npz"), key=pcode[pt_try[ev_rows]].astype(np.int64) * 100000 + pt_t[ev_rows], group=eg, range=re_,
             long=longans[ev_rows], **{f"L|{n}|{ver}": v[ver][0] for n, v in results.items() for ver in ("cosine, numbers per range", "length-aware, one pair")})
for ln, lm in (("all answers", np.ones(len(ev_rows), bool)), ("answers of 3+ characters", longans[ev_rows])):
    for r in ["start"] + RANGES + ["all but start"]:
        sel = lm & ((re_ == r) if r != "all but start" else (re_ != "start"))
        if sel.sum() < 30:
            continue
        cell = {"points": int(sel.sum()), "chance": round(float(chance[sel].mean()), 4)}
        for name, v in results.items():
            for ver in ("cosine, numbers per range", "length-aware, one pair"):
                L, acc, sacc, cacc = v[ver]
                cell.setdefault(ver, {})[name] = {"loss_change_vs_counts": round(float(L[sel].mean()), 4), "ci95": ci(L, sel),
                                                   "accuracy": round(float(acc[sel].mean()), 4), "score_only_accuracy": round(float(sacc[sel].mean()), 4)}
                cell[ver]["majority accuracy"] = round(float(cacc[sel].mean()), 4)
        for ver in ("cosine, numbers per range", "length-aware, one pair"):
            d = results["trained map"][ver][0] - results["untrained readout"][ver][0]
            cell[ver]["trained minus untrained"] = {"mean": round(float(d[sel].mean()), 4), "ci95": ci(d, sel)}
        report["rows"][f"{ln} | {r}"] = cell
        c = cell["cosine, numbers per range"]
        log(f"{ln} | {r} ({cell['points']}): loss change vs counts (cosine, per range) trained {c['trained map']['loss_change_vs_counts']:+.4f} "
            f"{c['trained map']['ci95']}, untrained {c['untrained readout']['loss_change_vs_counts']:+.4f}, per-range map "
            f"{c['map per distance range']['loss_change_vs_counts']:+.4f}, shuffled {c['shuffled targets (3 averaged)']['loss_change_vs_counts']:+.4f}, "
            f"true target {c['true target']['loss_change_vs_counts']:+.4f}; length-aware trained "
            f"{cell['length-aware, one pair']['trained map']['loss_change_vs_counts']:+.4f}")
OUT.write_text(json.dumps(report, indent=1))
