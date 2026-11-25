"""Step 1 tuning (Kaden, 2026-11-18: "Yes to both, go ahead with step 1."): the premise check's recipe (cat_premise.py,
left unchanged) with the two tuning settings the audit ranked highest, scored also on the competition value test.
Approved choices (rethink reply of 2026-11-18 and the answer to the side agent's note on resolution):
  1. inputs: cue state layer 32, ordinary state layers 16 and 32, all centred; target = the cue state at layer 32 at T1;
  2. ridge strength chosen two ways: squared error (as cat_premise.py) and the readout's loss on out-of-fold training
     predictions; same grid and extension rule; both reported;
  3. input window: the single point, or the mean of the point and up to three earlier points (768 tokens back);
  4. data: the pool's checking problems for category loss, the competition set (no problem shared with the pool) for the
     value-change score; the old set left out (irregular points);
  5. one cosine readout pair over all distances for the value score, fitted on the pool's training problems;
  6. value = forecast shares times grades (grade of an answer = mean first-answer grade of the OTHER tries that gave it);
  7. competition spans of 1,024 tokens (primary far out) and of 256 tokens beside, comparators paired on the same spans;
  8. positive control for category loss: the end-state plant at 0.1% of the input variance on every arm.
Everything else is cat_premise.py (docstring there), with these additions:
  WINDOW = number of points averaged (1 = cat_premise.py exactly): members are the point and the same try's points 256 k
    tokens earlier (k < WINDOW) with t > 0 (the competition set has no t = 0 point); the window is built from standardized
    states before centring, and centring uses the other kept tries' windows at the same t. Points at t = 0 stay themselves.
  PLANT with a window: alpha * R y_i is added at far points before windowing (a window member farther from the answer is
    also far, so a far point's window carries the whole plant; a nearer point whose window reaches far points carries a
    part); alpha sets the plant's variance to PLANT times the WINDOWED input's variance on training far points.
  Ridge by readout loss: for each strength, out-of-fold predictions of the sampled training points, cosine scores, one
    (a, beta) fitted on them, mean cross-entropy over those points; the lowest wins. Grid: the squared-error grid plus
    1e9, 1e10 and the infinite-strength limit (map = the input-target cross-products; the cosine readout ignores length);
    with a plant, a best strength at 1e2 extends downward as for squared error. No stop at an end: the end is reported.
  Rows added: "trained map, ridge by readout loss" and its 3 shuffles. Readout version added: "cosine, one pair".
  Competition values (PLANT = 0 only; OUT_JSON .values.parquet): the maps refit on all training folds, applied to
    competition inputs standardized with the pool's statistics, windowed the same way, centred by the OTHER measured tries
    with an answer at the same t (every measured try is valued, with or without an answer; its own answer is never used);
    anchors = the problem's other tries with an answer (cue state at T1, pool T1 statistics, centred by their mean without
    the valued try); candidates = their answers; V = sum_c softmax(a * score_c + beta * log count_c) * grade_c over real
    candidates (no options for 'an answer no other try gave' or 'no answer'); V undefined without a centring peer or a
    candidate. Values for the trained map (both strengths) and the untrained readout.
Usage: python cat_tune.py LT LI LOC CENTRE WINDOW OUT_JSON PLANT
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
CACHES = Path(os.environ.get("TUNE_CACHE_ROOT", A))  # a smoke run points this at a folder with a few linked shards
LT, LI, LOC, CENTRE, WINDOW, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), Path(sys.argv[6])
PLANT = float(sys.argv[7])
LAMBDAS = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
RO_GRID = LAMBDAS + [1e9, 1e10, np.inf]
RANGES = ["written", "<=256", "257-1024", ">1024"]
VERS = ("cosine, numbers per range", "length-aware, one pair", "cosine, one pair")
rng = np.random.default_rng(0)
log = lambda *a: print(f"[tune LT{LT} {LOC}{LI} {CENTRE} w{WINDOW} p{PLANT:g}]", *a, flush=True)
everything = lambda t, T1: np.ones(len(t), bool)
f32 = np.float32

# ---- tries kept, targets with leave-one-out problem means
meta, _, _, _, _, _, _, index, Zall, _ = load(CACHES / "cache_cue", LT, keep_t=everything)
tri, tt = index["try"].values, index.t.values
T1 = meta.T1.values
is_T1 = tt == T1[tri]
t1_row = np.full(len(meta), -1)
t1_row[tri[is_T1]] = np.flatnonzero(is_T1)
cat, pid, split = meta.cat.values, meta.prompt_id.values, meta.split.values
keep = (t1_row >= 0) & (cat >= 0)  # a state at T1 (not flagged) and an answer
trn_try = keep & (split == "train")
pcode = pd.factorize(pid)[0]


def loo_mean_g(V, kp, pc):
    """per row: the mean of V over the OTHER kept rows of its group pc (zeros when there is none)."""
    s = np.zeros((pc.max() + 1, V.shape[1]), np.float64)
    np.add.at(s, pc[kp], V[kp])
    n = np.bincount(pc[kp], minlength=pc.max() + 1).astype(f32)
    own = np.where(kp[:, None], V, 0.0)
    return ((s[pc] - own) / np.maximum(n[pc] - kp, 1)[:, None]).astype(f32)


loo_mean = lambda V: loo_mean_g(V, keep, pcode)


def t1_states(St):
    V = np.zeros((len(meta), St.shape[1]), f32)
    V[keep] = St[t1_row[keep]].astype(f32)
    mu, sd = V[trn_try].mean(0), V[trn_try].std(0) + 1e-3
    return np.where(keep[:, None], (V - mu) / sd, 0.0).astype(f32), mu, sd


Z, mu_z, sd_z = t1_states(Zall)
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
_, _, _, _, _, _, _, index2, Xall, _ = load(CACHES / f"cache_{LOC}", LI, keep_t=everything)
assert index2.equals(index)
U, mu_u, sd_u = t1_states(Xall)  # the untrained readout's anchors live in the input's own space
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


def window_rows(trys, ts):
    """rows (into these arrays) of the window members of every row: k = 0 is the row itself; k >= 1 the same try's
    point 256 k tokens earlier when that point exists and has t > 0 (-1 otherwise)."""
    wk = trys.astype(np.int64) * 1000 + ts // 256
    order = np.argsort(wk, kind="stable")
    sk = wk[order]
    out = [np.arange(len(ts))]
    for k in range(1, WINDOW):
        q = wk - k
        pos = np.minimum(np.searchsorted(sk, q), len(sk) - 1)
        out.append(np.where((sk[pos] == q) & (ts - 256 * k > 0), order[pos], -1))
    return out


def window(V, wr):
    if WINDOW == 1:
        return V
    out, n = V.astype(f32).copy(), np.ones(len(V), f32)
    for r in wr[1:]:
        m = r >= 0
        out[m] += V[r[m]]
        n += m
    return out / n[:, None]


WR = window_rows(pt_try, pt_t)
X = window(X, WR)

# ---- distance range of every point (the answer's first appearance: reporting and the per-range diagnostics only)
wr = pd.read_parquet(A / "readout/written.parquet").set_index(["prompt_id", "g"])
w = wr.reindex(pd.MultiIndex.from_arrays([pid[pt_try], meta.g.values[pt_try]]))
first = np.where(w.t_written.values >= 0, w.t_written.values, T1[pt_try])
gap = first - pt_t
rng_of = np.select([pt_t == 0, gap <= 0, gap <= 256, gap <= 1024], ["start", "written", "<=256", "257-1024"], ">1024")
longans = w.ans_len.values >= 3

# ---- planted positive control
far = rng_of == ">1024"
frac = window(far[:, None].astype(f32), WR)[:, 0]  # share of the window's members that carry the plant
alpha = 0.0
if PLANT > 0:
    assert Y.shape[1] == X.shape[1]
    R = np.linalg.qr(np.random.default_rng(12345).standard_normal((X.shape[1], X.shape[1])))[0].astype(f32)
    S_ = Y[pt_try[far]] @ R.T
    ftr = fit_mask[far]
    alpha = float(np.sqrt(PLANT * X[far][ftr].var(0).sum() / S_[ftr].var(0).sum()))
    pl = np.flatnonzero(frac > 0)
    if WINDOW > 1:  # one product over every planted row (with WINDOW = 1 these are the far rows: S_ as in cat_premise.py)
        S_ = Y[pt_try[pl]] @ R.T
    X[pl] += alpha * frac[pl, None] * S_
    del S_, R
plant = {"share_of_input_variance": PLANT, "alpha": alpha, "rotation_seed": 12345, "points_planted": int((frac > 0).sum()),
         "far_points": int(far.sum()), "training_points_planted": int(((frac > 0) & fit_mask).sum())}
log(f"plant {PLANT:g} of the (windowed) input variance at {int((frac > 0).sum())} points (alpha {alpha:.4f})")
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
    """strength by 5-fold held-out squared error over the given ranges; refuses an end of the grid (cat_premise.py)."""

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

sc_pt = scored_try[pt_try]
fit_rows = rng.choice(np.flatnonzero(fit_mask & sc_pt), min(80000, int((fit_mask & sc_pt).sum())), replace=False)
ev_rows = np.flatnonzero(~trn_pt & sc_pt)


def solve(fs, ranges, k, lam_):
    """the map from the training folds fs; infinite strength = the cross-products alone (direction of the limit)."""
    Cs = gsum(fs, ranges, k)
    return (Cs if np.isinf(lam_) else np.linalg.solve(gsum(fs, ranges) + lam_ * np.eye(D), Cs)).astype(f32)


def predict(rows, k, ranges, lam_):
    """[len(rows), D]: target k (0 true, 1-3 shuffles); out-of-fold for training rows."""
    P = np.zeros((len(rows), D), f32)
    for f in [-1] + list(range(5)):
        m = fold[rows] == f
        if not m.any():
            continue
        fs = list(range(5)) if f < 0 else [g for g in range(5) if g != f]
        P[m] = Xin[rows[m]] @ solve(fs, ranges, k, lam_)
    return P


# ---- readout scores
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


def row_loss(S, lc, mk, y, par):
    lg = np.where(mk, par[0] * np.where(np.isfinite(S), S, 0.0) + par[1] * lc, -1e9)
    lg = lg - lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y]


rf = rng_of[fit_rows]
ro_curve = {}


def ro_eval(lams):
    for lam_ in lams:
        cf_, _ = scores(predict(fit_rows, 0, RANGES, lam_), fit_rows, False)
        par_ = fit_pair(cf_, LCf, MKf, Yf)
        l_ = row_loss(cf_, LCf, MKf, Yf, par_)
        ro_curve[lam_] = {"loss": float(l_.mean()), "per range": {r: float(l_[rf == r].mean()) for r in RANGES}, "pair": par_.tolist()}
        log(f"readout loss at strength {lam_:g}: {ro_curve[lam_]['loss']:.5f} (far {ro_curve[lam_]['per range']['>1024']:.5f})")


ro_eval(RO_GRID)
lam_ro = min(ro_curve, key=lambda l: ro_curve[l]["loss"])
ro_extended = False
if lam_ro == LAMBDAS[0] and PLANT:
    ro_eval([1e1, 1e0, 1e-1, 1e-2])
    lam_ro, ro_extended = min(ro_curve, key=lambda l: ro_curve[l]["loss"]), True
lams_sorted = sorted(ro_curve)
ro_at_end = lam_ro in (lams_sorted[0], lams_sorted[-1])
log(f"ridge strength by readout loss {lam_ro:g} (squared error chose {lam:g}){'; AT AN END OF THE GRID' if ro_at_end else ''}")


# ---- predictions: out-of-fold for a sample of scored training points, final maps for checking points
def predictions():
    """(name, out-of-fold predictions for fit_rows, predictions for ev_rows), one row at a time (each is ~2 GB)."""
    yield "trained map", predict(fit_rows, 0, RANGES, lam), predict(ev_rows, 0, RANGES, lam)
    for d in range(3):
        yield f"shuffled targets {d}", predict(fit_rows, d + 1, RANGES, lam), predict(ev_rows, d + 1, RANGES, lam)
    yield "trained map, ridge by readout loss", predict(fit_rows, 0, RANGES, lam_ro), predict(ev_rows, 0, RANGES, lam_ro)
    for d in range(3):
        yield f"shuffled targets {d}, ridge by readout loss", predict(fit_rows, d + 1, RANGES, lam_ro), predict(ev_rows, d + 1, RANGES, lam_ro)
    pf, pe = np.zeros((len(fit_rows), D), f32), np.zeros((len(ev_rows), D), f32)
    for r in RANGES:  # the confound check: one map per distance range
        mf, me = rng_of[fit_rows] == r, rng_of[ev_rows] == r
        pf[mf], pe[me] = predict(fit_rows[mf], 0, [r], lam_r[r][0]), predict(ev_rows[me], 0, [r], lam_r[r][0])
    me = rng_of[ev_rows] == "start"  # never fitted: the global map
    pe[me] = predict(ev_rows[me], 0, RANGES, lam)
    yield "map per distance range", pf, pe
    pf, pe = np.zeros((len(fit_rows), D), f32), np.zeros((len(ev_rows), D), f32)
    for r in RANGES:  # length check: the mean training target of each range, no input
        tr_r = tr_idx[rng_of[tr_idx] == r]
        for f in range(5):
            pf[(rng_of[fit_rows] == r) & (fold[fit_rows] == f)] = Y[pt_try[tr_r[fold[tr_r] != f]]].mean(0)
        pe[rng_of[ev_rows] == r] = Y[pt_try[tr_r]].mean(0)
    yield "constant per distance range", pf, pe
    yield "true target", Y[pt_try[fit_rows]], Y[pt_try[ev_rows]]
    yield "untrained readout", Xc[fit_rows], Xc[ev_rows]


def evaluate(S, par, use=True):
    lg = (par[0] * np.where(np.isfinite(S), S, 0.0) if use else 0.0) + par[1] * LCe
    lg = np.where(MKe, lg, -1e9)
    lg = lg - lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    ar = np.arange(len(ev_rows))
    credit = lambda x: ((x == x.max(1, keepdims=True))[ar, Ye] / (x == x.max(1, keepdims=True)).sum(1)).astype(f32)  # a tie: 1 / (number tied)
    return -lp[ar, Ye], credit(lg), credit(np.where(MKe, np.where(np.isfinite(S), S, -1e9), -1e9))


re_ = rng_of[ev_rows]
results, r2 = {}, {}
Yev = Y[pt_try[ev_rows]]
for name, pf, pe in predictions():
    u = name == "untrained readout"
    if not u:  # held-out R2 of the prediction of the target, per range and answer set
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
    # version 3: cosine score, one pair for every point (the value test's readout: no stage knowledge)
    par3, pc3 = fit_pair(cf, LCf, MKf, Yf), fit_pair(cf, LCf, MKf, Yf, use=False)
    l3, a3, s3_ = evaluate(ce, par3)
    lc3, ac3, _ = evaluate(ce, pc3, use=False)
    results[name] = {VERS[0]: (L1, A1, S1, C1), VERS[1]: (l2 - lc2, a2, s2_, ac2), VERS[2]: (l3 - lc3, a3, s3_, ac3),
                     "pairs": {VERS[0]: pairs, VERS[1]: par2.tolist(), VERS[2]: par3.tolist()}}
    log(f"scored: {name}")
for sfx in ("", ", ridge by readout loss"):
    sh = [results.pop(f"shuffled targets {d}{sfx}") for d in range(3)]
    results[f"shuffled targets (3 averaged){sfx}"] = {v: tuple(np.mean([s_[v][j] for s_ in sh], 0) for j in range(4)) for v in VERS}
    results[f"shuffled targets (3 averaged){sfx}"]["pairs"] = [x["pairs"] for x in sh]

# ---- competition values (PLANT = 0 only)
values_note = None
if PLANT == 0:
    from anscat_common import LAYERS
    from cat_fc_values import load_test_points

    T = load_test_points("comp")
    Pc, cm, AN, an = T["P"], T["meta"], T["AN"], T["an"]
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(cm.prompt_id, cm.g, cm.cat)}
    y_of = {(p, int(g)): float(y) for p, g, y in zip(cm.prompt_id, cm.g, cm.y1)}
    ccat = np.array([cat_of.get((p, int(g)), -1) for p, g in zip(an.prompt_id, an.g)])
    cgr = np.array([y_of.get((p, int(g)), np.nan) for p, g in zip(an.prompt_id, an.g)])
    ck = ccat >= 0
    cp = pd.factorize(an.prompt_id.values)[0]
    lt_, li_ = LAYERS.index(LT), LAYERS.index(LI)
    Zc = np.zeros((len(an), D), f32)
    Zc[ck] = (AN[ck, 1, lt_].astype(f32) - mu_z) / sd_z  # anchors file: [tries, ordinary / cue, layer, D]
    Mc = loo_mean_g(Zc, ck, cp)
    Uc = np.zeros((len(an), D), f32)
    Uc[ck] = (AN[ck, 1 if LOC == "cue" else 0, li_].astype(f32) - mu_u) / sd_u
    UMc = loo_mean_g(Uc, ck, cp)
    oth, cnd, cnt_, grd = {}, {}, {}, {}
    for _, rows in pd.Series(np.arange(len(an))).groupby(cp):
        rows = rows.values
        for i in rows:
            o = rows[(rows != i) & ck[rows]]
            cs = sorted(set(ccat[o]))
            oth[i], cnd[i] = o, cs
            cnt_[i] = np.array([(ccat[o] == c).sum() for c in cs], f32)
            grd[i] = np.array([cgr[o][ccat[o] == c].mean() for c in cs], np.float64)
    row_of = {(p, int(g)): i for i, (p, g) in enumerate(zip(an.prompt_id, an.g))}
    ptry_c = np.array([row_of[(p, int(g))] for p, g in zip(Pc.prompt_id, Pc.g)])
    tc = Pc.t.values.astype(np.int64)
    Xs = (np.asarray(T["S"][LOC][:, li_]).astype(f32) - xmu) / xsd
    Xs = window(Xs, window_rows(ptry_c, tc))
    kc = cp[ptry_c].astype(np.int64) * 100000 + tc
    _, kinv_c = np.unique(kc, return_inverse=True)
    own = ck[ptry_c]
    s_c = np.zeros((kinv_c.max() + 1, D), np.float64)
    np.add.at(s_c, kinv_c[own], Xs[own])
    n_c = np.bincount(kinv_c[own], minlength=kinv_c.max() + 1)
    peers = n_c[kinv_c] - own
    Xcc = (Xs - (s_c[kinv_c] - np.where(own[:, None], Xs, 0.0)) / np.maximum(peers, 1)[:, None]).astype(f32)
    okc = (peers >= 1) & np.array([len(cnd[i]) >= 1 for i in ptry_c])
    Xin_c = Xcc if CENTRE == "loo" else Xs

    def comp_values(Pm, untrained, par):
        space, mean = (Uc, UMc) if untrained else (Zc, Mc)
        V = np.full(len(Pc), np.nan)
        pn = Pm / (np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-9)
        for i, ix in pd.Series(np.flatnonzero(okc)).groupby(ptry_c[okc]):
            ix, o = ix.values, oth[i]
            a_ = space[o] - mean[i]
            a_ /= np.linalg.norm(a_, axis=1, keepdims=True) + 1e-9
            sim = pn[ix] @ a_.T
            sc = np.stack([sim[:, ccat[o] == c].mean(1) for c in cnd[i]], 1)
            lg = par[0] * sc + par[1] * np.log(cnt_[i])[None]
            lg = lg - lg.max(1, keepdims=True)
            pr = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
            V[ix] = pr @ grd[i]
        return V

    full = list(range(5))
    vals = pd.DataFrame({"trace_id": Pc.trace_id.values, "t": tc})
    vals["V_trained"] = comp_values(Xin_c @ solve(full, RANGES, 0, lam), False, results["trained map"]["pairs"][VERS[2]])
    vals["V_trained_ro"] = comp_values(Xin_c @ solve(full, RANGES, 0, lam_ro), False, results["trained map, ridge by readout loss"]["pairs"][VERS[2]])
    vals["V_untrained"] = comp_values(Xcc, True, results["untrained readout"]["pairs"][VERS[2]])
    vals.to_parquet(OUT.with_suffix(".values.parquet"))
    values_note = {"points": int(len(Pc)), "valued": int(okc.sum()), "no centring peer": int((peers < 1).sum()),
                   "no candidate": int((peers >= 1).sum() - okc.sum())}
    log(f"competition values: {values_note}")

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


report = {"target_layer": LT, "input": f"{LOC} layer {LI}", "centre": CENTRE, "window": WINDOW,
          "ridge": {"strength": lam, "cv_error": cv, "per_range": {r: v[0] for r, v in lam_r.items()}},
          "ridge_by_readout_loss": {"strength": lam_ro, "at_an_end": bool(ro_at_end), "extended_down": ro_extended,
                                    "curve": {f"{k:g}": v for k, v in sorted(ro_curve.items())}},
          "fitted_numbers": {k: v["pairs"] for k, v in results.items()}, "plant": plant, "r2_heldout": r2,
          "ridge_grid_extended": [list(x) for x in grid_extended], "competition_values": values_note, "rows": {}}
np.savez(OUT.with_suffix(".npz"), key=pcode[pt_try[ev_rows]].astype(np.int64) * 100000 + pt_t[ev_rows], group=eg, range=re_,
         long=longans[ev_rows], **{f"L|{n}|{ver}": v[ver][0] for n, v in results.items() for ver in VERS})
for ln, lm in (("all answers", np.ones(len(ev_rows), bool)), ("answers of 3+ characters", longans[ev_rows])):
    for r in ["start"] + RANGES + ["all but start"]:
        sel = lm & ((re_ == r) if r != "all but start" else (re_ != "start"))
        if sel.sum() < 30:
            continue
        cell = {"points": int(sel.sum()), "chance": round(float(chance[sel].mean()), 4)}
        for name, v in results.items():
            for ver in VERS:
                L, acc, sacc, cacc = v[ver]
                cell.setdefault(ver, {})[name] = {"loss_change_vs_counts": round(float(L[sel].mean()), 4), "ci95": ci(L, sel),
                                                   "accuracy": round(float(acc[sel].mean()), 4), "score_only_accuracy": round(float(sacc[sel].mean()), 4)}
                cell[ver]["majority accuracy"] = round(float(cacc[sel].mean()), 4)
        for ver in VERS:
            for tm in ("trained map", "trained map, ridge by readout loss"):
                d = results[tm][ver][0] - results["untrained readout"][ver][0]
                cell[ver][f"{tm} minus untrained"] = {"mean": round(float(d[sel].mean()), 4), "ci95": ci(d, sel)}
        report["rows"][f"{ln} | {r}"] = cell
        c = cell[VERS[2]]
        log(f"{ln} | {r} ({cell['points']}): loss change vs counts (cosine, one pair) trained {c['trained map']['loss_change_vs_counts']:+.4f} "
            f"{c['trained map']['ci95']}, by readout loss {c['trained map, ridge by readout loss']['loss_change_vs_counts']:+.4f} "
            f"{c['trained map, ridge by readout loss']['ci95']}, untrained {c['untrained readout']['loss_change_vs_counts']:+.4f}, "
            f"shuffled {c['shuffled targets (3 averaged)']['loss_change_vs_counts']:+.4f}, true target {c['true target']['loss_change_vs_counts']:+.4f}")
OUT.write_text(json.dumps(report, indent=1))
