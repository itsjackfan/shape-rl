"""Continuation reference on the competition set (Kaden, 2026-11-18: "Yes go ahead"), beside the premise check's maps.
How well do the answers of the 8 continuations sampled from a point forecast the try's own eventual first answer far before
it is written, and how do the premise check's linear maps (trained on the pool) do on the same points? The continuation
forecast bounds what a reader of the state could gain; it does not show that the state holds the information.
Points: competition points (points256r: every 256 tokens before T1 of 4 measured tries per problem) of scored tries (own
  first answer among the answers of the problem's other tries, 2+ candidates; tries = the 8 per problem with an answer)
  that have another measured try at the same t.
Continuation forecast: share_c = the share of the point's continuations whose first answer falls in candidate c (the
  categories' equivalence rule: anscat_common norm_ans, then same); no answer or another answer counts for none.
Maps (as cat_premise.py: target = the cue state at T1 at layer LT, input = LOC at layer LI, CENTRE none / loo): refit on
  ALL the pool's training points with the ridge strength the premise check chose, applied to competition inputs
  standardized with the pool's training point statistics and centred (loo) by the other measured competition tries at the
  same t; anchors = competition T1 states standardized with the pool's training T1 statistics, centred by the mean of the
  problem's OTHER tries. Also the untrained readout (centred input against the T1 states in the input's own space) and the
  true target (the ceiling).
Readout: score_c as cat_premise.py (cosine; length-aware) or share_c; logits a * score + beta * log count over real
  candidates; (a, beta) and the counts-only beta fit two-fold over competition problems: version "per range" (one pair per
  distance range) and version "one pair" (one pair for every point).
Measures by distance range and answer set: loss change against counts (negative = better), accuracy with tie credit,
  score-only accuracy, majority accuracy; 95% intervals from resampling problems; each map minus the continuation
  forecast, paired per point.
Usage: python cat_contref.py LT LI LOC CENTRE OUT_JSON
"""
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = os.environ.get("PREMISE_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK", "1")
import numpy as np
import pandas as pd
import torch

from anscat_common import LAYERS, norm_ans, same
from cat_fc_values import load_test_points
from cat_train import K, load

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
LT, LI, LOC, CENTRE, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
RANGES = ["written", "<=256", "257-1024", ">1024"]
VERS = ("per range", "one pair")
f32 = np.float32
everything = lambda t, T1: np.ones(len(t), bool)
log = lambda *a: print(f"[contref LT{LT} {LOC}{LI} {CENTRE}]", *a, flush=True)


def loo_mean(V, keep, pc):
    """per row: the mean of V over the OTHER kept rows of its problem (zeros when there is none)."""
    s = np.zeros((pc.max() + 1, V.shape[1]))
    np.add.at(s, pc[keep], V[keep])
    n = np.bincount(pc[keep], minlength=pc.max() + 1).astype(f32)
    own = np.where(keep[:, None], V, 0.0)
    return ((s[pc] - own) / np.maximum(n[pc] - keep, 1)[:, None]).astype(f32)


def centre_same_t(Xs, rows, keys):
    """rows of Xs minus the mean of the other rows with the same key; -> (centred rows, has a peer)."""
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    s = np.zeros((inv.max() + 1, Xs.shape[1]))
    np.add.at(s, inv, Xs[rows])
    return (Xs[rows] - (s[inv] - Xs[rows]) / np.maximum(cnt[inv] - 1, 1)[:, None]).astype(f32), cnt[inv] > 1


# ---- pool: statistics and the map (premise recipe on all training points, the strength the premise check chose)
lam = json.loads((A / f"readout/premise/LT{LT}_{LOC}{LI}_{CENTRE}.json").read_text())["ridge"]["strength"]
meta, _, _, _, _, _, _, index, Zall, _ = load(A / "cache_cue", LT, keep_t=everything)
tri, tt = index["try"].values, index.t.values
is_T1 = tt == meta.T1.values[tri]
t1_row = np.full(len(meta), -1)
t1_row[tri[is_T1]] = np.flatnonzero(is_T1)
keep = (t1_row >= 0) & (meta.cat.values >= 0)
trn_try = keep & (meta.split.values == "train")
pcode = pd.factorize(meta.prompt_id.values)[0]
stats = lambda St: (St[t1_row[trn_try]].astype(f32).mean(0), St[t1_row[trn_try]].astype(f32).std(0) + 1e-3)
mu_z, sd_z = stats(Zall)
Z = np.zeros((len(meta), Zall.shape[1]), f32)
Z[keep] = (Zall[t1_row[keep]].astype(f32) - mu_z) / sd_z
Y = Z - loo_mean(Z, keep, pcode)
del Zall, Z
_, _, _, _, _, _, _, index2, Xall, _ = load(A / f"cache_{LOC}", LI, keep_t=everything)
assert index2.equals(index)
mu_u, sd_u = stats(Xall)
cand = np.flatnonzero(~is_T1 & keep[tri] & (tt > 0))
_, kinv, kcnt = np.unique(pcode[tri[cand]].astype(np.int64) * 100000 + tt[cand], return_inverse=True, return_counts=True)
pts = cand[kcnt[kinv] > 1]
pt_try = tri[pts]
trn = meta.split.values[pt_try] == "train"
X = Xall[pts].astype(f32)
del Xall
xmu, xsd = X[trn].mean(0), X[trn].std(0) + 1e-3
X = (X - xmu) / xsd
if CENTRE == "loo":
    X, _ = centre_same_t(X, np.arange(len(pts)), pcode[pt_try].astype(np.int64) * 100000 + tt[pts])
D = X.shape[1]
G, C = np.zeros((D, D)), np.zeros((D, Y.shape[1]))
tr = np.flatnonzero(trn)
for b in range(0, len(tr), 20000):
    x = X[tr[b: b + 20000]].astype(np.float64)
    G += x.T @ x
    C += x.T @ Y[pt_try[tr[b: b + 20000]]].astype(np.float64)
W = np.linalg.solve(G + lam * np.eye(D), C).astype(f32)
log(f"pool map refit on {len(tr)} training points, ridge strength {lam:g}")
del X, G, C, Y

# ---- competition tries, anchors, candidates
T = load_test_points("comp")
P, cm, AN, an = T["P"], T["meta"], T["AN"], T["an"]
cat_of = {(p, int(g)): int(c) for p, g, c in zip(cm.prompt_id, cm.g, cm.cat)}
ans_of = {(p, int(g)): a for p, g, a in zip(cm.prompt_id, cm.g, cm.ans)}
ccat = np.array([cat_of.get((p, int(g)), -1) for p, g in zip(an.prompt_id, an.g)])
ck = ccat >= 0
cp = pd.factorize(an.prompt_id.values)[0]
lt_, li_ = LAYERS.index(LT), LAYERS.index(LI)
Zc = np.zeros((len(an), D), f32)
Zc[ck] = (AN[ck, 1, lt_].astype(f32) - mu_z) / sd_z  # the cue state at T1 (anchors file: [tries, ordinary / cue, layer, D])
Mc = loo_mean(Zc, ck, cp)
Uc = np.zeros((len(an), D), f32)
Uc[ck] = (AN[ck, 1 if LOC == "cue" else 0, li_].astype(f32) - mu_u) / sd_u
UMc = loo_mean(Uc, ck, cp)
others, cands, slot = {}, {}, np.full(len(an), -1)
for _, rows in pd.Series(np.arange(len(an))).groupby(cp):
    rows = rows.values[ck[rows.values]]
    for i in rows:
        o = rows[rows != i]
        others[i], cands[i] = o, sorted(set(ccat[o]))
        if ccat[i] in cands[i]:
            slot[i] = cands[i].index(ccat[i])
scored = ck & (slot >= 0) & np.array([len(cands.get(i, [])) >= 2 for i in range(len(an))])

# ---- competition points: inputs, peers, ranges
row_of = {(p, int(g)): i for i, (p, g) in enumerate(zip(an.prompt_id, an.g))}
ptry = np.array([row_of[(p, int(g))] for p, g in zip(P.prompt_id, P.g)])
okp = np.flatnonzero(ck[ptry])
Xs = (np.asarray(T["S"][LOC][:, li_]).astype(f32) - xmu) / xsd
Xcen = np.zeros_like(Xs)
Xcen[okp], peer = centre_same_t(Xs, okp, cp[ptry[okp]].astype(np.int64) * 100000 + P.t.values[okp])
has_peer = np.zeros(len(P), bool)
has_peer[okp] = peer
ev = np.flatnonzero(has_peer & scored[ptry])
cf = pd.read_parquet(A / "readout/comp_first.parquet").set_index("trace_id")
first = cf["first"].reindex(P.trace_id.values[ev]).values  # T1 when the answer first appears in the box
gap = first - P.t.values[ev]
rng_of = np.select([gap <= 0, gap <= 256, gap <= 1024], RANGES[:3], RANGES[3])
longans = cf.ans_len.reindex(P.trace_id.values[ev]).values >= 3
ei = ptry[ev]
log(f"{len(P)} competition points; {len(ev)} scored with a peer ({int((rng_of == '>1024').sum())} more than 1,024 tokens before)")

# ---- continuation forecast: share of the point's continuations in each candidate
vans = pd.concat([pd.read_parquet(f, columns=["trace_id", "t", "v_ans"]) for f in sorted((A / "points256r").glob("points_*.parquet"))])
vans = vans.set_index(["trace_id", "t"]).v_ans.reindex(pd.MultiIndex.from_arrays([P.trace_id.values[ev], P.t.values[ev]]))
members = {}
for (p, g), c in cat_of.items():
    if c >= 0 and ans_of[(p, g)]:
        members.setdefault(p, {}).setdefault(c, set()).add(norm_ans(ans_of[(p, g)]))
memo, ambiguous = {}, 0


def category(p, v):
    global ambiguous
    if v is None or v == "":
        return -1
    if (p, v) not in memo:
        nv = norm_ans(v)
        hit = [c for c, ks in members[p].items() if nv in ks] or [c for c, ks in members[p].items() if any(same(nv, k) for k in ks)]
        ambiguous += len(hit) > 1
        memo[(p, v)] = hit[0] if hit else -1
    return memo[(p, v)]


SH = np.full((len(ev), K), -np.inf, f32)
n_cont, in_cand = 0, 0
for n, (i, va) in enumerate(zip(ei, vans.values)):
    cs = [category(an.prompt_id.values[i], v) for v in va]
    n_cont, in_cand = n_cont + len(cs), in_cand + sum(c in cands[i] for c in cs)
    for k, c in enumerate(cands[i]):
        SH[n, k] = sum(x == c for x in cs) / len(cs)
log(f"continuations: {n_cont}, in a candidate {in_cand / n_cont:.3f}; ambiguous matches {ambiguous}")

# ---- predictions and scores
LC = np.zeros((len(ev), K), f32)
MK = np.zeros((len(ev), K), bool)
for n, i in enumerate(ei):
    for k, c in enumerate(cands[i]):
        LC[n, k], MK[n, k] = np.log((ccat[others[i]] == c).sum()), True
YS = slot[ei]


def scores(Pm, untrained):
    space, mean = (Uc, UMc) if untrained else (Zc, Mc)
    cs, ls = np.full((len(ev), K), -np.inf, f32), np.full((len(ev), K), -np.inf, f32)
    pn = Pm / (np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-9)
    for i, ix in pd.Series(np.arange(len(ev))).groupby(ei):
        ix, o = ix.values, others[i]
        a_ = space[o] - mean[i]
        a_ /= np.linalg.norm(a_, axis=1, keepdims=True) + 1e-9
        simc, siml = pn[ix] @ a_.T, Pm[ix] @ a_.T
        for k, c in enumerate(cands[i]):
            m = ccat[o] == c
            cs[ix, k], ls[ix, k] = simc[:, m].mean(1), siml[:, m].mean(1)
    return cs, ls


Xin = Xcen if CENTRE == "loo" else Xs
c_tr, l_tr = scores(Xin[ev] @ W, False)
c_un, l_un = scores(Xcen[ev], True)
c_tt, l_tt = scores(Zc[ei] - Mc[ei], False)
S_rows = {"continuation forecast": (SH, SH), "trained map": (c_tr, l_tr), "untrained readout": (c_un, l_un), "true target": (c_tt, l_tt)}


def fit_pair(S, rows, use=True):
    s = torch.tensor(np.where(np.isfinite(S[rows]), S[rows], 0.0))
    lc_, mk_, y_ = torch.tensor(LC[rows]), torch.tensor(MK[rows]), torch.tensor(YS[rows])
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


def evaluate(S, rows, par, use=True):
    lg = (par[0] * np.where(np.isfinite(S[rows]), S[rows], 0.0) if use else 0.0) + par[1] * LC[rows]
    lg = np.where(MK[rows], lg, -1e9)
    lg = lg - lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    ar, y = np.arange(len(rows)), YS[rows]
    credit = lambda x: ((x == x.max(1, keepdims=True))[ar, y] / (x == x.max(1, keepdims=True)).sum(1)).astype(f32)
    return -lp[ar, y], credit(lg), credit(np.where(MK[rows], np.where(np.isfinite(S[rows]), S[rows], -1e9), -1e9))


probs = an.prompt_id.values[ei]
up = np.unique(probs)
fold = dict(zip(up, np.random.default_rng(0).permutation(len(up)) % 2))
fo = np.array([fold[p] for p in probs])
res = {}
for name, (Sc, Sl) in S_rows.items():
    for ver in VERS:
        S = Sc if ver == "per range" else Sl
        L, acc, sacc, cacc = (np.zeros(len(ev), f32) for _ in range(4))
        for f in (0, 1):
            for r in (RANGES if ver == "per range" else [None]):
                fit = (fo != f) & ((rng_of == r) if r else True)
                out = np.flatnonzero((fo == f) & ((rng_of == r) if r else True))
                par, pc = fit_pair(S, np.flatnonzero(fit)), fit_pair(S, np.flatnonzero(fit), use=False)
                l_, a_, s_ = evaluate(S, out, par)
                lc_, ac_, _ = evaluate(S, out, pc, use=False)
                L[out], acc[out], sacc[out], cacc[out] = l_ - lc_, a_, s_, ac_
        res[(name, ver)] = (L, acc, sacc, cacc)
    log(f"scored: {name}")

ug = np.unique(probs)
gi = np.searchsorted(ug, probs)
B = np.random.default_rng(1).integers(len(ug), size=(1000, len(ug)))


def ci(x, sel):
    s_ = np.bincount(gi[sel], weights=x[sel], minlength=len(ug))
    c_ = np.bincount(gi[sel], minlength=len(ug)).astype(float)
    m = s_[B].sum(1) / np.maximum(c_[B].sum(1), 1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


report = {"target_layer": LT, "input": f"{LOC} layer {LI}", "centre": CENTRE, "ridge_strength": lam, "points": int(len(ev)),
          "continuations_in_a_candidate": round(in_cand / n_cont, 4), "ambiguous_matches": ambiguous, "rows": {}}
for ln, lm in (("all answers", np.ones(len(ev), bool)), ("answers of 3+ characters", longans)):
    for r in RANGES + ["all ranges"]:
        sel = lm & ((rng_of == r) if r != "all ranges" else True)
        if sel.sum() < 30:
            continue
        cell = {"points": int(sel.sum()), "problems": int(len(np.unique(probs[sel]))), "chance": round(float((1 / MK.sum(1))[sel].mean()), 4)}
        for ver in VERS:
            c = cell.setdefault(ver, {})
            for name in S_rows:
                L, acc, sacc, cacc = res[(name, ver)]
                c[name] = {"loss_change_vs_counts": round(float(L[sel].mean()), 4), "ci95": ci(L, sel),
                           "accuracy": round(float(acc[sel].mean()), 4), "score_only_accuracy": round(float(sacc[sel].mean()), 4)}
                c["majority accuracy"] = round(float(cacc[sel].mean()), 4)
            for name in ("trained map", "untrained readout"):
                d = res[(name, ver)][0] - res[("continuation forecast", ver)][0]
                c[f"{name} minus continuation forecast"] = {"mean": round(float(d[sel].mean()), 4), "ci95": ci(d, sel)}
        report["rows"][f"{ln} | {r}"] = cell
        v = cell["per range"]
        log(f"{ln} | {r} ({cell['points']} points, {cell['problems']} problems): loss change vs counts (per range) continuations "
            f"{v['continuation forecast']['loss_change_vs_counts']:+.4f} {v['continuation forecast']['ci95']}, trained map "
            f"{v['trained map']['loss_change_vs_counts']:+.4f} {v['trained map']['ci95']}, untrained {v['untrained readout']['loss_change_vs_counts']:+.4f}, "
            f"true target {v['true target']['loss_change_vs_counts']:+.4f}; one pair: continuations "
            f"{cell['one pair']['continuation forecast']['loss_change_vs_counts']:+.4f}, trained {cell['one pair']['trained map']['loss_change_vs_counts']:+.4f}")
OUT.write_text(json.dumps(report, indent=1))
