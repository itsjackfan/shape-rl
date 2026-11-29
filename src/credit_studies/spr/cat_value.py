"""Score prefix value on the old set (development problems). Each try is one sampled response. The measured value
at t is the fraction of eight continuations with a correct final boxed answer. A try cut off at 16,384 tokens counts
as unsuccessful. The ordinary state at t has read response tokens [0, t). Row i of bench_states.npy belongs to
row i of bench_points.parquet. A nonnegative row key selects its outcome record in CF/index.parquet.
The main score keeps spans with both endpoints at t <= T1, the first detected box start or retained response length.
Also score all points, successive points and four-step spans between 128 and 512 tokens long.

Split problems in half within each source. Select up to 10, 40 or 136 training problems and score on the other half,
then swap. The two smaller budgets have five draws. The neural readout reserves part of this budget for selection
when at least five problems are available. --reps selects raw states, log(1+t) or the top 256 principal components
of standardized cache states. For the basis, sample 5,000 rows without replacement per shard, regardless of split.
Use the first eight completed shards in filename order, or all completed shards if fewer exist. Each needs 5,000 rows.
Supply --models checkpoints trained at --layer. Random checkpoints share z_random, so the last in filename order wins.
Category value uses forecast probabilities directly. Each --direct-file column needs one finite value per scored row
key. The file must use unique row keys.

For a span from scored point k to k+4 in one try, credit is the end value minus the start value. Rank predicted
and measured credits within each problem, then weight correlations by span count. For --first, supply a valid first
appearance offset (first) and answer length (ans_len) per trace_id. Among spans with both endpoints at t <= T1, label
a span before if its end is at or before first, after if its start is at or after first, and containing otherwise.
A missing offset falls in containing. The long-answer subset requires ans_len >= 3.
With --plant, fit and score against the last four outcomes. For fitted rows at zero strength, the appearance breakdown
uses all eight outcomes. The only direct comparison scores the first half's success fraction against the second half's.

Each row of OUT/value_*.json identifies the representation, readout, budget, draw, fold and planted strength.
before_* and all_* report change ranks, sign agreement, value ranks and calibration. fit_check ranks values within
selected training tries at t <= T1, including tries reserved for neural readout selection. Direct values need no fit.
The change head fits four-step value differences at t <= T1. Its point scores have no probability scale.
The endpoint and endpoint_change heads fit probabilities on the distinct endpoints of those same spans.
Only endpoint_change adds mean squared error on the span differences.

Usage: python -m credit_studies.spr.cat_value BENCH OUT [--models DIR] [--cache DIR] [--layer 16]
       [--reps raw,position,pca] [--heads endpoint,endpoint_change] [--plant] [--jobs 8]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from credit_studies.spr.anscat_common import CF, LAYERS

SPAN = 4


def labels(idx, half=None):
    v = np.stack(idx.v_out.values) == 1
    return (
        v.mean(1) if half is None
        else v[:, :4].mean(1) if half == "A"
        else v[:, 4:].mean(1)
    )


def head_logistic(Xtr, ytr, gtr, Xte, seed):
    """Fit fractional labels with weights y + 1e-9 for success and 1 - y + 1e-9 for failure.
    Standardize with all selected outer-training rows before splitting training problems for penalty selection.
    Choose the L2 penalty by log loss across three folds of training problems when at least three are available.
    Return probabilities for training and scoring rows, in order.
    """
    from sklearn.model_selection import GroupKFold

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    X2, y2, w2 = np.concatenate([Xtr, Xtr]), np.r_[np.ones(len(Xtr)), np.zeros(len(Xtr))], np.r_[ytr, 1 - ytr] + 1e-9
    g2 = np.r_[gtr, gtr]
    best, bestC = np.inf, 1.0
    if len(set(gtr)) >= 3:
        for C in 10.0 ** np.arange(-4, 3):
            ll = 0.0
            for a, b in GroupKFold(3).split(X2, y2, g2):
                m = LogisticRegression(C=C, max_iter=2000).fit(X2[a], y2[a], sample_weight=w2[a])
                p = np.clip(m.predict_proba(X2[b])[:, 1], 1e-6, 1 - 1e-6)
                ll += -(w2[b] * (y2[b] * np.log(p) + (1 - y2[b]) * np.log(1 - p))).sum()
            best, bestC = (ll, C) if ll < best else (best, bestC)
    m = LogisticRegression(C=bestC, max_iter=4000).fit(X2, y2, sample_weight=w2)
    return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]


def head_mlp(Xtr, ytr, gtr, Xte, seed):
    """Fit a 64-hidden-unit network to fractional labels by binary cross-entropy. Standardize on all selected rows.
    For n >= 5 selected problems, reserve floor(n/5) to choose weight decay and stopping time. Only the remaining
    problems update the final network. Return probabilities on both subsets for fit_check, and on scoring rows.
    """
    rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    probs = np.unique(gtr)
    hold = set(rng.choice(probs, max(1, len(probs) // 5), replace=False)) if len(probs) >= 5 else set()
    inner = np.array([g not in hold for g in gtr])

    def fit(wd, rows, steps=2000):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        X, y = torch.tensor(Xtr[rows], dtype=torch.float32), torch.tensor(ytr[rows], dtype=torch.float32)
        Xh, yh = torch.tensor(Xtr[~rows], dtype=torch.float32), torch.tensor(ytr[~rows], dtype=torch.float32)
        best, state, bad = np.inf, None, 0
        for s in range(steps):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], y)
            opt.zero_grad(), loss.backward(), opt.step()
            if (~rows).any() and s % 20 == 0:
                with torch.no_grad():
                    h = float(torch.nn.functional.binary_cross_entropy_with_logits(net(Xh)[:, 0], yh))
                if h < best - 1e-5:
                    best, state, bad = h, {k: v.clone() for k, v in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 10:
                        break
        if state is not None:
            net.load_state_dict(state)
        return net, best

    if inner.all() or not (~inner).any():
        net, _ = fit(1e-2, np.ones(len(Xtr), bool))
    else:
        wd = min((1e-3, 1e-2, 1e-1), key=lambda w: fit(w, inner)[1])
        net, _ = fit(wd, inner)
    with torch.no_grad():
        f = lambda X: torch.sigmoid(net(torch.tensor(X, dtype=torch.float32))[:, 0]).numpy()
        return f(Xtr), f(Xte)


def head_change(Xtr, ytr, gtr, Xte, a, b):
    """Fit ridge without an intercept on end-minus-start differences. Return one score per point and the penalty.
    Choose the penalty by pooled squared error on pairs from held-out training problems. At the largest penalties
    the weights point along the covariance of feature change and value change, and only their direction matters
    for a rank score.
    """
    from sklearn.model_selection import GroupKFold

    if not len(a):
        raise ValueError("The change head needs a pre-answer four-step training span")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    dx, dy = (Xtr[b] - Xtr[a]).astype(np.float64), ytr[b] - ytr[a]
    groups = gtr[a]

    def weights(x, y, penalties):
        # One factorization gives the ridge coefficients for every penalty.
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return vt.T @ ((s * (u.T @ y))[:, None] / (s[:, None] ** 2 + penalties))

    alpha = 1.0
    folds = min(3, len(np.unique(groups)))
    if folds >= 2:
        grid = 10.0 ** np.arange(-2, 9)
        error = np.zeros(len(grid))
        for train, valid in GroupKFold(folds).split(dx, dy, groups):
            pred = dx[valid] @ weights(dx[train], dy[train], grid)
            error += ((pred - dy[valid, None]) ** 2).sum(0)
        alpha = grid[error.argmin()]
    w = weights(dx, dy, alpha)[:, 0]
    return Xtr @ w, Xte @ w, float(alpha)


def fit_endpoint_logit(X, y, penalty, a=(), b=(), change_weight=0.0):
    """Minimize mean endpoint log loss plus L2 on the slopes and weighted mean squared span error."""
    from scipy.optimize import minimize
    from scipy.special import expit

    def objective(w):
        z = X @ w[:-1] + w[-1]
        p = expit(z)
        loss = (np.logaddexp(0, z) - y * z).mean() + 0.5 * penalty * (w[:-1] @ w[:-1])
        grad = (p - y) / len(y)
        if change_weight:
            error = (p[b] - p[a]) - (y[b] - y[a])
            loss += change_weight * (error @ error) / len(a)
            delta = 2 * change_weight * error / len(a)
            np.add.at(grad, b, delta * p[b] * (1 - p[b]))
            np.add.at(grad, a, -delta * p[a] * (1 - p[a]))
        return loss, np.r_[X.T @ grad + penalty * w[:-1], grad.sum()]

    fit = minimize(objective, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000})
    if not fit.success:
        raise RuntimeError(f"Endpoint fit failed: {fit.message}")
    return fit.x


def head_endpoint(Xtr, ytr, gtr, Xte, a, b, seed, change_weight):
    """Count each distinct endpoint once and each eligible span once. Both losses are means.
    With at least five eligible problems, choose L2 by endpoint-only log loss on a fifth of them.
    Refit on all eligible endpoints. A fixed change weight of one gives the span mean unit weight.
    """
    from scipy.special import expit

    if not len(a):
        raise ValueError("The endpoint heads need a pre-answer four-step training span")
    points = np.union1d(a, b)
    a, b = np.searchsorted(points, [a, b])
    X, y, groups = Xtr[points].astype(np.float64), ytr[points], gtr[points]
    problems = np.unique(groups)
    penalty = 0.01
    if len(problems) >= 5:
        held = np.random.default_rng(seed).choice(problems, len(problems) // 5, replace=False)
        valid = np.isin(groups, held)
        train = X[~valid]
        mu, sd = train.mean(0), train.std(0) + 1e-6
        train, test = (train - mu) / sd, (X[valid] - mu) / sd

        def log_loss(alpha):
            w = fit_endpoint_logit(train, y[~valid], alpha)
            z = test @ w[:-1] + w[-1]
            return (np.logaddexp(0, z) - y[valid] * z).mean()

        penalty = min(10.0 ** np.arange(-4, 1), key=log_loss)

    mu, sd = X.mean(0), X.std(0) + 1e-6
    w = fit_endpoint_logit((X - mu) / sd, y, penalty, a, b, change_weight)
    slope = w[:-1] / sd
    intercept = w[-1] - mu @ slope
    return expit(Xtr @ slope + intercept), expit(Xte @ slope + intercept), penalty


def category_value(B: Path, P: pd.DataFrame, I: pd.DataFrame, H: np.ndarray, ck: dict, li: int):
    """Return the probability-weighted mean of category grades from other responses to the same problem.
    An unmatched answer gets the checkpoint’s unmatched success rate, and a missing answer gets zero.
    """
    from credit_studies.spr.cat_train import build

    meta, cats = pd.read_parquet(B / "bench_meta.parquet"), pd.read_parquet(B / "bench_cats.parquet")
    desc = np.load(B / "bench_desc.npy", mmap_mode="r")[:, li].astype(np.float32)
    crow = {(p, c): r for r, (p, c) in enumerate(zip(cats.prompt_id, cats.cat))}
    count_only = ck.get("kind") == "count_only"
    net = build(ck, H.shape[1])
    net.load_state_dict(ck["state"])
    net.eval()
    V = np.zeros(len(P))
    with torch.no_grad():
        if not count_only:
            z = net.f(torch.tensor((H - ck["mu"]) / ck["sd"]))
            e_all = net.g(torch.tensor((desc - ck["dmu"]) / ck["dsd"]))
        for (pid, g), rows in pd.Series(np.arange(len(P))).groupby([I.prompt_id.values, I.sample_idx.values]):
            m = meta[meta.prompt_id == pid]
            cat, y = m.cat.values, m.y1.values.astype(float)
            me = m.g.values == g
            real = [c for c in sorted(set(cat) - {-1}) if ((cat == c) & ~me).any()]
            grade = [y[(cat == c) & ~me].mean() for c in real] + [ck["unmatched_grade"], 0.0]
            lc = torch.tensor([float(np.log(((cat == c) & ~me).sum())) for c in real] + [0.0, 0.0])
            if count_only:
                lg = torch.cat([net.beta * lc[:-2], net.b])[None].expand(len(rows), -1)
            else:
                e = torch.cat([e_all[[crow[(pid, c)] for c in real]], net.special], 0) if real else net.special
                lg = torch.einsum("bz,zy,ky->bk", z[rows.values], net.W, e)
                if net.scaled:
                    lg = net.alpha * lg + torch.cat([torch.zeros(len(real)), net.b])[None]
                if net.counts:
                    lg = lg + net.beta * lc[None]
            V[rows.values] = (torch.softmax(lg, 1).numpy() * np.asarray(grade)[None]).sum(1)
    return V


HEADS = {"logistic": head_logistic, "mlp": head_mlp}
ENDPOINT_WEIGHTS = {"endpoint": 0.0, "endpoint_change": 1.0}


def within_rank(pred, y, prob):
    """Average within-problem Spearman correlations between predictions and measured values, weighting problems equally.
    Each eligible problem has at least three points and variation in both series.
    """
    r = [
        spearmanr(pred[prob == p], y[prob == p])[0]
        for p in np.unique(prob)
        if (prob == p).sum() >= 3 and np.ptp(y[prob == p]) > 0 and np.ptp(pred[prob == p]) > 0
    ]
    return float(np.mean(r)) if r else float("nan")


def within_try_rank(pred, y, trace):
    """Average rank correlations over sampled responses with at least three points and variation in both series."""
    r = [spearmanr(pred[m], y[m])[0] for t in np.unique(trace) for m in [trace == t]
         if m.sum() >= 3 and np.ptp(y[m]) > 0 and np.ptp(pred[m]) > 0]
    return float(np.mean(r)) if r else float("nan")


def spans(pts, step=SPAN):
    """Return pairs of row indices separated by step scored positions in the same response, ordered by token offset."""
    a, b = [], []
    for _, g in pts.groupby("trace_id", sort=False):
        o = g.sort_values("t").index.values
        a += list(o[:-step])
        b += list(o[step:])
    return np.array(a, int), np.array(b, int)


def change_score(pred, y, prob, a, b):
    """Return (rank, sign agreement, per-problem (rank, span count)). Changes are end minus start for both values.
    Spearman uses average ranks for ties. Require at least three spans and variation in both changes within a problem.
    Weight eligible ranks by span count. With no eligible problem the aggregate is zero. For sign agreement, pool all
    spans with nonzero measured change. A zero prediction earns half a hit. An empty sign comparison gives NaN.
    """
    dp, dy, pa = pred[b] - pred[a], y[b] - y[a], prob[a]
    per = {}
    for p in np.unique(pa):
        m = pa == p
        if m.sum() >= 3 and np.ptp(dy[m]) > 0 and np.ptp(dp[m]) > 0:
            per[p] = (spearmanr(dp[m], dy[m])[0], int(m.sum()))
    nz = dy != 0
    rho = sum(r * n for r, n in per.values()) / max(1, sum(n for _, n in per.values()))
    hit = np.where(dp[nz] == 0, 0.5, (np.sign(dp[nz]) == np.sign(dy[nz])).astype(float))
    return float(rho), float(hit.mean()) if nz.any() else float("nan"), per


def paired_shared(per_a, per_b, probs, draws, shared=None):
    """Return the observed A minus B score, paired bootstrap differences and number of common problems.
    Weight each within-problem correlation by its span count and use the same resampled problems for both scores.
    """
    sh = (set(per_a) & set(per_b)) if shared is None else shared

    def side(per):
        r = np.array([per[p][0] if p in sh else 0.0 for p in probs])
        n = np.array([per[p][1] if p in sh else 0.0 for p in probs], float)
        return (
            float((r * n).sum() / max(n.sum(), 1)),
            (r[draws] * n[draws]).sum(1) / np.maximum(n[draws].sum(1), 1)
        )

    (oa, ba), (ob, bb) = side(per_a), side(per_b)
    return oa - ob, ba - bb, len(sh)


def calibration(pred, y, bins=10):
    """Return the absolute calibration gap and mean squared error. Bin by predicted-value deciles by default.
    Weight each nonempty bin's absolute difference of means by its share of points. Equal predictions stay together.
    """
    q = np.quantile(pred, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, bins - 1)
    gap = sum(
        (k == i).mean() * abs(pred[k == i].mean() - y[k == i].mean())
        for i in range(bins) if (k == i).any()
    )
    return float(gap), float(((pred - y) ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench"), ap.add_argument("out")
    ap.add_argument("--models", default=None), ap.add_argument("--cache", default=None)
    ap.add_argument("--layer", type=int, default=16), ap.add_argument("--reps", default="raw,position")
    ap.add_argument("--plant", action="store_true"), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--first", default=None)
    ap.add_argument("--direct-file", default=None)
    choices = ", ".join([*HEADS, "change", *ENDPOINT_WEIGHTS])
    ap.add_argument("--heads", default=",".join(HEADS), help=f"comma-separated heads: {choices}")
    args = ap.parse_args()
    heads = args.heads.split(",")
    if set(heads) - {*HEADS, "change", *ENDPOINT_WEIGHTS}:
        ap.error(f"--heads accepts {choices}")

    B, OUT = Path(args.bench), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print("[value]", *a, flush=True)

    idx = pd.read_parquet(f"{CF}/index.parquet")
    pts = pd.read_parquet(B / "bench_points.parquet")
    S = np.load(B / "bench_states.npy", mmap_mode="r")[:, LAYERS.index(args.layer)].astype(np.float32)
    m = pts.row.values >= 0
    P, H = pts[m].reset_index(drop=True), S[m]
    I = idx.loc[P.row.values].reset_index(drop=True)
    prob = I.prompt_id.values
    trace = P.trace_id.values

    T1 = P.T1.values.copy()
    ff = B.parent / "flags.parquet"
    if ff.exists():
        fl = pd.read_parquet(ff)
        fl = fl[fl["where"] == "bench"].set_index(
            fl[fl["where"] == "bench"].prompt_id + "-" + fl[fl["where"] == "bench"].g.astype(str)
        ).T1_new
        T1 = np.array([fl.get(tid, x) for tid, x in zip(P.trace_id.values, T1)])
    before = (P.t.values <= T1)

    reps, direct = {}, {}
    want = args.reps.split(",")
    if "raw" in want:
        reps["raw"] = H
    if "position" in want:
        reps["position"] = np.log1p(P.t.values.astype(np.float32))[:, None]
    for f in sorted(glob.glob(f"{args.models}/model_*.pt")) if args.models else []:
        ck = torch.load(f, weights_only=False)
        tag = Path(f).stem.split("_", 1)[1]
        if ck.get("kind") == "count_only":
            direct["catvalue_countonly"] = category_value(B, P, I, H, ck, LAYERS.index(args.layer))
            continue
        from credit_studies.spr.cat_train import build

        net = build(ck, H.shape[1])
        net.load_state_dict(ck["state"])
        with torch.no_grad():
            z = net.f(torch.tensor((H - ck["mu"]) / ck["sd"])).numpy()
        name = "z_random" if ck["random"] else f"z_{tag}"
        reps[name] = z
        if not ck["random"] and ck.get("kind") != "spr":
            direct[f"catvalue_{tag}"] = category_value(B, P, I, H, ck, LAYERS.index(args.layer))
    if args.direct_file:
        dfv = pd.read_parquet(args.direct_file).set_index("row")
        for c in dfv.columns:
            direct[c] = dfv[c].reindex(P.row.values).values.astype(float)
    if (B / "belief.parquet").exists():
        bel = pd.read_parquet(B / "belief.parquet").set_index("row").V_belief
        if pd.Index(bel.index).isin(P.row.values).sum() >= len(P):
            direct["belief"] = bel.reindex(P.row.values).values.astype(float)
        else:
            log(f"belief incomplete ({len(bel)} of {len(P)} points): skipped")
    if "pca" in want and args.cache:
        sample = []
        for sf in [
            f for f in sorted(glob.glob(f"{args.cache}/states_*.npy"))
            if Path(f.replace("states_", "done_").replace(".npy", "")).exists()
        ][:8]:
            st = np.load(sf, mmap_mode="r")
            sample.append(np.asarray(
                st[np.random.default_rng(0).choice(len(st), 5000, replace=False), LAYERS.index(args.layer)],
                np.float32
            ))
        X = np.concatenate(sample)
        mu, sd = X.mean(0), X.std(0) + 1e-3
        _, _, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
        reps["pca"] = ((H - mu) / sd) @ Vt[:256].T

    log(f"{len(P)} measured points of {P.trace_id.nunique()} tries, {len(set(prob))} problems; before the first answer {before.mean():.3f}; "
        f"representations {list(reps)}")

    # Stratify by source so both halves cover the same problem domains when possible.
    src = I.drop_duplicates("prompt_id").set_index("prompt_id").source
    rng = np.random.default_rng(args.seed)
    halves = [[], []]
    for s in sorted(src.unique()):
        ps = sorted(src.index[src == s])
        rng.shuffle(ps)
        halves[0] += ps[: len(ps) // 2]
        halves[1] += ps[len(ps) // 2:]
    a4, b4 = spans(P)
    a1, b1 = spans(P, 1)
    y_all = {None: labels(I), "A": labels(I, "A"), "B": labels(I, "B")}
    results = []

    split_kind = None
    if args.first:
        fr = pd.read_parquet(args.first).set_index("trace_id")
        f4 = fr.first.reindex(P.trace_id.values[a4]).values
        ta4, tb4 = P.t.values[a4], P.t.values[b4]
        split_kind = np.where(tb4 <= f4, "before", np.where(ta4 >= f4, "after", "containing"))
        long4 = fr.ans_len.reindex(P.trace_id.values[a4]).values >= 3

    def split_scores(pred, ok4):
        out = {}
        if split_kind is None:
            return out
        for kk in ("before", "containing", "after"):
            for sub_, m_ in (("", ok4 & (split_kind == kk)), ("_long", ok4 & (split_kind == kk) & long4)):
                r_, _, per_ = change_score(pred, y_all[None], prob, a4[m_], b4[m_])
                out[f"before_change_{kk}{sub_}"] = r_
                out[f"before_per_problem_{kk}{sub_}"] = {str(p_): v_ for p_, v_ in per_.items()}
        return out

    span_len4 = P.t.values[b4] - P.t.values[a4]
    mid4 = (span_len4 >= 128) & (span_len4 <= 512)

    def one_run(rep, X, head, plant, budget, draw, fold):
        """Standardize the first four outcomes' success fraction over all scored rows before selecting training rows.
        Add it along a fixed unit direction with scale sqrt(plant * variance), using the original feature variance
        along that direction over the same rows.
        """
        torch.set_num_threads(1)
        y = y_all["B" if args.plant else None]
        Xr = X
        if plant:
            r2 = np.random.default_rng(12345)
            u = r2.standard_normal(X.shape[1])
            u /= np.linalg.norm(u)
            nat = float(np.var((X - X.mean(0)) @ u))
            s_ = (y_all["A"] - y_all["A"].mean()) / (y_all["A"].std() + 1e-9)
            Xr = X + np.sqrt(plant * nat) * s_[:, None] * u[None]

        tr_p, te_p = halves[fold], halves[1 - fold]
        tr_p = (
            list(np.random.default_rng(1000 * budget + draw).choice(tr_p, budget, replace=False))
            if budget < len(tr_p) else tr_p
        )
        tr, te = np.isin(prob, tr_p), np.isin(prob, te_p)
        k_tr = tr & before
        penalty = None
        if head == "change" or head in ENDPOINT_WEIGHTS:
            ok = k_tr[a4] & k_tr[b4]
            local = np.cumsum(tr) - 1
            inputs = Xr[tr], y[tr], prob[tr], Xr[te], local[a4[ok]], local[b4[ok]]
            if head == "change":
                fit_tr, pred_te, penalty = head_change(*inputs)
            else:
                fit_tr, pred_te, penalty = head_endpoint(*inputs, draw, ENDPOINT_WEIGHTS[head])
        else:
            fit_tr, pred_te = HEADS[head](Xr[tr], y[tr], prob[tr], Xr[te], seed=draw)
        pred = np.full(len(y), np.nan)
        pred[te] = pred_te

        fit_try = within_try_rank(fit_tr[k_tr[tr]], y[k_tr], trace[k_tr])
        row = dict(rep=rep, head=head, planted=plant, budget=budget, draw=draw, fold=fold, fit_check=fit_try,
                   fit_check_within_problem=within_rank(fit_tr, y[tr], prob[tr]))
        if penalty is not None:
            row["penalty"] = penalty

        for name, keep in (("before", before), ("all", np.ones(len(y), bool))):
            k = te & keep
            ok4, ok1 = k[a4] & k[b4], k[a1] & k[b1]
            rho, sign, per = change_score(pred, y, prob, a4[ok4], b4[ok4])
            rho1, _, _ = change_score(pred, y, prob, a1[ok1], b1[ok1])
            rho_mid, _, _ = change_score(pred, y, prob, a4[ok4 & mid4], b4[ok4 & mid4])
            dp, dy = pred[b4[ok4]] - pred[a4[ok4]], y[b4[ok4]] - y[a4[ok4]]
            gap, mse = (np.nan, np.nan) if head == "change" else calibration(pred[k], y[k])
            row.update({
                f"{name}_rank": within_rank(pred[k], y[k], prob[k]),
                f"{name}_rank_within_try": within_try_rank(pred[k], y[k], trace[k]),
                f"{name}_change": rho, f"{name}_sign": sign, f"{name}_change_128_512": rho_mid,
                f"{name}_change_neighbours": rho1, f"{name}_calib_gap": gap, f"{name}_mse": mse,
                f"{name}_no_predicted_change": float((dp == 0).mean()) if len(dp) else float("nan"),
                f"{name}_ties_measured": {
                    "up": float((dy[dp == 0] > 0).mean()),
                    "down": float((dy[dp == 0] < 0).mean()),
                    "same": float((dy[dp == 0] == 0).mean()),
                    "n": int((dp == 0).sum())
                } if (dp == 0).any() else {},
                f"{name}_down_share": (
                    float((dy[dy != 0] < 0).mean())
                    if (dy != 0).any() else float("nan")
                ),
                f"{name}_per_problem": {str(p): v for p, v in per.items()}
            })
            if name == "before" and not plant:
                row.update(split_scores(pred, ok4))
        return row

    from joblib import Parallel, delayed

    jobs = [(rep, X, head, plant, budget, draw, fold) for rep, X in reps.items() for head in heads
            for plant in ([0, 1, 4, 24] if args.plant else [0]) for budget in (10, 40, 136)
            for draw in range(5 if budget < 136 else 1) for fold in (0, 1)]
    for row in Parallel(n_jobs=args.jobs, return_as="generator")(delayed(one_run)(*j) for j in jobs):
        results.append(row)
        log(f"{row['rep']} {row['head']} planted={row['planted']} budget {row['budget']} draw {row['draw']} fold {row['fold']}: "
            f"change {row['before_change']:.3f}, rank {row['before_rank']:.3f}, fit {row['fit_check']:.3f}")
    if args.plant:
        direct = {"planted_signal_itself": y_all["A"]}
    for name, V in direct.items():
        y = y_all["B" if args.plant else None]
        for fold in (0, 1):
            te = np.isin(prob, halves[1 - fold])
            row = dict(rep=name, head="none", planted=False, budget=0, draw=0, fold=fold, fit_check=float("nan"))
            for kname, keep in (("before", before), ("all", np.ones(len(y), bool))):
                k = te & keep
                ok4, ok1 = k[a4] & k[b4], k[a1] & k[b1]
                rho, sign, per = change_score(V, y, prob, a4[ok4], b4[ok4])
                rho1, _, _ = change_score(V, y, prob, a1[ok1], b1[ok1])
                rho_mid, _, _ = change_score(V, y, prob, a4[ok4 & mid4], b4[ok4 & mid4])
                dp, dy = V[b4[ok4]] - V[a4[ok4]], y[b4[ok4]] - y[a4[ok4]]
                gap, mse = calibration(V[k], y[k])
                row.update({
                    f"{kname}_rank": within_rank(V[k], y[k], prob[k]),
                    f"{kname}_rank_within_try": within_try_rank(V[k], y[k], trace[k]),
                    f"{kname}_change": rho, f"{kname}_sign": sign, f"{kname}_change_128_512": rho_mid,
                    f"{kname}_change_neighbours": rho1, f"{kname}_calib_gap": gap, f"{kname}_mse": mse,
                    f"{kname}_no_predicted_change": float((dp == 0).mean()) if len(dp) else float("nan"),
                    f"{kname}_ties_measured": {
                        "up": float((dy[dp == 0] > 0).mean()),
                        "down": float((dy[dp == 0] < 0).mean()),
                        "same": float((dy[dp == 0] == 0).mean()),
                        "n": int((dp == 0).sum())
                    } if (dp == 0).any() else {},
                    f"{kname}_down_share": (
                        float((dy[dy != 0] < 0).mean())
                        if (dy != 0).any() else float("nan")
                    ),
                    f"{kname}_per_problem": {str(p): v for p, v in per.items()}
                })
                if kname == "before" and not args.plant:
                    row.update(split_scores(V, ok4))
            results.append(row)
            log(f"{name} (no head) fold {fold}: change {row['before_change']:.3f}, rank {row['before_rank']:.3f}, calibration gap {row['before_calib_gap']:.3f}")
    pd.DataFrame(results).to_json(
        OUT / f"value_{'planted' if args.plant else 'main'}_{'_'.join(reps)}.json",
        orient="records", indent=1
    )
    log("done")


if __name__ == "__main__":
    main()
