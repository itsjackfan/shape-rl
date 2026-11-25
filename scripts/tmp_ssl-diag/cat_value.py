"""The value test of the plan agreed with Kaden on 2026-11-15 (branch ssl-diag): do representations from the
answer-category forecast make the value easier to read than the raw hidden state?

Labels (the 272 value-test problems, cf-data/full/index.parquet): at each measured point of a try, the value = the share
of its 8 continuations graded right (graded by the last boxed answer at 16,384 tokens; a cut-off counts as wrong).
Main scores use points before the try's first answer (t <= T1); all points are reported too.
Representations at each point (layer 16 state that has read response tokens [0, t), from cat_bench.py):
  raw (2,560 numbers, standardized), pca (raw cut to 256 numbers along the main directions of training-pool states),
  z_s{seed} (the trained forecast encoder f), z_random (an untrained encoder of the same shape), position (log(1 + t)),
  and catvalue (the category value V(t) = sum_c p(c | t) grade(c); no head; leave-one-out over the other 7 stored tries).
Heads, each with the same tuning budget, fitted on the graded points of the training problems with fractional labels:
  logistic (a weighted sum through the logistic function; L2 penalty from 7 values by 3-fold cross-validation over the
  training problems) and mlp (two layers, width 64; weight decay from 3 values by a held-out fifth of the training
  problems; early stopping).
Budgets: the problems are split into two halves of 136 (stratified by source, seeded); a head trains on 10, 40 or 136
problems of one half and is scored on the other half; then the halves swap; budgets 10 and 40 are drawn 5 times.
Scores on the scored half: fit check (within-problem rank correlation on the training problems), within-problem value
ranking (mean Spearman), calibration (10 equal-count bins: mean absolute gap; mean squared error), and the change
score (main): for each try, points sorted by t, spans from point k to point k + 4; within each problem, the Spearman
correlation of predicted and measured changes, averaged over problems with weights = their spans; sign agreement on
spans whose measured change is not 0. Neighbouring points (k to k + 1) are reported for information.
Planted control: for each representation and head, the value of 4 of the 8 continuations (half A) is added along a
random unit direction with the variance of the representation's 10th principal direction; heads train and are scored on
the other 4 continuations (half B), against the same recipe without planting. A recipe whose planted run does not beat
its unplanted run at the change score (95% interval above 0) cannot support a "no gain" result.
Bar (fixed before the run): z beats raw and z_random on the change score at budgets 10 and 40, 95% problem-bootstrap
intervals of the difference above 0; catvalue beats position and the untrained answer belief (separate script).
Usage: python cat_value.py BENCH OUT [--models DIR] [--cache DIR] [--layer 16] [--reps raw,position,...]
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

from anscat_common import CF, LAYERS

SPAN = 4


def labels(idx, half=None):
    v = np.stack(idx.v_out.values) == 1  # [points, 8]
    return v.mean(1) if half is None else v[:, :4].mean(1) if half == "A" else v[:, 4:].mean(1)


def head_logistic(Xtr, ytr, gtr, Xte, seed):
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


def category_value(B: Path, P: pd.DataFrame, I: pd.DataFrame, H: np.ndarray, ck: dict, li: int):
    """The forecast's own value at each measured point: V = sum_c p(c | t) grade(c) over the leave-one-out candidates of
    the measured try (categories reached by the other 7 stored tries of its problem, UNMATCHED, NO_ANSWER);
    grade(c) = mean first-answer grade of the other tries in c, grade(UNMATCHED) = the trainer's fitted share,
    grade(NO_ANSWER) = 0. -> (V [points], p of each candidate is not kept)."""
    from cat_train import build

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
                if net.scaled:  # the review fixes (2026-11-17): learned scale and special-slot offsets
                    lg = net.alpha * lg + torch.cat([torch.zeros(len(real)), net.b])[None]
                if net.counts:
                    lg = lg + net.beta * lc[None]
            V[rows.values] = (torch.softmax(lg, 1).numpy() * np.asarray(grade)[None]).sum(1)
    return V


HEADS = {"logistic": head_logistic, "mlp": head_mlp}


def within_rank(pred, y, prob):
    r = [spearmanr(pred[prob == p], y[prob == p])[0] for p in np.unique(prob) if (prob == p).sum() >= 3 and np.ptp(y[prob == p]) > 0 and np.ptp(pred[prob == p]) > 0]
    return float(np.mean(r)) if r else float("nan")


def within_try_rank(pred, y, trace):
    """mean over tries of the Spearman correlation of predicted and measured values along the try (tries with at least
    3 points and some variation in both)."""
    r = [spearmanr(pred[m], y[m])[0] for t in np.unique(trace) for m in [trace == t]
         if m.sum() >= 3 and np.ptp(y[m]) > 0 and np.ptp(pred[m]) > 0]
    return float(np.mean(r)) if r else float("nan")


def spans(pts, step=SPAN):
    """pts: frame with trace_id, t (rows = points) -> arrays (start row, end row) of spans k -> k + step within each try."""
    a, b = [], []
    for _, g in pts.groupby("trace_id", sort=False):
        o = g.sort_values("t").index.values
        a += list(o[:-step])
        b += list(o[step:])
    return np.array(a, int), np.array(b, int)


def change_score(pred, y, prob, a, b):
    """-> (weighted mean within-problem Spearman of predicted vs measured changes, sign agreement, per-problem (rho, n))."""
    dp, dy, pa = pred[b] - pred[a], y[b] - y[a], prob[a]
    per = {}
    for p in np.unique(pa):
        m = pa == p
        if m.sum() >= 3 and np.ptp(dy[m]) > 0 and np.ptp(dp[m]) > 0:
            per[p] = (spearmanr(dp[m], dy[m])[0], int(m.sum()))
    nz = dy != 0
    rho = sum(r * n for r, n in per.values()) / max(1, sum(n for _, n in per.values()))
    hit = np.where(dp[nz] == 0, 0.5, (np.sign(dp[nz]) == np.sign(dy[nz])).astype(float))  # no predicted change = half a hit
    return float(rho), float(hit.mean()) if nz.any() else float("nan"), per


def paired_shared(per_a, per_b, probs, draws, shared=None):
    """A minus B on the problems both score (Kaden, 2026-11-18; per: problem -> (rho, spans) as change_score returns): the
    observed difference of the span-weighted mean rho, and the difference under each resample (draws: [R, len(probs)]
    indices into probs, the same resample for A and B; a problem only one of them scores counts for neither).
    shared: the problem set to use (default: those both score). -> (difference, resampled differences [R], shared count)."""
    sh = (set(per_a) & set(per_b)) if shared is None else shared

    def side(per):
        r = np.array([per[p][0] if p in sh else 0.0 for p in probs])
        n = np.array([per[p][1] if p in sh else 0.0 for p in probs], float)
        return float((r * n).sum() / max(n.sum(), 1)), (r[draws] * n[draws]).sum(1) / np.maximum(n[draws].sum(1), 1)

    (oa, ba), (ob, bb) = side(per_a), side(per_b)
    return oa - ob, ba - bb, len(sh)


def calibration(pred, y, bins=10):
    q = np.quantile(pred, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, bins - 1)
    gap = sum((k == i).mean() * abs(pred[k == i].mean() - y[k == i].mean()) for i in range(bins) if (k == i).any())
    return float(gap), float(((pred - y) ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench"), ap.add_argument("out")
    ap.add_argument("--models", default=None), ap.add_argument("--cache", default=None)
    ap.add_argument("--layer", type=int, default=16), ap.add_argument("--reps", default="raw,position")
    ap.add_argument("--plant", action="store_true"), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    # split of the main score by the first appearance of the try's answer (Kaden, 2026-11-17: "Yes" to scoring the hidden
    # states on the belief's measure, split as the belief): FILE = cat_cuts.py bench_first.parquet
    ap.add_argument("--first", default=None)
    ap.add_argument("--direct-file", default=None)  # extra direct values (cat_fc_values.py old): columns fc_* / readout_* by row
    args = ap.parse_args()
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
    ff = B.parent / "flags.parquet"  # tries whose saved first-answer position was early (cat_flags.py)
    if ff.exists():
        fl = pd.read_parquet(ff)
        fl = fl[fl["where"] == "bench"].set_index(fl[fl["where"] == "bench"].prompt_id + "-" + fl[fl["where"] == "bench"].g.astype(str)).T1_new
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
        from cat_train import build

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
    if (B / "belief.parquet").exists():  # the untrained answer belief (cat_belief.py), a direct value with no head
        bel = pd.read_parquet(B / "belief.parquet").set_index("row").V_belief
        if pd.Index(bel.index).isin(P.row.values).sum() >= len(P):
            direct["belief"] = bel.reindex(P.row.values).values.astype(float)
        else:
            log(f"belief incomplete ({len(bel)} of {len(P)} points): skipped")
    if "pca" in want and args.cache:
        sample = []
        for sf in [f for f in sorted(glob.glob(f"{args.cache}/states_*.npy")) if Path(f.replace("states_", "done_").replace(".npy", "")).exists()][:8]:
            st = np.load(sf, mmap_mode="r")
            sample.append(np.asarray(st[np.random.default_rng(0).choice(len(st), 5000, replace=False), LAYERS.index(args.layer)], np.float32))
        X = np.concatenate(sample)
        mu, sd = X.mean(0), X.std(0) + 1e-3
        _, _, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
        reps["pca"] = ((H - mu) / sd) @ Vt[:256].T
    log(f"{len(P)} measured points of {P.trace_id.nunique()} tries, {len(set(prob))} problems; before the first answer {before.mean():.3f}; "
        f"representations {list(reps)}")
    # two stratified halves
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
    if args.first:  # stretch kind of every span: before / containing / after the first appearance; answers of 3+ characters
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

    span_len4 = P.t.values[b4] - P.t.values[a4]  # token length of each span of every fourth point
    mid4 = (span_len4 >= 128) & (span_len4 <= 512)  # the 128-512-token subset (reported beside the main score)

    def one_run(rep, X, head, plant, budget, draw, fold):
        """plant = 0: the representation as it is; plant = s > 0: the planted control at s times the natural variance of
        the representation along one fixed random direction (half-A values planted, half-B labels)."""
        torch.set_num_threads(1)
        y = y_all["B" if args.plant else None]
        Xr = X
        if plant:  # the planted control (a): into the representation the head reads
            r2 = np.random.default_rng(12345)
            u = r2.standard_normal(X.shape[1])
            u /= np.linalg.norm(u)
            nat = float(np.var((X - X.mean(0)) @ u))
            s_ = (y_all["A"] - y_all["A"].mean()) / (y_all["A"].std() + 1e-9)
            Xr = X + np.sqrt(plant * nat) * s_[:, None] * u[None]
        tr_p, te_p = halves[fold], halves[1 - fold]
        tr_p = list(np.random.default_rng(1000 * budget + draw).choice(tr_p, budget, replace=False)) if budget < len(tr_p) else tr_p
        tr, te = np.isin(prob, tr_p), np.isin(prob, te_p)
        fit_tr, pred_te = HEADS[head](Xr[tr], y[tr], prob[tr], Xr[te], seed=draw)
        pred = np.full(len(y), np.nan)
        pred[te] = pred_te
        k_tr = tr & before
        fit_try = within_try_rank(fit_tr[k_tr[tr]], y[k_tr], trace[k_tr])
        row = dict(rep=rep, head=head, planted=plant, budget=budget, draw=draw, fold=fold, fit_check=fit_try,
                   fit_check_within_problem=within_rank(fit_tr, y[tr], prob[tr]))
        for name, keep in (("before", before), ("all", np.ones(len(y), bool))):
            k = te & keep
            ok4, ok1 = k[a4] & k[b4], k[a1] & k[b1]
            rho, sign, per = change_score(pred, y, prob, a4[ok4], b4[ok4])
            rho1, _, _ = change_score(pred, y, prob, a1[ok1], b1[ok1])
            rho_mid, _, _ = change_score(pred, y, prob, a4[ok4 & mid4], b4[ok4 & mid4])
            dp, dy = pred[b4[ok4]] - pred[a4[ok4]], y[b4[ok4]] - y[a4[ok4]]
            gap, mse = calibration(pred[k], y[k])
            row.update({f"{name}_rank": within_rank(pred[k], y[k], prob[k]), f"{name}_rank_within_try": within_try_rank(pred[k], y[k], trace[k]),
                        f"{name}_change": rho, f"{name}_sign": sign, f"{name}_change_128_512": rho_mid,
                        f"{name}_change_neighbours": rho1, f"{name}_calib_gap": gap, f"{name}_mse": mse,
                        f"{name}_no_predicted_change": float((dp == 0).mean()) if len(dp) else float("nan"),
                        f"{name}_ties_measured": {"up": float((dy[dp == 0] > 0).mean()), "down": float((dy[dp == 0] < 0).mean()),
                                                   "same": float((dy[dp == 0] == 0).mean()), "n": int((dp == 0).sum())} if (dp == 0).any() else {},
                        f"{name}_down_share": float((dy[dy != 0] < 0).mean()) if (dy != 0).any() else float("nan"),
                        f"{name}_per_problem": {str(p): v for p, v in per.items()}})
            if name == "before" and not plant:
                row.update(split_scores(pred, ok4))
        return row

    from joblib import Parallel, delayed

    jobs = [(rep, X, head, plant, budget, draw, fold) for rep, X in reps.items() for head in HEADS
            for plant in ([0, 1, 4, 24] if args.plant else [0]) for budget in (10, 40, 136)
            for draw in range(5 if budget < 136 else 1) for fold in (0, 1)]
    for row in Parallel(n_jobs=args.jobs, return_as="generator")(delayed(one_run)(*j) for j in jobs):
        results.append(row)
        log(f"{row['rep']} {row['head']} planted={row['planted']} budget {row['budget']} draw {row['draw']} fold {row['fold']}: "
            f"change {row['before_change']:.3f}, rank {row['before_rank']:.3f}, fit {row['fit_check']:.3f}")
    if args.plant:  # the planted signal itself (half-A values) scored against half B: the best a recipe can recover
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
                row.update({f"{kname}_rank": within_rank(V[k], y[k], prob[k]), f"{kname}_rank_within_try": within_try_rank(V[k], y[k], trace[k]),
                            f"{kname}_change": rho, f"{kname}_sign": sign, f"{kname}_change_128_512": rho_mid,
                            f"{kname}_change_neighbours": rho1, f"{kname}_calib_gap": gap, f"{kname}_mse": mse,
                            f"{kname}_no_predicted_change": float((dp == 0).mean()) if len(dp) else float("nan"),
                        f"{kname}_ties_measured": {"up": float((dy[dp == 0] > 0).mean()), "down": float((dy[dp == 0] < 0).mean()),
                                                   "same": float((dy[dp == 0] == 0).mean()), "n": int((dp == 0).sum())} if (dp == 0).any() else {},
                            f"{kname}_down_share": float((dy[dy != 0] < 0).mean()) if (dy != 0).any() else float("nan"),
                            f"{kname}_per_problem": {str(p): v for p, v in per.items()}})
                if kname == "before" and not args.plant:
                    row.update(split_scores(V, ok4))
            results.append(row)
            log(f"{name} (no head) fold {fold}: change {row['before_change']:.3f}, rank {row['before_rank']:.3f}, calibration gap {row['before_calib_gap']:.3f}")
    pd.DataFrame(results).to_json(OUT / f"value_{'planted' if args.plant else 'main'}_{'_'.join(reps)}.json", orient="records", indent=1)
    log("done")


if __name__ == "__main__":
    main()
