"""Score prefix value on comp (competition problems). A try is one sampled response. At each measured prefix, value is
the fraction of eight continuations whose first boxed answer is correct. The point tables sample four of each
problem's eight tries, at 256-token intervals before the first answer. POINTS/points_*.parquet holds one row per
(trace_id, t), including the problem ID, try index g and outcomes v_out. Join ordinary states by (prompt_id, g, t).
Drop points without a cached state. Category value uses the other tries of the problem as peers.

The main span joins successive measured points within a try. On the complete 256-token grid, steps of one, two and
four points span 256, 512 and 1,024 tokens. For each problem with at least three spans and variation in both changes,
correlate the ranks of predicted and measured changes. Weight each problem by its span count. Sign agreement uses
all spans with nonzero measured change and gives a tied prediction half credit.

Randomly halve the problems. Fit each readout on 10, 40 or all problems in one half and score the other, then swap.
The two smaller budgets use five draws each. --models adds checkpoint encoders and available direct category values.
--reps selects ordinary states, log(1+t) or 256 principal components. --belief reads V_belief by (trace_id, t).
--direct-file uses each value column keyed by the same pair. --first supplies the first answer appearance per try
for scores before, across and after it. The long-answer subset uses at least three characters.

--plant adds a signal from the first four outcomes along a fixed direction in each representation. The strength
is added variance divided by natural variance along that direction. Fit and score on the remaining outcomes.
OUT/value_*.json contains one row per representation, readout, strength, budget, draw and fold. Direct values use
head="none". change, change_512 and change_1024 give ranks at the three spacings, with per-problem ranks and counts.

Usage: python -m credit_studies.spr.cat_value_comp CACHE POINTS OUT [--models DIR] [--reps raw,position,pca]
       [--plant] [--jobs 8]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit_studies.spr.anscat_common import LAYERS
from credit_studies.spr.cat_value import HEADS, calibration, change_score, spans, within_rank, within_try_rank


def load_points(cache: Path, points: Path, li: int):
    """Return measured points, their cached states, response metadata, answer categories and description states."""
    pts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "trace_id", "g", "t", "T1", "v_out"])
                     for f in sorted(glob.glob(str(points / "points_*.parquet")))], ignore_index=True)
    want = set(pts.prompt_id)
    H = np.zeros((len(pts), 2560), np.float32)
    found = np.zeros(len(pts), bool)
    metas, catss, descs, off = [], [], [], 0
    for mf in sorted(glob.glob(str(cache / "meta_*.parquet"))):
        s = Path(mf).stem.split("_")[1]
        m = pd.read_parquet(mf)
        if not m.prompt_id.isin(want).any():
            continue
        c, ix = pd.read_parquet(cache / f"cats_{s}.parquet"), pd.read_parquet(cache / f"index_{s}.parquet")
        st = np.load(cache / f"states_{s}.npy", mmap_mode="r")
        row_of_try = {(p, int(g)): i for i, (p, g) in enumerate(zip(m.prompt_id, m.g))}
        state_row = {(int(tr), int(t)): r for r, (tr, t) in enumerate(zip(ix["try"], ix.t))}

        for n, (p, g, t) in enumerate(zip(pts.prompt_id, pts.g, pts.t)):
            tr = row_of_try.get((p, int(g)))
            r = state_row.get((tr, int(t))) if tr is not None else None
            if r is not None:
                H[n], found[n] = st[r, li].astype(np.float32), True

        keep = m.prompt_id.isin(want)
        metas.append(m[keep])
        cs = c[c.prompt_id.isin(want)]
        catss.append(cs.assign(desc_row=np.arange(len(cs)) + off))
        descs.append(
            np.load(cache / f"desc_{s}.npy", mmap_mode="r")[
                np.flatnonzero(c.prompt_id.isin(want).values), li
            ].astype(np.float32)
        )
        off += len(cs)
    if not found.all():
        print(f"[value-comp] DROPPED {int((~found).sum())} points without a cached state "
              f"(tries: {sorted(set(pts.trace_id[~found]))})", flush=True)
    pts, H = pts[found].reset_index(drop=True), H[found]
    return pts, H, pd.concat(metas, ignore_index=True), pd.concat(catss, ignore_index=True), np.concatenate(descs)


def category_value(P, H, meta, cats, desc, ck):
    """Weight each category’s correctness among other responses to the same problem by its forecast probability.
    An unmatched answer gets the checkpoint’s unmatched success rate, and a missing answer gets zero.
    """
    from credit_studies.spr.cat_train import build

    crow = {(p, c): r for p, c, r in zip(cats.prompt_id, cats.cat, cats.desc_row)}
    count_only = ck.get("kind") == "count_only"
    net = build(ck, H.shape[1])
    net.load_state_dict(ck["state"])
    net.eval()
    V = np.zeros(len(P))
    with torch.no_grad():
        if not count_only:
            z = net.f(torch.tensor((H - ck["mu"]) / ck["sd"]))
            e_all = net.g(torch.tensor((desc - ck["dmu"]) / ck["dsd"]))
        for (pid, g), rows in pd.Series(np.arange(len(P))).groupby([P.prompt_id.values, P.g.values]):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("points"), ap.add_argument("out")
    ap.add_argument("--models", default=None), ap.add_argument("--reps", default="raw,position,pca")
    ap.add_argument("--layer", type=int, default=16), ap.add_argument("--plant", action="store_true")
    ap.add_argument("--seed", type=int, default=0), ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--belief", default=None)
    ap.add_argument("--direct-file", default=None)
    ap.add_argument("--first", default=None)
    args = ap.parse_args()
    cache, OUT = Path(args.cache), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print("[value-comp]", *a, flush=True)
    li = LAYERS.index(args.layer)
    P, H, meta, cats, desc = load_points(cache, Path(args.points), li)
    v = np.stack(P.v_out.values) == 1
    y_all = {None: v.mean(1), "A": v[:, :4].mean(1), "B": v[:, 4:].mean(1)}
    prob, trace = P.prompt_id.values, P.trace_id.values
    reps, direct, want = {}, {}, args.reps.split(",")
    if "raw" in want:
        reps["raw"] = H
    if "position" in want:
        reps["position"] = np.log1p(P.t.values.astype(np.float32))[:, None]
    if "pca" in want:
        sample = []
        for sf in [
            f for f in sorted(glob.glob(str(cache / "states_*.npy")))
            if Path(f.replace("states_", "done_").replace(".npy", "")).exists()
        ][:8]:
            st = np.load(sf, mmap_mode="r")
            sample.append(np.asarray(st[np.random.default_rng(0).choice(len(st), 5000, replace=False), li], np.float32))
        X = np.concatenate(sample)
        mu, sd = X.mean(0), X.std(0) + 1e-3
        _, _, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
        reps["pca"] = ((H - mu) / sd) @ Vt[:256].T
    for f in sorted(glob.glob(f"{args.models}/model_*.pt")) if args.models else []:
        ck = torch.load(f, weights_only=False)
        tag = Path(f).stem.split("_", 1)[1]
        if ck.get("kind") == "count_only":
            direct["catvalue_countonly"] = category_value(P, H, meta, cats, desc, ck)
            continue
        from credit_studies.spr.cat_train import build

        net = build(ck, H.shape[1])
        net.load_state_dict(ck["state"])
        with torch.no_grad():
            reps["z_random" if ck["random"] else f"z_{tag}"] = net.f(torch.tensor((H - ck["mu"]) / ck["sd"])).numpy()
        if not ck["random"] and ck.get("kind") != "spr":
            direct[f"catvalue_{tag}"] = category_value(P, H, meta, cats, desc, ck)
    if args.belief and Path(args.belief).exists():
        bel = pd.read_parquet(args.belief).set_index(["trace_id", "t"]).V_belief
        idx = pd.MultiIndex.from_arrays([P.trace_id, P.t])
        if idx.isin(bel.index).all():
            direct["belief"] = bel.reindex(idx).values.astype(float)
    if args.direct_file:
        dfv = pd.read_parquet(args.direct_file).set_index(["trace_id", "t"])
        ix2 = pd.MultiIndex.from_arrays([P.trace_id.values, P.t.values])
        for c in dfv.columns:
            direct[c] = dfv[c].reindex(ix2).values.astype(float)

    log(f"{len(P)} points of {P.trace_id.nunique()} tries, {len(set(prob))} problems; representations {list(reps)}; direct {list(direct)}")

    rng = np.random.default_rng(args.seed)
    ps = sorted(set(prob))
    rng.shuffle(ps)
    halves = [ps[: len(ps) // 2], ps[len(ps) // 2:]]
    S1, S2, S4 = spans(P, 1), spans(P, 2), spans(P, 4)
    y = y_all["B" if args.plant else None]
    kind1 = long1 = None
    if args.first:
        fr = pd.read_parquet(args.first).set_index("trace_id")
        f1 = fr.first.reindex(P.trace_id.values[S1[0]]).values
        kind1 = np.where(P.t.values[S1[1]] <= f1, "before", np.where(P.t.values[S1[0]] >= f1, "after", "containing"))
        long1 = fr.ans_len.reindex(P.trace_id.values[S1[0]]).values >= 3
    allp = np.ones(len(P), bool)

    def scores(pred, te, row):
        for name, (a, b) in (("change", S1), ("change_512", S2), ("change_1024", S4)):
            ok = te[a] & te[b]
            rho, sign, per = change_score(pred, y, prob, a[ok], b[ok])
            row[name], row[f"{name}_sign"] = rho, sign
            row[f"per_problem_{name}"] = {str(p): v for p, v in per.items()}
            if name == "change":
                dp, dy = pred[b[ok]] - pred[a[ok]], y[b[ok]] - y[a[ok]]
                row["before_per_problem"] = {str(p): v for p, v in per.items()}
                if kind1 is not None:
                    for kk in ("before", "containing", "after"):
                        for sfx, m_ in (("", ok & (kind1 == kk)), ("_long", ok & (kind1 == kk) & long1)):
                            r_, _, per_ = change_score(pred, y, prob, a[m_], b[m_])
                            row[f"before_change_{kk}{sfx}"], row[f"before_per_problem_{kk}{sfx}"] = r_, {
                                str(p_): v_ for p_, v_ in per_.items()
                            }

                row.update(
                    before_no_predicted_change=float((dp == 0).mean()) if len(dp) else float("nan"),
                    before_down_share=(
                        float((dy[dy != 0] < 0).mean())
                        if (dy != 0).any() else float("nan")
                    ),
                    before_ties_measured={
                        "up": float((dy[dp == 0] > 0).mean()),
                        "down": float((dy[dp == 0] < 0).mean()),
                        "same": float((dy[dp == 0] == 0).mean()),
                        "n": int((dp == 0).sum())
                    } if (dp == 0).any() else {}
                )

        gap, mse = calibration(pred[te], y[te])
        row.update(
            before_change=row["change"], before_sign=row["change_sign"],
            before_rank_within_try=within_try_rank(pred[te], y[te], trace[te]),
            before_rank=within_rank(pred[te], y[te], prob[te]), before_calib_gap=gap, before_mse=mse,
            before_change_128_512=float("nan"), before_change_neighbours=row["change"], all_change=row["change"]
        )
        return row

    def one_run(rep, X, head, plant, budget, draw, fold):
        torch.set_num_threads(1)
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
        fit_tr, pred_te = HEADS[head](Xr[tr], y[tr], prob[tr], Xr[te], seed=draw)
        pred = np.full(len(y), np.nan)
        pred[te] = pred_te

        row = dict(rep=rep, head=head, planted=plant, budget=budget, draw=draw, fold=fold,
                   fit_check=within_try_rank(fit_tr, y[tr], trace[tr]))
        return scores(pred, te, row)

    from joblib import Parallel, delayed

    budgets = (10, 40, 1000)
    jobs = [
        (rep, X, head, plant, b, draw, fold)
        for rep, X in reps.items() for head in HEADS
        for plant in ([0, 1, 4, 24] if args.plant else [0])
        for b in budgets for draw in range(5 if b < 1000 else 1) for fold in (0, 1)
    ]
    results = []
    for row in Parallel(n_jobs=args.jobs, return_as="generator")(delayed(one_run)(*j) for j in jobs):
        results.append(row)
        log(f"{row['rep']} {row['head']} planted={row['planted']} budget {row['budget']} draw {row['draw']} fold {row['fold']}: "
            f"change {row['change']:.3f} (512: {row['change_512']:.3f}, 1,024: {row['change_1024']:.3f}), fit {row['fit_check']:.3f}")
    if args.plant:
        direct = {"planted_signal_itself": y_all["A"]}
    for name, V in direct.items():
        for fold in (0, 1):
            te = np.isin(prob, halves[1 - fold])
            row = scores(
                V, te,
                dict(rep=name, head="none", planted=0, budget=0, draw=0, fold=fold, fit_check=float("nan"))
            )
            results.append(row)
            log(f"{name} (no head) fold {fold}: change {row['change']:.3f} (512: {row['change_512']:.3f}, 1,024: {row['change_1024']:.3f})")
    pd.DataFrame(results).to_json(
        OUT / f"value_{'planted' if args.plant else 'main'}_{'_'.join(reps)}.json",
        orient="records", indent=1
    )
    log("done")


if __name__ == "__main__":
    main()
