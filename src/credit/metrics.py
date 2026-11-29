"""Rank span credits, group spans by answer position, and resample whole problems.

N points, S spans, P problems, R draws.
"""
import numpy as np
from scipy.stats import spearmanr


BINS = [
    "before, ends <= 256 tokens before",
    "before, ends 257-1,024 tokens before",
    "before, ends > 1,024 tokens before",
    "containing",
    "after",
]


def kind_of(ta_S, tb_S, first_S):
    gap_S = first_S - tb_S
    return np.where(
        tb_S <= first_S,
        np.where(gap_S <= 256, BINS[0], np.where(gap_S <= 1024, BINS[1], BINS[2])),
        np.where(ta_S >= first_S, BINS[4], BINS[3]),
    )


def spans(pts, step=4):
    """Return endpoint row indices for spans separated by step scored positions in the same sampled response."""
    a_S, b_S = [], []
    for _, g in pts.groupby("trace_id", sort=False):
        order_N = g.sort_values("t").index.values
        a_S += list(order_N[:-step])
        b_S += list(order_N[step:])
    return np.array(a_S, int), np.array(b_S, int)


def change_score(pred_N, y_N, prob_N, a_S, b_S):
    """Compare end-minus-start changes in predictions and sampled correctness rates. Within each problem, rank
    both sets of changes (ties get their average rank) and compute their Spearman correlation. A problem needs
    at least three spans and variation in both sets of changes. Weight its correlation by its eligible span count.
    Return the weighted rank and each eligible problem's (correlation, span count). An empty panel scores zero."""
    dp_S, dy_S, prob_S = pred_N[b_S] - pred_N[a_S], y_N[b_S] - y_N[a_S], prob_N[a_S]
    per = {}
    for p in np.unique(prob_S):
        mask_S = prob_S == p
        if mask_S.sum() >= 3 and np.ptp(dy_S[mask_S]) > 0 and np.ptp(dp_S[mask_S]) > 0:
            per[p] = (spearmanr(dp_S[mask_S], dy_S[mask_S])[0], int(mask_S.sum()))
    rho = sum(r * n for r, n in per.values()) / max(1, sum(n for _, n in per.values()))
    return float(rho), per


def resampled_rank(per, probs_P, draws_RP):
    """Weight each rank by its span count in the full panel and in each whole-problem draw."""
    rho_P, count_P = np.array([per.get(p, (0., 0)) for p in probs_P]).reshape(-1, 2).T
    weighted_P = rho_P * count_P
    observed = weighted_P.sum() / max(count_P.sum(), 1)
    draws_R = weighted_P[draws_RP].sum(1) / np.maximum(count_P[draws_RP].sum(1), 1)
    return float(observed), draws_R


def paired_shared(per_a, per_b, probs_P, draws_RP):
    """Compare span-weighted ranks on the problems with ranks for both methods."""
    shared = per_a.keys() & per_b.keys()
    a, draws_a_R = resampled_rank({p: per_a[p] for p in shared}, probs_P, draws_RP)
    b, draws_b_R = resampled_rank({p: per_b[p] for p in shared}, probs_P, draws_RP)
    return a - b, draws_a_R - draws_b_R, len(shared)


def span_groups(points, finite_N, which):
    """On comp, pair sorted rows one or four scored positions apart within a try. These span 256 or 1,024 tokens
    on a complete grid. Missing grid points can make them longer. Require finite values from every compared method
    at both endpoints. Old-set endpoints are four positions apart and must fall at or before T1. Bin by distance to the
    first answer at the span's end, or by whether the span crosses or follows it. Keep bins with at least ten spans."""
    t_N = points.t.values.astype(int)
    span_sets = (
        [(4, "1,024-token spans"), (1, "256-token spans")]
        if which == "comp" else [(4, "spans of every fourth point")]
    )
    for step, label in span_sets:
        a_S, b_S = spans(points, step)
        if which == "old":
            keep_S = (t_N[a_S] <= points.T1.values[a_S]) & (t_N[b_S] <= points.T1.values[b_S])
            a_S, b_S = a_S[keep_S], b_S[keep_S]
        valid_S = finite_N[a_S] & finite_N[b_S]
        kind_S = kind_of(t_N[a_S], t_N[b_S], points["first"].values[a_S])
        bins = []
        for name in BINS + ["all spans"]:
            mask_S = valid_S & ((kind_S == name) if name in BINS else True)
            if mask_S.sum() >= 10:
                bins.append((name, mask_S))
        yield step, label, a_S, b_S, bins


def bootstrap(probs_P):
    return np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))


def comparison(per_a, per_b, probs_P, draws_RP, empty):
    difference, delta_R, count = paired_shared(per_a, per_b, probs_P, draws_RP)
    if count == 0:
        return empty
    return {"mean": round(difference, 4), "ci95": q95(delta_R), "shared_problems": count}


def q95(samples_R):
    return [
        round(float(np.percentile(samples_R, 2.5)), 4),
        round(float(np.percentile(samples_R, 97.5)), 4),
    ]
