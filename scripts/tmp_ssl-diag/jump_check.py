"""Error-event check (branch ssl-diag, exploratory, CPU; registered in STATE.md 2026-11-11 before it ran; the adviser's
test for the error-injection idea). If failures come from errors made at specific places, the value drops there, and
two independent Monte Carlo estimates of the value should locate the same drop; if the value drifts, they should not.

Data: the 925 tries of cf-data/full, 16 states each in order of position, the value from continuations 0-3 (half A) and
4-7 (half B), a cut-off continuation counted as a failure. Segments: the 15 between consecutive measured states.
Statistic per try: the probability that half A and half B pick the same segment as the largest drop (most negative
increment), ties broken at random in each half independently: |argmin A & argmin B| / (|argmin A| |argmin B|); and the
same for the largest absolute increment. Mean over failed tries (primary) and all tries; 2,000 problem bootstraps.
Nulls: (a) the halves' segment order permuted within the try: exactly 1/15 for any data; (b) drift only: a straight-line
fit of the 8-sample value against position within the try, clipped to [0.02, 0.98], with independent binomial
4-sample draws per state for each half (keeps the noise's dependence on the value), 1,000 draws per try.
Reading: agreement clearly above the drift-only null (lower bound of the per-try difference above 0) means drops at
specific places; at or near it means drift.
Usage: python jump_check.py D OUT   (writes OUT/jump_check.json)
Shapes: N = tries, S = 16 states, K = 15 segments, R = null draws.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "reward", "trace_len", "t", "v_out"]).sort_values(["trace_id", "t"])
g = ix.groupby("trace_id", sort=False)
V = np.stack(g.v_out.apply(lambda s: np.stack([np.asarray(x) == 1 for x in s])).values).astype(float)  # [N, S, 8]
rel = np.stack(g.t.apply(np.asarray).values) / g.trace_len.first().values[:, None]
failed = g.reward.first().values != 1
prob = pd.factorize(g.prompt_id.first().values)[0]
N = len(V)
vA, vB, v8 = V[..., :4].mean(-1), V[..., 4:].mean(-1), V.mean(-1)


def agree(a, b):
    """[..., S] value paths of the two halves -> [...] chance that random tie-breaking picks the same segment, for the
    largest drop and the largest absolute increment."""
    out = []
    for f in (lambda d: -d, np.abs):
        x, y = f(np.diff(a, axis=-1)), f(np.diff(b, axis=-1))
        ma, mb = x == x.max(-1, keepdims=True), y == y.max(-1, keepdims=True)
        out.append((ma & mb).sum(-1) / (ma.sum(-1) * mb.sum(-1)))
    return out


obs_drop, obs_abs = agree(vA, vB)
X = np.stack([np.ones_like(rel), rel], -1)  # drift-only path: least squares of v8 on position, per try
m = np.empty_like(v8)
for i in range(N):
    beta = np.linalg.lstsq(X[i], v8[i], rcond=None)[0]
    m[i] = np.clip(X[i] @ beta, 0.02, 0.98)
R = 1000
nd, na = np.zeros(N), np.zeros(N)
for _ in range(R):
    a, b = rng.binomial(4, m) / 4, rng.binomial(4, m) / 4
    d_, a_ = agree(a, b)
    nd += d_ / R
    na += a_ / R
res = {"tries": int(N), "failed_tries": int(failed.sum()), "null_permutation": 1 / 15}
for name, mask in (("failed", failed), ("all", np.ones(N, bool))):
    ps = np.unique(prob[mask])
    for stat, obs, nul in (("largest_drop", obs_drop, nd), ("largest_abs", obs_abs, na)):
        diff = obs - nul
        sums = np.stack([np.bincount(prob[mask], weights=x[mask], minlength=prob.max() + 1) for x in (obs, nul, diff, np.ones(N))])
        boot = []
        for _ in range(2000):
            w = np.bincount(rng.choice(ps, size=len(ps)), minlength=prob.max() + 1)
            s = sums @ w
            boot.append((s[0] / s[3], s[2] / s[3]))
        boot = np.array(boot)
        e = {"agreement": float(obs[mask].mean()), "agreement_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
             "null_drift": float(nul[mask].mean()), "difference": float(diff[mask].mean()),
             "difference_ci95": np.percentile(boot[:, 1], [2.5, 97.5]).tolist()}
        res[f"{name}_{stat}"] = e
        print(f"[jump] {name:>6} {stat:>12}: agreement {e['agreement']:.3f} {np.round(e['agreement_ci95'], 3).tolist()}; "
              f"drift-only null {e['null_drift']:.3f}; permutation null {1 / 15:.3f}; difference {e['difference']:+.3f} "
              f"{np.round(e['difference_ci95'], 3).tolist()}", flush=True)
(OUT / "jump_check.json").write_text(json.dumps(res, indent=1))
