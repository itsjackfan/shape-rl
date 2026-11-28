"""Paired comparison of first-answer success (shape_rl.firstbox outcomes): per problem, the mean of its matched draws for
each model; the difference of means with a 95% interval from a bootstrap over problems (models held fixed).
  python scripts/tmp_spr/pair_compare.py <outcomes A> <outcomes B> [<outcomes C> ...]   (all pairs, B - A etc.)"""
import itertools
import json
import sys

import numpy as np

R = 10_000
runs = {p: {(r["suite"], r["id"]): np.mean(r["grades"]) for r in map(json.loads, open(p))} for p in sys.argv[1:]}
keys = sorted(set.intersection(*(set(v) for v in runs.values())))
rng = np.random.default_rng(0)
for suite in ["all", *sorted({k[0] for k in keys})]:
    ks = [k for k in keys if suite == "all" or k[0] == suite]
    M = {p: np.array([v[k] for k in ks]) for p, v in runs.items()}
    print(f"\n{suite}: {len(ks)} problems; " + ", ".join(f"{p}: {m.mean():.3f}" for p, m in M.items()))
    idx = rng.integers(0, len(ks), (R, len(ks)))
    for a, b in itertools.combinations(M, 2):
        d = M[b] - M[a]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print(f"  {b} - {a}: {d.mean():+.4f} (95% {lo:+.4f} .. {hi:+.4f}); problems better {int((d > 0).sum())}, same {int((d == 0).sum())}, worse {int((d < 0).sum())}")
