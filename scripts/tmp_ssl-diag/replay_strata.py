"""Strata of the offline gradient replay (branch ssl-diag, exploratory, CPU; registered in STATE.md 2026-11-11 before it
ran). The variance ratio S_mc / S_loo (and S_shuf / S_loo) of the saved per-problem gradients (gradient_replay.py,
OUT/G.pt) within strata of problems: the 8-try pass rate (<= 3/8, 4/8, >= 5/8) and terciles of the mean response
length of the replayed tries; 200 problem bootstraps within each stratum.
Usage: python replay_strata.py D OUT   (writes OUT/replay_strata.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G = torch.load(OUT / "G.pt", mmap=True, weights_only=False)  # {advantage: [P, Dg]}, problems in sorted prompt-id order
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "trace_len"]).drop_duplicates("trace_id")
probs = sorted(ix.prompt_id.unique())
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
q = np.array([(np.asarray(prompts.loc[p].sample_rewards) == 1).mean() for p in probs])
L = ix.groupby("prompt_id").trace_len.mean().reindex(probs).values
K = {a: (G[a].double() @ G[a].double().T).numpy() for a in G}  # Gram matrices [P, P]: every variance below is a function of them
rng = np.random.default_rng(0)


def var(rows, a):
    """trace of the gradient covariance across the problems in rows (duplicates allowed), from the Gram matrix."""
    k = K[a][np.ix_(rows, rows)]
    n = len(rows)
    return float((np.trace(k) - k.sum() / n) / (n - 1))


def ratios(rows):
    out = {}
    for a in ("mc", "shuf"):
        r = var(rows, a) / var(rows, "loo")
        boot = [var(b, a) / var(b, "loo") for b in (rng.choice(rows, len(rows)) for _ in range(200))]
        out[a] = [r, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out


t1, t2 = np.quantile(L, [1 / 3, 2 / 3])
strata = {"pass <= 3/8": q <= 3 / 8, "pass 4/8": q == 4 / 8, "pass >= 5/8": q >= 5 / 8,
          f"length < {t1:.0f}": L < t1, f"length {t1:.0f}-{t2:.0f}": (L >= t1) & (L < t2), f"length >= {t2:.0f}": L >= t2,
          "all": np.ones(len(probs), bool)}
res = {}
for name, m in strata.items():
    rows = np.nonzero(m)[0]
    res[name] = {"problems": int(len(rows)), **ratios(rows)}
    print(f"[strata] {name}: {len(rows)} problems; S_mc / S_loo {res[name]['mc'][0]:.3f} [{res[name]['mc'][1]:.3f}, {res[name]['mc'][2]:.3f}]; "
          f"S_shuf / S_loo {res[name]['shuf'][0]:.3f}", flush=True)
(OUT / "replay_strata.json").write_text(json.dumps(res, indent=1))
