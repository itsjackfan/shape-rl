"""When is a try's fate decided? The reference line for the fate chart (branch ssl-diag, 2026-11-11; CPU, no new sampling).
The fate chart asks when the representation shows which same-problem try will succeed. A flat line there has two
readings: the outcome is not decided yet at that position, or it is decided and the representation does not show it.
This script reads the first from data we already hold: the 272 Monte Carlo problems of cf-data/full (the same rollouts
as the fate cache; at most 2 solved + 2 failed finished tries per problem; 16 states per try, 8 sampled continuations
from each). The sampled value of a state is the share of its continuations that solve the problem (a cut-off counts as
a failure). It is scored as the chart's lines are: the chance that the state of a try whose first answer is correct
outscores the state of a same-problem try whose first answer is wrong, both before their first answer and both in the
same position bin (state pairs pooled over problems; 1,000 problem bootstraps). Eight continuations leave sampling
noise in each value, so the number is a lower bound on what the true value would score.
Limits: continuations were graded by the last boxed answer; only tries on which that grade and the first-answer grade
agree are used. The tries are finished tries, so long failures that never stop are absent.
Usage: python fate_oracle.py CF_DATA FATE_CACHE   (writes FATE_CACHE/fate_oracle.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BINS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
FRAC = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
rng = np.random.default_rng(0)

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "sample_idx", "reward", "t", "v_out"])
meta = pd.concat([pd.read_parquet(f, columns=["prompt_id", "g", "T1", "y1", "y_reward", "level"]) for f in sorted(OUT.glob("meta_*.parquet"))])
d = ix.merge(meta, left_on=["prompt_id", "sample_idx"], right_on=["prompt_id", "g"])
print(f"[oracle] states {len(ix)}, joined to the cache {len(d)}; old grade equals the cache's copy {((d.reward == 1) == (d.y_reward > 0.5)).mean():.3f}; "
      f"old grade equals the first-answer grade {((d.reward == 1) == d.y1.astype(bool)).mean():.3f}", flush=True)
d = d[((d.reward == 1) == d.y1.astype(bool)) & (d.t <= d.T1)]
d = d.assign(V=d.v_out.map(lambda v: float((np.asarray(v) == 1).mean())), frac=d.t / d.T1.clip(lower=1), left=d.T1 - d.t)
print(f"[oracle] states before the first answer on tries where the grades agree: {len(d)} of {d.prompt_id.nunique()} problems, "
      f"{d.groupby(['prompt_id', 'g']).ngroups} tries", flush=True)


def line(d, key, edges, score="V"):
    """Within-problem AUROC of `score` over state pairs (correct try, wrong try) that fall in the same bin of `key`."""
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = d[(d[key] >= lo) & (d[key] < hi)]
        per = []  # per problem: (wins, pairs)
        for _, q in b.groupby("prompt_id"):
            pos, neg = q[score].values[q.y1.values.astype(bool)], q[score].values[~q.y1.values.astype(bool)]
            if len(pos) and len(neg):
                diff = pos[:, None] - neg[None, :]
                per.append(((diff > 0).sum() + 0.5 * (diff == 0).sum(), diff.size))
        per = np.array(per, float).reshape(-1, 2)
        if len(per) < 20:
            continue
        w = rng.multinomial(len(per), np.ones(len(per)) / len(per), size=1000)
        bs = (w @ per[:, 0]) / (w @ per[:, 1])
        out[f"{lo}-{hi}"] = {"auroc": float(per[:, 0].sum() / per[:, 1].sum()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             "problems": int(len(per)), "state_pairs": int(per[:, 1].sum())}
    return out


d = d.assign(neg_left=-d.left)
res = {}
for stratum, dd in (("all levels", d), ("Level 5", d[d.level == "Level 5"]), ("Levels 1-4", d[d.level != "Level 5"])):
    res[stratum] = {"problems": int(dd.prompt_id.nunique()), "by_position": line(dd, "t", BINS), "by_fraction_of_tokens_before_answer": line(dd, "frac", FRAC),
                    "by_position_true_tokens_left": line(dd, "t", BINS, "neg_left"), "by_fraction_true_tokens_left": line(dd, "frac", FRAC, "neg_left")}
    for name, r in res[stratum].items():
        if name == "problems":
            continue
        print(f"[oracle] {stratum} ({res[stratum]['problems']} problems): {name}")
        for k, v in r.items():
            print(f"[oracle]   {k:>12}: {v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  ({v['problems']} problems, {v['state_pairs']} state pairs)")
(OUT / "fate_oracle.json").write_text(json.dumps(res, indent=1))
