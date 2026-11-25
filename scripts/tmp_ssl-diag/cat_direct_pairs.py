"""Paired differences between direct readouts of one value-test folder (cat_value.py / cat_value_comp.py output; Kaden
approved the readout controls on 2026-11-17). For each pair (A, B): the main change score of A minus B and the same on the
spans before the answer first appears, averaged over folds, with a 95% interval from resampling problems (the same
resample for A and B). Since 2026-11-18 (Kaden): each pair on the problems both score, observed difference.
Usage: python cat_direct_pairs.py FOLDER "A1:B1,A2:B2,..." [COLS]   (writes FOLDER/pairs.json; COLS = per-problem keys to
       pair, default before_per_problem,before_per_problem_before; e.g. per_problem_change_512,per_problem_change_1024)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cat_value import paired_shared

D = Path(sys.argv[1])
fs = glob.glob(str(D / "value_main_*.json"))
assert len(fs) == 1
m = pd.read_json(fs[0])
m = m[(m.planted.astype(float) == 0) & (m["head"] == "none")]


def paired(ra, rb, col):
    """A minus B on the problems both score in each fold (Kaden, 2026-11-18): the observed difference averaged over folds,
    with a 95% interval from resampling problems (the same resample for A and B)."""
    ga, gb = m[m.rep == ra].sort_values("fold"), m[m.rep == rb].sort_values("fold")
    rng = np.random.default_rng(0)
    obs, out, nsh = 0.0, np.zeros(1000), []
    for (_, x), (_, y) in zip(ga.iterrows(), gb.iterrows()):
        assert x.fold == y.fold
        u = sorted(set(x[col]) | set(y[col]))
        d, bd, n = paired_shared(x[col], y[col], u, rng.integers(len(u), size=(1000, len(u))))
        obs, out = obs + d, out + bd
        nsh.append(n)
    obs, out = obs / len(ga), out / len(ga)
    return {"mean": round(obs, 4), "ci95": [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)],
            "shared_problems_per_fold": nsh}


cols = sys.argv[3].split(",") if len(sys.argv) > 3 else ["before_per_problem", "before_per_problem_before"]
res = {}
for pair in sys.argv[2].split(","):
    a, b = pair.split(":")
    res[f"{a} - {b}"] = {c: paired(a, b, c) for c in cols}
    print(f"{a} - {b}: " + " | ".join(f"{c} {v['mean']:+.3f} {v['ci95']}" for c, v in res[f"{a} - {b}"].items()), flush=True)
(D / "pairs.json").write_text(json.dumps(res, indent=1))
