"""Summary of the value test's score split by stretch kind (cat_value.py --first; Kaden approved the split on 2026-11-17).
Per representation, head and budget: the change score on spans before / containing / after the first appearance of the
try's answer (all answers, and answers of 3+ characters), averaged over draws and folds, with a 95% interval from
resampling the scored problems (1,000 resamples, as cat_value_summary.py).
Usage: python cat_value_split_summary.py FOLDER [FOLDER ...]   (prints; writes FOLDER/split_summary.json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = [f"{k}{s}" for s in ("", "_long") for k in ("before", "containing", "after")]
for d in sys.argv[1:]:
    fs = sorted(glob.glob(f"{d}/value_main_*.json"))
    assert len(fs) == 1, d
    m = pd.read_json(fs[0])
    m = m[m.planted.astype(float) == 0]
    rng = np.random.default_rng(0)
    out = {}
    for kd in KINDS:
        col = f"before_per_problem_{kd}"
        if col not in m:
            continue
        uni = {f: sorted({p for per in m[m.fold == f][col] for p in per}) for f in m.fold.unique()}
        draws = {f: rng.integers(len(u), size=(1000, len(u))) for f, u in uni.items()}
        for (rep, head, budget), g in m.groupby(["rep", "head", "budget"]):
            b = np.zeros(1000)
            for r in g.to_dict("records"):
                per, u, k = r[col], uni[r["fold"]], draws[r["fold"]]
                rho = np.array([per[p][0] if p in per else 0.0 for p in u])
                n = np.array([per[p][1] if p in per else 0.0 for p in u], float)
                b += (rho[k] * n[k]).sum(1) / np.maximum(n[k].sum(1), 1)
            b /= len(g)
            out.setdefault(f"{rep} | {head} | {budget}", {})[kd] = {
                "change": round(float(g[f"before_change_{kd}"].mean()), 4),
                "ci95": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]}
    Path(d, "split_summary.json").write_text(json.dumps(out, indent=1))
    print(f"=== {d}")
    for k, v in out.items():
        print(f"  {k:<26} " + "  ".join(f"{kd} {x['change']:+.3f}[{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]" for kd, x in v.items() if kd.endswith("_long") or kd in ("before",)))
