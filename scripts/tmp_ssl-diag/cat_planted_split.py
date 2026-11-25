"""Diagnostic of the planted arm (2026-11-20; the approved criterion is unchanged: far from the answer, marked minus unmarked
on minus off). Splits the saved per-point losses (points_{checking,training}_{update}.npz) by whether the try's mark told the
truth. A learned marker gives opposite signs: on minus off falls on truthful marks and rises on lying marks; the same sign on
both is a generic gain. Also bootstraps marked minus unmarked as ONE paired difference (problems resampled).
Usage: python cat_planted_split.py CACHE RUN_DIR OUT_JSON [--plant 0.5] [--plant-acc 0.75]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from cat_adapter import plant_marks, pool

ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--plant", type=float, default=0.5)
ap.add_argument("--plant-acc", type=float, default=0.75)
a = ap.parse_args()
d = pool(Path(a.cache))
marks = plant_marks(d, a.plant, a.plant_acc)  # same seed (777) as training
meta, tri = d["meta"], d["tri"]
matched = {}
for p, (rows, _) in d["struct"].items():
    cats = meta.cat.values[rows]
    for r, c in zip(rows, cats):
        matched[int(r)] = int((cats == c).sum() > 1)
rng = np.random.default_rng(0)
q95 = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
out = {"marked tries": len(marks), "truthful share of marks": round(float(np.mean([marks[r] == matched[r] for r in marks])), 4)}
for f in sorted(Path(a.run).glob("points_*_*.npz"), key=lambda x: (x.stem.split("_")[1], int(x.stem.split("_")[-1]))):
    which, upd = re.match(r"points_(\w+)_(\d+)", f.stem).groups()
    z = np.load(f)
    r = tri[z["rows"]]
    dlt = z["on"] - z["off"]
    mk = np.array([int(x) in marks for x in r])
    tru = np.array([int(x) in marks and marks[int(x)] == matched[int(x)] for x in r])
    lie = mk & ~tru
    probs = np.unique(z["prob"])
    pi = {p: np.flatnonzero(z["prob"] == p) for p in probs}
    B = [np.concatenate([pi[p] for p in rng.choice(probs, len(probs))]) for _ in range(1000)]
    res = {}
    for lab, sel in (("far", z["bins"] == 2), ("all", np.ones(len(dlt), bool))):
        cell = {}
        groups = {"truthful marks": tru, "lying marks": lie, "unmarked": ~mk, "marked": mk}
        for g, m in groups.items():
            m = m & sel
            bs = [dlt[b][m[b]].mean() for b in B]
            cell[g] = {"on minus off": round(float(dlt[m].mean()), 4), "ci95": q95(bs), "points": int(m.sum())}
        for nm, (g1, g2) in {"marked minus unmarked": ("marked", "unmarked"),
                             "truthful minus lying": ("truthful marks", "lying marks")}.items():
            m1, m2 = groups[g1] & sel, groups[g2] & sel
            bs = [dlt[b][m1[b]].mean() - dlt[b][m2[b]].mean() for b in B]
            cell[nm] = {"difference": round(float(dlt[m1].mean() - dlt[m2].mean()), 4), "ci95": q95(bs)}
        res[lab] = cell
    out[f"{which} update {upd}"] = res
    print(f"== {which} update {upd} far: " + " | ".join(f"{g} {v['on minus off']:+.4f} {v['ci95']}" if "on minus off" in v
                                                      else f"{g} {v['difference']:+.4f} {v['ci95']}" for g, v in res["far"].items()), flush=True)
Path(a.out).write_text(json.dumps(out, indent=1))
