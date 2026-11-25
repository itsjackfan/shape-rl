"""Planted positive control of the premise check (Kaden, 2026-11-18: "Yes, go ahead with all eight as recommended").
For each configuration (FOLDER/LT{t}_{loc}{layer}_{centre}_p{share}.json/.npz from cat_premise.py with PLANT):
  1. the strength-0 run must reproduce PREMISE_DIR/LT{t}_{loc}{layer}_{centre}.json exactly (every loss number);
  2. per strength: planted minus strength 0, paired per checking point, on the reported null's cell (more than 1,024 tokens
     before the answer's first appearance, answers of 3+ characters), for the trained map, the map per distance range,
     the untrained readout and the shuffled targets, both readout versions; 95% interval from resampling problem groups;
     DETECTED = the interval lies entirely below zero; and the held-out R2 of the trained map in that cell;
  3. the weakest detected strength per configuration and version (trained map).
Usage: python cat_planted_summary.py FOLDER PREMISE_DIR   (writes FOLDER/summary.json)
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

D, PRE = Path(sys.argv[1]), Path(sys.argv[2])
VERS = ("cosine, numbers per range", "length-aware, one pair")
ROWS = ("trained map", "map per distance range", "untrained readout", "shuffled targets (3 averaged)")
CELL = "answers of 3+ characters | >1024"
runs = {}
for f in glob.glob(str(D / "LT*_p*.json")):
    base, share = re.match(r"(.*)_p([0-9.e-]+)\.json$", Path(f).name).groups()
    runs.setdefault(base, {})[float(share)] = Path(f)
out = {}
for base, by in sorted(runs.items()):
    res = {"strengths": sorted(by)}
    j0 = json.loads(by[0.0].read_text())
    ref = json.loads((PRE / f"{base}.json").read_text())
    diff = max(abs(c[v][r]["loss_change_vs_counts"] - ref["rows"][k][v][r]["loss_change_vs_counts"])
               for k, c in j0["rows"].items() for v in VERS for r in c[v] if isinstance(c[v][r], dict) and r in ref["rows"][k][v]
               and "loss_change_vs_counts" in c[v][r])
    res["strength 0 reproduces the premise rerun"] = {"max loss difference": diff, "passed": diff < 1e-6}
    z0 = np.load(by[0.0].with_suffix(".npz"))
    sel = (z0["range"] == ">1024") & z0["long"]
    g = z0["group"][sel]
    ug = np.unique(g)
    gi = np.searchsorted(ug, g)
    B = np.random.default_rng(0).integers(len(ug), size=(1000, len(ug)))
    cnt = np.bincount(gi, minlength=len(ug)).astype(float)

    def boot(x):
        s_ = np.bincount(gi, weights=x, minlength=len(ug))
        m = s_[B].sum(1) / np.maximum(cnt[B].sum(1), 1)
        return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

    for s in sorted(by):
        if s == 0:
            continue
        js, zs = json.loads(by[s].read_text()), np.load(by[s].with_suffix(".npz"))
        assert (zs["key"] == z0["key"]).all(), "checking points differ between strengths"
        cell = {"points": int(sel.sum()), "alpha": js["plant"]["alpha"], "ridge": js["ridge"]["strength"],
                "ridge_per_range": js["ridge"]["per_range"], "grid_extended": js["ridge_grid_extended"],
                "r2 trained map": js["r2_heldout"]["trained map"].get(CELL), "r2 map per distance range": js["r2_heldout"]["map per distance range"].get(CELL)}
        for v in VERS:
            for r in ROWS:
                d = (zs[f"L|{r}|{v}"] - z0[f"L|{r}|{v}"])[sel]
                ci = boot(d)
                cell[f"{v} | {r}"] = {"planted": js["rows"][CELL][v][r]["loss_change_vs_counts"], "minus strength 0": round(float(d.mean()), 4),
                                      "ci95": ci, "detected": ci[1] < 0}
        res[f"{s:g}"] = cell
    res["r2 trained map at strength 0"] = j0["r2_heldout"]["trained map"].get(CELL)
    for v in VERS:
        det = [s for s in sorted(by) if s > 0 and res[f"{s:g}"][f"{v} | trained map"]["detected"]]
        res[f"weakest detected ({v})"] = min(det) if det else None
    out[base] = res
    print(f"== {base}: strength 0 reproduces the premise rerun: {res['strength 0 reproduces the premise rerun']}; "
          f"R2 trained map at strength 0 {res['r2 trained map at strength 0']}", flush=True)
    for s in sorted(by):
        if s == 0:
            continue
        c = res[f"{s:g}"]
        print(f"   {s:>6g}: R2 {c['r2 trained map']}, ridge {c['ridge']:g}" + "".join(
            f" | {v.split(',')[0]}: trained {c[f'{v} | trained map']['minus strength 0']:+.4f} {c[f'{v} | trained map']['ci95']}"
            f" per-range {c[f'{v} | map per distance range']['minus strength 0']:+.4f} untrained {c[f'{v} | untrained readout']['minus strength 0']:+.4f}"
            f" shuffled {c[f'{v} | shuffled targets (3 averaged)']['minus strength 0']:+.4f}" for v in VERS), flush=True)
    print(f"   weakest detected: " + ", ".join(f"{v}: {res[f'weakest detected ({v})']}" for v in VERS), flush=True)
(D / "summary.json").write_text(json.dumps(out, indent=1))
