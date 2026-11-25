"""Step 1 summary (Kaden, 2026-11-18). Per input and window (FOLDER/LT32_{loc}{li}_loo_w{1,4}_p{0,0.001}.json/.npz from
cat_tune.py):
  1. reproduction: the single-point run at strength 0 must give cat_premise.py's numbers (PREMISE_DIR) for every row and
     version both scripts share (max loss difference);
  2. ridge strengths: squared error and readout loss (and whether the readout-loss choice sits at an end of its grid);
  3. category loss on the pool's checking problems, far from the answer (> 1,024 tokens before the first appearance), all
     answers and 3+ characters: both trained maps against counts and minus the untrained readout (95% intervals from the
     run files);
  4. planted control: planted minus strength 0, paired per point, in the far cell (3+ characters and all answers), for both
     trained maps; DETECTED = the 95% interval from resampling problem groups lies below zero;
  5. window minus single point, paired per point (strength 0), far cell, both trained maps;
  6. the value-change results (VALUE_JSON from cat_tune_value.py), far range, 1,024- and 256-token spans.
Usage: python cat_tune_summary.py FOLDER PREMISE_DIR VALUE_JSON   (writes FOLDER/summary.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

D, PRE, VJ = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
VERS = ("cosine, numbers per range", "length-aware, one pair", "cosine, one pair")
TM = ("trained map", "trained map, ridge by readout loss")
FAR = ">1024"
out = {}
runs = sorted({p.name.rsplit("_p", 1)[0] for p in D.glob("LT*_w*_p*.json")})
z = {}


def load(run, s):
    f = D / f"{run}_p{s}.json"
    return (json.loads(f.read_text()), np.load(f.with_suffix(".npz"))) if f.exists() else (None, None)


def boot_ci(x, g, seed=0):
    ug = np.unique(g)
    gi = np.searchsorted(ug, g)
    B = np.random.default_rng(seed).integers(len(ug), size=(1000, len(ug)))
    s_, c_ = np.bincount(gi, weights=x, minlength=len(ug)), np.bincount(gi, minlength=len(ug)).astype(float)
    m = s_[B].sum(1) / np.maximum(c_[B].sum(1), 1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


for run in runs:
    j0, z0 = load(run, "0")
    jp, zp = load(run, "0.001")
    res = {}
    if j0 is None:
        out[run] = {"missing": "strength 0"}
        continue
    z[run] = z0
    if run.endswith("_w1"):
        ref = json.loads((PRE / f"{run[:-3]}.json").read_text())
        diff = max(abs(c[v][r]["loss_change_vs_counts"] - ref["rows"][k][v][r]["loss_change_vs_counts"])
                   for k, c in j0["rows"].items() if k in ref["rows"] for v in VERS[:2] for r in ref["rows"][k][v]
                   if isinstance(ref["rows"][k][v][r], dict) and "loss_change_vs_counts" in ref["rows"][k][v][r] and r in c[v])
        res["reproduces cat_premise.py"] = {"max loss difference": diff, "passed": diff < 1e-6}
        pp = D.parent / "planted" / f"{run[:-3]}_p0.001.json"  # the earlier planted run, where one exists
        if jp is not None and pp.exists():
            refp = json.loads(pp.read_text())
            dp = max(abs(c[v][r]["loss_change_vs_counts"] - refp["rows"][k][v][r]["loss_change_vs_counts"])
                     for k, c in jp["rows"].items() if k in refp["rows"] for v in VERS[:2] for r in refp["rows"][k][v]
                     if isinstance(refp["rows"][k][v][r], dict) and "loss_change_vs_counts" in refp["rows"][k][v][r] and r in c[v])
            res["planted run reproduces the earlier planted run"] = {"max loss difference": dp, "passed": dp < 1e-6}
    res["ridge"] = {"squared error": j0["ridge"]["strength"], "readout loss": j0["ridge_by_readout_loss"]["strength"],
                    "readout-loss choice at an end": j0["ridge_by_readout_loss"]["at_an_end"]}
    for ln in ("all answers", "answers of 3+ characters"):
        cell = j0["rows"][f"{ln} | {FAR}"]
        res[f"category loss | {ln} | far"] = {v: {t: {"vs counts": cell[v][t]["loss_change_vs_counts"], "ci95": cell[v][t]["ci95"],
                                                     "minus untrained": cell[v][f"{t} minus untrained"]} for t in TM} for v in VERS}
    if jp is not None:
        assert (zp["key"] == z0["key"]).all()
        for ln, lm in (("all answers", np.ones(len(z0["key"]), bool)), ("answers of 3+ characters", z0["long"])):
            sel = (z0["range"] == FAR) & lm
            for v in VERS:
                for t in TM:
                    d = (zp[f"L|{t}|{v}"] - z0[f"L|{t}|{v}"])[sel]
                    ci = boot_ci(d, z0["group"][sel])
                    res.setdefault(f"plant 0.001 | {ln} | far", {}).setdefault(v, {})[t] = {"minus strength 0": round(float(d.mean()), 4), "ci95": ci, "detected": ci[1] < 0}
        res["plant"] = jp["plant"]
    out[run] = res
for run in runs:
    if run.endswith("_w4") and run[:-1] + "1" in z and run in z:
        z4, z1 = z[run], z[run[:-1] + "1"]
        assert (z4["key"] == z1["key"]).all()
        for ln, lm in (("all answers", np.ones(len(z1["key"]), bool)), ("answers of 3+ characters", z1["long"])):
            sel = (z1["range"] == FAR) & lm
            for v in VERS:
                for t in TM:
                    d = (z4[f"L|{t}|{v}"] - z1[f"L|{t}|{v}"])[sel]
                    out[run].setdefault(f"window minus single | {ln} | far", {}).setdefault(v, {})[t] = {"mean": round(float(d.mean()), 4), "ci95": boot_ci(d, z1["group"][sel])}
if VJ.exists():
    vj = json.loads(VJ.read_text())
    far = "before, ends > 1,024 tokens before"
    out["value-change score, competition, far"] = {lab: {k: v for k, v in vj["spans"][lab][far].items()} for lab in vj["spans"]}
(D / "summary.json").write_text(json.dumps(out, indent=1))
for run, res in out.items():
    if not run.startswith("LT"):
        continue
    print(f"== {run}: {res.get('reproduces cat_premise.py', '')} ridge {res.get('ridge')}", flush=True)
    for ln in ("all answers", "answers of 3+ characters"):
        c = res.get(f"category loss | {ln} | far", {}).get("cosine, one pair", {})
        print(f"   {ln}, far, cosine one pair: " + "; ".join(f"{t}: {c[t]['vs counts']:+.4f} {c[t]['ci95']} (minus untrained {c[t]['minus untrained']['mean']:+.4f} {c[t]['minus untrained']['ci95']})" for t in c), flush=True)
        pl = res.get(f"plant 0.001 | {ln} | far", {}).get("cosine, one pair", {})
        if pl:
            print(f"   plant: " + "; ".join(f"{t}: {pl[t]['minus strength 0']:+.4f} {pl[t]['ci95']} detected {pl[t]['detected']}" for t in pl), flush=True)
