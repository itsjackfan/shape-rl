"""Re-cut comparison (Kaden, 2026-11-17: "Approved for both"). The frozen cue forecasts (trained on the original cuts)
evaluated on the original checking states (SWEEP/{config}/rows_eval.npz) and on the re-cut ones (RECUT_SWEEP/{config}/
rows_eval.npz, cache_cue_recut). On the moved rows (cut inside math, moved back outside), per stage: the gain over the
count-only guess among real candidates and over all options with each cut, and the paired difference re-cut minus
original, with 95% intervals from resampling problems. Scored rows; all and not-yet-written ones (3+ characters).
Usage: python cat_recut_compare.py CACHE SWEEP RECUT_SWEEP RECUT_PARQUET OUT_JSON
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CACHE, SW, RSW, RC, OUT = (Path(x) for x in sys.argv[1:6])
metas, idxs, off = [], [], 0
for mf in sorted(glob.glob(str(CACHE / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
    s = Path(mf).stem.split("_")[1]
    m = pd.read_parquet(mf, columns=["prompt_id", "g"])
    ix = pd.read_parquet(CACHE / f"index_{s}.parquet")
    idxs.append(ix.assign(**{"try": ix["try"] + off}))
    metas.append(m)
    off += len(m)
meta, index = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True)
rc = pd.read_parquet(RC)
moved_keys = set(zip(rc.prompt_id, rc.g.astype(int), rc.t.astype(int)))
res = {}
for f in sorted(glob.glob(str(RSW / "*" / "rows_eval.npz"))):
    name = Path(f).parent.name
    z1, z0 = np.load(f, allow_pickle=True), np.load(SW / name / "rows_eval.npz", allow_pickle=True)
    va = z0["va"]
    assert (z1["va"] == va).all()
    tr = index["try"].values[va]
    pid = meta.prompt_id.values[tr]
    moved = np.array([(p, int(g), int(t)) in moved_keys for p, g, t in zip(pid, meta.g.values[tr], index.t.values[va])])
    probs = np.unique(pid)
    pi = np.searchsorted(probs, pid)
    B = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))

    def boot(x, sel):
        n = np.bincount(pi[sel], weights=x[sel], minlength=len(probs))
        c = np.bincount(pi[sel], minlength=len(probs)).astype(float)
        m_ = n[B].sum(1) / np.maximum(c[B].sum(1), 1)
        return [round(float(np.quantile(m_, 0.025)), 4), round(float(np.quantile(m_, 0.975)), 4)]

    for st in ("0-25%", "25-50%", "50-75%", "75-100%"):
        for rname, rm in (("scored", z0["scored"] & moved), ("scored, not written, 3+ characters", z0["scored"] & ~z0["written"] & ~z0["short"] & moved),
                          ("all scored rows", z0["scored"]), ("all scored rows, not written, 3+ characters", z0["scored"] & ~z0["written"] & ~z0["short"])):
            sel = rm & (z0["stage"] == st)
            if sel.sum() < 30:
                continue
            out = {"rows": int(sel.sum())}
            for meas in ("real", "all"):
                g0, g1 = z0[f"c0_{meas}"] - z0[f"k0_{meas}"], z1[f"c0_{meas}"] - z1[f"k0_{meas}"]
                out[meas] = {"original": round(float(g0[sel].mean()), 4), "recut": round(float(g1[sel].mean()), 4),
                             "recut_minus_original": round(float((g1 - g0)[sel].mean()), 4), "ci95": boot(g1 - g0, sel)}
            res.setdefault(name, {}).setdefault(st, {})[rname] = out
OUT.write_text(json.dumps(res, indent=1))
for name, v in res.items():
    for st in ("25-50%", "50-75%", "75-100%"):
        x = v.get(st, {}).get("scored")
        if x:
            print(f"{name:<18} {st:<8} moved rows {x['rows']}: gain among real candidates original {x['real']['original']:+.3f} re-cut "
                  f"{x['real']['recut']:+.3f} (difference {x['real']['recut_minus_original']:+.3f} {x['real']['ci95']})", flush=True)
