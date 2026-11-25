"""The trained forecasts' gains over the count-only guess by where the cue was cut in (Kaden, 2026-11-17: "Yes" to the cut
check). Per sweep configuration (cat_train2.py --eval-only: rows_eval.npz, two-fold per-row losses on the checking rows),
per stage and cut type (cat_cuts.py pool_cuts.parquet: line break, mid-line, inside math): the mean gain of c0 (with
counts) over k0 among the real candidates and over all options, on scored rows, all and not-yet-written ones (answers
of 3+ characters), with a 95% interval from resampling problems.
Usage: python cat_cut_split.py CACHE SWEEP CUTS OUT_JSON
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CACHE, SWEEP, CUTS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
metas, idxs, off = [], [], 0
for mf in sorted(glob.glob(str(CACHE / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
    s = Path(mf).stem.split("_")[1]
    m = pd.read_parquet(mf, columns=["prompt_id", "g"])
    ix = pd.read_parquet(CACHE / f"index_{s}.parquet")
    idxs.append(ix.assign(**{"try": ix["try"] + off}))
    metas.append(m)
    off += len(m)
meta, index = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True)
cuts = pd.read_parquet(CUTS).set_index(["prompt_id", "g", "t"]).cut
res = {}
for f in sorted(glob.glob(str(SWEEP / "*" / "rows_eval.npz"))):
    z = np.load(f, allow_pickle=True)
    va = z["va"]
    tr = index["try"].values[va]
    key = pd.MultiIndex.from_arrays([meta.prompt_id.values[tr], meta.g.values[tr], index.t.values[va]])
    cut = cuts.reindex(key).values
    pid = meta.prompt_id.values[tr]
    probs = np.unique(pid)
    pi = np.searchsorted(probs, pid)
    B = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))

    def boot(x, sel):
        n = np.bincount(pi[sel], weights=x[sel], minlength=len(probs))
        c = np.bincount(pi[sel], minlength=len(probs)).astype(float)
        m_ = n[B].sum(1) / np.maximum(c[B].sum(1), 1)
        return [round(float(np.quantile(m_, 0.025)), 4), round(float(np.quantile(m_, 0.975)), 4)]

    d_real, d_all = z["c0_real"] - z["k0_real"], z["c0_all"] - z["k0_all"]
    name = Path(f).parent.name
    for st in ("0-25%", "25-50%", "50-75%", "75-100%"):
        for rows_name, rm in (("scored", z["scored"]), ("scored, not written, 3+ characters", z["scored"] & ~z["written"] & ~z["short"])):
            for c in ("line break", "mid-line", "inside math"):
                sel = rm & (z["stage"] == st) & (cut == c)
                if sel.sum() < 30:
                    continue
                res.setdefault(name, {}).setdefault(st, {}).setdefault(rows_name, {})[c] = {
                    "rows": int(sel.sum()), "gain_real": round(float(d_real[sel].mean()), 4), "gain_real_ci95": boot(d_real, sel),
                    "gain_all": round(float(d_all[sel].mean()), 4), "gain_all_ci95": boot(d_all, sel)}
OUT.write_text(json.dumps(res, indent=1))
for name in ("cue_peer_L24-32", "cue_both_L32", "plain_peer_L24-32"):
    for st in ("25-50%", "50-75%", "75-100%"):
        v = res.get(name, {}).get(st, {}).get("scored", {})
        print(f"{name:<18} {st:<8} " + "  ".join(f"{c} ({x['rows']}): {x['gain_real']:+.3f}{x['gain_real_ci95']}" for c, x in v.items()), flush=True)
