"""Count (2026-11-20, side agent's note forwarded by Kaden): in the SPR arm's loss, a loss point with no later forecast of its
own try in the update falls back to the one-hot target at full weight (1 + beta) = 3, i.e. 3x the realized-answer weight of
the main arm. Replicates cat_adapter.pool's loss points and groups from the cache's meta/index files (no states), training
split. Usage: python cat_spr_boundary.py CACHE WRITTEN_PARQUET OUT_JSON"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

cache = Path(sys.argv[1])
metas, idxs, off = [], [], 0
for mf in sorted(glob.glob(str(cache / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
    s = Path(mf).stem.split("_")[1]
    if not (cache / f"done_{s}").exists():
        continue
    m = pd.read_parquet(mf, columns=["prompt_id", "g", "T1", "cat", "split"])
    ix = pd.read_parquet(cache / f"index_{s}.parquet", columns=["try", "t"])
    idxs.append(ix.assign(**{"try": ix["try"] + off})); metas.append(m); off += len(m)
meta, index = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True)
tri, tt, T1 = index["try"].values, index.t.values, meta.T1.values
is_T1 = tt == T1[tri]
t1_row = np.full(len(meta), -1); t1_row[tri[is_T1]] = np.flatnonzero(is_T1)
kept = (t1_row >= 0) & (meta.cat.values >= 0)
w = pd.read_parquet(sys.argv[2]).set_index(["prompt_id", "g"])
tw = w.t_written.reindex(pd.MultiIndex.from_arrays([meta.prompt_id.values, meta.g.values])).values
first = np.where(np.nan_to_num(tw, nan=-1) >= 0, tw, T1).astype(np.int64)
pcode = pd.factorize(meta.prompt_id.values)[0]
trn = meta.split.values == "train"
cand = np.flatnonzero(~is_T1 & kept[tri] & (tt > 0))
key = pcode[tri[cand]].astype(np.int64) * 100000 + tt[cand]
_, kinv, kcnt = np.unique(key, return_inverse=True, return_counts=True)
cen = cand[kcnt[kinv] > 1]
is_pt = np.zeros(len(tt), bool); is_pt[cen[tt[cen] < first[tri[cen]]]] = True
rec = []  # per loss point: number of later forecasts of its own try in the update (capped view), distance to first appearance
for p, rr in pd.Series(cen).groupby(pcode[tri[cen]]):
    rr = rr.values
    if not trn[tri[rr[0]]] or not is_pt[rr].any():
        continue
    pos_with_pt = {int(t) for t, g in pd.Series(rr).groupby(tt[rr]) if is_pt[g.values].any()}
    in_groups = rr[np.isin(tt[rr], list(pos_with_pt))]
    for j, rj in pd.Series(in_groups).groupby(tri[in_groups]):
        rj = rj.values[np.argsort(tt[rj.values])]
        for k, r in enumerate(rj):
            if is_pt[r]:
                rec.append((len(rj) - 1 - k, int(first[tri[r]] - tt[r])))
n_later, gap = np.array([r[0] for r in rec]), np.array([r[1] for r in rec])
bins = {"<=256": gap <= 256, "257-1,024": (gap > 256) & (gap <= 1024), ">1,024": gap > 1024, "all": np.ones(len(gap), bool)}
out = {"training loss points": int(len(rec))}
for b, m in bins.items():
    out[b] = {"points": int(m.sum()), "share with NO later forecast (3x answer weight)": round(float((n_later[m] == 0).mean()), 4),
              "share with 1-4 later forecasts (shorter average)": round(float(((n_later[m] > 0) & (n_later[m] < 5)).mean()), 4)}
out["share of all 3x points that sit <= 256 tokens before the answer"] = round(float((gap[n_later == 0] <= 256).mean()), 4)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
