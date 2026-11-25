"""Are the cached states the states of the tries the index names? A model-free check of the fate cache (branch ssl-diag,
2026-11-11; CPU). Two facts hold for a correct cache whatever the model knows:
  identical prefix  two tries of a problem whose first t response tokens are the same have the same state at t
                    (up to rounding), and two tries whose prefixes differ do not
  same last token   among tries whose prefixes differ, two tries that have just read the same token have more similar
                    states at t than two tries that have just read different tokens
Both are read as the chance that a pair of the first kind has a higher cosine than a pair of the second kind (AUROC over
same-problem pairs of tries present at t; raw states, no centring). A cache whose rows belong to other tries or other
positions scores 0.5 on both. The chart's first row check (a try's state at 64 tokens must pick its own state at 128
tokens) was the wrong test: it read 0.121 against a chance of 0.125, because a state mostly encodes where the try is in
its text, not which try it is.
Usage: python fate_rowcheck.py CF_DATA FATE_CACHE [NFILES=4]   (writes FATE_CACHE/fate_rowcheck.json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NFILES = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TS, LAYER_I = (16, 64, 256, 1024, 4096), 1  # layer 24

shards = sorted(int(f.stem.split("_")[1]) for f in OUT.glob("done_*"))
metas, idxs, mms = [], [], {}
for s in shards:
    m = pd.read_parquet(OUT / f"meta_{s}.parquet", columns=["prompt_id", "g", "T1"])
    ix = pd.read_parquet(OUT / f"index_{s}.parquet")
    idxs.append(ix.assign(shard=s, srow=np.arange(len(ix)), tid=sum(len(x) for x in metas) + ix["try"].values))
    metas.append(m)
    mms[s] = np.load(OUT / f"states_{s}.npy", mmap_mode="r")
meta, idx = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True)
ids = {}  # (prompt_id, g) -> response tokens
for f in sorted(glob.glob(f"{D}/rollout/s*.prompts.parquet"))[:NFILES]:
    for r in pq.read_table(f, columns=["prompt_id", "sample_ids"]).to_pandas().itertuples():
        for g in range(8):
            ids[(r.prompt_id, g)] = np.asarray(r.sample_ids[g])
keep = np.array([(p, g) in ids for p, g in zip(meta.prompt_id, meta.g)])
print(f"[rows] {keep.sum()} cached tries of {meta.prompt_id[keep].nunique()} problems have their tokens in the first {NFILES} rollout files", flush=True)


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


res = {}
for t in TS:
    rows = idx[(idx.t == t) & keep[idx.tid.values]]
    X = np.stack([np.asarray(mms[s][r, LAYER_I], dtype=np.float32) for s, r in zip(rows.shard.values, rows.srow.values)])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    pid, g = meta.prompt_id.values[rows.tid.values], meta.g.values[rows.tid.values]
    same, diff_tok, diff_other = [], [], []  # cosines: identical prefix; different prefix, same last token; different prefix and last token
    for p in pd.unique(pid):
        j = np.flatnonzero(pid == p)
        C = X[j] @ X[j].T
        for a in range(len(j)):
            for b in range(a + 1, len(j)):
                ia, ib = ids[(p, g[j[a]])], ids[(p, g[j[b]])]
                (same if (ia[:t] == ib[:t]).all() else diff_tok if ia[t - 1] == ib[t - 1] else diff_other).append(C[a, b])
    same, diff_tok, diff_other = (np.array(v) for v in (same, diff_tok, diff_other))
    diff = np.concatenate([diff_tok, diff_other])
    res[t] = {"tries": int(len(rows)), "pairs_identical_prefix": int(len(same)), "pairs_different_prefix": int(len(diff)),
              "median_cos_identical": float(np.median(same)) if len(same) else None, "share_identical_above_0.999": float((same > 0.999).mean()) if len(same) else None,
              "median_cos_different": float(np.median(diff)), "share_different_above_0.999": float((diff > 0.999).mean()),
              "auroc_identical_vs_different": auroc(same, diff), "pairs_same_last_token": int(len(diff_tok)),
              "auroc_same_last_token_vs_not": auroc(diff_tok, diff_other)}
    e = res[t]
    fmt = lambda v, n=4: "none" if v is None else f"{v:.{n}f}"  # late positions hold no identical prefixes
    print(f"[rows] t {t:>5}: {e['tries']} tries; identical prefix {e['pairs_identical_prefix']} pairs, median cosine {fmt(e['median_cos_identical'], 5)}, "
          f"above 0.999 in {fmt(e['share_identical_above_0.999'], 3)}; different prefix {e['pairs_different_prefix']} pairs, median cosine "
          f"{e['median_cos_different']:.4f}, above 0.999 in {e['share_different_above_0.999']:.4f}; AUROC identical over different "
          f"{fmt(e['auroc_identical_vs_different'])}; same last token {e['pairs_same_last_token']} pairs, AUROC over other different pairs "
          f"{fmt(e['auroc_same_last_token_vs_not'])}", flush=True)
(OUT / "fate_rowcheck.json").write_text(json.dumps(res, indent=1))
