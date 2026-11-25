"""The ordinary states at exactly the points of the cue cache (cat_cue_states.py train mode), in the same shard layout:
CUE/meta_S, cats_S, desc_S, index_S are copied; states_S holds the shared cache's ordinary states (all four layers) at
the same (try, t) rows. Both arms then load through the same code with identical rows (Kaden, 2026-11-17: the cue
states against the ordinary states at the same points). Efficiency only: the shared cache's rows are read once.
Usage: python cat_plain_cache.py SHARED CUE OUT
"""
import glob
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SHARED, CUE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
where = {}  # (prompt_id, g) -> (shared shard, meta row)
state_row = {}  # shared shard -> {(meta row, t): state row}
for mf in sorted(glob.glob(str(SHARED / "meta_*.parquet"))):
    s = Path(mf).stem.split("_")[1]
    m = pd.read_parquet(mf, columns=["prompt_id", "g"])
    where.update({(p, int(g)): (s, i) for i, (p, g) in enumerate(zip(m.prompt_id, m.g))})
    ix = pd.read_parquet(SHARED / f"index_{s}.parquet")
    state_row[s] = {(int(a), int(b)): r for r, (a, b) in enumerate(zip(ix["try"], ix.t))}
print(f"[plain] shared cache indexed in {(time.time() - t0) / 60:.1f} min", flush=True)
for mf in sorted(glob.glob(str(CUE / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
    S = Path(mf).stem.split("_")[1]
    if (OUT / f"done_{S}").exists():
        continue
    m, ix = pd.read_parquet(mf), pd.read_parquet(CUE / f"index_{S}.parquet")
    src = [where[(m.prompt_id.iloc[a], int(m.g.iloc[a]))] for a in ix["try"].values]
    rows = np.array([state_row[s][(i, int(t))] for (s, i), t in zip(src, ix.t.values)])
    shard = np.array([s for s, _ in src])
    st = np.zeros((len(ix), 4, 2560), np.float16)
    for s in np.unique(shard):
        k = np.flatnonzero(shard == s)
        o = np.argsort(rows[k])  # read in file order
        st[k[o]] = np.load(SHARED / f"states_{s}.npy", mmap_mode="r")[rows[k][o]]
    np.save(OUT / f"states_{S}.tmp.npy", st)
    (OUT / f"states_{S}.tmp.npy").rename(OUT / f"states_{S}.npy")
    for f in (f"meta_{S}.parquet", f"cats_{S}.parquet", f"desc_{S}.npy", f"index_{S}.parquet"):
        shutil.copy(CUE / f, OUT / f)
    (OUT / f"done_{S}").touch()
    print(f"[plain] shard {S}: {len(ix)} states, {(time.time() - t0) / 60:.1f} min", flush=True)
print("[plain] done", flush=True)
