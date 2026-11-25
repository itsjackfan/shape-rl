"""Re-cut run (Kaden, 2026-11-17: "Approved for both"): the cue states of the checking problems with each cut moved outside
its math expression. A point whose text ends inside math (cat_cuts.py rule) moves BACK to just before the delimiter that
opened that expression (no later text is read); repeated if the new point is inside an earlier expression. Other points
keep their cut. Rows keep their identity (t) and stage; the new position is t_new.
Modes: points CACHE CUTS OUT_PARQUET            (CPU: t_new for every checking row cut inside math)
       build  CACHE RECUT_DIR OUT               (CPU: a copy of CACHE whose checking rows cut inside math carry the
                                                 re-cut states; meta/cats/desc/index unchanged)
"""
import glob
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

mode = sys.argv[1]
if mode == "points":
    from transformers import AutoTokenizer

    from anscat_common import MODEL, load_tries
    from cat_cuts import cut_of, tok
    from shape_rl.rollout import write

    CACHE, OUT = Path(sys.argv[2]), Path(sys.argv[4])
    cuts = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(sys.argv[3]))], ignore_index=True)  # CUTS may be a glob
    rows = cuts[cuts.cut == "inside math"].reset_index(drop=True)
    meta = pd.concat([pd.read_parquet(f, columns=["prompt_id", "source"]) for f in glob.glob(str(CACHE / "meta_*.parquet"))]).drop_duplicates("prompt_id")
    tries = load_tries(list(rows.prompt_id.unique()), set(meta[meta.prompt_id.isin(set(rows.prompt_id))].source))

    def opener(text):
        """char position of the delimiter that opened the math expression the text ends in (None if not inside math)."""
        if text.count("$$") % 2 == 1:
            return text.rfind("$$")
        if text.count("\\[") > text.count("\\]"):
            return text.rfind("\\[")
        start = text.rfind("\n") + 1
        line = text[start:]
        singles, i = [], 0
        while i < len(line):
            if line.startswith("$$", i):
                i += 2
                continue
            if line[i] == "$":
                singles.append(i)
            i += 1
        if len(singles) % 2 == 1:
            return start + singles[-1]
        if line.count("\\(") > line.count("\\)"):
            return start + line.rfind("\\(")
        return None

    out = []
    for r in rows.itertuples():
        resp = tries[r.prompt_id][2][int(r.g)].tolist()
        t = int(r.t)
        for _ in range(5):
            c = opener(tok.decode(resp[:t]))
            if c is None:
                break
            lo, hi = 0, t  # largest t' with len(decode(resp[:t'])) <= c
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if len(tok.decode(resp[:mid])) <= c else (lo, mid)
            t = lo
        out.append(dict(prompt_id=r.prompt_id, g=int(r.g), t=int(r.t), t_new=t, new_cut=cut_of(resp, t)))
    d = pd.DataFrame(out)
    write(d, OUT)
    print(f"[recut] {len(d)} rows moved; shift in tokens: median {int((d.t - d.t_new).median())}, 90th percentile "
          f"{int((d.t - d.t_new).quantile(0.9))}; new cuts {d.new_cut.value_counts(normalize=True).round(3).to_dict()}", flush=True)
else:
    CACHE, OUT = Path(sys.argv[2]), Path(sys.argv[4])  # sys.argv[3]: one or more folders of recut_states_S / recut_index_S, joined by ','
    OUT.mkdir(parents=True, exist_ok=True)
    shards = sorted(f for rd in sys.argv[3].split(",") for f in glob.glob(str(Path(rd) / "recut_index_*.parquet")))
    ri = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    new = np.concatenate([np.load(f.replace("recut_index_", "recut_states_").replace(".parquet", ".npy")) for f in shards])
    pos = {(p, int(g), int(t)): k for k, (p, g, t) in enumerate(zip(ri.prompt_id, ri.g, ri.t))}
    n_rep = 0
    for mf in sorted(glob.glob(str(CACHE / "meta_*.parquet"))):
        s = Path(mf).stem.split("_")[1]
        m, ix = pd.read_parquet(mf), pd.read_parquet(CACHE / f"index_{s}.parquet")
        st = np.load(CACHE / f"states_{s}.npy")
        for r, (tr, t) in enumerate(zip(ix["try"].values, ix.t.values)):
            k = pos.get((m.prompt_id.iloc[tr], int(m.g.iloc[tr]), int(t)))
            if k is not None:
                st[r] = new[k]
                n_rep += 1
        np.save(OUT / f"states_{s}.npy", st)
        for f in (f"meta_{s}.parquet", f"cats_{s}.parquet", f"desc_{s}.npy", f"index_{s}.parquet", f"done_{s}"):
            shutil.copy(CACHE / f, OUT / f)
    print(f"[recut] built {OUT}: {n_rep} of {len(ri)} re-cut rows placed", flush=True)
