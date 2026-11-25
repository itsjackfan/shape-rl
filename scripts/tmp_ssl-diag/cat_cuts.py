"""Shared marks for the checks Kaden approved on 2026-11-17 ("Yes"): where each point's cut falls in the text, and where a
try's own answer first appears.
cut (the text up to the point, i.e. what the cue is appended to): "start" (t = 0), "line break" (the text ends with a new
line), "inside math" (an open display-math block, or an odd number of inline '$' / an open '\\(' on the current line),
"mid-line" (otherwise).
first appearance: the first response position where the try's own first answer appears as a standalone string (rule of
cat_written.py); the box position T1 if it first appears there.
Modes: bench  BENCH OUT_DIR -> OUT_DIR/bench_cuts.parquet (every measured point of the old set: trace_id, t, cut) and
              OUT_DIR/bench_first.parquet (trace_id, first, ans_len)
       pool   CACHE OUT_DIR -> OUT_DIR/pool_cuts.parquet (every checking-split row of the cache: prompt_id, g, t, cut)
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from anscat_common import CF, MODEL, load_tries
from shape_rl.rollout import write

tok = AutoTokenizer.from_pretrained(MODEL)


def cut_of(resp, t):
    if t == 0:
        return "start"
    text = tok.decode(resp[:t])
    if text.endswith("\n"):
        return "line break"
    line = text.split("\n")[-1]
    disp = text.count("$$") % 2 == 1 or text.count("\\[") > text.count("\\]")
    inl = line.replace("$$", "").count("$") % 2 == 1 or line.count("\\(") > line.count("\\)")
    return "inside math" if (disp or inl) else "mid-line"


def first_of(resp, ans, T1):
    if not ans:
        return T1
    pat = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(ans) + r"(?![0-9A-Za-z])")
    if not pat.search(tok.decode(resp[:T1])):
        return T1
    lo, hi = 0, T1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if pat.search(tok.decode(resp[:mid])) else (mid, hi)
    return hi


if __name__ == "__main__":  # importable by cat_recut.py
    mode, SRC, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "comp":  # SRC = points256r: first appearance of every selected competition try -> OUT/comp_first.parquet
        sel = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SRC / "tries_*.parquet")))], ignore_index=True)
        d = pd.DataFrame([dict(trace_id=r.trace_id, first=first_of([int(v) for v in r.resp], r.ans or "", int(r.T1)), ans_len=len(r.ans or ""))
                          for r in sel.itertuples()])
        write(d, OUT / "comp_first.parquet")
        print("[cuts] comp first appearances before the box:", round(float((d["first"] < sel.T1.values).mean()), 3), flush=True)
    elif mode == "bench":
        idx = pd.read_parquet(f"{CF}/index.parquet", columns=["trace_id", "prompt_id", "sample_idx", "prompt_len"])
        pts = pd.read_parquet(SRC / "bench_points.parquet")
        pts = pts[pts.row >= 0]
        meta = pd.read_parquet(SRC / "bench_meta.parquet").set_index(["prompt_id", "g"])
        traces = pd.concat([pd.read_parquet(f, columns=["trace_id", "token_ids"]) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
        traces = traces[traces.trace_id.isin(set(pts.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
        info = idx.drop_duplicates("trace_id").set_index("trace_id")
        cuts, firsts = [], []
        for tid, g in pts.groupby("trace_id"):
            r = info.loc[tid]
            resp = [int(x) for x in traces.loc[tid, "token_ids"]][int(r.prompt_len):]
            m = meta.loc[(r.prompt_id, int(r.sample_idx))]
            firsts.append(dict(trace_id=tid, first=first_of(resp, m.ans, int(m.T1)), ans_len=len(m.ans)))
            cuts += [dict(trace_id=tid, t=int(t), cut=cut_of(resp, int(t))) for t in sorted(set(g.t))]
        write(pd.DataFrame(cuts), OUT / "bench_cuts.parquet")
        write(pd.DataFrame(firsts), OUT / "bench_first.parquet")
        print("[cuts] bench:", pd.DataFrame(cuts).cut.value_counts(normalize=True).round(3).to_dict(), flush=True)
    else:
        meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SRC / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1]))], ignore_index=True)
        idxs, off = [], 0
        for mf in sorted(glob.glob(str(SRC / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
            s = Path(mf).stem.split("_")[1]
            ix = pd.read_parquet(SRC / f"index_{s}.parquet")
            idxs.append(ix.assign(**{"try": ix["try"] + off}))
            off += len(pd.read_parquet(mf, columns=["g"]))
        index = pd.concat(idxs, ignore_index=True)
        if mode == "pool":  # checking rows only; mode "pool-train": the training rows (the full re-cut, 2026-11-17)
            index = index[meta.split.values[index["try"].values] == "val"]
        else:
            index = index[meta.split.values[index["try"].values] == "train"]
            index = index.iloc[int(sys.argv[4])::int(sys.argv[5])]
        m = meta.iloc[index["try"].values]
        tries = load_tries(list(m.prompt_id.unique()), set(m.source))
        cuts = [dict(prompt_id=p, g=int(g), t=int(t), cut=cut_of(tries[p][2][int(g)].tolist(), int(t))) for p, g, t in zip(m.prompt_id, m.g, index.t)]
        write(pd.DataFrame(cuts), OUT / ("pool_cuts.parquet" if mode == "pool" else f"pool_cuts_train_{sys.argv[4]}.parquet"))
        print("[cuts] pool:", pd.DataFrame(cuts).cut.value_counts(normalize=True).round(3).to_dict(), flush=True)
