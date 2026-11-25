"""When does a try first write its own answer in its reasoning? (Kaden, 2026-11-17, approved: split the readouts by
whether the answer is already written, to separate forecasting the answer from copying it.)
For every try of a cache (meta_*): t_written = the smallest t <= T1 such that the try's own first answer (meta.ans, the
raw box content) appears in the decoded response prefix [0, t) as a standalone string: not preceded by a letter, digit
or period, not followed by a letter or digit. -1 if it never appears before T1 (the box itself starts at T1). Found by
binary search on t (the predicate only turns on as the prefix grows). Answers of 1-2 characters (about half) often
appear by coincidence, so the readouts report them apart (ans_len).
Usage: python cat_written.py CACHE OUT_PARQUET
"""
import glob
import re
import sys
import time
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from anscat_common import MODEL, load_tries
from shape_rl.rollout import write

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(MODEL)
meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(CACHE / "meta_*.parquet")))], ignore_index=True)
tries = load_tries(list(meta.prompt_id.unique()), set(meta.source))
t0, rows = time.time(), []
for n, r in enumerate(meta.itertuples()):
    tw = -1
    if r.ans:
        pat = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(r.ans) + r"(?![0-9A-Za-z])")
        resp = tries[r.prompt_id][2][int(r.g)].tolist()
        T1 = int(r.T1)
        if pat.search(tok.decode(resp[:T1])):
            lo, hi = 0, T1  # predicate false at lo (empty prefix), true at hi
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if pat.search(tok.decode(resp[:mid])) else (mid, hi)
            tw = hi
    rows.append(dict(prompt_id=r.prompt_id, g=int(r.g), ans_len=len(r.ans), t_written=tw))
    if n % 2000 == 0:
        print(f"[written] {n + 1}/{len(meta)} tries, {(time.time() - t0) / 60:.1f} min", flush=True)
d = pd.DataFrame(rows)
write(d, OUT)
a = d[d.ans_len > 0]
print(f"[written] done: {len(d)} tries; answer written before T1 in {(a.t_written >= 0).mean():.3f} of tries with an answer "
      f"({(a[a.ans_len <= 2].t_written >= 0).mean():.3f} for 1-2 characters, {(a[a.ans_len > 2].t_written >= 0).mean():.3f} for longer)", flush=True)
