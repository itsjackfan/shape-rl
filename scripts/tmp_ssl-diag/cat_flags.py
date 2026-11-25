"""Tries whose first-answer position came from the word "boxed" in plain text (Opus review, 2026-11-15): the cache and
bench metadata were written before anscat_common.first_answer skipped such tokens. For every try with an answer, the
saved T1 must start a real "\\boxed" (the text of tokens [T1, T1 + 3) holds it); where it does not, the patched finder
gives the true T1, E and answer. Analyses drop the flagged tries (their state grid stops early).
Usage: python cat_flags.py ANSCAT     (reads ANSCAT/cache/meta_*.parquet and ANSCAT/bench/bench_meta.parquet; writes
  ANSCAT/flags.parquet: where, prompt_id, g, T1_old, T1_new, E_old, E_new, ans_old, ans_new)
"""
import glob
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from anscat_common import MODEL, first_answer, load_tries

A = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(MODEL)
metas = [(Path(f).stem, pd.read_parquet(f)) for f in sorted(glob.glob(str(A / "cache" / "meta_*.parquet")))]
metas.append(("bench", pd.read_parquet(A / "bench" / "bench_meta.parquet")))
rows, n = [], 0
for where, m in metas:
    tries = load_tries(m.prompt_id.unique(), set(m.source))
    for r in m[m.has_box].itertuples():
        resp = tries[r.prompt_id][2][int(r.g)].tolist()
        n += 1
        if "\\boxed" in tok.decode(resp[int(r.T1): int(r.T1) + 3]):
            continue
        T1, E, ans = first_answer(tok, resp)
        rows.append(dict(where=where, prompt_id=r.prompt_id, g=int(r.g), T1_old=int(r.T1), T1_new=int(T1), E_old=int(r.E), E_new=int(E),
                         ans_old=r.ans, ans_new=ans or ""))
    print(f"[flags] {where}: {len(m)} tries; flagged so far {len(rows)}", flush=True)
f = pd.DataFrame(rows, columns=["where", "prompt_id", "g", "T1_old", "T1_new", "E_old", "E_new", "ans_old", "ans_new"])
f.to_parquet(A / "flags.parquet")
print(f"[flags] {n} tries with an answer checked; {len(f)} flagged; answer changed in {int((f.ans_old != f.ans_new).sum())}; "
      f"T1 moved by {(f.T1_new - f.T1_old).describe().round(1).to_dict() if len(f) else {}}", flush=True)
