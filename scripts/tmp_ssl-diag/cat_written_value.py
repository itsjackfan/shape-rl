"""Do the measured value changes sit where a try first writes its answer? (Kaden, 2026-11-17: "Yes", with the six design
choices below.) Purpose: the cue state shows a try's answer only once the answer is in the text; if the real chance of
being right also moves mostly at that moment, a readout of written answers already gives real credit (to the stretch
that produces the answer); if it moves earlier, the signal must be found before the answer.
Data: the old value-test set (cf-data/full/index.parquet: 925 tries of 272 problems, 16 measured points per try, 8
continuations each; value = share of continuations graded right).
  1. unit: the stretch between two consecutive measured points of a try (points at the same t are averaged);
  2. first appearance f: the first response position where the try's own first answer (bench_meta.ans, raw box content)
     appears in its text as a standalone string (rule of cat_written.py); if never before the box, f = T1 (the box);
  3. stretch kinds: before (ends at or before f), containing (starts before f and ends at or after it), after;
  4. main measure: movement toward the try's own outcome, (v_end - v_start) times +1 if the try is graded right, -1 if
     wrong (the trace's own reward, the grader of the continuations), per stretch and per 100 tokens;
  5. second measure: the share of all movement toward the outcome that happens in the containing stretches (ratio of sums);
  6. scope: all measured points, and only points at or before the box (t <= T1); answers of 3+ characters as the
     headline, 1-2 characters apart; 95% intervals from resampling problems.
Usage: python cat_written_value.py BENCH OUT_JSON
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from anscat_common import CF, MODEL

BENCH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(MODEL)
idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "reward", "t", "v_out"])
meta = pd.read_parquet(BENCH / "bench_meta.parquet").set_index(["prompt_id", "g"])
traces = pd.concat([pd.read_parquet(f, columns=["trace_id", "token_ids"]) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
traces = traces[traces.trace_id.isin(set(idx.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
idx["v"] = idx.v_out.map(lambda x: float(np.mean(np.asarray(x) > 0)))
rows = []
for tid, g in idx.groupby("trace_id"):
    pid, gi_, plen = g.prompt_id.iloc[0], int(g.sample_idx.iloc[0]), int(g.prompt_len.iloc[0])
    m = meta.loc[(pid, gi_)]
    T1, ans = int(m.T1), m.ans
    if not ans:
        continue
    resp = [int(x) for x in traces.loc[tid, "token_ids"]][plen:]
    pat = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(ans) + r"(?![0-9A-Za-z])")
    f = T1
    if pat.search(tok.decode(resp[:T1])):
        lo, hi = 0, T1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if pat.search(tok.decode(resp[:mid])) else (mid, hi)
        f = hi
    pts = g.groupby("t").v.mean().sort_index()
    sign = 1.0 if g.reward.iloc[0] > 0 else -1.0
    t_, v_ = pts.index.values, pts.values
    for a in range(len(t_) - 1):
        s, e = int(t_[a]), int(t_[a + 1])
        kind = "before" if e <= f else ("after" if s >= f else "containing")
        rows.append(dict(prompt_id=pid, trace_id=tid, start=s, end=e, kind=kind, toward=(v_[a + 1] - v_[a]) * sign,
                         tokens=e - s, short=len(ans) <= 2, in_box_scope=e <= T1, written_before_box=f < T1))
S = pd.DataFrame(rows)
probs = S.prompt_id.unique()
B = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
pi = pd.Index(probs).get_indexer(S.prompt_id)


def boot(num, den=None):
    """ratio of problem-resampled sums: mean of num per row (den None) or sum(num) / sum(den)."""
    n = np.bincount(pi, weights=num, minlength=len(probs))
    d = np.bincount(pi, weights=np.ones(len(num)) if den is None else den, minlength=len(probs))
    m = n[B].sum(1) / np.maximum(d[B].sum(1), 1e-9)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


out = {}
for scope_name, scope in (("all measured points", np.ones(len(S), bool)), ("points at or before the box", S.in_box_scope.values)):
    for length, lm in (("answers of 3+ characters", ~S.short.values), ("answers of 1-2 characters", S.short.values), ("all answers", np.ones(len(S), bool))):
        sel = scope & lm
        res = {"stretches": int(sel.sum()), "tries": int(S.trace_id[sel].nunique())}
        for k in ("before", "containing", "after"):
            m = sel & (S.kind.values == k)
            x = np.where(m, S.toward.values, 0.0)
            tk = np.where(m, S.tokens.values, 0.0)
            res[k] = {"stretches": int(m.sum()), "token_share": round(float(tk.sum() / S.tokens.values[sel].sum()), 4),
                      "toward_per_stretch": round(float(S.toward.values[m].mean()), 4) if m.any() else None,
                      "toward_per_stretch_ci95": boot(x, m.astype(float)),
                      "toward_per_100_tokens": round(float(100 * x.sum() / max(tk.sum(), 1)), 4),
                      "toward_per_100_tokens_ci95": [round(100 * v, 4) for v in boot(x, tk)],
                      "share_of_all_movement": round(float(x.sum() / S.toward.values[sel].sum()), 4),
                      "share_ci95": boot(x, np.where(sel, S.toward.values, 0.0))}
        out.setdefault(scope_name, {})[length] = res
OUT.write_text(json.dumps(out, indent=1))
for sc, d in out.items():
    for ln, r in d.items():
        print(f"== {sc}, {ln}: {r['stretches']} stretches of {r['tries']} tries", flush=True)
        for k in ("before", "containing", "after"):
            x = r[k]
            print(f"   {k:<10} {x['stretches']:>5} stretches, {x['token_share']:.2f} of tokens: toward outcome per stretch {x['toward_per_stretch']} "
                  f"{x['toward_per_stretch_ci95']}, per 100 tokens {x['toward_per_100_tokens']} {x['toward_per_100_tokens_ci95']}, "
                  f"share of all movement {x['share_of_all_movement']} {x['share_ci95']}", flush=True)
