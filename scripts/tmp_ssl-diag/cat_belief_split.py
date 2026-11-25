"""Where does the untrained belief's value-test score come from? (Kaden, 2026-11-17: "Go ahead with the CPU check.")
The old set's value test (cat_value.py, unchanged): spans from each measured point to the fourth point after it within a
try, points at or before the try's first answer (t <= T1, flag-corrected), score = within-problem Spearman of predicted
against measured value changes, weighted by spans (change_score). The belief = bench/belief.parquet (V_belief).
Split: each span by the first appearance f of the try's own answer in its text (the rule of cat_written.py; f = T1 if it
first appears in the box): before (span ends at or before f), containing (starts before f, ends at or after it), after
(starts at or after f). For each kind: the value test's own statistic restricted to that kind's spans, and a pooled
Spearman over the kind's spans; 95% intervals from resampling problems; answers of 3+ characters and 1-2 characters apart.
Added (Kaden, 2026-11-17: "Yes" to the leakage and cut checks), when CUTS (cat_cuts.py bench_cuts.parquet) is given:
  - leakage: the "before" spans by how far their end lies before the first appearance: <= 256, 257-1,024, > 1,024 tokens;
  - cuts: all spans by where their cuts fall, the worse of the two end points (inside math > mid-line > line break / start).
Usage: python cat_belief_split.py BENCH OUT_JSON [CUTS]
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from anscat_common import CF, MODEL
from cat_value import change_score, spans

B, OUT = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(MODEL)
idx = pd.read_parquet(f"{CF}/index.parquet")
pts = pd.read_parquet(B / "bench_points.parquet")
P = pts[pts.row.values >= 0].reset_index(drop=True)
I = idx.loc[P.row.values].reset_index(drop=True)
prob = I.prompt_id.values
y = (np.stack(I.v_out.values) == 1).mean(1)
V = pd.read_parquet(B / "belief.parquet").set_index("row").V_belief.reindex(P.row.values).values.astype(float)
T1 = P.T1.values.copy()
fl = pd.read_parquet(B.parent / "flags.parquet")
fl = fl[fl["where"] == "bench"].set_index(fl[fl["where"] == "bench"].prompt_id + "-" + fl[fl["where"] == "bench"].g.astype(str)).T1_new
T1 = np.array([fl.get(tid, x) for tid, x in zip(P.trace_id.values, T1)])
before = P.t.values <= T1
meta = pd.read_parquet(B / "bench_meta.parquet").set_index(["prompt_id", "g"])
traces = pd.concat([pd.read_parquet(f, columns=["trace_id", "token_ids"]) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
traces = traces[traces.trace_id.isin(set(P.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
first, alen = {}, {}
for tid, g in I.groupby(P.trace_id.values):
    pid, gi_, plen = g.prompt_id.iloc[0], int(g.sample_idx.iloc[0]), int(g.prompt_len.iloc[0])
    m = meta.loc[(pid, gi_)]
    ans, t1 = m.ans, int(T1[P.trace_id.values == tid][0])
    alen[tid] = len(ans)
    f = t1
    if ans:
        resp = [int(x) for x in traces.loc[tid, "token_ids"]][plen:]
        pat = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(ans) + r"(?![0-9A-Za-z])")
        if pat.search(tok.decode(resp[:t1])):
            lo, hi = 0, t1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if pat.search(tok.decode(resp[:mid])) else (mid, hi)
            f = hi
    first[tid] = f
a4, b4 = spans(P)
ok = before[a4] & before[b4]
a, b = a4[ok], b4[ok]
f_ = np.array([first[t] for t in P.trace_id.values[a]])
ta, tb = P.t.values[a], P.t.values[b]
kind = np.where(tb <= f_, "before", np.where(ta >= f_, "after", "containing"))
short = np.array([alen[t] <= 2 for t in P.trace_id.values[a]])
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))


def score(sel):
    rho, sign, per = change_score(V, y, prob, a[sel], b[sel])
    r = np.array([per.get(p, (0.0, 0))[0] for p in probs])
    n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
    boot = (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)
    dp, dy = V[b[sel]] - V[a[sel]], y[b[sel]] - y[a[sel]]
    pooled = spearmanr(dp, dy)[0] if sel.sum() > 2 else float("nan")
    return {"spans": int(sel.sum()), "problems_scored": len(per), "change_score": round(rho, 4),
            "change_score_ci95": [round(float(np.quantile(boot, q)), 4) for q in (0.025, 0.975)],
            "sign_agreement": round(sign, 4), "pooled_spearman": round(float(pooled), 4),
            "mean_span_tokens": round(float((tb - ta)[sel].mean()), 1)}


out = {}
if len(sys.argv) > 3:
    cuts = pd.read_parquet(sys.argv[3]).set_index(["trace_id", "t"]).cut
    tid_a = P.trace_id.values[a]
    ca = cuts.reindex(pd.MultiIndex.from_arrays([tid_a, ta])).values
    cb = cuts.reindex(pd.MultiIndex.from_arrays([tid_a, tb])).values
    rank = {"start": 0, "line break": 0, "mid-line": 1, "inside math": 2}
    worse = np.array([max(rank[x], rank[z]) for x, z in zip(ca, cb)])
    gap = f_ - tb
    for ln, lm in (("all answers", np.ones(len(a), bool)), ("answers of 3+ characters", ~short)):
        bk = lm & (kind == "before")
        out[f"leakage, {ln}"] = {nm: score(bk & m) for nm, m in (("ends <= 256 tokens before", gap <= 256),
                                                                ("ends 257-1,024 tokens before", (gap > 256) & (gap <= 1024)),
                                                                ("ends > 1,024 tokens before", gap > 1024))}
        out[f"cuts, {ln}"] = {nm: score(lm & (worse == v)) for nm, v in (("clean (line break or start)", 0), ("mid-line", 1), ("inside math", 2))}
        out[f"cuts, before spans, {ln}"] = {nm: score(bk & (worse == v)) for nm, v in (("clean (line break or start)", 0), ("mid-line", 1), ("inside math", 2))}
for ln, lm in (("all answers", np.ones(len(a), bool)), ("answers of 3+ characters", ~short), ("answers of 1-2 characters", short)):
    out[ln] = {"all spans": score(lm), **{k: score(lm & (kind == k)) for k in ("before", "containing", "after")}}
OUT.write_text(json.dumps(out, indent=1))
for ln, d in out.items():
    print(f"== {ln}", flush=True)
    for k, v in d.items():
        print(f"   {k:<10} {v['spans']:>5} spans ({v['problems_scored']} problems scored, mean {v['mean_span_tokens']} tokens): change score "
              f"{v['change_score']:+.3f} {v['change_score_ci95']}, pooled {v['pooled_spearman']:+.3f}, sign {v['sign_agreement']:.3f}", flush=True)
