"""Where does the clean comparison readout's value-test score sit, by distance before the answer? (Kaden, 2026-11-17:
"Yes" to the two reads.) Old set, the value test unchanged (spans of every fourth point, points at or before the first
answer, within-problem Spearman of value changes; cat_value.py), split as cat_belief_split.py: spans before the first
appearance of the try's answer by how far they end before it (<= 256, 257-1,024, > 1,024 tokens), the span containing
it, and spans after. Values: the belief, and the readouts of cat_readout_ctrl.py without stage knowledge and without the
try's own points (cue and ordinary states, layers 32 and 24+32). Each readout is paired with the belief in every bin,
with a 95% interval from resampling problems (the same resample for both); since 2026-11-18 (Kaden) on the
problems both score, with the observed difference.
Usage: python cat_distance_split.py BENCH CTRL_PARQUET FIRST_PARQUET OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anscat_common import CF
from cat_value import change_score, paired_shared, spans

B, CTRL, FIRST, OUT = (Path(x) for x in sys.argv[1:5])
idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out"])
pts = pd.read_parquet(B / "bench_points.parquet")
P = pts[pts.row.values >= 0].reset_index(drop=True)
I = idx.loc[P.row.values].reset_index(drop=True)
prob = I.prompt_id.values
y = (np.stack(I.v_out.values) == 1).mean(1)
T1 = P.T1.values.copy()
fl = pd.read_parquet(B.parent / "flags.parquet")
fl = fl[fl["where"] == "bench"].set_index(fl[fl["where"] == "bench"].prompt_id + "-" + fl[fl["where"] == "bench"].g.astype(str)).T1_new
T1 = np.array([fl.get(tid, x) for tid, x in zip(P.trace_id.values, T1)])
before = P.t.values <= T1
vals = {"belief": pd.read_parquet(B / "belief.parquet").set_index("row").V_belief.reindex(P.row.values).values.astype(float)}
ctrl = pd.read_parquet(CTRL).set_index("row")
for c in ("readout_cue_32_no_stage_50", "readout_cue_24+32_no_stage_50", "readout_plain_32_no_stage_50", "readout_plain_24+32_no_stage_50"):
    vals[c.replace("_no_stage_50", " (clean)")] = ctrl[c].reindex(P.row.values).values.astype(float)
fr = pd.read_parquet(FIRST).set_index("trace_id")
a4, b4 = spans(P)
ok = before[a4] & before[b4]
a, b = a4[ok], b4[ok]
f_ = fr["first"].reindex(P.trace_id.values[a]).values
ta, tb = P.t.values[a], P.t.values[b]
gap = f_ - tb
bins = {"before, ends <= 256 tokens before the answer": (tb <= f_) & (gap <= 256),
        "before, ends 257-1,024 tokens before": (tb <= f_) & (gap > 256) & (gap <= 1024),
        "before, ends > 1,024 tokens before": (tb <= f_) & (gap > 1024),
        "containing the first appearance": (ta < f_) & (tb > f_),
        "after": ta >= f_, "all spans": np.ones(len(a), bool)}
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))


def boot(per):
    r = np.array([per.get(p, (0.0, 0))[0] for p in probs])
    n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
    return (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)


out = {}
for bname, m in bins.items():
    res = {"spans": int(m.sum())}
    per = {}
    for name, V in vals.items():
        rho, _, per[name] = change_score(V, y, prob, a[m], b[m])
        bb = boot(per[name])
        res[name] = {"score": round(rho, 4), "ci95": [round(float(np.percentile(bb, q)), 4) for q in (2.5, 97.5)]}
    for name in vals:
        if name != "belief":
            d0, d, nsh = paired_shared(per[name], per["belief"], probs, Bt)  # on the problems both score (2026-11-18)
            res[name]["minus_belief"] = round(d0, 4)
            res[name]["minus_belief_shared_problems"] = nsh
            res[name]["minus_belief_ci95"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
    out[bname] = res
    print(f"== {bname} ({res['spans']} spans): belief {res['belief']['score']:+.3f} {res['belief']['ci95']}", flush=True)
    for name in vals:
        if name != "belief":
            x = res[name]
            print(f"   {name:<30} {x['score']:+.3f} {x['ci95']}  minus belief {x['minus_belief']:+.3f} {x['minus_belief_ci95']}", flush=True)
OUT.write_text(json.dumps(out, indent=1))
