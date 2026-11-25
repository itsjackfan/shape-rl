"""Can the value test see credit far from the answer? (Kaden, 2026-11-17: "Yes".) The half-against-half agreement used as
the ceiling of the planted control (cat_value.py labels: half A = continuations 1-4, half B = 5-8): the change score of
the half-A value against half-B labels, restricted to the spans of each distance bin before the answer's first
appearance (<= 256, 257-1,024, > 1,024 tokens; containing; after; all), with a 95% interval from resampling problems.
Old set: the value test's spans (every fourth measured point, points at or before the first answer). Competition set:
spans of 256 and of 1,024 tokens. Near zero in a bin = the test cannot see credit there with 8 continuations.
Usage: python cat_far_power.py OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anscat_common import CF
from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, spans

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
OUT = Path(sys.argv[1])


def halves(v_out, pos):
    v = np.stack(v_out) == pos
    return v[:, :4].mean(1), v[:, 4:].mean(1)


def table(VA, VB, prob, a, b, kind):
    probs = np.unique(prob)
    Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
    res = {}
    for k in BINS + ["all spans"]:
        m = (kind == k) if k in BINS else np.ones(len(a), bool)
        rho, _, per = change_score(VA, VB, prob, a[m], b[m])
        r = np.array([per.get(p, (0.0, 0))[0] for p in probs])
        n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
        bb = (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)
        res[k] = {"spans": int(m.sum()), "problems_scored": len(per), "half_against_half": round(rho, 4),
                  "ci95": [round(float(np.percentile(bb, q)), 4) for q in (2.5, 97.5)]}
        print(f"   {k:<40} {res[k]['spans']:>6} spans: half against half {rho:+.3f} {res[k]['ci95']}", flush=True)
    return res


out = {}
# old set
idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out"])
pts = pd.read_parquet(A / "bench/bench_points.parquet")
P = pts[pts.row.values >= 0].reset_index(drop=True)
I = idx.loc[P.row.values].reset_index(drop=True)
T1 = P.T1.values.copy()
fl = pd.read_parquet(A / "flags.parquet")
fl = fl[fl["where"] == "bench"].set_index(fl[fl["where"] == "bench"].prompt_id + "-" + fl[fl["where"] == "bench"].g.astype(str)).T1_new
T1 = np.array([fl.get(tid, x) for tid, x in zip(P.trace_id.values, T1)])
before = P.t.values <= T1
VA, VB = halves(I.v_out.values, 1)
a4, b4 = spans(P)
ok = before[a4] & before[b4]
a, b = a4[ok], b4[ok]
f_ = pd.read_parquet(A / "readout/bench_first.parquet").set_index("trace_id")["first"].reindex(P.trace_id.values[a]).values
print("== old set, value-test spans", flush=True)
out["old set"] = table(VA, VB, I.prompt_id.values, a, b, kind_of(P.t.values[a], P.t.values[b], f_))
# competition set
C = comp_points()
VA, VB = halves(C.v_out.values, 1)
for step, name in ((1, "256-token spans"), (4, "1,024-token spans")):
    a, b = spans(C, step)
    print(f"== competition set, {name}", flush=True)
    out[f"competition set, {name}"] = table(VA, VB, C.prompt_id.values, a, b, kind_of(C.t.values[a], C.t.values[b], C["first"].values[a]))
OUT.write_text(json.dumps(out, indent=1))
