"""Candidate share (Kaden, 2026-11-19: "I accept your recommendation for all three decisions"; decision 3): on the
competition set, how much of the true value change (continuations 1-4 x 5-8, cat_size_audit.py's estimate) falls in tries
whose final answer no other try of the problem reached (the readout can only give such a try one fixed grade), against tries
with a shared answer and tries with no answer; 1,024- and 256-token spans by distance bin (cat_far.kind_of). Labels only;
no reader enters. Usage: python cat_cand_share.py OUT_JSON"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from cat_far import BINS, comp_points, kind_of
from cat_value import spans
A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
P = comp_points()
want = set(P.prompt_id)
meta = pd.concat([m[m.prompt_id.isin(want)] for m in (pd.read_parquet(f, columns=["prompt_id", "g", "cat"]) for f in sorted(glob.glob(str(A / "cache/meta_*.parquet"))))], ignore_index=True)
n_in = meta.groupby(["prompt_id", "cat"]).size()
st = {}
for p, g, c in zip(meta.prompt_id, meta.g, meta.cat):
    st[(p, int(g))] = "no answer" if c < 0 else ("answer no other try reached" if n_in[(p, c)] == 1 else "answer shared with another try")
P["status"] = [st[(p, int(g))] for p, g in zip(P.prompt_id, P.g)]
vo = np.stack(P.v_out.values) == 1
yA, yB = vo[:, :4].mean(1), vo[:, 4:].mean(1)
out = {"tries per problem (median)": float(meta.groupby("prompt_id").size().median()),
       "measured tries by status": P.drop_duplicates("trace_id").status.value_counts().to_dict()}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
    tv = (yA[b] - yA[a]) * (yB[b] - yB[a])
    s = P.status.values[a]
    res = {}
    for k in BINS[:3] + ["all spans"]:
        m = (kind == k) if k in BINS else np.ones(len(a), bool)
        cell = {"spans": int(m.sum())}
        for g in ("answer shared with another try", "answer no other try reached", "no answer"):
            mg = m & (s == g)
            cell[g] = {"share of spans": round(float(mg.sum() / m.sum()), 3),
                       "share of true change variance": round(float(tv[mg].sum() / tv[m].sum()), 3),
                       "true change variance per span": round(float(tv[mg].mean()), 5) if mg.any() else None,
                       "mean measured value": round(float(P.v.values[a][mg].mean()), 3) if mg.any() else None}
        res[k] = cell
        print(lab, k, json.dumps(cell), flush=True)
    out[lab] = res
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(out["tries per problem (median)"], out["measured tries by status"])
