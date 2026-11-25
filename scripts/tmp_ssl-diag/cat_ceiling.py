"""Target ceiling and two signal screens on saved continuations (Kaden, 2026-11-19, approved list choice 12 and choice 14:
"run now"). Competition set, the same spans, bins and same-span rule as cat_size_audit.py. Each "reader" below is built
from continuations 1-4 of a point and scored against the measured value of continuations 5-8 (and the reverse; the two
directions averaged), so its noise is independent of the label:
  raw value            share of continuations 1-4 graded correct (the 4-continuation reader of the audit);
  target ceiling       the adapter's readout formula applied to the continuations' answers: an answer that another try of
                       the problem reached gets that category's grade (mean first-answer grade of the OTHER tries in it), an
                       answer no other try reached gets the training share of such answers that are correct, no answer 0;
                       = what a perfect reader of the answer target could give, through this readout's grades;
  agreement            share of continuations 1-4 whose answer another try reached;
  tokens left          mean length of continuations 1-4 (sign expected negative).
Reported per bin: rank score (cat_value.change_score, per-problem mean of the two directions, 95% interval from
resampling problems) and the pooled correlation with the true change (corrected for the noise of the 4-continuation label).
Matching of answers to categories as cat_contref.py (norm_ans, then same). Usage: python cat_ceiling.py OUT_JSON"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anscat_common import norm_ans, same
from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, spans

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
O = A / "readout/tune"
P = comp_points()
key = pd.MultiIndex.from_arrays([P.trace_id.values, P.t.values])
# ---- same-span rule of cat_size_audit.py (every reader valued at both ends)
V2 = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief.reindex(key).values}
c2 = pd.read_parquet(A / "readout/ctrl_loo3_comp.parquet").set_index(["trace_id", "t"])
V2["c"] = c2["readout_cue_32_no_stage_50"].reindex(key).values
V2["p"] = c2["readout_plain_32_no_stage_50"].reindex(key).values
for f in sorted(glob.glob(str(O / "*_p0.values.parquet"))):
    v = pd.read_parquet(f).set_index(["trace_id", "t"])
    for c in ("V_trained", "V_untrained"):
        V2[f + c] = v[c].reindex(key).values
fc = pd.read_parquet(A / "readout/fc_values_comp.parquet").set_index(["trace_id", "t"]).reindex(key)
for c in fc.columns:
    if c.startswith("fc_"):
        V2[c] = fc[c].values
fin = np.all([np.isfinite(np.asarray(x, float)) for x in V2.values()], 0)
# ---- categories, grades, continuation answers and lengths
want = set(P.prompt_id)
meta = pd.concat([m[m.prompt_id.isin(want)] for m in (pd.read_parquet(f, columns=["prompt_id", "g", "cat", "y1", "ans"]) for f in sorted(glob.glob(str(A / "cache/meta_*.parquet"))))], ignore_index=True)
unm_grade = float(torch.load(A / "adapter/readout0.pt", weights_only=False)["unm_grade"])
members, grade_of = {}, {}
for p, g in meta.groupby("prompt_id"):
    for c, ans in zip(g.cat.values, g.ans.values):
        if c >= 0 and isinstance(ans, str) and ans:
            members.setdefault(p, {}).setdefault(int(c), set()).add(norm_ans(ans))
rows_of = {p: g for p, g in meta.groupby("prompt_id")}
memo = {}


def category(p, v):
    if v is None or v == "" or p not in members:
        return -1
    if (p, v) not in memo:
        nv = norm_ans(v)
        hit = [c for c, ks in members[p].items() if nv in ks] or [c for c, ks in members[p].items() if any(same(nv, k) for k in ks)]
        memo[(p, v)] = hit[0] if hit else -2  # -2: an answer that matches no category
    return memo[(p, v)]


ext = pd.concat([pd.read_parquet(f, columns=["trace_id", "t", "v_ans", "v_len"]) for f in sorted((A / "points256r").glob("points_*.parquet"))])
ext = ext.set_index(["trace_id", "t"]).reindex(key)
vo = np.stack(P.v_out.values) == 1
N = len(P)
G = np.zeros((N, 8))  # grade of each continuation through the readout formula
SH = np.zeros((N, 8))  # continuation's answer reached by another try
LN = np.stack(ext.v_len.values).astype(float)
for n, (p, g, va) in enumerate(zip(P.prompt_id.values, P.g.values, ext.v_ans.values)):
    r = rows_of[p]
    oth = r[r.g.values != int(g)]
    for k, v in enumerate(va):
        c = category(p, v)
        in_oth = c >= 0 and (oth.cat.values == c).any()
        SH[n, k] = in_oth
        G[n, k] = oth.y1.values[oth.cat.values == c].mean() if in_oth else (0.0 if c == -1 else unm_grade)
readers = {"raw value": (vo[:, :4].mean(1), vo[:, 4:].mean(1)), "target ceiling": (G[:, :4].mean(1), G[:, 4:].mean(1)),
           "agreement": (SH[:, :4].mean(1), SH[:, 4:].mean(1)), "tokens left": (LN[:, :4].mean(1), LN[:, 4:].mean(1))}
yA, yB = vo[:, :4].mean(1), vo[:, 4:].mean(1)
prob = P.prompt_id.values
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
out = {"unmatched grade": unm_grade, "continuation answers matching no category": float(np.mean(np.array(list(memo.values())) == -2))}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    ok = fin[a] & fin[b]
    kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
    res = {}
    for k in BINS + ["all spans"]:
        m = ok & ((kind == k) if k in BINS else True)
        aa, bb = a[m], b[m]
        dA, dB = yA[bb] - yA[aa], yB[bb] - yB[aa]
        mp = float((dA * dB).mean())
        cell = {"spans": int(m.sum()), "problems": int(len(set(prob[aa]))), "true change variance": round(mp, 5)}
        for nm, (xa, xb) in readers.items():
            p1 = change_score(xa, yB, prob, aa, bb)[2]
            p2 = change_score(xb, yA, prob, aa, bb)[2]
            r_ = np.array([(p1.get(q, (0.0, 0))[0] + p2.get(q, (0.0, 0))[0]) / 2 for q in probs])
            n_ = np.array([max(p1.get(q, (0.0, 0))[1], p2.get(q, (0.0, 0))[1]) for q in probs], float)
            bs = (r_[Bt] * n_[Bt]).sum(1) / np.maximum(n_[Bt].sum(1), 1)
            corr = []
            for xs, lab_ in ((xa, dB), (xb, dA)):
                dp = xs[bb] - xs[aa]
                rel = mp / float((lab_ ** 2).mean())
                corr.append(float((dp * lab_).sum() / np.sqrt((dp ** 2).sum() * (lab_ ** 2).sum())) / np.sqrt(max(rel, 1e-12)))
            cell[nm] = {"rank": round(float((r_ * n_).sum() / max(n_.sum(), 1)), 4), "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
                        "corr with true change": round(float(np.mean(corr)), 4)}
        res[k] = cell
        print(f"== {lab} | {k} ({cell['spans']} spans, {cell['problems']} problems): " + "  ".join(
            f"{nm} rank {cell[nm]['rank']:+.3f} {cell[nm]['ci95']} corr {cell[nm]['corr with true change']:+.3f}" for nm in readers), flush=True)
    out[lab] = res
print("unmatched grade", unm_grade, "| continuation answers matching no category", out["continuation answers matching no category"])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
