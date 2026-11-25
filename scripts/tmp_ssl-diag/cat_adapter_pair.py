"""Pair two adapter arms on the competition set (counted comparisons fixed before the runs, 2026-11-20): arm A's adapted
values minus arm B's, by rank (cat_value.change_score), paired on shared problems (cat_value.paired_shared), far from the
answer and in every bin, 1,024- and 256-token spans; plus each arm's jitter (consecutive-change correlation, 256-token spans)
and change size relative to the true change. Inputs: the .values.npz files written by cat_adapter_eval.py score (same points).
Primary for the SPR-inspired arm: A = spr, B = adapted, far bin, 1,024-token spans.
Usage: python cat_adapter_pair.py A_VALUES_NPZ B_VALUES_NPZ OUT_JSON [VALUE_KEY_A=on] [VALUE_KEY_B=VALUE_KEY_A]"""
import json
import sys
from pathlib import Path

import numpy as np

from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, paired_shared, spans

fa, fb, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
key = sys.argv[4] if len(sys.argv) > 4 else "on"
key_b = sys.argv[5] if len(sys.argv) > 5 else key  # e.g. the frozen-reference arm is read as cross_A (adapted points, adapter-off references)
P = comp_points()
za, zb = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
assert (za["keys"].astype(str) == P.trace_id.values.astype(str)).all() and (za["t"] == P.t.values).all()
assert (zb["keys"].astype(str) == za["keys"].astype(str)).all() and (zb["t"] == za["t"]).all()
VA, VB = za[key].astype(float), zb[key_b].astype(float)
y, prob = P.v.values, P.prompt_id.values
vo = np.stack(P.v_out.values) == 1
yA, yB = vo[:, :4].mean(1), vo[:, 4:].mean(1)
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
q95 = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
fin = np.isfinite(VA) & np.isfinite(VB)
out = {"A": str(fa), "B": str(fb), "value A": key, "value B": key_b}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    ok = fin[a] & fin[b]
    kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
    res = {}
    for k in BINS + ["all spans"]:
        m = ok & ((kind == k) if k in BINS else True)
        if m.sum() < 10:
            continue
        aa, bb = a[m], b[m]
        mp = float(((yA[bb] - yA[aa]) * (yB[bb] - yB[aa])).mean())
        cell = {"spans": int(m.sum()), "problems": int(len(set(prob[aa])))}
        per = {}
        for nm, v in (("A", VA), ("B", VB)):
            rk = change_score(v, y, prob, aa, bb)
            per[nm] = rk[2]
            dp = v[bb] - v[aa]
            cell[nm] = {"rank": round(rk[0], 4), "change size / true change size": round(float(np.sqrt((dp ** 2).mean() / mp)), 4) if mp > 0 else None}
            if step == 1:
                start = {int(x): i for i, x in enumerate(a)}
                jj = np.array([i for i in np.flatnonzero(m) if int(b[i]) in start and m[start[int(b[i])]]], int)
                kk = np.array([start[int(b[i])] for i in jj], int)
                if len(jj) > 10:
                    d_ = v[b] - v[a]
                    cell[nm]["jitter (consecutive-change correlation)"] = round(float(np.corrcoef(d_[jj], d_[kk])[0, 1]), 4)
        d0, dd, nsh = paired_shared(per["A"], per["B"], probs, Bt)
        cell["A minus B"] = {"mean": round(d0, 4), "ci95": q95(dd), "shared_problems": nsh} if nsh > 0 else {"mean": None}
        res[k] = cell
        print(f"== {lab} | {k}: A {cell['A']['rank']:+.4f} B {cell['B']['rank']:+.4f} | A minus B {cell['A minus B']}", flush=True)
    out[lab] = res
out_json.write_text(json.dumps(out, indent=1))
