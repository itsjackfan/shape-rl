"""Far from the answer (Kaden, 2026-11-17: "Yes" to the two reads).
movement  How much of the real movement toward a try's outcome happens far before its answer first appears? Stretches
          between consecutive measured points (old set: 16 points per try, at or before the box; competition set: every
          256 tokens, before the box), movement toward the outcome = value change times +1 if the try ends right, -1 if
          wrong (old set: the trace's reward, the continuations' grader; competition: the first-answer grade, the
          continuations' grader there). Stretches before the first appearance f (cat_cuts.py) are split by how far they
          end before it: <= 256, 257-1,024, > 1,024 tokens; then the stretch containing f, and stretches after.
          Reported: share of tokens, share of all movement, movement per 100 tokens; 95% intervals from resampling problems.
split     Competition set, value test at 1,024-token chunks (cat_value_comp.py spans of four points): the change score
          by the same distance bins, for the belief and the clean comparison readouts (cat_readout_ctrl.py no_stage_50:
          cue and ordinary states, layers 32 and 24+32), with paired differences cue minus ordinary, belief minus
          ordinary and cue minus belief per bin (since 2026-11-18, Kaden: on the problems both score, observed difference).
Usage: python cat_far.py movement OUT_JSON  |  python cat_far.py split OUT_JSON [CTRL_PARQUET]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anscat_common import CF
from cat_value import change_score, paired_shared, spans

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
BINS = ["before, ends <= 256 tokens before", "before, ends 257-1,024 tokens before", "before, ends > 1,024 tokens before", "containing", "after"]


def kind_of(ta, tb, f):
    gap = f - tb
    return np.where(tb <= f, np.where(gap <= 256, BINS[0], np.where(gap <= 1024, BINS[1], BINS[2])), np.where(ta >= f, BINS[4], BINS[3]))


def comp_points():
    P = pd.concat([pd.read_parquet(f, columns=["prompt_id", "trace_id", "g", "t", "T1", "y1", "v_out"]) for f in sorted(glob.glob(str(A / "points256r/points_*.parquet")))], ignore_index=True)
    P["v"] = [float(np.mean(np.asarray(x) == 1)) for x in P.v_out]
    first = pd.read_parquet(A / "readout/comp_first.parquet").set_index("trace_id")
    P["first"] = first["first"].reindex(P.trace_id).values
    P["ans_len"] = first.ans_len.reindex(P.trace_id).values
    return P.sort_values(["trace_id", "t"]).reset_index(drop=True)


if __name__ == "__main__":  # importable by cat_far_power.py
    mode, OUT = sys.argv[1], Path(sys.argv[2])
    out = {}
    if mode == "movement":
        sets = {}
        # old set
        idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "trace_id", "reward", "t", "v_out"])
        pts = pd.read_parquet(A / "bench/bench_points.parquet")
        pts = pts[pts.row >= 0]
        first = pd.read_parquet(A / "readout/bench_first.parquet").set_index("trace_id")
        rows = []
        for tid, g in idx[idx.trace_id.isin(set(pts.trace_id))].groupby("trace_id"):
            T1 = int(pts[pts.trace_id == tid].T1.iloc[0])
            v = g.assign(v=[float(np.mean(np.asarray(x) > 0)) for x in g.v_out]).groupby("t").v.mean().sort_index()
            v = v[v.index <= T1]
            sign = 1.0 if g.reward.iloc[0] > 0 else -1.0
            f = int(first.loc[tid, "first"])
            for a in range(len(v) - 1):
                rows.append(dict(prompt_id=g.prompt_id.iloc[0], ta=int(v.index[a]), tb=int(v.index[a + 1]), f=f, toward=(v.values[a + 1] - v.values[a]) * sign,
                                 long=first.loc[tid, "ans_len"] >= 3))
        sets["old set"] = pd.DataFrame(rows)
        # competition set
        P = comp_points()
        rows = []
        for tid, g in P.groupby("trace_id"):
            sign = 1.0 if g.y1.iloc[0] else -1.0
            for a in range(len(g) - 1):
                rows.append(dict(prompt_id=g.prompt_id.iloc[0], ta=int(g.t.iloc[a]), tb=int(g.t.iloc[a + 1]), f=int(g["first"].iloc[0]),
                                 toward=(g.v.iloc[a + 1] - g.v.iloc[a]) * sign, long=g.ans_len.iloc[0] >= 3))
        sets["competition set"] = pd.DataFrame(rows)
        for sname, S in sets.items():
            S["kind"] = kind_of(S.ta.values, S.tb.values, S.f.values)
            S["tokens"] = S.tb - S.ta
            probs = S.prompt_id.unique()
            pi = pd.Index(probs).get_indexer(S.prompt_id)
            Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))

            def ratio(num, den):
                n, d = np.bincount(pi, weights=num, minlength=len(probs)), np.bincount(pi, weights=den, minlength=len(probs))
                m = n[Bt].sum(1) / np.maximum(d[Bt].sum(1), 1e-9)
                return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

            for ln, lm in (("answers of 3+ characters", S.long.values), ("all answers", np.ones(len(S), bool))):
                res = {"stretches": int(lm.sum())}
                tot = np.where(lm, S.toward.values, 0.0)
                for k in BINS:
                    m = lm & (S.kind.values == k)
                    x, tk = np.where(m, S.toward.values, 0.0), np.where(m, S.tokens.values, 0.0)
                    res[k] = {"stretches": int(m.sum()), "token_share": round(float(tk.sum() / S.tokens.values[lm].sum()), 4),
                              "movement_share": round(float(x.sum() / tot.sum()), 4), "movement_share_ci95": ratio(x, tot),
                              "per_100_tokens": round(float(100 * x.sum() / max(tk.sum(), 1)), 4)}
                out.setdefault(sname, {})[ln] = res
                print(f"== {sname}, {ln}: {res['stretches']} stretches", flush=True)
                for k in BINS:
                    x = res[k]
                    print(f"   {k:<40} tokens {x['token_share']:.2f}  movement {x['movement_share']:+.2f} {x['movement_share_ci95']}  per 100 tokens {x['per_100_tokens']:+.4f}", flush=True)
    else:
        P = comp_points()
        y = P.v.values
        prob = P.prompt_id.values
        vals = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief}
        ctrl = pd.read_parquet(sys.argv[3] if len(sys.argv) > 3 else A / "readout/ctrl_comp.parquet").set_index(["trace_id", "t"])
        key = pd.MultiIndex.from_arrays([P.trace_id.values, P.t.values])
        V = {"belief": vals["belief"].reindex(key).values.astype(float)}
        for c in ("readout_cue_32_no_stage_50", "readout_cue_24+32_no_stage_50", "readout_plain_32_no_stage_50", "readout_plain_24+32_no_stage_50"):
            V[c.replace("_no_stage_50", " (clean)")] = ctrl[c].reindex(key).values.astype(float)
        a, b = spans(P, 4)
        kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
        probs = np.unique(prob)
        Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))

        def boot(per):
            r = np.array([per.get(p, (0.0, 0))[0] for p in probs])
            n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
            return (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)

        for k in BINS + ["all 1,024-token spans"]:
            m = (kind == k) if k in BINS else np.ones(len(a), bool)
            per = {nm: change_score(v, y, prob, a[m], b[m])[2] for nm, v in V.items()}
            res = {"spans": int(m.sum())}
            for nm in V:
                bb = boot(per[nm])
                res[nm] = {"score": round(float(change_score(V[nm], y, prob, a[m], b[m])[0]), 4), "ci95": [round(float(np.percentile(bb, q)), 4) for q in (2.5, 97.5)]}
            for x_, y_ in (("readout_cue_32 (clean)", "readout_plain_32 (clean)"), ("readout_cue_24+32 (clean)", "readout_plain_24+32 (clean)"),
                           ("belief", "readout_plain_32 (clean)"), ("readout_cue_32 (clean)", "belief")):
                d0, d, nsh = paired_shared(per[x_], per[y_], probs, Bt)  # on the problems both score (2026-11-18)
                res[f"{x_} minus {y_}"] = {"mean": round(d0, 4), "ci95": [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)], "shared_problems": nsh}
            out[k] = res
            print(f"== {k} ({res['spans']} spans): " + "  ".join(f"{nm} {res[nm]['score']:+.3f}{res[nm]['ci95']}" for nm in V), flush=True)
            for dk in [x for x in res if " minus " in x]:
                print(f"   {dk}: {res[dk]['mean']:+.3f} {res[dk]['ci95']}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
