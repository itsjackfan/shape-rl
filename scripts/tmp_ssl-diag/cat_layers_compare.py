"""Layer check reading (Kaden, 2026-11-19, decision 3; primary comparison named before the results, STATE.md 13:5x):
untrained readout, 4-point window, cue layer 16 minus cue layer 32, paired on shared problems (cat_value.paired_shared),
competition set, far bin, 1,024-token spans, rank score; family: every other layer-8 / layer-16 column minus its layer-32
twin, at 1,024 and 256 tokens, far bin, with interval counts. Spans and labels as cat_tune_value.py (same-span rule over the
belief, the clean readouts and every run in FOLDER). Usage: python cat_layers_compare.py FOLDER OUT_JSON"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from cat_far import BINS, comp_points, kind_of
from cat_value import change_score, paired_shared, spans
A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
P = comp_points()
key = pd.MultiIndex.from_arrays([P.trace_id.values, P.t.values])
V = {"belief": pd.read_parquet(A / "points256r/belief_comp.parquet").set_index(["trace_id", "t"]).V_belief.reindex(key).values.astype(float)}
ctrl = pd.read_parquet(A / "readout/ctrl_loo3_comp.parquet").set_index(["trace_id", "t"])
for c, nm in (("readout_cue_32_no_stage_50", "clean cue 32"), ("readout_plain_32_no_stage_50", "clean ordinary 32")):
    V[nm] = ctrl[c].reindex(key).values.astype(float)
for f in sorted(glob.glob(str(D / "*_p0.values.parquet"))):
    run = Path(f).name.replace("_p0.values.parquet", "").replace("LT32_", "").replace("_loo", "")
    v = pd.read_parquet(f).set_index(["trace_id", "t"])
    for col, lab in (("V_trained", "trained"), ("V_trained_ro", "trained ro"), ("V_untrained", "untrained")):
        V[f"{run} {lab}"] = v[col].reindex(key).values.astype(float)
fin = np.all([np.isfinite(x) for x in V.values()], 0)
y, prob = P.v.values, P.prompt_id.values
probs = np.unique(prob)
Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def boot(per):
    r = np.array([per.get(p, (0.0, 0))[0] for p in probs]); n = np.array([per.get(p, (0.0, 0))[1] for p in probs], float)
    return (r[Bt] * n[Bt]).sum(1) / np.maximum(n[Bt].sum(1), 1)


out = {}
for step, lab in ((4, "1,024-token spans"), (1, "256-token spans")):
    a, b = spans(P, step)
    ok = fin[a] & fin[b]
    kind = kind_of(P.t.values[a], P.t.values[b], P["first"].values[a])
    m = ok & (kind == BINS[2])
    per = {nm: change_score(v, y, prob, a[m], b[m]) for nm, v in V.items()}
    cell = {"spans": int(m.sum()), "problems": len(set(prob[a[m]])),
            "scores": {nm: {"rank": round(per[nm][0], 4), "ci95": q(boot(per[nm][2]))} for nm in V}, "minus layer 32": {}}
    for li in ("cue8", "cue16"):
        for w in ("w1", "w4"):
            for lab_t in ("untrained", "trained", "trained ro"):
                x, x32 = f"{li}_{w} {lab_t}", f"cue32_{w} {lab_t}"
                if x in V and x32 in V:
                    d0, d, nsh = paired_shared(per[x][2], per[x32][2], probs, Bt)
                    cell["minus layer 32"][f"{x} minus {x32}"] = {"mean": round(d0, 4), "ci95": q(d), "shared_problems": nsh}
    out[lab] = cell
    print(f"== {lab}, far ({cell['spans']} spans, {cell['problems']} problems)")
    for k, v in cell["minus layer 32"].items():
        print(f"   {k}: {v['mean']:+.4f} {v['ci95']}")
    print("   scores:", {k: v["rank"] for k, v in cell["scores"].items() if "untrained" in k or k in ("belief", "clean cue 32")})
fam = [v for lab in out for v in out[lab]["minus layer 32"].values()]
out["family"] = {"differences": len(fam), "above zero": sum(v["ci95"][0] > 0 for v in fam), "below zero": sum(v["ci95"][1] < 0 for v in fam)}
print("family:", out["family"])
OUT.write_text(json.dumps(out, indent=1))
