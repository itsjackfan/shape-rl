"""Is the sampled state value a martingale that ends at the outcome? (branch ssl-diag, exploratory; CPU; the
adviser's check before the step-credit bench, 2026-11-11.) Step credit A_k = V(s_{k+1}) - V(s_k) is unbiased only if
E[V(s_{k+1}) - V(s_k)] = 0 for every segment k; the 16 states sit at positions chosen from the whole try (8 among its
top-20% entropy tokens, 8 uniform over [1, T-2]), not at stopping times, and length predicts outcome here, so drift is
possible.

Data: the 272 Monte Carlo problems of cf-data/full (925 tries, 2 solved + 2 failed at most per problem, graded at
16,384 tokens; continuations from state t were capped at 16,384 - t new tokens, the same total cap as the tries).
Segments k = 0..16 between V_0 = loo (mean outcome of the other 7 of the problem's 8 tries), V_1..V_16 = the sampled
values of the try's states in order of position, and V_17 = y. Two conventions for a cut-off continuation (code -1):
counted as a failure (as the tries are graded: y = 0 when cut off), or dropped (as gradient_replay.py did).
Per increment: the class-weighted mean over tries (weight = #tries of that outcome among the 8 / #selected of that
outcome, so the selected tries stand for all 8), its standard error over 2,000 problem bootstraps, and the same split
by the kind of the later state (entropy or random).
Usage: python martingale_check.py D OUT   (writes OUT/martingale_check.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "t", "kind", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
probs = sorted(ix.prompt_id.unique())

rows = {c: [] for c in ("p", "w", "y", "dV_fail", "dV_drop", "kind_next", "len_rank")}  # one row per try: 17 increments
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == 1).sum()) if c else int((sel.reward != 1).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        y = float(r.reward == 1)
        st = d[d.trace_id == r.trace_id].sort_values("t")
        v = np.stack(st.v_out.map(np.asarray).values)  # [16, 8]
        V_fail = (v == 1).mean(1)
        with np.errstate(invalid="ignore"):
            V_drop = np.where((v >= 0).any(1), (v == 1).sum(1) / (v >= 0).sum(1), np.nan)
        loo = float(np.delete(y8, r.sample_idx).mean())
        for name, V in (("dV_fail", V_fail), ("dV_drop", V_drop)):
            rows[name].append(np.diff(np.concatenate([[loo], V, [y]])))
        rows["p"].append(p_i)
        rows["w"].append(float((y8 == y).sum() / n_sel[int(y)]))
        rows["y"].append(y)
        rows["kind_next"].append(np.concatenate([st.kind.values, ["end"]]))
A = {k: np.array(v) for k, v in rows.items()}
P = A["p"]
print(f"[mart] {len(probs)} problems, {len(P)} tries", flush=True)


def wmean(x, w):
    ok = ~np.isnan(x)
    return float((x[ok] * w[ok]).sum() / w[ok].sum())


rng = np.random.default_rng(0)
boots = [np.bincount(rng.integers(len(probs), size=len(probs)), minlength=len(probs)) for _ in range(2000)]
res = {"problems": len(probs), "tries": int(len(P))}
for name in ("dV_fail", "dV_drop"):
    X = A[name]  # [tries, 17]
    est = [wmean(X[:, k], A["w"]) for k in range(17)]
    se = np.std([[wmean(X[:, k], A["w"] * b[P]) for k in range(17)] for b in boots], 0)
    tot = wmean(np.nansum(X, 1), A["w"])
    res[name] = {"mean_increment": est, "se": se.tolist(), "sum_of_increments_mean": tot,
                 "abs_z_max": float(np.max(np.abs(np.array(est) / se)))}
    for kind in ("entropy", "random"):
        m = A["kind_next"][:, :16] == kind  # increments that end at a state of this kind (k = 0..15)
        x = X[:, :16][m]
        w = np.broadcast_to(A["w"][:, None], m.shape)[m]
        res[name][f"into_{kind}"] = wmean(x, w)
    print(f"[mart] {name}: increments " + " ".join(f"{e:+.3f}" for e in est) +
          f"\n[mart]   se " + " ".join(f"{s:.3f}" for s in se) + f"; max |z| {res[name]['abs_z_max']:.1f}; "
          f"into entropy states {res[name]['into_entropy']:+.4f}, into random states {res[name]['into_random']:+.4f}", flush=True)
# mean squared increment per segment (the true-value share of each segment, before noise), sampled-noise estimate
v_all = np.stack(ix.sort_values(["trace_id", "t"]).groupby("trace_id").v_out.apply(lambda s: np.stack(s.map(np.asarray).values)).values)
Vf = (v_all == 1).mean(2)
res["mean_binomial_noise_var_8"] = float((Vf * (1 - Vf) / 7).mean())  # unbiased per-state variance of the 8-sample mean
print(f"[mart] mean sampling variance of one 8-sample state value: {res['mean_binomial_noise_var_8']:.4f}", flush=True)
(OUT / "martingale_check.json").write_text(json.dumps(res, indent=1))
