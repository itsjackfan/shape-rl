"""Where the step-credit prize sits along the try (branch ssl-diag, exploratory, descriptive; registered in STATE.md
2026-11-11 before it ran). Same data, sketches, weights and bootstraps as step_bench.py (see its header).

A value that is perfect only from a cut c of the try's length on: V = loo at the measured states before c and the
sampled value at and after c, so the segments before c get no credit and the segment that crosses c gets the whole
change accumulated since loo; c = 0 is the perfect value at all 16 states, c = 1 the constant control. Per cut, in
step-credit form (lam = 0):
  S_clean ratio  trace of the cross-covariance of the half-A and half-B versions over leave-one-out's S (Monte Carlo
                 noise removed through the independent halves)
  alpha          same-segment slope of the increments against the halves, computed on the half-B version (no noise
                 shared with half A); 1 at c = 0, the constant control's 0.22 at c = 1
  eff_opt        alpha^2 / S_clean ratio;  eff_pess = (alpha_same_scale / alpha_loo)^2 / S_clean ratio, as step_bench.py
Reading: the share of the prize (eff at c = 0) that a value accurate only late in the try collects, e.g. one that
reads the answer it is about to write (cued answer belief carries information only after about 50-75%).
Two forms of using such a value (the second added 2026-11-11 before it ran, the adviser's correction: the first form
is unfair to a late value, since it gives the early tokens no credit):
  zero   the step credit of the hybrid value (segments before the cut get 0; the crossing segment takes the change)
  macro  every segment up to the crossing one gets V(first state at or after c) - loo (the whole early part as one
         macro-action, unbiased), step credit after; c = 1 is GRPO's leave-one-out advantage (eff 1), c = 0 the full
         step credit. Unbiased in theory, so eff_opt takes alpha = 1 (the pessimistic slope is measured as above).
Usage: python step_bench_pos.py D OUT [HALF]   (reads OUT/sketch_*.pt; writes OUT/step_bench_pos_v2.json; the first
version, zero form only, wrote OUT/step_bench_pos.json). HALF = continuations per independent half (default 4: 0-3 and
4-7); HALF = 2 uses 0-1 and 2-3 and writes OUT/step_bench_pos_v2_half2.json (added 2026-11-11 before it ran, the adviser's
test of whether 4 continuations per state, 2 per half, keep usable intervals for the harder set).
Shapes: N = tries, K = 17 segments, M = sketch size, P = problems.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HALF = int(sys.argv[3]) if len(sys.argv) > 3 else 4
K, NB, CUTS = 17, 200, (0.0, 0.25, 0.5, 0.75, 1.0)
log = lambda *a: print("[pos]", *a, flush=True)
rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
rec = {k: [] for k in ("tid", "p", "w", "y", "loo", "T", "ts", "vout")}
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):  # as step_bench.py: tries in problem order
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        y = float(r.reward == 1)
        for k, v in (("tid", r.trace_id), ("p", p_i), ("w", (y8 == y).sum() / n_sel[int(y)]), ("y", y),
                     ("loo", np.delete(y8, r.sample_idx).mean()), ("T", int(r.trace_len)), ("ts", st.t.values),
                     ("vout", np.stack(st.v_out.map(np.asarray).values))):
            rec[k].append(v)
tids = rec.pop("tid")
Pi, W, Y, LOO, T, TS, VOUT = (np.array(rec[k]) for k in ("p", "w", "y", "loo", "T", "ts", "vout"))
N, nP = len(tids), int(Pi.max()) + 1
sk = {}
for f in sorted(OUT.glob("sketch_[0-9].pt")):
    sk.update(torch.load(f, weights_only=False))
for i, t in enumerate(tids):
    assert sk[t]["T"] == T[i] and (sk[t]["edges"][1:-1] == TS[i]).all(), t
H = torch.stack([sk.pop(t)["H"] for t in tids]).to(dev)  # [N, K, M]
Pt = torch.as_tensor(Pi, device=dev)
sA, sB = (VOUT[..., :HALF] == 1).mean(-1), (VOUT[..., HALF:2 * HALF] == 1).mean(-1)
rel = TS / T[:, None]


def increments(V):
    return np.diff(np.concatenate([LOO[:, None], V, Y[:, None]], 1), axis=1)  # [N, K], step-credit advantages


def problem_grads(A):  # token sum (loss_type dapo), the registered weighting
    c = torch.as_tensor(W[:, None] * A, dtype=torch.float32, device=dev)
    return torch.zeros(nP, H.shape[2], dtype=torch.float64, device=dev).index_add_(0, Pt, torch.einsum("nk,nkm->nm", c, H).double())


def cov_trace(Kxy, c):
    n = c.sum()
    return (c @ np.diag(Kxy) - c @ Kxy @ c / n) / (n - 1)


boots = np.stack([np.bincount(rng.integers(nP, size=nP), minlength=nP) for _ in range(NB)]).astype(float)
one, wb = np.ones(nP), W[None, :] * boots[:, Pi]
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
dA, dB = increments(sA)[:, 1:], increments(sB)[:, 1:]
slope = lambda A, wc: float((wc[:, None] * A[:, 1:] * dA).sum() / (wc[:, None] * dA * dB).sum())  # segments 1-16

A_loo = (Y - LOO)[:, None].repeat(K, 1)  # baseline form of the constant value: GRPO's leave-one-out advantage
G_loo = problem_grads(A_loo)
K_loo = (G_loo @ G_loo.T).cpu().numpy()
S_loo, S_loo_b = cov_trace(K_loo, one), np.array([cov_trace(K_loo, b) for b in boots])
a_loo, a_loo_b = slope(A_loo, W), np.array([slope(A_loo, wc) for wc in wb])
res = {"alpha_same_scale_loo": a_loo, "forms": {"zero": {}, "macro": {}}}
for form in ("zero", "macro"):
    for c in CUTS:
        m = (rel < c).sum(1)  # states before the cut (rel increases along each row); segment m crosses the cut

        def adv(V):
            d = increments(np.where(rel >= c, V, LOO[:, None]))
            if form == "zero":
                return d
            return np.where(np.arange(K)[None, :] <= m[:, None], d[np.arange(N), m][:, None], d)

        AA, AB = adv(sA), adv(sB)
        Kab = (problem_grads(AA) @ problem_grads(AB).T).cpu().numpy()
        Sr, Sr_b = cov_trace(Kab, one) / S_loo, np.array([cov_trace(Kab, b) for b in boots]) / S_loo_b
        al, al_b = slope(AB, W), np.array([slope(AB, wc) for wc in wb])  # measured on half B (no noise shared with A)
        at, at_b = (1.0, np.ones(NB)) if form == "macro" else (al, al_b)  # theory convention: macro is unbiased
        e = {"S_clean_ratio": Sr, "S_clean_ratio_ci95": ci(Sr_b), "alpha": al, "alpha_ci95": ci(al_b),
             "eff_opt": at ** 2 / Sr, "eff_opt_ci95": ci(at_b ** 2 / Sr_b),
             "eff_pess": (al / a_loo) ** 2 / Sr, "eff_pess_ci95": ci((al_b / a_loo_b) ** 2 / Sr_b),
             "states_after_cut_share": float((rel >= c).mean())}
        res["forms"][form][f"{c:g}"] = e
        log(f"{form:>5} perfect from {c:>4g}: S_clean ratio {Sr:.3f} {np.round(e['S_clean_ratio_ci95'], 3).tolist()}, slope {al:.3f} "
            f"{np.round(e['alpha_ci95'], 3).tolist()}, eff opt {e['eff_opt']:.2f} {np.round(e['eff_opt_ci95'], 2).tolist()} "
            f"pess {e['eff_pess']:.2f} {np.round(e['eff_pess_ci95'], 2).tolist()}")
(OUT / ("step_bench_pos_v2.json" if HALF == 4 else f"step_bench_pos_v2_half{HALF}.json")).write_text(json.dumps(res, indent=1))
