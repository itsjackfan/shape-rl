"""How many branch points pay (branch ssl-diag, exploratory, descriptive room measurement; registered in STATE.md
2026-11-11 before it ran; the adviser's request after the user put tree-structured tries on the table). Same data,
sketches, weights and bootstraps as step_bench.py and step_bench_pos.py (see their headers).

Values are kept at only m of each try's 16 measured states, evenly spaced by index (state floor((j + 1/2) 16 / m),
j = 0..m-1), m = 1, 2, 4, 8, 16. The stretches between kept states merge: every fine segment in a merged stretch is
credited with the change of the value across that stretch (loo before the first kept state, the reward after the last),
the macro-action advantage, unbiased in theory for a perfect value. Per m, token sum:
  perfect value  S_clean ratio (cross-covariance of the half-A and half-B versions, sampling noise removed);
                 eff_opt = 1 / S_clean ratio; eff_pess = (alpha_same_scale / alpha_loo)^2 / S_clean ratio
  sampled value  the 8-continuation value at the kept states: S ratio; eff_opt = 1 / S ratio; eff_pess as above
  cost           generated tokens of the value continuations at the kept states over the tries' own tokens (each
                 state's gen_tokens counts its 8 value and 24 action continuations; the value share is 8/32 of it),
                 and eff_opt of the sampled value per generated token, eff / (1 + cost) (GRPO = 1).
Reading: the m beyond which more branch points add little to eff (a tree of 8 leaves affords about 3 levels). Limit: in a
tree the continuations would also be training tries, which this cost model does not credit.
Usage: python step_bench_m.py D OUT   (reads OUT/sketch_*.pt; writes OUT/step_bench_m.json)
Shapes: N = tries, K = 17 segments, M = sketch size, P = problems.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
K, NB, MS = 17, 200, (1, 2, 4, 8, 16)
log = lambda *a: print("[m]", *a, flush=True)
rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out", "gen_tokens"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
rec = {k: [] for k in ("tid", "p", "w", "y", "loo", "T", "ts", "vout", "gen")}
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):  # as step_bench.py: tries in problem order
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        y = float(r.reward == 1)
        for k, v in (("tid", r.trace_id), ("p", p_i), ("w", (y8 == y).sum() / n_sel[int(y)]), ("y", y),
                     ("loo", np.delete(y8, r.sample_idx).mean()), ("T", int(r.trace_len)), ("ts", st.t.values),
                     ("vout", np.stack(st.v_out.map(np.asarray).values)), ("gen", st.gen_tokens.values)):
            rec[k].append(v)
tids = rec.pop("tid")
Pi, W, Y, LOO, T, TS, VOUT, GEN = (np.array(rec[k]) for k in ("p", "w", "y", "loo", "T", "ts", "vout", "gen"))
N, nP = len(tids), int(Pi.max()) + 1
sk = {}
for f in sorted(OUT.glob("sketch_[0-9].pt")):
    sk.update(torch.load(f, weights_only=False))
for i, t in enumerate(tids):
    assert sk[t]["T"] == T[i] and (sk[t]["edges"][1:-1] == TS[i]).all(), t
H = torch.stack([sk.pop(t)["H"] for t in tids]).to(dev)  # [N, K, M]
Pt = torch.as_tensor(Pi, device=dev)
s8, sA, sB = ((VOUT[..., a:b] == 1).mean(-1) for a, b in ((0, 8), (0, 4), (4, 8)))
VTOK = GEN * 8 / 32  # [N, 16] generated tokens of the 8 value continuations at each state


def problem_grads(A):  # token sum (loss_type dapo), the registered weighting
    c = torch.as_tensor(W[:, None] * A, dtype=torch.float32, device=dev)
    return torch.zeros(nP, H.shape[2], dtype=torch.float64, device=dev).index_add_(0, Pt, torch.einsum("nk,nkm->nm", c, H).double())


def cov_trace(Kxy, c):
    n = c.sum()
    return (c @ np.diag(Kxy) - c @ Kxy @ c / n) / (n - 1)


boots = np.stack([np.bincount(rng.integers(nP, size=nP), minlength=nP) for _ in range(NB)]).astype(float)
one, wb = np.ones(nP), W[None, :] * boots[:, Pi]
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
fine = lambda V: np.diff(np.concatenate([LOO[:, None], V, Y[:, None]], 1), axis=1)  # [N, K] increments at all 16 states
dA, dB = fine(sA)[:, 1:], fine(sB)[:, 1:]
slope = lambda A, wc: float((wc[:, None] * A[:, 1:] * dA).sum() / (wc[:, None] * dA * dB).sum())  # fine segments 1-16


def coarse(V, keep):
    """[N, K] credit of each fine segment = the change of V across its merged stretch (kept states `keep`)."""
    Vk = np.concatenate([LOO[:, None], V[:, keep], Y[:, None]], 1)
    return np.diff(Vk, axis=1)[:, np.searchsorted(keep, np.arange(K), side="left")]


A_loo = (Y - LOO)[:, None].repeat(K, 1)
K_loo = (problem_grads(A_loo) @ problem_grads(A_loo).T).cpu().numpy()
S_loo, S_loo_b = cov_trace(K_loo, one), np.array([cov_trace(K_loo, b) for b in boots])
a_loo, a_loo_b = slope(A_loo, W), np.array([slope(A_loo, wc) for wc in wb])
res = {"alpha_same_scale_loo": a_loo, "m": {}}
for m in MS:
    keep = np.floor((np.arange(m) + 0.5) * 16 / m).astype(int)
    al, al_b = slope(coarse(sB, keep), W), np.array([slope(coarse(sB, keep), wc) for wc in wb])
    Kab = (problem_grads(coarse(sA, keep)) @ problem_grads(coarse(sB, keep)).T).cpu().numpy()
    G8 = problem_grads(coarse(s8, keep))
    K88 = (G8 @ G8.T).cpu().numpy()
    Sc, Sc_b = cov_trace(Kab, one) / S_loo, np.array([cov_trace(Kab, b) for b in boots]) / S_loo_b
    S8, S8_b = cov_trace(K88, one) / S_loo, np.array([cov_trace(K88, b) for b in boots]) / S_loo_b
    cost = float(VTOK[:, keep].sum() / T.sum())
    pess, pess_b = (al / a_loo) ** 2, (al_b / a_loo_b) ** 2
    e = {"kept_states": keep.tolist(), "slope": al, "slope_ci95": ci(al_b),
         "perfect": {"S_clean_ratio": Sc, "ci95": ci(Sc_b), "eff_opt": 1 / Sc, "eff_opt_ci95": ci(1 / Sc_b),
                     "eff_pess": pess / Sc, "eff_pess_ci95": ci(pess_b / Sc_b)},
         "sampled": {"S_ratio": S8, "ci95": ci(S8_b), "eff_opt": 1 / S8, "eff_opt_ci95": ci(1 / S8_b),
                     "eff_pess": pess / S8, "eff_pess_ci95": ci(pess_b / S8_b)},
         "continuation_tokens_over_try_tokens": cost, "sampled_eff_opt_per_generated_token": 1 / S8 / (1 + cost)}
    res["m"][str(m)] = e
    log(f"m {m:>2}: perfect eff opt {e['perfect']['eff_opt']:.2f} {np.round(e['perfect']['eff_opt_ci95'], 2).tolist()} "
        f"pess {e['perfect']['eff_pess']:.2f} {np.round(e['perfect']['eff_pess_ci95'], 2).tolist()}; sampled eff opt "
        f"{e['sampled']['eff_opt']:.2f} {np.round(e['sampled']['eff_opt_ci95'], 2).tolist()} pess {e['sampled']['eff_pess']:.2f}; "
        f"continuation tokens {cost:.1f}x the tries'; sampled eff per generated token {e['sampled_eff_opt_per_generated_token']:.3f}")
(OUT / "step_bench_m.json").write_text(json.dumps(res, indent=1))
