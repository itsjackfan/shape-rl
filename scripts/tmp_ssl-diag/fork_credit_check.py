"""How much of a try's value change happens in single tokens at forks? (branch ssl-diag, exploratory; CPU; registered in
STATE.md 2026-11-11 before it ran.) If the value process jumps at a few high-entropy tokens, a credit estimator can
target forks (and the policy's own alternatives there) instead of spreading credit over segments.

Data: the 272 Monte Carlo problems of cf-data/full; at each of a try's 16 states s (8 drawn among its top-20% entropy
tokens, 8 uniform), 8 continuations from s (V) and 8 from s + a for the sampled token and its 2 most likely
alternatives (Q). A cut-off continuation counts as a failure.
Per state, with sampling noise removed (an 8-sample mean p has unbiased noise variance p (1 - p) / 7):
  jump2 = E[(Q(s, a_t) - V(s))^2], the squared value change of the sampled token alone;
  gap2  = E[mean over the 3 actions of (Q(s, a) - mean_a Q(s, a))^2], the spread of the value across the top actions.
Against: the try's total quadratic variation qv = E[(y - V(s_first))^2] summed over all its tokens (also noise
corrected), and the mean squared change per token, qv / T. Class weights as everywhere (the selected tries stand for
all 8). Ratio jump2 / (qv / T) = how many times a typical token's share the token at the state carries; entropy and
random states reported apart, with 2,000 problem bootstraps.
Reading: entropy-state ratio >> random-state ratio, and 8 entropy tokens' jump2 a large share of qv, means the value
moves at forks (fork-targeted credit is worth building); similar ratios mean the value drifts (segment credit).
Usage: python fork_credit_check.py D OUT   (writes OUT/fork_credit_check.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "kind", "v_out", "q_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
probs = sorted(ix.prompt_id.unique())
mean8 = lambda x: (np.asarray(x) == 1).reshape(-1, 8).mean(1)  # -> one 8-sample mean per block
noise = lambda p: p * (1 - p) / 7
rows = []  # per state: problem, weight, kind, jump2, gap2 and per try: qv, T
tries = []
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        y = float(r.reward == 1)
        w = (y8 == y).sum() / n_sel[int(y)]
        st = d[d.trace_id == r.trace_id].sort_values("t")
        V = np.array([mean8(v)[0] for v in st.v_out])
        Q = np.stack([mean8(q) for q in st.q_out])  # [16, 3]: sampled token, 2 alternatives
        jump2 = (Q[:, 0] - V) ** 2 - noise(Q[:, 0]) - noise(V)
        gap2 = ((Q - Q.mean(1, keepdims=True)) ** 2).mean(1) - noise(Q).mean(1) * (1 - 1 / 3)
        for k in range(len(st)):
            rows.append((p_i, w, st.kind.iloc[k], jump2[k], gap2[k]))
        tries.append((p_i, w, (y - V[0]) ** 2 - noise(V[0]), int(r.trace_len) - int(st.t.iloc[0])))
R = pd.DataFrame(rows, columns=["p", "w", "kind", "jump2", "gap2"])
Tr = pd.DataFrame(tries, columns=["p", "w", "qv", "T"])
print(f"[fork] {len(probs)} problems, {len(Tr)} tries, {len(R)} states", flush=True)


def stats(cnt):
    wr, wt = R.w.values * cnt[R.p.values], Tr.w.values * cnt[Tr.p.values]
    qv, per_tok = (wt * Tr.qv).sum() / wt.sum(), (wt * Tr.qv / Tr["T"]).sum() / wt.sum()
    out = {"qv": qv, "qv_per_token": per_tok}
    for kind in ("entropy", "random"):
        m = (R.kind == kind).values
        j2, g2 = (wr[m] * R.jump2[m]).sum() / wr[m].sum(), (wr[m] * R.gap2[m]).sum() / wr[m].sum()
        out |= {f"jump2_{kind}": j2, f"gap2_{kind}": g2, f"jump_ratio_{kind}": j2 / per_tok, f"share_8_{kind}": 8 * j2 / qv}
    return out


rng = np.random.default_rng(0)
est = stats(np.ones(len(probs)))
boot = [stats(np.bincount(rng.integers(len(probs), size=len(probs)), minlength=len(probs)).astype(float)) for _ in range(2000)]
res = {k: {"est": float(v), "ci95": [float(np.percentile([b[k] for b in boot], 2.5)), float(np.percentile([b[k] for b in boot], 97.5))]}
       for k, v in est.items()}
for k, v in res.items():
    print(f"[fork] {k}: {v['est']:.4g} [{v['ci95'][0]:.4g}, {v['ci95'][1]:.4g}]", flush=True)
(OUT / "fork_credit_check.json").write_text(json.dumps(res, indent=1))
