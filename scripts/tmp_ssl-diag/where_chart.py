"""Which steps matter? One chart for every selector of steps (branch ssl-diag, exploratory; registered in STATE.md on
2026-11-12 before it ran). Reads the geometric step scores of where_encode.py and the token probabilities of
surprise_trace.py on the 925 benchmark tries, and asks one question of each selector: does it pick the stretches of a
try where the sampled value moves?

A try has 17 segments (between its start, its 16 measured states and its end). Each selector gives a score per token of
a segment. Selection rule, the same for all: take the segments with the highest scores until 25% of the try's tokens
are covered (the last one in part; ties in random order). "Credit only on certain steps" = credit on those tokens.
Selectors: geometry (move, apart_mean, set_apart, set_contrast [PRIMARY], set_net, band_contrast, band_net), the
wording control (lex_apart, lex_contrast, lex_net: the same distances on input embeddings), the model's probabilities
(viol90 confident violations, surp surprisal, ent entropy), and two baselines: count (every token alike: selects a
quarter of every segment) and posonly (the average size of the value's change per token as a function of the relative
position, learned on the other half of the problems from the second half of the continuations).
Reading 1, capture: the share of the value's squared movement that falls on the selected tokens, with the sampling
noise removed through the two independent halves of the continuations:
  C = sum w f_k dA_k dB_k / sum w dA_k dB_k over segments 1..16 (f = selected share of the segment; w = class weights);
  count gives 0.25 by construction; 500 problem bootstraps, the same draws for all selectors (paired differences).
Reading 2, efficiency: each selection as a locator in step_bench.py (credit = (reward - group mean) x share of the
selected tokens in the segment, entered as a value path), written as value files here.
Usage: python where_chart.py D WHERE_OUT SURPRISE_OUT   (writes WHERE_OUT/where_chart.json and WHERE_OUT/loc_<name>.npz)
Shapes: N = tries, K = 17 segments.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT, SUR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BUDGET, NB = 0.25, 500
GEO = ("move", "apart_mean", "set_apart", "set_contrast", "set_net", "band_contrast", "band_net")
LEX = ("lex_apart", "lex_contrast", "lex_net")
log = lambda *a: print("[where chart]", *a, flush=True)
rng = np.random.default_rng(0)

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
where, gate = {}, []
for f in sorted(OUT.glob("where_[0-9]*.pt")):
    z = torch.load(f, weights_only=False)
    where.update(z["scores"])
    gate += z["gate"]
z = np.load(SUR / "trace_bench_0.npz")
off = np.concatenate([[0], np.cumsum(z["n_tok"])])
arr = {f: z[f] for f in ("lp", "pmax", "rank", "ent")}  # load each field once: every z[f] reads the whole array
tok = {k: {f: arr[f][off[i]: off[i + 1]] for f in arr} for i, k in enumerate(z["key"].tolist())}
rec = []
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):  # the benchmark's order and class weights (step_bench.py)
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        y = float(r.reward == 1)
        rec.append({"tid": r.trace_id, "p": p_i, "w": (y8 == y).sum() / n_sel[int(y)], "y": y, "loo": float(np.delete(y8, r.sample_idx).mean()),
                    "T": int(r.trace_len), "ts": st.t.values, "vout": np.stack(st.v_out.map(np.asarray).values)})
N = len(rec)
P, W, Y, LOO, T = (np.array([r[k] for r in rec]) for k in ("p", "w", "y", "loo", "T"))
TS, VOUT = np.stack([r["ts"] for r in rec]), np.stack([r["vout"] for r in rec])
B = np.concatenate([np.zeros((N, 1), int), TS, T[:, None]], 1)  # [N, 18] segment boundaries in tokens
LEN = np.diff(B, axis=1).astype(float)  # [N, 17]
MID = (B[:, :-1] + B[:, 1:]) / 2 / T[:, None]
ext = lambda V: np.concatenate([LOO[:, None], V, Y[:, None]], 1)
dA, dB = np.diff(ext((VOUT[..., :4] == 1).mean(-1)), axis=1), np.diff(ext((VOUT[..., 4:] == 1).mean(-1)), axis=1)  # [N, 17]
have = np.array([r["tid"] in where and r["tid"] in tok for r in rec])
log(f"{P.max() + 1} problems, {N} tries; {int(have.sum())} with geometric scores and token probabilities")

dens = {}  # selector -> [N, 17] score per token of each segment
for name in GEO + LEX:
    dens[name] = np.stack([where[r["tid"]][name] if r["tid"] in where else np.zeros(17) for r in rec])
segmean = lambda i, v: np.array([v[a:c].mean() if c > a else 0.0 for a, c in zip(B[i, :-1], B[i, 1:])])
for name, fn in (("viol90", lambda q: ((q["rank"] > 0) & (q["pmax"].astype(np.float32) >= 0.9)).astype(float)),
                 ("surp", lambda q: -q["lp"].astype(np.float32)), ("ent", lambda q: q["ent"].astype(np.float32))):
    dens[name] = np.stack([segmean(i, fn(tok[r["tid"]])) if r["tid"] in tok else np.zeros(17) for i, r in enumerate(rec)])
fold = rng.permutation(P.max() + 1)[P] % 2
bins = np.minimum((MID * 10).astype(int), 9)
pos = np.zeros((N, 17))
for f in (0, 1):  # position only: the mean |change| per token by relative position, from the other fold's half-B increments
    tr = fold != f
    prof = np.array([(np.abs(dB[tr]) * (bins[tr] == b)).sum() / max((LEN[tr] * (bins[tr] == b)).sum(), 1) for b in range(10)])
    pos[fold == f] = prof[bins[fold == f]]
dens["posonly"] = pos


def select(dn):
    """dn [N, 17] -> f [N, 17]: the share of each segment inside the top BUDGET of the try's tokens."""
    f = np.zeros((N, 17))
    for i in range(N):
        left = BUDGET * T[i]
        for k in np.lexsort((rng.random(17), -dn[i])):  # highest score first, ties in random order
            take = min(LEN[i, k], left)
            f[i, k] = take / LEN[i, k] if LEN[i, k] > 0 else 0.0
            left -= take
            if left <= 0:
                break
    return f


sel = {name: select(dn) for name, dn in dens.items()}
sel["count"] = np.full((N, 17), BUDGET)
wb = np.stack([np.bincount(rng.integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1)[P] for _ in range(NB)])
SEG = np.zeros((N, 17), bool)
SEG[:, 1:] = True  # segment 0 shares the first value's noise between the halves and is left out


def capture(f, rows):
    num, den = (W[:, None] * f * dA * dB * SEG).sum(1) * rows, (W[:, None] * dA * dB * SEG).sum(1) * rows
    return float(num.sum() / den.sum()), (wb @ num) / (wb @ den)


res = {"tries": int(N), "tries_scored": int(have.sum()), "budget": BUDGET, "capture": {}}
g = np.array([(b, h, k) for b, h, k, _ in gate]) if gate else np.zeros((0, 3))
res["gate"] = {name: {"top1": float(q[:, 1].sum() / q[:, 2].sum()), "chance": float(len(q) / q[:, 2].sum()), "comparisons": int(q[:, 2].sum())}
               for bk, name in enumerate(("up to 256 tokens", "257 to 1,024", "after 1,024")) for q in [g[g[:, 0] == bk]] if len(q)}
log(f"gate (a stretch mean finds its own try's next stretch): {res['gate']}")
for rows_name, rows in (("all", have.astype(float)), ("failed", (have & (Y == 0)).astype(float))):
    c, b = {}, {}
    for name, f in sel.items():
        c[name], b[name] = capture(f, rows)
    e = {name: {"capture": c[name], "ci95": np.percentile(b[name], [2.5, 97.5]).tolist(),
                "minus_count": c[name] - c["count"], "minus_count_ci95": np.percentile(b[name] - b["count"], [2.5, 97.5]).tolist(),
                "minus_posonly": c[name] - c["posonly"], "minus_posonly_ci95": np.percentile(b[name] - b["posonly"], [2.5, 97.5]).tolist(),
                "minus_lex_contrast": c[name] - c["lex_contrast"], "minus_lex_contrast_ci95": np.percentile(b[name] - b["lex_contrast"], [2.5, 97.5]).tolist()}
         for name in sel}
    res["capture"][rows_name] = e
    log(f"capture at a {BUDGET:.0%} token budget, {rows_name} tries ({int(rows.sum())}): " + "; ".join(
        f"{n} {v['capture']:.3f} (minus position only {v['minus_posonly']:+.3f} [{v['minus_posonly_ci95'][0]:+.3f}, {v['minus_posonly_ci95'][1]:+.3f}])" for n, v in e.items()))
p = res["capture"]["all"]["set_contrast"]
res["W1"] = {"reading": "CAPTURES" if p["minus_count_ci95"][0] > 0 and p["minus_posonly_ci95"][0] > 0 else "DOES NOT CAPTURE",
             "geometry_beyond_wording": bool(p["minus_lex_contrast_ci95"][0] > 0), **p}
log(f"W1 (set_contrast, all tries): capture {p['capture']:.3f}; minus count {p['minus_count']:+.3f} [{p['minus_count_ci95'][0]:+.3f}, {p['minus_count_ci95'][1]:+.3f}]; "
    f"minus position only {p['minus_posonly']:+.3f} [{p['minus_posonly_ci95'][0]:+.3f}, {p['minus_posonly_ci95'][1]:+.3f}]; minus the wording control "
    f"{p['minus_lex_contrast']:+.3f} [{p['minus_lex_contrast_ci95'][0]:+.3f}, {p['minus_lex_contrast_ci95'][1]:+.3f}] -> {res['W1']['reading']}")
tids = np.array([r["tid"] for r in rec])
for name, f in sel.items():  # the selection as a locator for step_bench.py: V_k = loo + (y - loo) x cumulative share of the selected tokens
    w = f * LEN
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    np.savez(OUT / f"loc_{name}.npz", trace_id=tids[have], t=TS[have], V=(LOO[:, None] + (Y - LOO)[:, None] * np.cumsum(w, 1))[:, :16][have])
(OUT / "where_chart.json").write_text(json.dumps(res, indent=1))
