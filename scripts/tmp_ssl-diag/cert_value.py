"""Graded sibling endings as certificates: values and readings (branch ssl-diag, exploratory; registered in STATE.md on
2026-11-12 before it ran). Reads the supports of cert_score.py and writes value files for step_bench.py.

Value of try i at a measured state, for ending length L (the reviewer's unnormalised, clipped form; lam = 0 returns
the benchmark's first value, the mean outcome of the other seven tries, exactly):
  V = clip( ( sum over correct siblings k with an ending of exp(lam * support_ik) + m ) / 7 , 0, 1 )
  m = the correct siblings without a boxed first answer (no information: weight 1); failed and cut-off siblings add 0.
lam is one number per quarter of the try (relative position of the state), chosen on the other half of the problems
by the class-weighted squared error to the try's OWN final reward (no sampled value enters), from a grid that holds 0.
Comparators in the same form: placebo (endings of another problem's correct tries: the drift control) and number
matching (content_match_check.py's readout of the numbers written so far against the peers' full responses; its two
constants chosen the same way), the free, published readout.
Value-space reading, copied from step_bench.py: the signal slope of a value's increments against the increments of the
sampled value, with the sampling noise removed through the two independent halves of the continuations,
  alpha_pre75 = sum w d_k dA_k / sum w dA_k dB_k  over the segments that start before 75% of the try and end at a
  measured state (segment 0, which starts at the first value, is left out; w = the benchmark's class weights),
  alpha_in75  = the same over the segments that also END before 75% (a value that only moves in the last quarter
  still scores on alpha_pre75 through the segment that crosses 75%; the registered comparisons use alpha_in75),
1 for the true value, 0 for a constant; 500 problem bootstraps, the same draws for every value (paired differences).
Usage: python cert_value.py D OUT   (reads OUT/cert_*.pt; writes OUT/cert{32,128,512}.npz, plac512.npz, nummatch.npz
       with trace_id and V [n, 16], and OUT/cert_value.json)
Shapes: N = tries, S = 16 states, K = endings of one try.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LE, LAMS, BINS, NB, LONG = (32, 128, 512), (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0), np.array([0, 0.25, 0.5, 0.75, 1.0]), 500, 3413
TAUS, THETAS, NUM = (0.05, 0.1, 0.2, 0.5, 1.0), (None, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7), re.compile(r"\d+(?:\.\d+)?")
log = lambda *a: print("[cert value]", *a, flush=True)
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                     for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
cert = {}
for f in sorted(OUT.glob("cert_[0-9]*.pt")):
    cert.update(torch.load(f, weights_only=False))
rec = []
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):  # the benchmark's order and class weights (step_bench.py)
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        y = float(r.reward == 1)
        rec.append({"tid": r.trace_id, "pid": pid, "p": p_i, "g": int(r.sample_idx), "w": (y8 == y).sum() / n_sel[int(y)], "y": y,
                    "loo": float(np.delete(y8, r.sample_idx).mean()), "ncorr": int(np.delete(y8, r.sample_idx).sum()), "T": int(r.trace_len),
                    "ts": st.t.values, "vout": np.stack(st.v_out.map(np.asarray).values)})
N = len(rec)
P, W, Y, LOO, T = (np.array([r[k] for r in rec]) for k in ("p", "w", "y", "loo", "T"))
TS, VOUT = np.stack([r["ts"] for r in rec]), np.stack([r["vout"] for r in rec])
BIN = np.clip(np.searchsorted(BINS, TS / T[:, None], side="right") - 1, 0, 3)  # the quarter of the try each state sits in
fold = rng.permutation(P.max() + 1)[P] % 2
log(f"{P.max() + 1} problems, {N} tries; {sum(r['tid'] in cert for r in rec)} tries have supports")


def cert_values(L, placebo, lam):
    """-> [N, 16] the certificate value for one lam (lam = 0: the mean outcome of the other seven tries)."""
    V = np.empty((N, 16))
    for i, r in enumerate(rec):
        c = cert.get(r["tid"])
        k = np.zeros(0, int) if c is None else np.flatnonzero(c["placebo"] == placebo)
        s = np.zeros((16, 0)) if c is None else c["sup"][:, k, L]
        V[i] = np.clip((np.exp(np.clip(lam * s, -30, 30)).sum(1) + r["ncorr"] - len(k)) / 7, 0, 1)
    return V


def crossfit(cands):
    """cands {constant: V [N, 16]} -> V [N, 16]: per quarter of the try, the constant with the least class-weighted
    squared error to the try's own reward on the other half of the problems; and the picks."""
    out, picks = np.empty((N, 16)), {}
    for f in (0, 1):
        for b in range(4):
            tr, te = (fold != f)[:, None] & (BIN == b), (fold == f)[:, None] & (BIN == b)
            best = min(cands, key=lambda c: float((W[:, None] * (cands[c] - Y[:, None]) ** 2)[tr].sum()))
            out[te], picks[f"fold{f}/quarter{b}"] = cands[best][te], str(best)
    return out, picks


def number_matching():
    """content_match_check.py's readout at the 16 states -> {(tau, theta): V [N, 16]}."""
    V = {(tau, th): np.empty((N, 16)) for tau in TAUS for th in THETAS}
    for i, r in enumerate(rec):
        row = prompts.loc[r["pid"]]
        pn = set(NUM.findall(tok.decode(row.prompt_ids)))
        full = [set(NUM.findall(tok.decode(s))) - pn for s in row.sample_ids]
        peers = [j for j in range(8) if j != r["g"]]
        yp = (np.asarray(row.sample_rewards)[peers] == 1).astype(float)
        for k, t in enumerate(r["ts"]):
            mine = set(NUM.findall(tok.decode(row.sample_ids[r["g"]][:t]))) - pn
            w = {n: np.log(8 / (1 + sum(n in full[j] for j in peers))) for n in mine}
            tot = sum(w.values())
            a = None if tot <= 0 else np.array([sum(w[n] for n in mine if n in full[j]) / tot for j in peers])
            for tau, th in V:
                if a is None:
                    V[(tau, th)][i, k] = r["loo"]
                else:
                    m = a.max() if th is None else max(a.max(), th)
                    e = np.exp((a - m) / tau)
                    V[(tau, th)][i, k] = (e * yp).sum() / (e.sum() + (0.0 if th is None else np.exp((th - m) / tau)))
    return V


vals, picks = {}, {}
for L, n in enumerate(LE):
    vals[f"cert{n}"], picks[f"cert{n}"] = crossfit({lam: cert_values(L, False, lam) for lam in LAMS})
vals["plac512"], picks["plac512"] = crossfit({lam: cert_values(2, True, lam) for lam in LAMS})
vals["nummatch"], picks["nummatch"] = crossfit(number_matching())
vals["const"] = np.repeat(LOO[:, None], 16, 1)
for name in ("cert32", "cert128", "cert512", "plac512", "nummatch"):
    np.savez(OUT / f"{name}.npz", trace_id=np.array([r["tid"] for r in rec]), t=TS, V=vals[name])  # t: step_bench.py checks the states

# ---- the value-space slope before 75% (step_bench.py's alpha_pre75), paired over 500 problem bootstraps
ext = lambda V: np.concatenate([LOO[:, None], V, Y[:, None]], 1)  # the 18 segment boundaries
dA, dB = np.diff(ext((VOUT[..., :4] == 1).mean(-1)), axis=1), np.diff(ext((VOUT[..., 4:] == 1).mean(-1)), axis=1)  # [N, 17]
seg = np.zeros((N, 17), bool)
seg[:, 1:16] = TS[:, :15] / T[:, None] < 0.75  # segment k starts at state k (k = 1..15) and ends at state k + 1
seg_in = seg.copy()
seg_in[:, 1:16] &= TS[:, 1:16] / T[:, None] < 0.75  # ... and also ends before 75%: no segment that crosses into the last quarter
SEGS = {"pre75": seg, "in75": seg_in}
wb = np.stack([np.bincount(rng.integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1)[P] for _ in range(NB)])  # [NB, N]


def slope(V, rows, sg):
    num, den = (W[:, None] * np.diff(ext(V), axis=1) * dA * sg).sum(1) * rows, (W[:, None] * dA * dB * sg).sum(1) * rows
    return float(num.sum() / den.sum()), (wb @ num) / (wb @ den)


res = {"tries": int(N), "long_tries": int((T >= LONG).sum()), "long_tries_with_supports": int(sum(T[i] >= LONG and rec[i]["tid"] in cert and (~cert[rec[i]["tid"]]["placebo"]).any() for i in range(N))),
       "tries_with_a_correct_sibling_ending": int(sum(r["tid"] in cert and (~cert[r["tid"]]["placebo"]).any() for r in rec)), "picks": picks,
       "alpha_pre75": {}, "alpha_in75": {}}
for sname, sg in SEGS.items():
    for rows_name, rows in (("all", np.ones(N)), ("long", (T >= LONG).astype(float))):
        b, e = {}, res[f"alpha_{sname}"]
        for name, V in vals.items():
            a, b[name] = slope(V, rows, sg)
            e[f"{rows_name}/{name}"] = {"alpha": a, "ci95": np.percentile(b[name], [2.5, 97.5]).tolist()}
        for x, y in (("cert512", "plac512"), ("cert512", "nummatch"), ("cert512", "cert32"), ("cert128", "cert32")):
            e[f"{rows_name}/{x} minus {y}"] = {"diff": e[f"{rows_name}/{x}"]["alpha"] - e[f"{rows_name}/{y}"]["alpha"], "ci95": np.percentile(b[x] - b[y], [2.5, 97.5]).tolist()}
        log(f"slope, segments {sname}, {rows_name} tries ({int(rows.sum())}): " + "; ".join(
            f"{k.split('/')[1]} {v.get('alpha', v.get('diff')):+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in e.items() if k.startswith(rows_name)))
a = res["alpha_in75"]  # the registered comparisons use the segments that lie wholly inside the first three quarters
res["readings"] = {"above_placebo": bool(a["all/cert512 minus plac512"]["ci95"][0] > 0), "worth_its_cost_over_number_matching": bool(a["all/cert512 minus nummatch"]["ci95"][0] > 0),
                   "reach_on_long_tries": bool(a["long/cert512 minus cert32"]["ci95"][0] > 0)}
log(f"readings (the efficiency against GRPO comes from step_bench.py): {res['readings']}; long tries {res['long_tries']} ({res['long_tries_with_supports']} with supports); picks of lam for cert512 {picks['cert512']}")
(OUT / "cert_value.json").write_text(json.dumps(res, indent=1))
