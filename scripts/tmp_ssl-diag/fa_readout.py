"""Readout capacity of the forced-answer probe's scores (branch ssl-diag, exploratory control; registered in STATE.md
2026-11-11 before it ran; CPU). A diagnostic, not a method: the scores use the cue and the parsed answer strings.

Question: if a group readout had the model's own cued answer belief at every anchor, how much of the leave-one-out
error would it remove? Rows from fa_probe.py (OUT/fa_probe_rows.pt): per finished anchor try g of problem i at anchor
index k, s[a] = log P(a + "}" | prefix + cue) - log P(a + "}" | prompt + cue) for each distinct finished answer a.
Readout over the finished peers j != g, with a "no peer matches" slot of value 0 (the cut-off peers have no answer):
  V = sum_j exp(s[a_j] / tau) y_j / (sum_j exp(s[a_j] / tau) + exp(theta / tau))
Comparator: loo = the mean reward of all 7 other tries (cut-off tries count as 0). Score: the class-weighted squared
error ratio sum_problems [q E_solved + (1 - q) E_failed] / the same for loo, per relative-position bin (per-try means
first). tau and theta are chosen on one half of the problems and scored on the other half, both ways (cross-fitted);
the in-sample best is reported too. Also the answer oracle (mean reward of the same-answer finished peers, 0 if none).
Usage: python fa_readout.py OUT D   (OUT = the fa_probe folder; D = the cf-data folder; writes OUT/fa_readout.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from ft_common import G, load_tries, try_meta

OUT, D = Path(sys.argv[1]), Path(sys.argv[2])
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
TAUS, THETAS = [0.25, 0.5, 1.0, 2.0, 4.0], [None, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
val = df[(df.split == "val") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, val, tok)  # the same problem order as fa_probe.py, so row index i matches
rows = torch.load(OUT / "fa_probe_rows.pt", weights_only=False)

recs = []  # (problem, try, bin, y, q, {(tau, theta): V}, loo, oracle)
for i, g, k, rel, s, rw in rows:
    y, ans = meta["y"][i], meta["ans"][i]
    peers = [j for j in rw if j != g]
    others = [j for j in range(G) if j != g]
    b = int(np.searchsorted(BINS, rel, side="right") - 1)
    sc = np.array([s[rw[j]] for j in peers]) if peers else np.zeros(0)
    yp = y[peers] if peers else np.zeros(0)
    V = {}
    for tau in TAUS:
        for th in THETAS:
            if not peers:
                V[(tau, th)] = 0.0
                continue
            m = max(sc.max(), -np.inf if th is None else th)
            e = np.exp((sc - m) / tau)
            V[(tau, th)] = float((e * yp).sum() / (e.sum() + (0.0 if th is None else np.exp((th - m) / tau))))
    same = [j for j in peers if ans[j] == ans[g]]
    recs.append((i, g, b, float(y[g]), float(y.mean()), V, float(y[others].mean()), float(y[same].mean()) if same else 0.0))


def ratio(problems, key, b):
    """class-weighted error ratio over loo in bin b on the given problems; key None = the oracle."""
    E = E0 = 0.0
    for p in problems:
        tr = {}
        for i, g, bb, y, q, V, loo, orc in by_p[p]:
            if bb != b:
                continue
            v = orc if key is None else V[key]
            tr.setdefault(g, [y, q, [], []])
            tr[g][2].append((y - v) ** 2)
            tr[g][3].append((y - loo) ** 2)
        s_ = [(np.mean(e), np.mean(e0)) for y, q, e, e0 in tr.values() if y == 1]
        f_ = [(np.mean(e), np.mean(e0)) for y, q, e, e0 in tr.values() if y == 0]
        if s_ and f_:
            q = next(iter(tr.values()))[1]
            E += q * np.mean([a for a, _ in s_]) + (1 - q) * np.mean([a for a, _ in f_])
            E0 += q * np.mean([c for _, c in s_]) + (1 - q) * np.mean([c for _, c in f_])
    return E / E0 if E0 else float("nan")


by_p = {}
for r in recs:
    by_p.setdefault(r[0], []).append(r)
probs = sorted(by_p)
rng = np.random.default_rng(0)
perm = rng.permutation(len(probs))
halves = [[probs[k] for k in perm[: len(probs) // 2]], [probs[k] for k in perm[len(probs) // 2:]]]
keys = list(recs[0][5])
res = {"anchors": len(recs), "problems": len(probs), "bins": {}}
for b in range(len(BINS) - 1):
    name = f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}"
    insample = min((ratio(probs, k, b), k) for k in keys)
    cross = []
    for a in (0, 1):
        best = min((ratio(halves[a], k, b), k) for k in keys)[1]
        cross.append((ratio(halves[1 - a], best, b), best))
    no_slot = min((ratio(probs, k, b), k) for k in keys if k[1] is None)
    res["bins"][name] = {"in_sample_best": [insample[0], list(insample[1])], "cross_fitted": [c[0] for c in cross],
                         "cross_fitted_choices": [list(c[1]) for c in cross], "best_without_slot": [no_slot[0], list(no_slot[1])],
                         "oracle": ratio(probs, None, b)}
    r = res["bins"][name]
    print(f"[fa-readout] {name}: in-sample best {insample[0]:.3f} {insample[1]} | cross-fitted {cross[0][0]:.3f} / {cross[1][0]:.3f} "
          f"| without slot {no_slot[0]:.3f} | answer oracle {r['oracle']:.3f}", flush=True)
(OUT / "fa_readout.json").write_text(json.dumps(res, indent=1))
