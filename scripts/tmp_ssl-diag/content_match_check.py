"""Does matching on reasoning content carry the outcome mid-response? (branch ssl-diag, exploratory diagnostic; CPU;
registered in STATE.md 2026-11-11 before it ran). Not a method: a hand-written number extractor stands in for a
learned matching.

Fresh problems: the cf-data test split without the 272 Monte Carlo problems, graded at 8,192 tokens; mixed only.
Anchor t of try i (8 stratified anchors per try): N_i(t) = the numbers in its response so far, minus the prompt's
numbers. Number n gets weight w_n = log(8 / (1 + #other tries whose full response contains n)): content every try
writes counts 0, content no other try writes counts most; the try's own future never enters. a_ij = the weighted
share of N_i(t) that peer j's full response (capped) contains. Readout over the 7 peers, with a "no peer is on my
path" slot of value 0:
  V = sum_j exp(a_ij / tau) y_j / (sum_j exp(a_ij / tau) + exp(theta / tau));  V = loo if N_i(t) has no weight.
Score: the class-weighted squared-error ratio over loo (the plain mean of the 7 peers), per relative-position bin,
per-try means first; tau and theta chosen on one half of the problems, scored on the other (both ways).
Rows: finished anchor tries (primary) and all anchor tries.
Group-size curve (registered 2026-11-11, the adviser's check): with M < 7, each anchor try sees a random subset of M of
its 7 peers (seeded per try), used alike by the readout, the rarity weights (log((M + 1) / (1 + #subset peers with n)))
and the loo comparator. M = 7 reproduces the first run exactly.
Usage: python content_match_check.py D OUT [M]   (writes OUT/content_match_check.json, or ..._m{M}.json for M < 7)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ft_common import CAP, G, load_tries, try_meta

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
M = int(sys.argv[3]) if len(sys.argv) > 3 else G - 1
rng_sub = np.random.default_rng(1)
OUT.mkdir(parents=True, exist_ok=True)
BINS, K = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 8
TAUS, THETAS = [0.05, 0.1, 0.2, 0.5, 1.0], [None, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
NUM = re.compile(r"\d+(?:\.\d+)?")
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
fresh = df[(df.split == "test") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, fresh, tok)
mixed = [i for i in range(len(fresh)) if 0 < meta["y"][i].mean() < 1]
print(f"[content] {len(mixed)} mixed fresh problems", flush=True)

recs = []  # (problem, try, finished, bin, y, q, {(tau, theta): V}, loo)
for i in mixed:
    r = df.loc[fresh[i]]
    y, fin, L = meta["y"][i], meta["fin"][i], meta["L"][i]
    prompt_nums = set(NUM.findall(tok.decode(r.prompt_ids)))
    full = [set(NUM.findall(tok.decode(s[:CAP]))) - prompt_nums for s in r.sample_ids]
    for g in range(G):
        peers = [j for j in range(G) if j != g]
        if M < G - 1:
            peers = sorted(int(j) for j in rng_sub.choice(peers, M, replace=False))
        yp = y[peers]
        loo = float(yp.mean())
        for k, t in enumerate(np.minimum(((np.arange(K) + rng.random(K)) / K * L[g]).astype(int), L[g] - 1)):
            mine = set(NUM.findall(tok.decode(r.sample_ids[g][:t]))) - prompt_nums
            w = {n: np.log((len(peers) + 1) / (1 + sum(n in full[j] for j in peers))) for n in mine}
            tot = sum(w.values())
            V = {}
            if tot <= 0:
                V = {(tau, th): loo for tau in TAUS for th in THETAS}
            else:
                a = np.array([sum(w[n] for n in mine if n in full[j]) / tot for j in peers])
                for tau in TAUS:
                    for th in THETAS:
                        m = a.max() if th is None else max(a.max(), th)
                        e = np.exp((a - m) / tau)
                        V[(tau, th)] = float((e * yp).sum() / (e.sum() + (0.0 if th is None else np.exp((th - m) / tau))))
            b = int(np.searchsorted(BINS, t / L[g], side="right") - 1)
            recs.append((i, g, bool(fin[g]), b, float(y[g]), float(y.mean()), V, loo))


def ratio(problems, key, b, finished_only):
    E = E0 = 0.0
    for p in problems:
        tr = {}
        for i, g, f, bb, y, q, V, loo in by_p[p]:
            if bb != b or (finished_only and not f):
                continue
            tr.setdefault(g, [y, q, [], []])
            tr[g][2].append((y - V[key]) ** 2)
            tr[g][3].append((y - loo) ** 2)
        s_ = [(np.mean(e), np.mean(e0)) for y, q, e, e0 in tr.values() if y == 1]
        f_ = [(np.mean(e), np.mean(e0)) for y, q, e, e0 in tr.values() if y == 0]
        if s_ and f_:
            q = next(iter(tr.values()))[1]
            E += q * np.mean([x for x, _ in s_]) + (1 - q) * np.mean([x for x, _ in f_])
            E0 += q * np.mean([x for _, x in s_]) + (1 - q) * np.mean([x for _, x in f_])
    return E / E0 if E0 else float("nan")


by_p = {}
for rec in recs:
    by_p.setdefault(rec[0], []).append(rec)
probs = sorted(by_p)
perm = rng.permutation(len(probs))
halves = [[probs[k] for k in perm[: len(probs) // 2]], [probs[k] for k in perm[len(probs) // 2:]]]
keys = list(recs[0][6])
res = {"mixed_problems": len(mixed), "anchors": len(recs)}
for rows_name, fo in (("finished", True), ("all", False)):
    res[rows_name] = {}
    for b in range(len(BINS) - 1):
        name = f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}"
        ins = min((ratio(probs, k, b, fo), k) for k in keys)
        cross = []
        for h in (0, 1):
            best = min((ratio(halves[h], k, b, fo), k) for k in keys)[1]
            cross.append((ratio(halves[1 - h], best, b, fo), list(best)))
        res[rows_name][name] = {"in_sample_best": [ins[0], list(ins[1])], "cross_fitted": [c[0] for c in cross],
                                "cross_fitted_choices": [c[1] for c in cross]}
        print(f"[content] {rows_name} {name}: cross-fitted {cross[0][0]:.3f} / {cross[1][0]:.3f} (in-sample {ins[0]:.3f} {ins[1]})", flush=True)
(OUT / ("content_match_check.json" if M == G - 1 else f"content_match_check_m{M}.json")).write_text(json.dumps(res, indent=1))
