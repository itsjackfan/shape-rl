"""Ranking scores on the benchmark set, every reader on the same pairs (branch ssl-diag; ADDED AFTER the tests, decides
nothing). Why: the board drew the ranking score of the ending check (0.67, benchmark set, before 75% of the try) on one
scale with the hidden-state cards (0.46 to 0.54, MATH Level 5, 1,024 tokens); a side agent's note that Kaden forwarded on
2026-11-13 pointed it out. Two readers were scored on these 272 problems on 2026-11-11, so a same-set table needs no new
run. Existing files only; nothing is fitted here.

Statistic (cert_extra.py's): the share of pairs of one correct and one failed measured try of the same problem in which
the correct try has the higher score, the score being the mean over the try's measured states before 75% of its length;
ties count half; each problem counts once (weights renormalised over the pairs that a row can score); 1,000 problem
bootstraps, the same draws for every row.
Rows:
  sampled 8, sampled 4   the mean of the 8 (of continuations 4-7) sampled continuations at the state
  endings, correct alone the mean support of the 512-token endings of the tries stored as correct (cert_score.py)
  endings, gap           the mean standardized support of the endings with a correct first boxed answer minus that of
                         the endings with a wrong one (cert_score.py + cert_score2.py; tries whose endings hold both)
  number matching        the share of the numbers written so far that a correct peer's full response holds
                         (content_match_check.py's readout, as in cert_extra.py); no pass of the model
  reader                 the supervised hidden-state reader of 2026-11-11 (value_ceiling.py: the first 24 layers with
                         rank-16 adapters and a linear head on the state before each response token, trained with
                         rewards on other problems, graded at 8,192 tokens; it FAILED its own test and had no positive
                         control). Its file holds V = sigmoid(logit(loo) + h) for the tries whose other seven tries do
                         not all agree; the row uses h alone, because loo ranks a correct try below a failed try of the
                         same problem by construction. States past 8,192 tokens reuse the head's last position.
  self-check             the model's own yes/no judgment of its partial response (cue_probe.py, 2026-11-11)
  control endings        the same mean support for the 512-token endings of correct tries of ANOTHER problem
                         (cert_score.py's control; it carries the position in the try, not the content)
  tokens read            minus log(1 + response tokens read at the state) (the position alone)
  length                 minus the try's final length (a shorter try ranks higher)
  loo                    the plain average of the other seven tries' stored rewards (the built-in offset alone)
Second scale, the one of the linear hidden-state readout that was FITTED ON THIS SET on 2026-11-10 (branch_read.py, quoted
from its result file; no hidden state is fitted here): the share of the within-problem variance of the sampled value that
a readout explains on held-out problems. Rows = (try, state) with at least 2 finished continuations; target = the mean of
the finished continuations, centred per problem; 5 folds grouped by problem; R2 = 1 - mean((target - prediction)^2) /
mean(target^2). Here each row above is ONE feature (centred per problem, least-squares slope fitted on the training
folds); a (try, state) without the feature gets the prediction 0, so the number counts all rows as the hidden-state
number does, and the R2 on the rows that have the feature is given beside it.
Usage: python same_set_table.py D OUT   (OUT = outputs/ssl-diag; writes OUT/cert2/same_set_table.json; needs PYTHONPATH=src)
Shapes: N = measured tries, S = 16 states.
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
NB, NUM = 1000, re.compile(r"\d+(?:\.\d+)?")
log = lambda *a: print("[same set]", *a, flush=True)  # noqa: E731
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                     for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
c1 = {t: v for s in range(4) for t, v in torch.load(OUT / "cert" / f"cert_{s}.pt", weights_only=False).items()}
table = torch.load(OUT / "cert2" / "cert2_table.pt", weights_only=False)
cue = {t: v for f in sorted((OUT / "step_bench").glob("cue_[0-9].pt")) for t, v in torch.load(f, weights_only=False).items()}
rd = np.load(OUT / "value_ceiling" / "run" / "mc_states_V.npz", allow_pickle=True)
rd = {t: (rd["t"][k], rd["V"][k]) for k, t in enumerate(rd["trace_id"])}

rec = []
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    row = prompts.loc[pid]
    pn = set(NUM.findall(tok.decode(row.prompt_ids)))
    full = [set(NUM.findall(tok.decode(s))) - pn for s in row.sample_ids]
    y8 = np.asarray(row.sample_rewards) == 1
    for tid, st in d.groupby("trace_id"):
        st, g = st.sort_values("t"), int(st.sample_idx.iloc[0])
        ts, T, peers = st.t.values, int(st.trace_len.iloc[0]), [j for j in range(8) if j != g]
        match = np.full(16, np.nan)  # cert_extra.py's number matching: mean over the correct peers
        if y8[peers].any():
            for k, t in enumerate(ts):
                mine = set(NUM.findall(tok.decode(row.sample_ids[g][:t]))) - pn
                w = {n: np.log(8 / (1 + sum(n in full[j] for j in peers))) for n in mine}
                tot = sum(w.values())
                match[k] = 0.0 if tot <= 0 else np.mean([sum(w[n] for n in mine if n in full[j]) / tot for j in peers if y8[j]])
        c = c1[tid]
        real, plac = np.flatnonzero(~c["placebo"]), np.flatnonzero(c["placebo"])
        z, lab = table[tid]["sup"][:, :, 2], table[tid]["ok"]
        z = (z - z.mean(0)) / z.std(0, ddof=1)
        loo = float(np.delete(y8, g).mean())
        h = np.full(16, np.nan)
        if tid in rd:
            o = np.argsort(rd[tid][0])
            assert (rd[tid][0][o] == ts).all() and 0 < loo < 1, tid
            v = np.clip(rd[tid][1][o], 1e-9, 1 - 1e-9)
            h = np.log(v / (1 - v)) - np.log(loo / (1 - loo))
        assert (cue[tid]["t"] == ts).all(), tid
        raw = np.stack(st.v_out.map(np.asarray).values)  # [16, 8]: 1 correct, 0 failed, -1 cut off
        vout = raw == 1
        rec.append({"p": p_i, "y": float(st.reward.iloc[0] == 1), "T": T, "rel": ts / T, "in_reader": tid in rd,
                    "V": np.where((raw >= 0).sum(1) >= 2, np.where(raw >= 0, raw, 0).sum(1) / np.maximum((raw >= 0).sum(1), 1), np.nan),
                    "sampled 8": vout.mean(1), "sampled 4": vout[:, 4:].mean(1),
                    "endings, correct alone": c["sup"][:, real, 2].mean(1) if len(real) else np.full(16, np.nan),
                    "endings, gap": z[lab].mean(0) - z[~lab].mean(0) if 0 < lab.sum() < len(lab) else np.full(16, np.nan),
                    "number matching": match, "reader": h, "self-check": np.asarray(cue[tid]["score"], float),
                    "control endings": c["sup"][:, plac, 2].mean(1) if len(plac) else np.full(16, np.nan), "tokens read": -np.log1p(ts.astype(float)),
                    "length": np.full(16, -float(T)), "loo": np.full(16, loo)})
N = len(rec)
P, Y, T, REL = (np.array([r[k] for r in rec]) for k in ("p", "y", "T", "rel"))
ROWS = ("sampled 8", "sampled 4", "endings, correct alone", "endings, gap", "number matching", "reader", "self-check", "control endings", "tokens read", "length", "loo")
WIN = REL < 0.75
score = {}
for k in ROWS:
    X = np.stack([r[k] for r in rec])
    score[k] = np.where(WIN.any(1) & ~np.isnan(X[:, 0]), np.where(WIN, np.nan_to_num(X), 0.0).sum(1) / np.maximum(WIN.sum(1), 1), np.nan)
pairs = np.array([(i, j) for p in range(P.max() + 1) for i in np.flatnonzero((P == p) & (Y == 1)) for j in np.flatnonzero((P == p) & (Y == 0))])
pp = P[pairs[:, 0]]
rng = np.random.default_rng(0)
boots = np.stack([np.bincount(rng.integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1) for _ in range(NB)])  # [NB, problems]


def read(wins, m):
    """wins [pairs] (or a difference of two), m [pairs] the pairs that count -> the value with each problem counted once."""
    cnt = np.bincount(pp[m], minlength=P.max() + 1)
    w = np.where(m, 1 / np.maximum(cnt[pp], 1), 0.0)
    num, den = np.bincount(pp, weights=w * np.nan_to_num(wins), minlength=P.max() + 1), (cnt > 0).astype(float)
    b = (boots @ num) / np.maximum(boots @ den, 1e-12)
    return {"value": float(num.sum() / den.sum()), "ci95": np.percentile(b[(boots @ den) > 0], [2.5, 97.5]).tolist(), "pairs": int(m.sum()), "problems": int(den.sum())}


wins, valid = {}, {}
for k in ROWS:
    d = score[k][pairs[:, 0]] - score[k][pairs[:, 1]]
    valid[k], wins[k] = ~np.isnan(d), (d > 0) + 0.5 * (d == 0)
f3 = lambda e: f"{e['value']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}] ({e['pairs']} pairs, {e['problems']} problems)"  # noqa: E731
res = {"tries": N, "pairs": int(len(pairs)), "reproduction": {}, "reader_file": {}, "own_pairs": {}, "common_pairs": {}, "common_pairs_short": {}, "differences_on_common_pairs": {}}

# ---- reproduction of the numbers already on the board (the first test's 718 pairs: both tries have a correct ending)
m718 = valid["endings, correct alone"]
for k, want in (("endings, correct alone", 0.666), ("number matching", 0.618), ("sampled 8", 0.921)):
    e = res["reproduction"][k] = read(wins[k], m718 & valid[k])
    log(f"reproduction, {k}: {f3(e)}; cert_extra.json has {want}")
    assert abs(e["value"] - want) < 0.002 and e["pairs"] == 718, (k, e)
S = np.stack([r["self-check"] for r in rec])
for b, name in enumerate(("0-25", "25-50", "50-75", "75-100")):  # cue_analysis.py's R1: pairs pooled over problems
    inb = np.searchsorted([0, 0.25, 0.5, 0.75, 1.0], REL, side="right") - 1 == b
    sb = np.where(inb.any(1), (S * inb).sum(1) / np.maximum(inb.sum(1), 1), np.nan)
    d = sb[pairs[:, 0]] - sb[pairs[:, 1]]
    v = float(np.nanmean(np.where(np.isnan(d), np.nan, (d > 0) + 0.5 * (d == 0))))
    res["reproduction"][f"self-check, {name}%"] = v
log("reproduction, self-check by quarter (pairs pooled): " + ", ".join(f"{res['reproduction'][f'self-check, {n}%']:.3f}" for n in ("0-25", "25-50", "50-75", "75-100")) + "; cue_analysis.json has 0.493, 0.541, 0.563, 0.571")

# ---- the reader's file: which tries it lacks
inr = np.array([r["in_reader"] for r in rec])
LOO = np.array([r["loo"][0] for r in rec])
res["reader_file"] = {"tries_present": int(inr.sum()), "tries_absent": int((~inr).sum()), "absent_because_the_other_seven_agree": int(((~inr) & ((LOO == 0) | (LOO == 1))).sum()),
                      "absent_tries_longer_than_8192": int(((~inr) & (T > 8192)).sum()), "present_tries_longer_than_8192": int((inr & (T > 8192)).sum()),
                      "present_tries_with_a_state_before_75pct_past_8192": int((inr & ((np.stack([r["rel"] for r in rec]) * T[:, None] > 8192) & WIN).any(1)).sum()),
                      "median_length_present": float(np.median(T[inr])), "median_length_absent": float(np.median(T[~inr]))}
log(f"the reader's file: {res['reader_file']}")

# ---- every row on its own pairs, on the common pairs, and on the common pairs of tries of at most 8,192 tokens
core = ("endings, correct alone", "endings, gap", "number matching", "reader", "self-check", "sampled 8")
common = np.all([valid[k] for k in core], 0)
short = common & (T[pairs[:, 0]] <= 8192) & (T[pairs[:, 1]] <= 8192)
for k in ROWS:
    res["own_pairs"][k], res["common_pairs"][k], res["common_pairs_short"][k] = read(wins[k], valid[k]), read(wins[k], common & valid[k]), read(wins[k], short & valid[k])
    log(f"{k:24s} own pairs {f3(res['own_pairs'][k])}; common pairs {f3(res['common_pairs'][k])}; common pairs, tries of at most 8,192 tokens {res['common_pairs_short'][k]['value']:.3f} ({res['common_pairs_short'][k]['pairs']} pairs)")
for a, b in (("endings, correct alone", "reader"), ("endings, gap", "reader"), ("endings, correct alone", "number matching"), ("endings, gap", "number matching"), ("number matching", "reader"),
             ("reader", "length"), ("endings, gap", "endings, correct alone"), ("endings, gap", "self-check")):
    e = res["differences_on_common_pairs"][f"{a} minus {b}"] = read(wins[a] - wins[b], common)
    log(f"difference on the common pairs, {a} minus {b}: {e['value']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]")

# ---- the scale of the linear hidden-state readout fitted on this set on 2026-11-10
from sklearn.model_selection import GroupKFold  # noqa: E402

V = np.stack([r["V"] for r in rec])                      # [N, 16]
keep = ~np.isnan(V)
grp = np.repeat(P[:, None], 16, 1)[keep]
centre = lambda x, g, m: x - (np.bincount(g[m], weights=x[m], minlength=g.max() + 1) / np.maximum(np.bincount(g[m], minlength=g.max() + 1), 1))[g]  # noqa: E731
tgt = centre(V[keep], grp, np.ones(keep.sum(), bool))
br = json.loads((OUT / "branch_read" / "branch_read.json").read_text())
assert keep.sum() == br["rows"], (int(keep.sum()), br["rows"])
res["value_variance_explained"] = {"rows": int(keep.sum()), "hidden states, linear readout fitted on this set (2026-11-10, quoted)": {
    f"layer {l}": br["reads"][f"problem/layer{l}"]["value"]["r2"] for l in (8, 16, 24, 32)}, "its positive control, position (quoted)": {
    f"layer {l}": br["reads"][f"problem/layer{l}"]["position"]["r2"] for l in (8, 16, 24, 32)}, "its planted signal at the last layer, share -> recovered (quoted)": {
    k.split("_")[1]: v["r2"] for k, v in br["reads"]["problem/layer32"].items() if k.startswith("planted")}, "one feature each": {}}
log(f"value variance explained within a problem, {int(keep.sum())} rows; hidden states, linear readout fitted on this set (quoted): "
    + ", ".join(f"layer {l} {br['reads'][f'problem/layer{l}']['value']['r2']:.3f}" for l in (8, 16, 24, 32)))
for k in ("endings, gap", "endings, correct alone", "control endings", "tokens read", "number matching", "reader", "self-check", "sampled 4"):
    x = np.stack([r[k] for r in rec])[keep].astype(float)
    has = ~np.isnan(x)
    xc = np.where(has, centre(np.nan_to_num(x), grp, has), 0.0)
    pred = np.zeros(len(tgt))
    for tr, te in GroupKFold(5).split(xc, tgt, grp):
        pred[te] = xc[te] * (xc[tr] @ tgt[tr]) / max(xc[tr] @ xc[tr], 1e-12)
    e = res["value_variance_explained"]["one feature each"][k] = {"all_rows": float(1 - np.mean((tgt - pred) ** 2) / np.mean(tgt ** 2)), "rows_with_the_feature": int(has.sum()),
                                                               "on_those_rows": float(1 - np.mean((tgt[has] - pred[has]) ** 2) / np.mean(tgt[has] ** 2))}
    log(f"   {k:24s} explains {e['all_rows']:.3f} of the within-problem variance of the sampled value over all rows; {e['on_those_rows']:.3f} on the {e['rows_with_the_feature']} rows that have it"
        + (" (shares 4 of the 8 continuations with the target: an upper anchor, not a comparison)" if k == "sampled 4" else ""))

# ---- the same scale WITHIN A TRY (features and target centred per try; the adviser's last row, 2026-11-13): does a
# signal follow the value along one try? The hidden-state comparator is the try-centred fit of 2026-11-10 (quoted).
tri = np.repeat(np.arange(N)[:, None], 16, 1)[keep]
tgt_t = centre(V[keep], tri, np.ones(keep.sum(), bool))
wt = res["value_variance_explained_within_a_try"] = {"rows": int(keep.sum()), "hidden states, linear readout fitted on this set (2026-11-10, quoted)": {
    f"layer {l}": br["reads"][f"try/layer{l}"]["value"]["r2"] for l in (8, 16, 24, 32)}, "its positive control, position (quoted)": {
    f"layer {l}": br["reads"][f"try/layer{l}"]["position"]["r2"] for l in (8, 16, 24, 32)}, "one feature each": {}}
log("value variance explained WITHIN A TRY; hidden states, linear readout fitted on this set (quoted): " + ", ".join(f"layer {l} {br['reads'][f'try/layer{l}']['value']['r2']:.3f}" for l in (8, 16, 24, 32)))
for k in ("endings, gap", "endings, correct alone", "control endings", "tokens read", "number matching", "reader", "self-check", "sampled 4"):
    x = np.stack([r[k] for r in rec])[keep].astype(float)
    has = ~np.isnan(x)
    xc = np.where(has, centre(np.nan_to_num(x), tri, has), 0.0)
    pred = np.zeros(len(tgt_t))
    for tr, te in GroupKFold(5).split(xc, tgt_t, grp):
        pred[te] = xc[te] * (xc[tr] @ tgt_t[tr]) / max(xc[tr] @ xc[tr], 1e-12)
    e = wt["one feature each"][k] = {"all_rows": float(1 - np.mean((tgt_t - pred) ** 2) / np.mean(tgt_t ** 2)), "rows_with_the_feature": int(has.sum()),
                                     "on_those_rows": float(1 - np.mean((tgt_t[has] - pred[has]) ** 2) / np.mean(tgt_t[has] ** 2))}
    log(f"   {k:24s} explains {e['all_rows']:+.3f} of the variance of the sampled value within a try over all rows; {e['on_those_rows']:+.3f} on the {e['rows_with_the_feature']} rows that have it")
(OUT / "cert2" / "same_set_table.json").write_text(json.dumps(res, indent=1))
log(f"wrote {OUT / 'cert2' / 'same_set_table.json'}")
