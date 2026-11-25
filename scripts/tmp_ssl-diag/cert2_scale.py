"""The next test of the ending check, step 2: look at the SCALE of the scores only (branch ssl-diag, exploratory; the
adviser's staging and the label rule are in STATE.md, 2026-11-12 and 2026-11-13). No outcome of the judged try and no
sampled value enters. The only labels used belong to the OTHER try whose ending is scored:
  primary    the grade of the ending's own first boxed answer (the ending is cut there)
  secondary  the stored reward of the try that the ending comes from (last boxed answer; a cut-off counts as failed)
The value form, its grid and the primary ending length are fixed after this look and before any reading on the benchmark.

Reads OUT1/cert_{0..3}.pt (cert_score.py: the endings of the tries stored as correct, and the control) and
OUT2/cert_{0..3}.pt with OUT2/cache_check_{0..3}.txt (cert_score2.py: the endings of all other tries with a boxed answer,
and for every 20th try the first kind again). It stops if a file is missing, if a pass does not hold all 925 measured
tries, if a shard has no check of its cached scores, or if the two passes disagree on the endings scored in both.
Prints and writes OUT2/cert2_scale.json:
  cache check  per shard of pass 2: the largest |cached - uncached| in nats and the GPU. bfloat16 rounding alone gives
               up to about 1 nat here, so the limit is 3 nats (1 nat until 2026-11-13, when shard 1 read 1.12; STATE.md),
               and the float32 check of the cached path (cert_cache_diag.py -> OUT2/cache_diag.json) must have passed
  rescoring    on the endings scored in both passes: median and largest |difference| of the support and its
               correlation, per ending length (required: median at most 1 nat and correlation at least 0.99)
  labels       how many endings carry each pair of primary and secondary label
  by label     the support by primary label: quartiles per ending length and group of states
  by share     the same by the ending's share of the other try's text up to its first boxed answer (the whole text; more
               than half; 15 to 50%; at most 15%), with the number of endings of each label in each bin
  weights      for a softmax over all other tries with an ending, weight_k = exp(beta * support_k) / sum, on a grid of
               beta: the effective number of other tries that keep weight (exp of the entropy), and the weight on the
               correct endings against their plain share, without and with the per-label median removed
Usage: python cert2_scale.py D OUT1 OUT2   (needs PYTHONPATH=src and the tokenizer's cache)
Shapes: S = 16 states, K = endings of one try, 3 ending lengths.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from shape_rl.rewards import _match, first_boxed

D, OUT1, OUT2 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LE, NSH, BETAS = (32, 128, 512), 4, (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
GROUPS = {"states 1-4": slice(0, 4), "states 5-8": slice(4, 8), "states 9-12": slice(8, 12), "states 13-16": slice(12, 16)}
log = lambda *a: print("[cert2 scale]", *a, flush=True)  # noqa: E731
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def load(out):
    c = {}
    for s in range(NSH):
        f = out / f"cert_{s}.pt"  # final files only: a partial file of a running shard must not count
        assert f.exists(), f"missing {f}"
        c.update(torch.load(f, weights_only=False))
    return c


def first_answer_end(ids):
    """cert_score.py's function, copied: response tokens through the end of the first complete boxed answer."""
    toks = tok.convert_ids_to_tokens(ids)
    for i in (i for i, w in enumerate(toks) if "boxed" in w):
        s = i
        while s > 0 and i - s < 3 and "\\boxed" not in tok.decode(ids[s: i + 1]):
            s -= 1
        for j in range(i, min(len(ids), i + 256)):
            b = first_boxed(tok.decode(ids[s: j + 1]))
            if b and (j + 1 == len(ids) or (first_boxed(tok.decode(ids[s: j + 2])) or b)[1] == b[1]):
                return j + 1
    return None


ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "answer"]).drop_duplicates("trace_id")
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
c1, c2 = load(OUT1), load(OUT2)
assert set(c1) == set(ix.trace_id) and set(c2) == set(ix.trace_id), (len(c1), len(c2), len(ix))
pid_of, res = dict(zip(ix.trace_id, ix.prompt_id)), {}

# ---- the check of the cached scores, per shard of pass 2 (a restart cannot erase these files)
res["cache_check"] = {}
for s in range(NSH):
    f = OUT2 / f"cache_check_{s}.txt"
    assert f.exists() and f.read_text().strip(), f"shard {s} of pass 2 has no check of its cached scores"
    rows = [l.split() for l in f.read_text().strip().splitlines()]
    diffs = [abs(float(r[r.index("diff") + 1])) for r in rows]
    res["cache_check"][str(s)] = {"checks": len(rows), "max_abs_diff": max(diffs), "gpu": sorted({" ".join(r[r.index("gpu") + 1:]) for r in rows})}
    assert max(diffs) <= 3.0, f"shard {s}: cached and uncached scores differ by {max(diffs):.2f} nats"
diag = json.loads((OUT2 / "cache_diag.json").read_text())["marks"]  # written by cert_cache_diag.py; no scale look without it
assert diag["logic, float32"]["passed"] and diag["control, bfloat16 against the recorded lines"]["passed"], diag
res["cache_check"]["float32 check of the cached path"] = diag
log("cache check, pass 2: " + "; ".join(f"shard {s}: {v['checks']} checks, largest |difference| {v['max_abs_diff']:.3f} nats on {', '.join(v['gpu'])}" for s, v in res["cache_check"].items() if s.isdigit()))
log(f"float32 check of the cached path: {json.dumps(diag)}")

# ---- labels of every try of the benchmark problems that has a boxed first answer: (end of the first box, primary, secondary)
info = {}
for pid in ix.prompt_id.unique():
    r, gold = prompts.loc[pid], str(ix[ix.prompt_id == pid].answer.iloc[0])
    for g, (s, rew) in enumerate(zip(r.sample_ids, r.sample_rewards)):
        ids = [int(x) for x in s]
        e = first_answer_end(ids)
        if e is not None:
            b = first_boxed(tok.decode(ids[:e]))
            try:
                ok = bool(b is not None and _match(gold, b[1]))
            except Exception:  # an answer string that the matcher cannot parse counts as wrong
                ok = False
            info[(pid, g)] = (e, ok, bool(rew == 1))

# ---- one table of endings: pass 1 holds the tries stored as correct, pass 2 the others (and some of the first kind again)
rows, resc = [], []  # row: (tid, primary, secondary, n_tok [3], end of the first box, sup [16, 3])
for tid, c in c1.items():
    for k in np.flatnonzero(~c["placebo"]):
        e, ok, st = info[(pid_of[tid], int(c["g"][k]))]
        assert st and c["n_tok"][k, 2] == min(512, e), tid
        rows.append((tid, ok, st, c["n_tok"][k], e, c["sup"][:, k, :].astype(np.float64)))
for tid, c in c2.items():
    for k in range(len(c["g"])):
        g = int(c["g"][k])
        e, ok, st = info[(pid_of[tid], g)]
        assert st == bool(c["correct"][k]) and c["n_tok"][k, 2] == min(512, e), tid
        if st:  # scored in both passes
            k1 = np.flatnonzero((~c1[tid]["placebo"]) & (c1[tid]["g"] == g))
            assert len(k1) == 1, tid
            resc.append((c["sup"][:, k, :].astype(np.float64), c1[tid]["sup"][:, k1[0], :].astype(np.float64)))
        else:
            rows.append((tid, ok, st, c["n_tok"][k], e, c["sup"][:, k, :].astype(np.float64)))
assert resc, "no ending was scored in both passes: the passes cannot be compared"
A, B = np.stack([a for a, _ in resc]), np.stack([b for _, b in resc])  # [n, 16, 3]
res["rescoring"] = {}
for L, n in enumerate(LE):
    d = np.abs(A[..., L] - B[..., L])
    e = res["rescoring"][str(n)] = {"endings": int(len(A)), "median_abs_diff": float(np.median(d)), "max_abs_diff": float(d.max()), "correlation": float(np.corrcoef(A[..., L].ravel(), B[..., L].ravel())[0, 1])}
    assert e["median_abs_diff"] <= 1.0 and e["correlation"] >= 0.99, f"the two passes disagree at {n} tokens: {e}"
log("rescoring check (nats): " + "; ".join(f"{n} tokens: median |difference| {v['median_abs_diff']:.3f}, largest {v['max_abs_diff']:.2f}, correlation {v['correlation']:.4f} on {v['endings']} endings" for n, v in res["rescoring"].items()))

OK = np.array([r[1] for r in rows])   # primary label: the ending's own first boxed answer is correct
ST = np.array([r[2] for r in rows])   # secondary label: the try is stored as correct
NT, EN, SUP = np.stack([r[3] for r in rows]), np.array([r[4] for r in rows]), np.stack([r[5] for r in rows])  # [E, 3], [E], [E, 16, 3]
res["labels"] = {f"ending {'correct' if a else 'wrong'}, try stored as {'correct' if b else 'failed'}": int(((OK == a) & (ST == b)).sum()) for a in (True, False) for b in (True, False)}
log(f"endings: {len(rows)}; labels: {res['labels']}")
q = lambda x: [float(v) for v in np.percentile(x, [25, 50, 75])] if len(x) else [float("nan")] * 3  # noqa: E731
res["by_label"], res["by_share"] = {}, {}
for L, n in enumerate(LE):
    res["by_label"][str(n)] = {}
    for gname, sl in GROUPS.items():
        e = res["by_label"][str(n)][gname] = {cls: q(SUP[m][:, sl, L].mean(1)) for cls, m in (("correct", OK), ("wrong", ~OK))}
        log(f"support, {n:3d} tokens, {gname}: correct endings {np.round(e['correct'], 1).tolist()}; wrong endings {np.round(e['wrong'], 1).tolist()} (quartiles)")
    share = NT[:, L] / EN  # the ending's share of the other try's text up to its first boxed answer
    bins = {"the whole text": share >= 1, "more than half": (share > 0.5) & (share < 1), "15 to 50%": (share > 0.15) & (share <= 0.5), "at most 15%": share <= 0.15}
    assert sum(m.sum() for m in bins.values()) == len(rows)
    res["by_share"][str(n)] = {}
    for bname, m in bins.items():
        e = res["by_share"][str(n)][bname] = {"correct": int((m & OK).sum()), "wrong": int((m & ~OK).sum()),
                                              "median_support_correct": q(SUP[m & OK][:, :, L].mean(1))[1], "median_support_wrong": q(SUP[m & ~OK][:, :, L].mean(1))[1]}
        log(f"  {n:3d} tokens, the ending is {bname}: {e['correct']} correct and {e['wrong']} wrong endings; median support {e['median_support_correct']:.1f} / {e['median_support_wrong']:.1f}")

# ---- the softmax over all other tries with an ending: how many keep weight, and where the weight goes by label
by_try = {}
for i, r in enumerate(rows):
    by_try.setdefault(r[0], []).append(i)
med = {(L, cls): np.median(SUP[m][:, :, L], 0) for L in range(3) for cls, m in ((True, OK), (False, ~OK))}  # [16] per-label median by state
res["weights"] = {}
for L, n in enumerate(LE):
    res["weights"][str(n)] = {}
    for centred in (False, True):
        out = res["weights"][str(n)]["label median removed" if centred else "raw"] = {}
        for beta in BETAS:
            neff, wc, pc = [], [], []
            for tid, idx in by_try.items():
                idx = np.array(idx)
                if OK[idx].all() or (~OK[idx]).all():
                    continue  # one label only: the value is the plain average whatever the weights
                s = SUP[idx][:, :, L].copy()  # [K, 16] float64
                if centred:
                    s -= np.stack([med[(L, bool(o))] for o in OK[idx]])
                w = np.exp(beta * (s - s.max(0)))
                w /= w.sum(0)
                ent = -np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0).sum(0)  # 0 log 0 = 0
                neff.append(np.exp(ent).mean())
                wc.append(w[OK[idx]].sum(0).mean())
                pc.append(OK[idx].mean())
            out[str(beta)] = {"tries": len(neff), "effective_other_tries": float(np.mean(neff)), "weight_on_correct": float(np.mean(wc)), "share_of_correct": float(np.mean(pc))}
        log(f"softmax over the other tries, {n:3d} tokens, {'label median removed' if centred else 'raw'} ({out[str(BETAS[0])]['tries']} tries with both labels; plain share of correct endings {out[str(BETAS[0])]['share_of_correct']:.2f}): "
            + "; ".join(f"beta {b}: {v['effective_other_tries']:.1f} tries keep weight, {v['weight_on_correct']:.2f} on correct" for b, v in out.items()))

# ---- what a formula without fitted constants needs to know (still no outcome of the judged try): per judged try, how
# many other tries have an ending and how many of them are correct; the spread of the support across the endings of one
# judged try at one state, by the response tokens read; and the same softmax on supports standardized within that cell
ix2 = pd.read_parquet(D / "index.parquet", columns=["trace_id", "t"])
off = json.loads((OUT2.parent / "surprise" / "bench_alignment.json").read_text())["offset"]
read = {tid: np.sort(d.t.values) + off + 1 for tid, d in ix2.groupby("trace_id")}  # [16] response tokens read at each state
K = np.array([len(v) for v in by_try.values()])
nc = np.array([int(OK[np.array(v)].sum()) for v in by_try.values()])
res["endings_per_judged_try"] = {"judged_tries_with_an_ending": int(len(K)), "of_925": 925, "count_of_endings": {str(k): int((K == k).sum()) for k in np.unique(K)},
                                 "one_label_only": int(((nc == 0) | (nc == K)).sum()), "both_labels": int(((nc > 0) & (nc < K)).sum())}
log(f"endings per judged try: {res['endings_per_judged_try']}")
TOK = (("up to 256", 0, 256), ("257 to 1,024", 256, 1024), ("1,025 to 4,096", 1024, 4096), ("above 4,096", 4096, 10 ** 9))
res["spread_within_one_judged_try_and_state"], res["standardized_softmax"] = {}, {}
for L, n in enumerate(LE):
    sd, tk = [], []
    for tid, idx in by_try.items():
        if len(idx) >= 3:
            sd.append(SUP[np.array(idx)][:, :, L].std(0, ddof=1)); tk.append(read[tid])
    sd, tk = np.concatenate(sd), np.concatenate(tk)
    e = res["spread_within_one_judged_try_and_state"][str(n)] = {name: {"cells": int(((tk > a) & (tk <= b)).sum()), "sd_quartiles": q(sd[(tk > a) & (tk <= b)])} for name, a, b in TOK}
    log(f"spread of the support across the endings of one judged try at one state, {n:3d} tokens (quartiles of the sd, by response tokens read): " + "; ".join(f"{k}: {np.round(v['sd_quartiles'], 1).tolist()} ({v['cells']} cells)" for k, v in e.items()))
    out = res["standardized_softmax"][str(n)] = {}
    for gamma in (0.5, 1.0, 2.0, 4.0):
        neff, wc, pc, top = [], [], [], []
        for tid, idx in by_try.items():
            idx = np.array(idx)
            if OK[idx].all() or (~OK[idx]).all() or len(idx) < 3:
                continue
            x = SUP[idx][:, :, L]
            z = (x - x.mean(0)) / x.std(0, ddof=1)
            w = np.exp(gamma * (z - z.max(0)))
            w /= w.sum(0)
            ent = -np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0).sum(0)
            neff.append(np.exp(ent).mean()); wc.append(w[OK[idx]].sum(0).mean()); pc.append(OK[idx].mean()); top.append(w.max(0).mean())
        out[str(gamma)] = {"tries": len(neff), "effective_other_tries": float(np.mean(neff)), "largest_weight": float(np.mean(top)), "weight_on_correct": float(np.mean(wc)), "share_of_correct": float(np.mean(pc))}
    log(f"softmax on supports standardized within one judged try and state, {n:3d} tokens ({out['1.0']['tries']} tries with both labels and 3+ endings): "
        + "; ".join(f"gamma {g}: {v['effective_other_tries']:.1f} tries keep weight, largest weight {v['largest_weight']:.2f}, {v['weight_on_correct']:.2f} on correct" for g, v in out.items()))

# ---- what moves along a try (still no outcome of the judged try). Within one judged try, after the mean over its
# endings is removed at every state (a softmax over the endings ignores it): how much of the remaining spread is a fixed
# offset of each ending (its mean over the 16 states) and how much changes from state to state; the correlation of
# that changing part between neighbouring states; and the spread across endings of the CHANGE of the support since the
# first measured state, by state.
res["offset_and_change"] = {}
for L, n in enumerate(LE):
    share, ac, chg, tot = [], [], [], []
    for tid, idx in by_try.items():
        if len(idx) < 3:
            continue
        x = SUP[np.array(idx)][:, :, L]            # [K, 16]
        x = x - x.mean(0)                          # the state's common level is gone
        off = x.mean(1, keepdims=True)             # [K, 1] each ending's fixed offset for this judged try
        r = x - off                                # what changes along the try
        share.append(float((off ** 2).sum() * 16 / (x ** 2).sum()))
        ac.append(float((r[:, 1:] * r[:, :-1]).sum() / np.sqrt((r[:, 1:] ** 2).sum() * (r[:, :-1] ** 2).sum())))
        d = SUP[np.array(idx)][:, :, L] - SUP[np.array(idx)][:, :1, L]
        chg.append(d.std(0, ddof=1)); tot.append(SUP[np.array(idx)][:, :, L].std(0, ddof=1))
    chg, tot = np.stack(chg), np.stack(tot)
    e = res["offset_and_change"][str(n)] = {"share_of_spread_that_is_a_fixed_offset_per_ending": q(np.array(share)), "correlation_of_the_changing_part_between_neighbouring_states": q(np.array(ac)),
                                            "median_sd_across_endings_by_state": np.median(tot, 0).tolist(), "median_sd_of_change_since_state_1_by_state": np.median(chg, 0).tolist()}
    log(f"{n:3d} tokens, within one judged try: a fixed offset per ending is {np.round(e['share_of_spread_that_is_a_fixed_offset_per_ending'], 2).tolist()} of the spread across endings (quartiles over tries); "
        f"the changing part correlates between neighbouring states at {np.round(e['correlation_of_the_changing_part_between_neighbouring_states'], 2).tolist()}")
    log(f"     median sd across endings by state: {np.round(e['median_sd_across_endings_by_state'], 1).tolist()}")
    log(f"     median sd across endings of the change since state 1: {np.round(e['median_sd_of_change_since_state_1_by_state'], 1).tolist()}")
(OUT2 / "cert2_scale.json").write_text(json.dumps(res, indent=1))
log(f"wrote {OUT2 / 'cert2_scale.json'}")
