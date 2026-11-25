"""Upper-bound check of the 'future intermediate results' target (approved by Kaden 2026-11-20: "Take a try's true future
numbers, leave the answer itself out, and match them to the other tries' numbers. Does that predict which answer the try
ends on, far from the answer?"). CPU, text only, nothing fitted. Not a method: an oracle of the target's content.

Pool: the anscat cue cache's tries (8 per problem, first-answer rule), validation split only, kept tries (category >= 0).
Anchor (i, t): t = 256, 512, ... before try i's first appearance of its answer (readout/written.parquet; else T1), in bins by
tokens to that appearance (<= 256, 257-1,024, > 1,024 = far). Numbers: regex \\d+(?:\\.\\d+)? on decoded text, minus the prompt's.
  future   F_i(t) = numbers in response[t : T1] minus numbers already in response[:t] minus every number in try i's own
           answer string ('ans') -- the answer itself and its parts are left out;
  past     P_i(t) = numbers in response[:t] (the 11 Nov content-matching quantity), same exclusions of prompt numbers;
  future+answer   F_i(t) with the answer's numbers kept (sanity row: should be high).
Peer j != i (kept tries of the same problem): N_j = numbers in j's response up to its T1 plus its own answer string, minus
the prompt's. Score a_ij = sum_{n in S} w_n [n in N_j] / sum_{n in S} w_n with w_n = log(8 / (1 + #peers whose N contains n))
(11 Nov rarity weights over the 7 peers). Label: same answer category (cat_i == cat_j).
Reported per bin and set: within-anchor AUROC of same-answer peers over different-answer peers (anchors with both kinds and a
non-empty, non-zero-weight set), mean over anchors with 95% problem-bootstrap intervals; coverage = share of anchors scored.
Usage: python cat_future_numbers.py CACHE WRITTEN_PARQUET OUT_JSON [--split val]"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from anscat_common import load_tries

ap = argparse.ArgumentParser()
ap.add_argument("cache"), ap.add_argument("written"), ap.add_argument("out")
ap.add_argument("--split", default="val")
a = ap.parse_args()
NUM = re.compile(r"\d+(?:\.\d+)?")
meta = pd.concat([pd.read_parquet(f, columns=["prompt_id", "g", "source", "split", "T1", "ans", "cat"])
                  for f in sorted(glob.glob(f"{a.cache}/meta_*.parquet"))], ignore_index=True)
meta = meta[(meta.split == a.split)].reset_index(drop=True)
w = pd.read_parquet(a.written).set_index(["prompt_id", "g"]).t_written
tw = w.reindex(pd.MultiIndex.from_arrays([meta.prompt_id.values, meta.g.values])).values
meta["first"] = np.where(np.nan_to_num(tw, nan=-1) >= 0, tw, meta.T1.values).astype(int)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
tries = load_tries(sorted(set(meta.prompt_id)), set(meta.source))
nums = lambda ids: set(NUM.findall(tok.decode(ids))) if len(ids) else set()


def auroc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


rows = []  # (problem, source, bin, set, auroc)
STEP = 256
for p, grp in meta.groupby("prompt_id"):
    grp = grp[grp.cat >= 0]
    if len(grp) < 3 or grp.cat.nunique() < 2 or p not in tries:
        continue
    _, pids, resp, _ = tries[p]
    pn = nums(pids)
    occ = {}  # per try: (number, start char, end char) over its response up to T1, decoded once in 256-token chunks
    for r in grp.itertuples():
        x, T1 = resp[int(r.g)], int(r.T1)
        chunks = [tok.decode(x[k:min(k + STEP, T1)]) for k in range(0, T1, STEP)]
        bnd = np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
        occ[int(r.g)] = ([(m.group(), m.start(), m.end()) for m in NUM.finditer("".join(chunks))], bnd)
    full = {int(r.g): ({n for n, _, _ in occ[int(r.g)][0]} | set(NUM.findall(str(r.ans)))) - pn for r in grp.itertuples()}
    for r in grp.itertuples():
        i = int(r.g)
        peers = [int(x) for x in grp.g if int(x) != i]
        y = np.array([int(grp.cat.values[list(grp.g).index(j)] == r.cat) for j in peers])
        if y.min() == y.max():
            continue
        cnt = {}
        for j in peers:
            for n in full[j]:
                cnt[n] = cnt.get(n, 0) + 1
        wt = lambda n: math.log(8 / (1 + cnt.get(n, 0)))
        own_ans = set(NUM.findall(str(r.ans)))
        mo, bnd = occ[i]
        for t in range(STEP, min(int(r.first), int(r.T1)), STEP):
            gap = int(r.first) - t
            b = "<=256" if gap <= 256 else ("257-1,024" if gap <= 1024 else ">1,024")
            c_t = bnd[t // STEP]
            past = {n for n, _, e in mo if e <= c_t} - pn
            fut_all = {n for n, st, _ in mo if st >= c_t} - pn - past
            ci = lambda tok_pos: bnd[min(tok_pos // STEP, len(bnd) - 1)]  # char offset of a 256-aligned token position
            win = lambda c0, c1: {n for n, st, _ in mo if c0 <= st < c1} - pn - past - own_ans
            sets = {"future (answer left out)": fut_all - own_ans, "past (written so far)": past, "future + answer": fut_all | (own_ans - pn),
                    # windowed variants (2026-11-20, approved after a side agent's note): is the far signal carried by numbers
                    # written just before the answer (its building blocks), or is it there in the near future?
                    "next 1,024 tokens (answer left out)": win(c_t, ci(t + 1024)),
                    "next 256 tokens (answer left out)": win(c_t, ci(t + 256)),
                    "future except the last 1,024 tokens before the answer (answer left out)": win(c_t, ci(max(int(r.first) - 1024, t)))}
            for nm, S in sets.items():
                tot = sum(wt(n) for n in S)
                if tot <= 0:
                    rows.append((p, r.source, b, nm, np.nan))
                    continue
                sc = np.array([sum(wt(n) for n in S if n in full[j]) / tot for j in peers])
                rows.append((p, r.source, b, nm, auroc(sc, y)))
df = pd.DataFrame(rows, columns=["prob", "source", "bin", "set", "auroc"])
out = {"split": a.split, "anchors": int(len(df) // df.set.nunique()), "problems": int(df.prob.nunique())}
rng = np.random.default_rng(0)
for b in ["<=256", "257-1,024", ">1,024"]:
    for nm in df.set.unique():
        m = (df.bin == b) & (df.set == nm)
        sub = df[m]
        ok = sub.dropna()
        probs = ok.prob.unique()
        per = ok.groupby("prob").auroc.agg(["sum", "count"])
        bs = []
        for _ in range(1000):
            pk = rng.choice(probs, len(probs))
            s_, c_ = per.loc[pk, "sum"].sum(), per.loc[pk, "count"].sum()
            bs.append(s_ / c_)
        out[f"{b} | {nm}"] = {"mean within-anchor AUROC": round(float(ok.auroc.mean()), 4) if len(ok) else None,
                              "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)] if len(ok) else None,
                              "anchors scored": int(len(ok)), "coverage": round(float(len(ok) / max(len(sub), 1)), 4),
                              "by source": {s: round(float(v), 4) for s, v in ok.groupby("source").auroc.mean().items()}}
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
