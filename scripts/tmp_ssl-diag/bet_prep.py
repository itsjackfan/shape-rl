"""Data of the last test of the bet (branch ssl-diag, 2026-11-12; CPU). See bet_common.py for the test.
Reads the per-try tables of the two fate caches (MATH train, competition math) and the rollout tokens, keeps the
problems whose tries end differently, and writes OUT/tries.parquet (one row per try) and OUT/problems.parquet.
  ans      the normalized first boxed answer ("<none>" without a box): MATH decoded from the tokens between T1 and E,
           competition math from the cache's own column. The bet arm's only label; no reward, no answer key.
  differ   mixed first answers, or none correct with at least two different endings.
  pid      "<set>:<prompt id>": 64 problem texts are in both sets, each with its own 8 tries
  comp     near-duplicate component: the cache's own group within each set, joined across the two sets by the same
           test on the decoded prompts (one problem holds at least half of the other's rare word 8-grams).
  fold     0 or 1 by component, alternating inside each (set, level) after a seeded shuffle. A model trained on one
           fold is read on the other.
  role     per problem, inside its own fold: "val" (32 MATH + 32 competition: checkpoint selection by the arm's own
           loss), else "train"; insample (75 + 75 mixed training problems: the fit diagnostic); smoke (15 MATH Level 5
           + 15 competition mixed training problems of fold 0: the overfit check before any full run).
Tokens kept per try: the prompt and the first min(T1, CAPT) response tokens.
Usage: python bet_prep.py OUT   (O = the output root in the environment, as py.sbatch exports it)
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from bet_common import CAPT, SETS, norm_answer
from problem_clean import near_duplicate_groups
from shape_rl.rewards import first_boxed

OUT, R = Path(sys.argv[1]), Path(os.environ["O"])
OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: print("[prep]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
rng = np.random.default_rng(0)

parts = []
for name, (cache, rolls) in SETS.items():
    m = pd.concat([pd.read_parquet(f).assign(shard=int(Path(f).stem.split("_")[1])) for f in sorted(glob.glob(f"{R / cache}/meta_*.parquet"))], ignore_index=True)
    m["try"] = m.groupby("shard").cumcount()  # the row of the try in its shard's table: the key of the cache's index
    k1 = m.groupby("prompt_id").y1.transform("sum")
    need = m[k1 < 8].copy()  # all 8 correct: one ending, not needed
    ids = {}
    for d in rolls:
        for f in sorted(glob.glob(f"{R / d}/rollout/s*.prompts.parquet")):
            t = pq.read_table(f, columns=["prompt_id", "prompt_ids", "sample_ids"], filters=[("prompt_id", "in", list(need.prompt_id.unique()))]).to_pandas()
            for r in t.itertuples():
                ids.setdefault(r.prompt_id, (np.asarray(r.prompt_ids, dtype=np.int32), r.sample_ids))
    assert set(need.prompt_id) <= set(ids), (name, len(set(need.prompt_id) - set(ids)))
    if "ans1" not in need:  # MATH: decode the first box
        need["ans1"] = [(first_boxed(tok.decode(list(ids[r.prompt_id][1][r.g][r.T1: r.E]))) or (0, ""))[1] if r.has_box else "" for r in need.itertuples()]
    need["ans"] = [norm_answer(a) if h else "<none>" for a, h in zip(need.ans1, need.has_box)]
    g = need.groupby("prompt_id")
    k, nd = g.y1.sum(), g.ans.nunique()
    differ = (k > 0) | (nd >= 2)
    need = need[need.prompt_id.isin(differ[differ].index)].copy()
    need["prompt_ids"] = [ids[p][0] for p in need.prompt_id]
    need["resp_ids"] = [np.asarray(ids[r.prompt_id][1][r.g][: min(r.T1, CAPT)], dtype=np.int32) for r in need.itertuples()]
    assert (need.plen.values == need.prompt_ids.map(len).values).all()
    need["set"] = name
    parts.append(need)
    log(f"{name}: {m.prompt_id.nunique()} problems in the cache; tries end differently in {need.prompt_id.nunique()} "
        f"(mixed {int((k[differ] > 0).sum())}); tries {len(need)}")
tr = pd.concat(parts, ignore_index=True)

# ---- near-duplicate components across both sets, folds, roles
tr["pid"] = tr.set + ":" + tr.prompt_id  # 64 problems are in both sets with the same text: a problem is keyed by its set too
pr = tr.groupby("pid", sort=False).agg(set=("set", "first"), level=("level", "first"), group=("group", "first"), k1=("y1", "sum"),
                                       n_ans=("ans", "nunique"), prompt_ids=("prompt_ids", "first")).reset_index()
cross = near_duplicate_groups([tok.decode(list(x), skip_special_tokens=True) for x in pr.prompt_ids])
parent = list(range(len(pr)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


first = {}
for i, key in enumerate(list(zip(pr.set, pr.group)) + [("cross", c) for c in cross]):
    j = i % len(pr)
    if key in first:
        parent[find(j)] = find(first[key])
    else:
        first[key] = j
pr["comp"] = [find(i) for i in range(len(pr))]
log(f"{len(pr)} problems, {pr.comp.nunique()} near-duplicate components; components that join the two sets: "
    f"{int((pr.groupby('comp').set.nunique() > 1).sum())}; problem texts in both sets: {int(tr.groupby('prompt_id').set.nunique().gt(1).sum())}")
pr["fold"] = -1
head = pr.drop_duplicates("comp")
for _, d in head.groupby(["set", "level"]):
    for n, c in enumerate(rng.permutation(d.comp.values)):
        pr.loc[pr.comp == c, "fold"] = n % 2
pr["mixed"] = (pr.k1 > 0) & (pr.k1 < 8)
pr["role"], pr["insample"], pr["smoke"] = "train", False, False
for f in (0, 1):
    for s in ("math", "dapo"):
        pool = pr.index[(pr.fold == f) & (pr.set == s) & pr.mixed].values
        pick = rng.permutation(pool)
        pr.loc[pick[:32], "role"] = "val"
        pr.loc[pick[32: 107], "insample"] = True
    if f == 0:
        for s, lv in (("math", "Level 5"), ("dapo", "Competition")):
            pool = pr.index[(pr.fold == 0) & (pr.set == s) & (pr.level == lv) & pr.mixed & (pr.role == "train")].values
            pr.loc[rng.permutation(pool)[:15], "smoke"] = True
tr = tr.merge(pr[["pid", "comp", "fold", "role", "insample", "smoke"]], on="pid")
keep = ["set", "shard", "try", "pid", "prompt_id", "g", "comp", "fold", "role", "insample", "smoke", "level", "type", "T1", "E", "has_box", "y1", "plen", "answer", "ans",
        "prompt_ids", "resp_ids"]
tr[keep].to_parquet(OUT / "tries.parquet")
pr.drop(columns=["prompt_ids"]).to_parquet(OUT / "problems.parquet")
for f in (0, 1):
    d = pr[pr.fold == f]
    t = tr[tr.fold == f]
    log(f"fold {f}: {len(d)} problems (MATH {int((d.set == 'math').sum())}, of them Level 5 {int((d.level == 'Level 5').sum())}; competition "
        f"{int((d.set == 'dapo').sum())}); mixed {int(d.mixed.sum())}; train {int((d.role == 'train').sum())}, val {int((d.role == 'val').sum())}, "
        f"insample {int(d.insample.sum())}, smoke {int(d.smoke.sum())}; tokens per pass over its training problems "
        f"{(t[t.role == 'train'].plen + t[t.role == 'train'].resp_ids.map(len)).sum() / 1e6:.1f}M")
log(f"wrote {OUT / 'tries.parquet'} ({len(tr)} tries)")
