"""Candidate harder training sets for the non-toy setting (branch ssl-diag, exploratory; CPU; no sampling; the adviser's
check before any pilot). Per candidate: rows and distinct problems, columns, whether the reward function can grade the
gold answers (math_verify self-match of a sample of 2,000), and overlap with the evaluation sets (AIME 2024, MATH-500,
GSM8K test): exact matches of normalized problem text, and problems sharing any word 13-gram with an evaluation problem
(the usual contamination test; 8-grams reported as a looser count). The any-13-gram test is too loose for AIME-style
text (stock phrases exceed 13 words), so near duplicates (added 2026-11-11) are the candidates that contain at least
half of an evaluation problem's word 8-grams, after dropping 8-grams found in 20 or more candidate problems; their
indices are written (OUT/near_dup_<candidate>.json), and the normalized texts of every flagged or exact match, over all
evaluation sets, are the exclusion list the train loaders read (OUT/exclude_<candidate>.json; shape_rl.data.norm_problem
is the same normalization).
Usage: python dataset_check.py OUT   (writes OUT/dataset_check.json)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from shape_rl.rewards import _match

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[$\\{}]", " ", s.lower())).strip()
grams = lambda s, n: {tuple(w[i: i + n]) for w in [norm(s).split()] for i in range(max(0, len(w) - n + 1))}
DAPO_HEAD = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
DAPO_TAIL = "\n\nRemember to put your answer on its own line after \"Answer:\"."

local = lambda rid, f: Path(snapshot_download(rid, repo_type="dataset", local_files_only=True)) / f  # files cached beforehand
evals = {"aime24": pd.read_parquet(local("Maxwell-Jia/AIME_2024", "aime_2024_problems.parquet")).Problem.tolist(),
         "math500": pd.read_json(local("HuggingFaceH4/MATH-500", "test.jsonl"), lines=True).problem.tolist(),
         "gsm8k_test": pd.read_parquet(local("openai/gsm8k", "main/test-00000-of-00001.parquet")).question.tolist()}
ev_norm = {k: {norm(x) for x in v} for k, v in evals.items()}
ev_g = {(k, n): set().union(*(grams(x, n) for x in v)) for k, v in evals.items() for n in (8, 13)}
print({k: len(v) for k, v in evals.items()}, flush=True)


def candidates():
    ds = pd.read_json(local("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json"))
    yield "deepscaler", list(ds.columns), list(zip(ds.problem, ds.answer.astype(str)))
    ds = pd.read_parquet(local("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet"))
    rows = [(p[0]["content"].removeprefix(DAPO_HEAD).removesuffix(DAPO_TAIL), str(r["ground_truth"])) for p, r in zip(ds.prompt, ds.reward_model)]
    yield "dapo17k", list(ds.columns), rows


res = {"evals": {k: len(v) for k, v in evals.items()}}
rng = np.random.default_rng(0)
for name, cols, rows in candidates():
    uniq = {}
    for q, a in rows:
        uniq.setdefault(norm(q), (q, a))
    probs = list(uniq.values())
    e = {"columns": cols, "rows": len(rows), "distinct_problems": len(probs), "example": probs[0]}
    for k in evals:
        e[f"exact_{k}"] = int(sum(norm(q) in ev_norm[k] for q, _ in probs))
        for n in (8, 13):
            e[f"gram{n}_{k}"] = int(sum(bool(grams(q, n) & ev_g[(k, n)]) for q, _ in probs))
    sample = [probs[i] for i in rng.choice(len(probs), size=min(2000, len(probs)), replace=False)]
    ok = []
    for _, a in sample:
        try:
            ok.append(bool(_match(a, a)))
        except Exception:
            ok.append(False)
    e["gold_self_match"] = float(np.mean(ok))
    cg = [grams(q, 8) for q, _ in probs]  # near duplicates: containment of an evaluation problem's rare 8-grams
    df_ = {}
    for gs in cg:
        for x in gs:
            df_[x] = df_.get(x, 0) + 1
    index = {}
    for j, gs in enumerate(cg):
        for x in gs:
            if df_[x] < 20:
                index.setdefault(x, []).append(j)
    flagged = {}
    for k, v in evals.items():
        hits = []
        for q in v:
            eg = {x for x in grams(q, 8) if df_.get(x, 0) < 20}
            cnt = {}
            for x in eg:
                for j in index.get(x, []):
                    cnt[j] = cnt.get(j, 0) + 1
            hits.append(sorted(j for j, c in cnt.items() if eg and c / len(eg) >= 0.5))
        flagged[k] = sorted({j for h in hits for j in h} | {j for j, (q, _) in enumerate(probs) if norm(q) in ev_norm[k]})
        e[f"near_dup_eval_problems_{k}"] = int(sum(bool(h) for h in hits))
        e[f"near_dup_candidates_{k}"] = len(flagged[k])
    (OUT / f"near_dup_{name}.json").write_text(json.dumps({"problems": [q for q, _ in probs], "flagged": flagged}))
    (OUT / f"exclude_{name}.json").write_text(json.dumps(sorted({norm(probs[j][0]) for v in flagged.values() for j in v})))
    e["gold_examples"] = [a for _, a in sample[:12]]
    res[name] = e
    print(name, json.dumps({k: v for k, v in e.items() if k not in ("example",)}, default=str)[:1500], flush=True)
    print("  example:", repr(e["example"][0][:300]), "->", repr(e["example"][1]), flush=True)
(OUT / "dataset_check.json").write_text(json.dumps(res, indent=1, default=str))
