"""Shared pieces of the answer-category forecast (objective 3 of the plan agreed with Kaden on 2026-11-15; branch ssl-diag).

The problem pool: every stored Qwen3.5-4B try (8 per problem, thinking off) of GSM8K train and MATH train (cf-data/full)
and of the cleaned competition set (DAPO-Math-17k, hard16c-dapo), without
  - multiple-choice MATH problems (an option list "(A) ... (B)": the model boxes the letter, the key holds the value),
  - competition problems that problem_clean.keep_competition drops (language, wording, conflicting keys, duplicates),
  - the 272 problems of the value test (cf-data/full/index.parquet) and every problem in the near-duplicate group of a
    test problem (the 272, MATH-500, AIME 2024; AMC, Minerva Math and OlympiadBench are not cached offline and are
    removed before RL).
Near-duplicate groups (problem_clean.near_duplicate_groups) are computed over the union of all these texts, so groups
cross datasets. Split: each group takes the stored split (train / val / test, 70 / 15 / 15 by prompt-id hash) of its
member with the smallest prompt id, so near-duplicates never sit in two splits.

The first-answer rule: a response ends at its first boxed answer with a non-empty argument, and that answer is graded
by the grader's equivalence check (shape_rl.rewards._match, key first); no such box within the 16,384-token cap = no
answer, grade 0. Empty boxes are skipped: the model sometimes quotes the instruction "\\boxed{}".
Answer categories of a problem: the normalized first answers of its 8 tries, merged when the check calls two equal in
either order (union-find); "no answer" is its own category (id -1).
"""
import glob
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from problem_clean import keep_competition, near_duplicate_groups
from shape_rl.data import MATH_PROMPT
from shape_rl.rewards import _boxed_at, _match, last_boxed
from shape_rl.rollout import prompt_id, split_of

OUT_ROOT = "/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs"
CF, DAPO = f"{OUT_ROOT}/cf-data/full", f"{OUT_ROOT}/ssl-diag/hard16c-dapo"
CAP, MODEL, LAYERS = 16384, "Qwen/Qwen3.5-4B", (8, 16, 24, 32)
DESC = "The final answer is \\boxed{{{c}}}"  # the category description the released model reads after the problem
pid_of = lambda q: prompt_id([{"role": "user", "content": MATH_PROMPT.format(q=q)}])


def norm_ans(a: str) -> str:
    return re.sub(r"\s+", "", a).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "").rstrip(".")


def correct(gold, arg) -> bool:
    try:
        return arg is not None and bool(_match(str(gold), arg))
    except Exception:
        return False


def same(a: str, b: str) -> bool:
    try:
        return bool(_match(a, b) or _match(b, a))
    except Exception:
        return False


def first_answer_text(text: str):
    """(end index, argument) of the first \\boxed with a non-empty argument, or None."""
    i = text.find("\\boxed")
    while i >= 0:
        b = _boxed_at(text, i)
        if b and b[1].strip():
            return b
        i = text.find("\\boxed", i + 1)
    return None


def first_answer(tok, ids):
    """ids: response token ids (list of int) -> (T1, E, argument): tokens before the first non-empty box starts, tokens
    through its end, its argument; (len(ids), len(ids), None) when there is none. Token-exact version of
    first_answer_text (after fate_cache.py, with empty boxes skipped)."""
    toks = tok.convert_ids_to_tokens(ids)
    for i in (i for i, w in enumerate(toks) if "boxed" in w):
        s = i  # the box starts at the token that holds its backslash (usually i - 1)
        while s > 0 and i - s < 3 and "\\boxed" not in tok.decode(ids[s: i + 1]):
            s -= 1
        if "\\boxed" not in tok.decode(ids[s: i + 1]):
            continue  # the word "boxed" in plain text (no backslash): not a box (Opus review, 2026-11-15)
        for j in range(i, min(len(ids), i + 256)):
            w = tok.decode(ids[s: j + 1])
            b = _boxed_at(w, w.find("\\boxed")) if "\\boxed" in w else None
            if b is None:
                continue  # the box is not complete yet
            if not b[1].strip():
                break  # an empty box: try the next one
            if j + 1 == len(ids):
                return s, j + 1, b[1]
            w2 = tok.decode(ids[s: j + 2])
            b2 = _boxed_at(w2, w2.find("\\boxed"))
            if b2 is None or b2[1] == b[1]:  # one more token does not change the argument: it is complete
                return s, j + 1, b[1]
    return len(ids), len(ids), None


def categories(answers):
    """answers: raw first answers of a problem's tries (None = no answer) -> (category id per try, -1 = no answer;
    {category id: (representative raw answer = the most frequent one, number of tries)})."""
    keys = sorted({norm_ans(a) for a in answers if a is not None})
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if find(a) != find(b) and same(a, b):
                parent[find(b)] = find(a)
    roots = sorted({find(k) for k in keys})
    cid = [-1 if a is None else roots.index(find(norm_ans(a))) for a in answers]
    rep = {c: (str(pd.Series([a for a, k in zip(answers, cid) if k == c]).value_counts().index[0]), sum(k == c for k in cid))
           for c in sorted(set(cid) - {-1})}
    return cid, rep


def test_texts():
    """Problem texts of the test sets whose near-duplicates leave training: MATH-500 and AIME 2024 (offline cache)."""
    import datasets

    return (list(datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"])
            + list(datasets.load_dataset("Maxwell-Jia/AIME_2024", split="train")["Problem"]))


def pool(log=print) -> pd.DataFrame:
    """All problems of the three sources -> one row each: prompt_id, source, text, answer, level, group, split
    (group-consistent), stored_split, out (why a problem is not in the pool; '' = in the pool)."""
    import datasets
    from shape_rl.data import dapo17k

    rows = []
    m = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    for q, sol, lv in zip(m["problem"], m["solution"], m["level"]):
        rows.append(dict(source="math", text=q, answer=last_boxed(sol), level=lv,
                         out="multiple choice" if re.search(r"\(A\).*\(B\)", q, flags=re.S) else ""))
    g = datasets.load_dataset("openai/gsm8k", "main", split="train")
    for q, a in zip(g["question"], g["answer"]):
        rows.append(dict(source="gsm8k", text=q, answer=a.split("####")[-1].strip(), level="GSM8K", out=""))
    d = dapo17k()
    qs = [x[0]["content"].rsplit(MATH_PROMPT.format(q=""), 1)[0] for x in d["prompt"]]
    reason, _ = keep_competition(qs, list(d["answer"]))
    for q, a, r in zip(qs, d["answer"], reason):
        rows.append(dict(source="dapo", text=q, answer=str(a), level="Competition", out=f"competition {r}" if r else ""))
    P = pd.DataFrame(rows)
    P["prompt_id"] = [pid_of(q) for q in P.text]
    P = P.drop_duplicates("prompt_id").reset_index(drop=True)
    stored = set()
    for f in sorted(glob.glob(f"{CF}/rollout/s*.prompts.parquet")) + sorted(glob.glob(f"{DAPO}/rollout/s*.prompts.parquet")):
        stored |= set(pq.read_table(f, columns=["prompt_id"]).column("prompt_id").to_pylist())
    bench = set(pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id"]).prompt_id)
    T = test_texts()
    grp = near_duplicate_groups(list(P.text) + T)
    P["group"] = grp[: len(P)]
    test_groups = set(grp[len(P):]) | set(P.group[P.prompt_id.isin(bench)])
    P.loc[(P.out == "") & ~P.prompt_id.isin(stored), "out"] = "no stored tries"
    P.loc[P.prompt_id.isin(bench), "out"] = "value-test problem"
    P.loc[(P.out == "") & P.group.isin(test_groups), "out"] = "near-duplicate of a test problem"
    first = P[P.out == ""].sort_values("prompt_id").groupby("group").prompt_id.first()
    P["stored_split"] = [split_of(p, [70, 15, 15]) for p in P.prompt_id]
    P["split"] = [split_of(first.get(gg, p), [70, 15, 15]) for gg, p in zip(P.group, P.prompt_id)]
    log("problem table: " + str(P.groupby(["source", "out"]).size().to_dict()))
    log(f"pool: {int((P.out == '').sum())} problems ({P[P.out == ''].groupby('source').size().to_dict()}); split moved by its "
        f"near-duplicate group: {int(((P.out == '') & (P.split != P.stored_split)).sum())}")
    return P


def load_tries(prompt_ids, sources):
    """-> {prompt_id: (answer, prompt token ids, [8 response token id arrays cut at CAP], [8 full lengths])}."""
    want, out, files = set(prompt_ids), {}, []
    if {"math", "gsm8k"} & set(sources):
        files += sorted(glob.glob(f"{CF}/rollout/s*.prompts.parquet"))
    if "dapo" in sources:
        files += sorted(glob.glob(f"{DAPO}/rollout/s*.prompts.parquet"))
    for f in files:
        t = pq.read_table(f, columns=["prompt_id", "answer", "prompt_ids", "sample_ids"], filters=[("prompt_id", "in", list(want))]).to_pandas()
        for r in t.itertuples():
            if r.prompt_id not in out and len(r.sample_ids) == 8:
                out[r.prompt_id] = (r.answer, np.asarray(r.prompt_ids, np.int32), [np.asarray(s[:CAP], np.int32) for s in r.sample_ids],
                                    [len(s) for s in r.sample_ids])
    return out


def try_meta(tok, P_rows, tries, log=print, check=40):
    """Per try: first answer (token-exact), grade, category. P_rows: pool rows (prompt_id, source, level, split, group).
    -> (meta: one row per try; cats: one row per (problem, category) with its representative answer and try count)."""
    meta, cats, mismatch = [], [], 0
    for r in P_rows.itertuples():
        if r.prompt_id not in tries:
            continue
        gold, pids, resp, full = tries[r.prompt_id]
        fa = [first_answer(tok, x.tolist()) for x in resp]
        for g, (x, (a, b, arg)) in enumerate(zip(resp, fa)):
            text = first_answer_text(tok.decode(x.tolist()))
            mismatch += (text[1] if text else None) != arg
            if len(meta) < check and arg is not None:  # the kept prefix holds no answer; [T1, E) holds exactly it
                assert first_answer_text(tok.decode(x[:a].tolist())) is None, (r.prompt_id, g)
                assert first_answer_text(tok.decode(x[a:b].tolist()))[1] == arg, (r.prompt_id, g)
        cid, rep = categories([f[2] for f in fa])
        y = [correct(gold, f[2]) for f in fa]
        for g, ((a, b, arg), c) in enumerate(zip(fa, cid)):
            meta.append(dict(prompt_id=r.prompt_id, g=g, source=r.source, level=r.level, split=r.split, group=r.group, answer=str(gold),
                             plen=len(pids), n_resp=len(resp[g]), full_len=int(full[g]), T1=int(a), E=int(b), has_box=arg is not None,
                             ans=arg or "", y1=bool(y[g]), cat=int(c)))
        for c, (s, n) in rep.items():
            cats.append(dict(prompt_id=r.prompt_id, cat=int(c), text=s, n=int(n), right=correct(gold, s),
                             right_share=float(np.mean([yy for yy, k in zip(y, cid) if k == c]))))
    log(f"first answers of {len(meta)} tries; token-level and text-level first answers differ on {mismatch}")
    return pd.DataFrame(meta), pd.DataFrame(cats)
