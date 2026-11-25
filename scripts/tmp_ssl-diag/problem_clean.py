"""Problem-level cleaning shared by the fate cache and the rollout exclusion list (branch ssl-diag; confounds found on
2026-11-11). near_duplicate_groups: connected components of "one problem holds at least half of the other's rare word
8-grams". keep_competition: which competition-math (DAPO-Math-17k) problems stay, and why the others go:
  language   not in English (CJK characters; 18.5% of the set), while the instruction and the evaluation sets are English
  wording    a multiple-choice list or its own answer-format wording ("Answer:", "boxed")
  keys       its near-duplicate group holds more than one answer key (a wrong key or a variant; 3.0%)
  duplicate  not the first problem (by text) of its near-duplicate group: one problem per group stays
About one answer key in twenty is probably wrong (near-identical pairs disagree in 18 of 189); the rule removes the
visible conflicts, and the rest cannot be told from the text.
Usage: python problem_clean.py OUT_JSON [STAGE_A_DIR ...]   writes the normalized texts to exclude from the DAPO loader:
the problems not kept, the copies of evaluation problems already listed in exclude_dapo17k.json beside OUT_JSON, and
the problems of the given stage-A folders (so a new draw repeats none of them).
"""
import re
from collections import Counter, defaultdict

from shape_rl.data import norm_problem


def near_duplicate_groups(texts):
    """-> group id per text: connected components of "one holds at least half of the other's rare word 8-grams"."""
    grams = [{hash(tuple(w[i: i + 8])) for i in range(max(0, len(w) - 7))} for w in (norm_problem(q).split() for q in texts)]
    df = Counter(x for g in grams for x in g)
    index = defaultdict(list)
    for j, g in enumerate(grams):
        for x in g:
            if 2 <= df[x] < 20:
                index[x].append(j)
    parent = list(range(len(texts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, g in enumerate(grams):
        rare = [x for x in g if df[x] < 20]
        for j, c in Counter(j for x in rare for j in index.get(x, ()) if j != i).items():
            if c / len(rare) >= 0.5:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(texts))]


def keep_competition(qs, golds):
    """-> (reason per problem: "" = kept, else why it goes; near-duplicate group per problem)."""
    group = near_duplicate_groups(qs)
    keys, first = defaultdict(set), {}
    for i, (q, g) in enumerate(zip(qs, group)):
        keys[g].add(str(golds[i]).strip())
        if g not in first or norm_problem(q) < norm_problem(qs[first[g]]):
            first[g] = i
    reason = []
    for i, (q, g) in enumerate(zip(qs, group)):
        reason.append("language" if re.search(r"[一-鿿]", q) else
                      "wording" if re.search(r"\(A\).*\(B\)|Answer\s*:|boxed", q, flags=re.S) else
                      "keys" if len(keys[g]) > 1 else
                      "duplicate" if first[g] != i else "")
    return reason, group


if __name__ == "__main__":
    import glob
    import json
    import sys
    from pathlib import Path

    import pandas as pd

    from shape_rl.data import MATH_PROMPT, dapo17k
    from shape_rl.rollout import prompt_id

    out = Path(sys.argv[1])
    ds = dapo17k()
    qs = [x[0]["content"].rsplit(MATH_PROMPT.format(q=""), 1)[0] for x in ds["prompt"]]
    reason, _ = keep_competition(qs, list(ds["answer"]))
    drop = {norm_problem(q) for q, r in zip(qs, reason) if r} | set(json.loads((out.parent / "exclude_dapo17k.json").read_text()))
    used = set()
    for d in sys.argv[2:]:
        for f in glob.glob(f"{d}/rollout/s*.prompts.parquet"):
            used |= set(pd.read_parquet(f, columns=["prompt_id"]).prompt_id)
    drop |= {norm_problem(q) for q in qs if prompt_id([{"role": "user", "content": MATH_PROMPT.format(q=q)}]) in used}
    out.write_text(json.dumps(sorted(drop)))
    print(f"[clean] {len(qs)} problems; removed: {dict(Counter(r for r in reason if r))}; already sampled {len(used)}; "
          f"excluded in all {len(drop)}; left for a new draw {len(qs) - len(drop)}", flush=True)
