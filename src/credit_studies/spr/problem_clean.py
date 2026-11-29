"""Group near-duplicate math problems and write normalized problem texts to exclude from sampling.
OUT_JSON is a sorted list of normalized texts. It combines filtered problems, the exclude_dapo17k.json list
beside OUT_JSON, and problems whose prompt IDs appear in the supplied folders' rollout shards.

Usage: python -m credit_studies.spr.problem_clean OUT_JSON [STAGE_A_DIR ...]
"""
import re
from collections import Counter, defaultdict

from shape_rl.data import norm_problem


def near_duplicate_groups(texts):
    """Return one connected-component ID per text using distinct normalized word 8-grams.
    A gram is rare if it occurs in fewer than 20 input texts. Link a pair if their shared grams cover at least
    half the rare grams of either text. Grams unique to a text still count in its denominator.
    """
    grams = [
        {hash(tuple(w[i: i + 8])) for i in range(max(0, len(w) - 7))}
        for w in (norm_problem(q).split() for q in texts)
    ]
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
    """Return an exclusion reason and group ID per input. Check reasons in order. "language" flags CJK characters.
    "wording" flags a choice list or an embedded answer instruction. "keys" marks groups with conflicting stripped
    answer keys. "duplicate" drops all but the lexicographically first normalized text in each group, with input
    order breaking ties. An empty reason means the problem passes all four checks.
    """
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
    drop = (
        {norm_problem(q) for q, r in zip(qs, reason) if r}
        | set(json.loads((out.parent / "exclude_dapo17k.json").read_text()))
    )
    used = set()
    for d in sys.argv[2:]:
        for f in glob.glob(f"{d}/rollout/s*.prompts.parquet"):
            used |= set(pd.read_parquet(f, columns=["prompt_id"]).prompt_id)
    drop |= {
        norm_problem(q) for q in qs
        if prompt_id([{"role": "user", "content": MATH_PROMPT.format(q=q)}]) in used
    }
    out.write_text(json.dumps(sorted(drop)))
    print(f"[clean] {len(qs)} problems; removed: {dict(Counter(r for r in reason if r))}; already sampled {len(used)}; "
          f"excluded in all {len(drop)}; left for a new draw {len(qs) - len(drop)}", flush=True)
