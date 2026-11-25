"""Confound audit of the harder setting (branch ssl-diag, exploratory; CPU, text level; the user's request before the
fate-visibility chart). Which factors could make same-problem tries look separable for a trivial reason, or need
normalizing first? Stage-A tries of shape_rl.rollout (8 per problem), graded at CAP: solved = graded correct within CAP
tokens; cut off = truncated or longer than CAP; finished wrong = the rest.
Sections:
  1 length      within-problem AUROC of "shorter = solved" from the final length alone (all failures; finished-wrong
                only); by absolute position t: share of tries still running, their solve rate, and the same AUROC among
                same-problem tries still running at t (an oracle forecast of the remaining length)
  2 answer      where the boxed answer sits (tokens before the end), early boxes, and by position t the share of
                still-running tries whose prefix already holds a box
  3 grader      finished-wrong tries whose boxed answer equals the gold as a number (suspect false negatives); problems
                where no try is graded correct although 5 or more tries agree on one answer (suspect gold)
  4 instruction the prompt's instruction (identical for every problem?) and answer-format phrases left in the problem texts
  5 type        coarse question types by keyword: problems, solve rate, mixed share, mean length (constant within a
                problem, so no bias for same-problem comparisons; reported as heterogeneity)
  6 duplicates  near-duplicate problems in the whole set (one holds at least half of the other's rare word 8-grams)
Usage: python confound_audit.py CAP NEAR_DUP_JSON OUT_JSON A_DIR [A_DIR ...]
"""
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from shape_rl.data import MATH_PROMPT, norm_problem
from shape_rl.rewards import last_boxed

CAP, NEAR, OUT, DIRS = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df = pd.concat([pd.read_parquet(f) for d in DIRS for f in sorted(glob.glob(f"{d}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id").reset_index(drop=True)
Lf = np.stack(df.sample_ids.map(lambda s: np.array([len(x) for x in s])))
R = np.stack(df.sample_rewards.map(np.asarray))
L = np.minimum(Lf, CAP)
y = (R == 1) & (Lf <= CAP)
cut = (R == -1) | (Lf > CAP)
fw = ~y & ~cut
k = y.sum(1)
mixed = (k > 0) & (k < 8)
res = {"cap": CAP, "problems": int(len(df)), "mixed_problems": int(mixed.sum()), "solve_rate": float(y.mean()),
       "cut_off_share": float(cut.mean())}
print(f"[audit] {len(df)} problems, {mixed.sum()} mixed; solve rate {y.mean():.2f}; cut off {cut.mean():.1%}; finished wrong {fw.mean():.1%}", flush=True)
rng = np.random.default_rng(0)


def auroc(score, pos, neg, boot=500):
    """Within-problem AUROC of score, pos tries above neg tries; pairs pooled over problems; problem bootstrap."""
    c = np.zeros((len(score), 2))
    for p in range(len(score)):
        a, b = score[p][pos[p]], score[p][neg[p]]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            c[p] = ((d > 0).sum() + 0.5 * (d == 0).sum(), d.size)
    if c[:, 1].sum() == 0:
        return float("nan"), [float("nan")] * 2, 0
    w = rng.multinomial(len(c), np.ones(len(c)) / len(c), size=boot)
    with np.errstate(invalid="ignore"):
        b = (w @ c[:, 0]) / (w @ c[:, 1])
    return float(c[:, 0].sum() / c[:, 1].sum()), [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))], int((c[:, 1] > 0).sum())


# ---- 1 length
s = -L.astype(float)
res["length"] = {"final_all": auroc(s, y, ~y), "final_finished_wrong": auroc(s, y, fw), "by_position": {}}
print(f"[audit] 1 length: 'shorter = solved' within problem: against all failures {res['length']['final_all'][0]:.3f} "
      f"{np.round(res['length']['final_all'][1], 3).tolist()}; against finished-wrong only {res['length']['final_finished_wrong'][0]:.3f} "
      f"{np.round(res['length']['final_finished_wrong'][1], 3).tolist()} ({res['length']['final_finished_wrong'][2]} problems)", flush=True)
for t in (256, 1024, 2048, 4096, 8192, 12288):
    run = L > t
    a_all, a_fw = auroc(s, y & run, ~y & run), auroc(s, y & run, fw & run)
    e = {"running_share": float(run.mean()), "solve_rate_running": float(y[run].mean()), "oracle_length_all": a_all, "oracle_length_finished_wrong": a_fw}
    res["length"]["by_position"][t] = e
    print(f"[audit]   t {t:>5}: still running {run.mean():.0%}, their solve rate {y[run].mean():.2f}; oracle remaining length: "
          f"all failures {a_all[0]:.3f} ({a_all[2]} problems), finished-wrong {a_fw[0]:.3f} ({a_fw[2]} problems)", flush=True)

# ---- 2 answer position
first, last, nbox = np.full(L.shape, -1), np.full(L.shape, -1), np.zeros(L.shape, int)
for p in range(len(df)):
    for g in range(8):
        toks = tok.convert_ids_to_tokens([int(x) for x in df.sample_ids.iloc[p][g][:CAP]])
        ix = [i for i, w in enumerate(toks) if "boxed" in w]
        if ix:
            first[p, g], last[p, g], nbox[p, g] = ix[0], ix[-1], len(ix)
fin = ~cut
gap = (L - last)[fin & (last >= 0)]
res["answer"] = {"finished_with_box": float((last >= 0)[fin].mean()), "tokens_from_last_box_to_end": {q: float(np.percentile(gap, q)) for q in (50, 90, 99)},
                 "finished_with_a_box_64_tokens_before_the_end": float(((first >= 0) & (first < L - 64))[fin].mean()),
                 "cut_off_with_a_box": float((first >= 0)[cut].mean()) if cut.any() else float("nan"), "by_position": {}}
print(f"[audit] 2 answer: finished tries with a box {res['answer']['finished_with_box']:.1%}; the last box sits a median of "
      f"{res['answer']['tokens_from_last_box_to_end'][50]:.0f} tokens before the end (90%: {res['answer']['tokens_from_last_box_to_end'][90]:.0f}); "
      f"finished tries with a box more than 64 tokens before the end {res['answer']['finished_with_a_box_64_tokens_before_the_end']:.1%}; "
      f"cut-off tries with a box {res['answer']['cut_off_with_a_box']:.1%}", flush=True)
for t in (1024, 2048, 4096, 8192):
    run = L > t
    sh = float(((first >= 0) & (first < t))[run].mean())
    res["answer"]["by_position"][t] = sh
    print(f"[audit]   t {t:>5}: still-running tries whose prefix already holds a box {sh:.1%}", flush=True)

# ---- 3 grader
num = lambda a: re.sub(r"[^0-9.\-]", "", str(a)).rstrip(".")
sus = tot = 0
agree_fail = 0
for p in range(len(df)):
    ans = [last_boxed(tok.decode(df.sample_ids.iloc[p][g][:CAP], skip_special_tokens=True)) if not cut[p, g] else None for g in range(8)]
    gold = num(df.answer.iloc[p])
    for g in range(8):
        if fw[p, g] and ans[g] is not None:
            tot += 1
            try:
                sus += bool(gold) and bool(num(ans[g])) and float(num(ans[g])) == float(gold)
            except ValueError:
                pass
    top = Counter(norm_problem(a) for a in ans if a is not None).most_common(1)
    agree_fail += bool(k[p] == 0 and top and top[0][1] >= 5)
res["grader"] = {"finished_wrong_with_box": tot, "boxed_number_equals_gold": int(sus), "all_failed_problems": int((k == 0).sum()),
                 "all_failed_with_5_agreeing": int(agree_fail)}
print(f"[audit] 3 grader: finished-wrong tries with a box {tot}; boxed number equal to the gold {sus} ({sus / max(tot, 1):.1%}); "
      f"problems with no try graded correct {(k == 0).sum()}, of which 5 or more tries agree on one answer: {agree_fail}", flush=True)

# ---- 4 instruction
texts = [tok.decode(x, skip_special_tokens=False) for x in df.prompt_ids]
suffix = MATH_PROMPT.format(q="")
tails = Counter(t[t.rfind(suffix.strip()[:20]):] if suffix.strip()[:20] in t else "<missing>" for t in texts)
allp = json.load(open(NEAR))["problems"]
pats = {"Answer:": r"Answer\s*:", "without quotes": r"without quotes", "boxed": r"boxed", "step by step": r"step by step",
        "Express/Enter/Give your answer": r"(Express|Enter|Give|Write|Provide) (your|the) (final )?answer", "multiple choice (A)...(B)": r"\(A\).*\(B\)",
        "find m+n style": r"(find|compute|what is) \$?[a-z]\s*\+\s*[a-z]\$?"}
res["instruction"] = {"distinct_prompt_endings": len(tails), "problems_scanned": len(allp),
                      "phrase_counts": {n: int(sum(bool(re.search(r, q, flags=re.I | re.S)) for q in allp)) for n, r in pats.items()}}
print(f"[audit] 4 instruction: distinct prompt endings {len(tails)} (1 = the same instruction and template for every problem); "
      f"phrases in the {len(allp)} problem texts: {res['instruction']['phrase_counts']}", flush=True)

# ---- 5 question type (coarse keywords; first match in this order)
TYPES = [("geometry", r"triangle|circle|angle|polygon|square|rectangle|perimeter|radius|chord|tangent|quadrilateral|sphere|cube"),
         ("counting and probability", r"how many ways|number of ways|arrangement|permutation|probability|expected|committee|choose|subsets"),
         ("number theory", r"prime|divis|remainder|\\pmod|modulo|gcd|lcm|digit|multiple of|integers? (solutions|n\b)"),
         ("algebra and other", r".")]
q_of = [t.split("<|im_start|>user\n")[-1] for t in texts]
typ = np.array([next(n for n, r in TYPES if re.search(r, q, flags=re.I)) for q in q_of])
res["type"] = {}
for n, _ in TYPES:
    m = typ == n
    if m.any():
        e = {"problems": int(m.sum()), "solve_rate": float(y[m].mean()), "mixed_share": float(mixed[m].mean()), "mean_length": float(L[m].mean()),
             "cut_off": float(cut[m].mean())}
        res["type"][n] = e
        print(f"[audit] 5 type {n:>24}: {e['problems']:>4} problems, solve rate {e['solve_rate']:.2f}, mixed {e['mixed_share']:.0%}, "
              f"mean length {e['mean_length']:.0f}, cut off {e['cut_off']:.1%}", flush=True)

# ---- 6 near duplicates in the whole set
grams = [{hash(tuple(w[i: i + 8])) for i in range(max(0, len(w) - 7))} for w in (norm_problem(q).split() for q in allp)]
dfc = Counter(x for g in grams for x in g)
index = defaultdict(list)
for j, g in enumerate(grams):
    for x in g:
        if 2 <= dfc[x] < 20:
            index[x].append(j)
pairs = set()
for i, g in enumerate(grams):
    rare = [x for x in g if dfc[x] < 20]
    cnt = Counter(j for x in rare for j in index.get(x, ()) if j != i)
    pairs |= {(min(i, j), max(i, j)) for j, c in cnt.items() if rare and c / len(rare) >= 0.5}
involved = {i for pr in pairs for i in pr}
res["duplicates"] = {"problems": len(allp), "near_duplicate_pairs": len(pairs), "problems_in_a_pair": len(involved)}
print(f"[audit] 6 duplicates: {len(pairs)} near-duplicate pairs among {len(allp)} problems; {len(involved)} problems "
      f"({len(involved) / len(allp):.1%}) have a near duplicate", flush=True)
ex = sorted(pairs)[:2]
for i, j in ex:
    print(f"[audit]   example: {allp[i][:110]!r} | {allp[j][:110]!r}", flush=True)
(OUT.parent / "near_dup_within.json").write_text(json.dumps(sorted(pairs)))
OUT.write_text(json.dumps(res, indent=1, default=str))
