"""Do intermediate results that a try shares with other tries place credit early? A text-only, optimistic read. (CPU)

Usage: PYTHONPATH=<repo>/src python shared_results_text.py OUT_NPZ OUT_JSON

Why (Codex's third idea, 2026-11-26): far from the answer the cue state does not yet show the final answer, but a
try may already have written a quantity that other tries reach too, or one that no other try reaches. Before any
predictor is trained, this asks whether the OBSERVED intermediate results carry credit at all. No model and no
hidden state is used; grades of the other tries are used at inference only, as in the reader.

A RESULT is a number written right after an equals sign in the response ("= 12", "= \\frac{3}{4}", "= 3.5"),
normalized (no commas, no trailing zeros, fractions as a/b). Numbers that occur in the problem text are left out
(copied quantities). "Final answers out" also leaves out every result equal to the final answer of any try of the
problem, so that what remains is intermediate. For a try i, B is the mean grade of the other answered tries and a
result r that i writes is valued by
    shared  the mean grade of the other tries that write r anywhere before their own first boxed answer, minus B;
    orphan  the grade of an unmatched answer (readout0's unm_grade) minus B, when no other try writes r.
Scores at a point (try i, position t), summed over the results i has finished writing in its first t response tokens
(each distinct result once, at its first occurrence):
    shared results          the shared terms only;
    orphan results          the orphan terms only;
    shared and orphan       both: every written result is valued by the tries that reach it, or as unmatched;
    result count            the number of results (a control: how much is just "more text").
Each score is written with and without the final-answer results ("..., answers in"). OUT_NPZ has the layout of
score_old.values.npz, so yardstick.py and outcome_aware_credit.py rank the score changes over spans beside the
reader's rows, with their exchange control (the same score of another try of the problem with the same answer and
grade at a matched span). OUT_JSON: per distance cell, the share of spans in which the try writes a new result, a
shared one, an orphan one, and a result shared with tries of both grades (only those can order spans by more than
the group mean).
Limits: only numeric right-hand sides (no symbolic results); a token's position is found from per-token decoded
lengths, exact for ASCII text; "optimistic" because the result is read after it is written, not predicted.

Dimensions: N points, S spans.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from credit import evaluate
from credit.data import A_ROOT, load_tries, score_points
from credit.encoder import MODEL

NUMBER = r'-?(?:\\[dt]?frac\{-?\d+\}\{\d+\}|\d[\d,]*(?:\.\d+)?(?:/\d+)?)'
RESULT = re.compile(r'(?:=|\\approx)\s*\$?\s*(' + NUMBER + r')(?![\d.]|[a-zA-Z(^]|\\(?![%,$;! )]|text))')
SCORES = ('shared results', 'orphan results', 'shared and orphan', 'result count')


def normalized(number):
    number = re.sub(r'\\[dt]?frac\{(-?\d+)\}\{(\d+)\}', r'\1/\2', number).replace(',', '')
    return re.sub(r'(\.\d*?)0+$', r'\1', number).rstrip('.') if '.' in number and '/' not in number else number


def written_results(tokenizer, ids):
    """[(tokens read when the result is complete, normalized result)] for each distinct result, first occurrence,
    before the first boxed answer."""
    pieces = [tokenizer.convert_tokens_to_string([token]) for token in tokenizer.convert_ids_to_tokens(ids)]
    ends_T = np.cumsum([len(piece) for piece in pieces])
    text = ''.join(pieces)
    box = text.find('\\boxed')
    seen, out = set(), []
    for match in RESULT.finditer(text if box < 0 else text[:box]):
        result = normalized(match.group(1))
        if result not in seen:
            seen.add(result)
            out.append((int(np.searchsorted(ends_T, match.end(1))) + 1, result))
    return out


def problem_scores(results_of, grades, answered, excluded, unmatched):
    """{try: [(position, {score: term}, grades of the other tries that write the result)]} for one problem;
    results in `excluded` are left out."""
    writers = defaultdict(set)
    for g, results in results_of.items():
        for _, result in results:
            writers[result].add(g)
    out = {}
    for g, results in results_of.items():
        others = [h for h in answered if h != g]
        base = np.mean([grades[h] for h in others]) if others else np.nan
        terms = []
        for position, result in results:
            if result in excluded:
                continue
            peers = writers[result] - {g}
            shared = np.mean([grades[h] for h in peers]) - base if peers else 0.
            orphan = 0. if peers else unmatched - base
            terms.append((position, {'shared results': shared, 'orphan results': orphan,
                                     'shared and orphan': shared + orphan, 'result count': 1.},
                          {grades[h] for h in peers}))
        out[g] = terms
    return out


def coverage(points, terms_of, cells, a_S, b_S):
    """{cell: shares of spans with a new result of each kind} from the terms without the final answers."""
    t_N, keys = points.t.values, list(zip(points.prompt_id.values, points.g.values.astype(int)))
    kinds_S = np.zeros((len(a_S), 4), bool)
    for s, (a, b) in enumerate(zip(a_S, b_S)):
        new = [peer_grades for position, _, peer_grades in terms_of[keys[a]] if t_N[a] < position <= t_N[b]]
        kinds_S[s] = [bool(new), any(new), not all(new) and bool(new), any(len(grades) == 2 for grades in new)]
    names = ('a new result', 'a new shared result', 'a new orphan result', 'a new result shared with both grades')
    return {cell: {'spans': int(mask_S.sum()), **{name: round(float(kinds_S[mask_S, k].mean()), 3)
                                                  for k, name in enumerate(names)}} for cell, mask_S in cells}


def main():
    out_npz, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    points, _ = score_points('old')
    meta = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet', columns=['prompt_id', 'g', 'ans', 'y1', 'cat'])
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    unmatched = float(torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)['unm_grade'])
    tries = load_tries(sorted(set(meta.prompt_id)), {'math', 'gsm8k'})
    terms = {'answers out': {}, 'answers in': {}}
    for problem, of_problem in meta.groupby('prompt_id'):
        _, prompt_ids, responses, _ = tries[problem]
        in_prompt = {normalized(n) for n in re.findall(NUMBER, tokenizer.decode(prompt_ids))}
        results_of = {g: written_results(tokenizer, responses[g]) for g in range(len(responses))}
        grades = dict(zip(of_problem.g.astype(int), of_problem.y1.astype(float)))
        answered = list(of_problem.g[of_problem.cat >= 0].astype(int))
        answers = {normalized(str(a)) for a in of_problem.ans.dropna()}
        for variant, excluded in (('answers out', in_prompt | answers), ('answers in', in_prompt)):
            scores = problem_scores(results_of, grades, answered, excluded, unmatched)
            terms[variant].update({(problem, g): rows for g, rows in scores.items()})

    t_N, keys = points.t.values, list(zip(points.prompt_id.values, points.g.values.astype(int)))
    values = {}
    for variant, terms_of in terms.items():
        for score in SCORES:
            name = score.replace(' ', '_') + ('' if variant == 'answers out' else '_answers_in')
            values[name] = np.array([sum(term[score] for position, term, _ in terms_of[key] if position <= t)
                                     for key, t in zip(keys, t_N)], float)
    np.savez(out_npz, keys=np.asarray(points.trace_id.values, dtype=object), t=t_N.astype(int), **values)

    _, _, a_S, b_S, bins = next(evaluate._span_groups(points, np.ones(len(points), bool), 'old'))
    report = {'results per try before the first boxed answer (answers out)': round(float(np.mean(
        [len(rows) for rows in terms['answers out'].values()])), 2),
        'spans': coverage(points, terms['answers out'], bins, a_S, b_S)}
    out_json.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
