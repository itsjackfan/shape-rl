"""Two prefixes, one fixed bank: can the cue-state geometry tell which try heads to which answer, and which try heads
to an answer that none of the bank's tries reach? (CPU; no fitting)

Usage: PYTHONPATH=<repo>/src python fixed_bank_test.py OUT_JSON NAME=STATES_FOLDER,CHECKPOINT_PT [NAME=STATES_FOLDER,off] ...

Why (Codex's review, 2026-11-26): when one try is compared with "the other tries", leaving it out changes the bank
itself (a try with a unique answer sees one answer fewer), so counts and best-match numbers leak the try's kind. Here
two tries i, j of one problem with DIFFERENT final answers are both left out of the answer references (the bank) and
of the centring, and both are read at the same position (within 128 tokens) against the same bank, the same counts
and the same centre. Old set, points before each try's first answer, both points in the same distance bin
(<= 256, 257-1,024, > 1,024 tokens before its own first answer). s_x(c) is the mean cosine of x's centred state with
the bank's centred references of answer c.
  IDENTITY (both answers A, B are in the bank): right when s_i(A) - s_i(B) + s_j(B) - s_j(A) > 0 (the pair arm's
            margin, credit.estimator.pair_margins). "Identity, one answer": right when s_i(A) > s_j(A), and
            likewise for B (each pair counts twice): the same question without the second difference.
  COVERAGE (one answer, A, is in the bank, the other is not): "the known answer": right when the try that ends on A
            has the higher s(A) (does the try with the missing answer look less like A?); "best match": right when
            the try whose answer is in the bank has the higher max_c s(c); "unseen probability": right when, with the
            read's own readout, the try whose answer is missing gets the higher unseen probability (counts are equal
            for both, so only the cosines can separate them; a read trained with the match handle also uses its
            mismatch term here, each query against this bank).
Chance is 0.5 for all five; a tie counts one half. The unseen probabilities of both tries use the first try's position,
so that only the cosines can differ (Codex's review, 2026-11-26). Per test and bin: the mean over problems of each problem's share of right pairs, an
interval from resampling problems, and the numbers of problems and pairs. Exchanging the two states turns every share
s into 1 - s by construction, so no exchange control is printed.

Dimensions: N points, A bank references, C answers, D features.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_credit import open_read
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit.estimator import Readout

BINS = ('<=256', '257-1,024', '>1,024')
TESTS = ('identity', 'identity, one answer', 'coverage, the known answer', 'coverage, best match',
         'coverage, unseen probability')


def scores(x_D, centred_AD, categories_A):
    """(mean cosine per answer, the answers in that order) of one centred state against the bank."""
    cosine_A = (centred_AD @ x_D) / (np.linalg.norm(centred_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
    answers = sorted(set(categories_A))
    return np.array([cosine_A[categories_A == c].mean() for c in answers]), answers


def unseen(score_C, count_C, t, q_Q, term=None):
    """term: ((a, b), the mismatch of the query with the bank) for a read with the match handle, else None."""
    logits_C = Readout.numpy_logits(q_Q, score_C, count_C, np.log1p(t / 256), term)
    return 1 / np.exp(logits_C - logits_C[-1]).sum()


def won(margin):
    """1 for a positive margin, one half for a tie, 0 otherwise."""
    return 0.5 * (np.sign(margin) + 1)


def pair_outcomes(pair, bank, context):
    """[(test, bin, right)] for the matched points of two left-out tries i, j against one bank."""
    (i, j), (points_ND, anchors_AD, rows_of, t_N, gap_N, category_of, anchor_of, tries_N, q_Q, handle) = pair, context
    references_AD = anchors_AD[[anchor_of[g] for g in bank]]
    centred_AD, categories_A = references_AD - references_AD.mean(0), np.array([category_of[g] for g in bank])
    counts = np.array([(categories_A == c).sum() for c in sorted(set(categories_A))], float)
    inside = {g: category_of[g] in set(categories_A) for g in (i, j)}
    others = [p for g in bank for p in rows_of[g]]
    out = []
    for p in rows_of[i]:
        if not gap_N[p] > 0:
            continue
        cell = int(np.searchsorted([256, 1024], gap_N[p]))
        partners = [q for q in rows_of[j] if abs(t_N[q] - t_N[p]) <= 128 and gap_N[q] > 0
                    and int(np.searchsorted([256, 1024], gap_N[q])) == cell]
        peers = evaluate._nearest([o for o in others if abs(t_N[o] - t_N[p]) <= 128], tries_N, t_N, p)
        if not partners or not peers:
            continue
        q, bins = min(partners, key=lambda r: abs(t_N[r] - t_N[p])), [cell, cell]
        centre_D = points_ND[peers].mean(0)
        (s_i, answers), (s_j, _) = (scores(points_ND[r] - centre_D, centred_AD, categories_A) for r in (p, q))
        if inside[i] and inside[j]:
            a, b = answers.index(category_of[i]), answers.index(category_of[j])
            out.append(('identity', BINS[bins[0]], won(s_i[a] - s_i[b] + s_j[b] - s_j[a])))
            out += [('identity, one answer', BINS[bins[0]], won(d)) for d in (s_i[a] - s_j[a], s_j[b] - s_i[b])]
        else:
            best_in, best_out = (s_i.max(), s_j.max()) if inside[i] else (s_j.max(), s_i.max())
            known = answers.index(category_of[i] if inside[i] else category_of[j])
            sign = 1 if inside[i] else -1
            out.append(('coverage, the known answer', BINS[bins[0]], won(sign * (s_i[known] - s_j[known]))))
            terms = [None, None]
            if handle is not None:  # the match handle: each query's own mismatch with this bank
                terms = [(np.asarray(handle['unseen']), evaluate._mismatch(
                    points_ND[r], references_AD, categories_A, answers, handle)) for r in (p, q)]
            u_i, u_j = (unseen(s, counts, t_N[p], q_Q, term) for s, term in zip((s_i, s_j), terms))
            out.append(('coverage, best match', BINS[bins[0]], won(best_in - best_out)))
            out.append(('coverage, unseen probability', BINS[bins[0]], won(sign * (u_j - u_i))))
    return out


def read_outcomes(points, meta, states, mode, q_Q, readout0, handle=None):
    """{(test, bin): {problem: [right, ...]}} of one read."""
    point_key, anchor_key = ('on', 'aon') if mode == 'on' else ('off', 'aoff')
    standard_ND = (states[point_key].astype(np.float32) - np.asarray(readout0['xmu'], np.float32)) / np.asarray(readout0['xsd'], np.float32)
    anchors_AD = (states[anchor_key].astype(np.float32) - np.asarray(readout0['amu'], np.float32)) / np.asarray(readout0['asd'], np.float32)
    where = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states['keys'], states['ts']))}
    t_N, tries_N = points.t.values.astype(int), points.g.values.astype(int)
    state_N = np.array([where.get((str(k), int(t)), -1) for k, t in zip(points.trace_id.values, t_N)])
    points_ND = standard_ND[np.maximum(state_N, 0)]  # indexed like the points table; rows without a state are never used
    gap_N = points['first'].values - t_N
    out = {}
    for problem, index in pd.Series(np.arange(len(points))).groupby(points.prompt_id.values):
        of_problem = meta[(meta.prompt_id == problem) & (meta.cat >= 0)]
        anchor_rows = np.flatnonzero(states['akeys_p'] == problem)
        anchor_of = {int(states['akeys_g'][row]): int(row) for row in anchor_rows}
        category_of = dict(zip(of_problem.g.astype(int), of_problem.cat.astype(int)))
        category_of = {g: c for g, c in category_of.items() if g in anchor_of}
        rows_of = {g: [r for r in index.values if tries_N[r] == g and state_N[r] >= 0] for g in category_of}
        for i, j in combinations(sorted(category_of), 2):
            bank = [g for g in category_of if g not in (i, j)]
            answers = {category_of[g] for g in bank}
            if category_of[i] == category_of[j] or len(bank) < 2 or not ({category_of[i], category_of[j]} & answers):
                continue
            context = (points_ND, anchors_AD, rows_of, t_N, gap_N, category_of, anchor_of, tries_N, q_Q, handle)
            for test, label, right in pair_outcomes((i, j), bank, context):
                out.setdefault((test, label), {}).setdefault(problem, []).append(float(right))
    return out


def summary(per_problem, rng):
    share_P = np.array([np.mean(values) for values in per_problem.values()])
    boot_R = share_P[rng.integers(len(share_P), size=(2000, len(share_P)))].mean(1)
    return {'right': round(float(share_P.mean()), 3), 'ci95': [round(float(np.percentile(boot_R, q)), 3) for q in (2.5, 97.5)],
            'problems': len(share_P), 'pairs': int(sum(len(values) for values in per_problem.values()))}


def main():
    out_json, specs = Path(sys.argv[1]), [arg.partition('=') for arg in sys.argv[2:]]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    report = {}
    for name, _, source in specs:
        states, mode, q_Q, handle = open_read(source, readout0)
        assert handle is None or handle.get('kind') == 'match', 'the direction handle is not read here'
        outcomes = read_outcomes(points, meta, states, mode, q_Q, readout0, handle)
        rng = np.random.default_rng(0)
        report[name] = {f'{test} | {label}': summary(outcomes[test, label], rng)
                        for test in TESTS for label in BINS if (test, label) in outcomes}
        for test in TESTS:
            cells = [f"{label} {row['right']} {row['ci95']} ({row['problems']} problems, {row['pairs']} pairs)"
                     for label in BINS if (row := report[name].get(f'{test} | {label}'))]
            print(f'{name} | {test}: ' + ' | '.join(cells), flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
