"""Test whether mismatch identifies which of two tries gives an answer absent from their shared bank.
On the old set (development problems), remove both tries from the references and the centring peers. At least two
answered references must remain and exactly one query answer must be absent. Match pre-answer prefixes within
128 tokens and the same distance band. For each query, average the centred, feature-scaled cosines by bank answer.
Mismatch is one minus the highest category mean. A larger mismatch for the absent answer wins. A tie counts as half.

Usage: python -m credit_studies.peer_banks.peer_absence OUT_JSON ENTRY ... [--difference LEFT RIGHT]
ENTRY is NAME=FOLDER,CHECKPOINT_PT_OR_off. Use off for adapter off. OUT_JSON gives the equally weighted mean
of problem win rates and its 95% interval from 2,000 whole-problem resamples in each distance band (seed zero).
The difference is LEFT minus RIGHT on identical query rows, bank members and centring peers. An empty band gives
null estimates and zero counts.

Dimensions: N points, A answer references, C answer categories, D hidden features.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit_studies.peer_banks.bank_absence_credit import matched_rows
from credit_studies.peer_readout.coverage_credit import open_read
from credit.data import A_ROOT, score_points
from credit.estimator import peer_scores
from credit.evaluate import _nearest
from credit_studies.peer_banks.fixed_bank import BINS, summary, won


def absence_banks(roster):
    """Yield each pair with one absent answer, a flag for whether the first answer is absent, and the shared bank."""
    for i, j in combinations(roster.index, 2):
        bank = roster.drop([i, j])
        absent = ~np.isin(roster.loc[[i, j], 'cat'], bank.cat)
        if len(bank) >= 2 and absent.sum() == 1:
            yield i, j, absent[0], bank


def problem_scores(frame, roster, points_ND, refs_AD, spreads):
    t_N, tries_N = frame.t.to_numpy(), frame.g.to_numpy()
    gap_N = frame['first'].to_numpy() - t_N
    state_N, row_N = frame.state.to_numpy(), frame.index.to_numpy()
    rows_of = {g: np.flatnonzero(tries_N == g) for g in roster.index}

    for i, j, i_absent, bank in absence_banks(roster):
        cats_A = bank.cat.to_numpy()
        membership_CA = torch.from_numpy(np.unique(cats_A)[:, None] == cats_A)
        bank_AD = refs_AD[bank.anchor.tolist()]
        peer_rows = np.flatnonzero(np.isin(tries_N, bank.index))
        for a, b, near, cell in matched_rows(rows_of[i], rows_of[j], peer_rows, t_N, gap_N):
            peers = sorted(_nearest(near, tries_N, t_N, a), key=lambda r: tries_N[r])
            peer_ND = points_ND[state_N[peers]]
            absent, present = (a, b) if i_absent else (b, a)
            misses = [peer_scores(points_ND[state_N[r]], peer_ND, bank_AD, spreads, membership_CA)[2].item()
                      for r in (absent, present)]
            yield (cell, row_N[absent], row_N[present], tuple(bank.index), tuple(row_N[peers]),
                   won(misses[0] - misses[1]))


def read_scores(points, meta, states, mode, spreads):
    """Index scores by problem, matched positions, reference bank, and centring peers so paired comparisons share all
    inputs.
    """
    coords = pd.MultiIndex.from_arrays([states['keys'].astype(str), states['ts']])
    state_N = coords.get_indexer(zip(points.trace_id.astype(str), points.t))
    refs = pd.DataFrame({'prompt_id': states['akeys_p'], 'g': states['akeys_g']})
    refs['anchor'] = refs.index
    refs = refs.merge(meta, on=['prompt_id', 'g']).query('cat >= 0')
    rosters = {p: f.set_index('g').sort_index() for p, f in refs.groupby('prompt_id')}

    points_ND = torch.as_tensor(states[mode], dtype=torch.float32)
    refs_AD = torch.as_tensor(states['a' + mode], dtype=torch.float32)
    records = []
    for problem, frame in points.assign(state=state_N)[state_N >= 0].groupby('prompt_id'):
        if problem in rosters:
            rows = problem_scores(frame, rosters[problem], points_ND, refs_AD, spreads)
            records.extend((problem, *row) for row in rows)
    keys = ['problem', 'cell', 'absent', 'present', 'bank', 'peers']
    return pd.DataFrame(records, columns=[*keys, 'score']).set_index(keys)['score']


def cell_summary(scores):
    cells = {}
    for cell in BINS:
        group = scores[scores.index.get_level_values('cell') == cell]
        per_problem = group.groupby(level='problem').agg(list).to_dict()
        cells[cell] = (summary(per_problem, np.random.default_rng(0)) if per_problem else
                       {'right': None, 'ci95': [None, None], 'problems': 0, 'pairs': 0})
    return cells


def paired_difference(left, right):
    left, right = left.align(right, join='inner')
    return cell_summary(left - right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json', type=Path)
    parser.add_argument('entries', nargs='+', metavar='NAME=FOLDER,CHECKPOINT_PT_OR_off')
    parser.add_argument('--difference', nargs=2, metavar=('LEFT', 'RIGHT'))
    args = parser.parse_args()
    points, meta = score_points('old')
    readout = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    spreads = tuple(torch.as_tensor(readout[k], dtype=torch.float32) for k in ('xsd', 'asd'))

    sources = dict(entry.split('=', 1) for entry in args.entries)
    scores = {}
    for name, source in sources.items():
        states, mode, _, _ = open_read(source, readout)
        scores[name] = read_scores(points, meta, states, mode, spreads)
        del states
    entries = {name: cell_summary(values) for name, values in scores.items()}
    report = {'sources': sources, 'entries': entries}
    tables = list(entries.items())
    if args.difference:
        left, right = args.difference
        cells = paired_difference(scores[left], scores[right])
        report['difference'] = {'left': left, 'right': right, 'cells': cells}
        tables.append((f'{left} minus {right}', cells))

    args.out_json.write_text(json.dumps(report, indent=2) + '\n')
    print('entry | tokens before answer | estimate | 95% interval | pairs | problems')
    for name, cells in tables:
        for cell, row in cells.items():
            print(f"{name} | {cell} | {row['right']} | {row['ci95']} | {row['pairs']} | {row['problems']}")


if __name__ == '__main__':
    main()
