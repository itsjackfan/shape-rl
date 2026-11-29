"""Measure what adding a try's own ending to the bank of peer answer states contributes to span credit on the old set.
A shared answer occurs in another answered try of the problem. A donor also needs a reference in this reader's bank
and the same grade. In sorted try-ID order, use the next matching donor cyclically. Replacing the own vector with
a copy of the donor preserves category counts and grades and recentres the bank. With no donor, put the own slot
at the peer mean. Its centred cosine is then zero, while its category, count and grade still enter the readout.

Usage: python -m credit_studies.own_ending.own_ending_controls OUT_JSON ENTRY ...
ENTRY is NAME=STATES_FOLDER,CHECKPOINT_PT. Supply exactly one NAME=STATES_FOLDER,off for the adapter off comparison.
Every reader uses the same spans, four measured positions apart, with finite values strictly before both the ending
reference and the first answer. OUT_JSON reports coverage by donor availability, problem and within-try ranks,
and paired differences with or without outcome-by-length allocation. The trained-minus-off contrast compares the
own-minus-peer-only rank gains. A cell with one eligible problem has no interval.

Dimensions: N points, S spans, A answer references, D state features, P problems, R resamples.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from credit_studies.peer_readout.coverage_credit import centred_points, forecast, open_read
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.own_ending.outcome_aware_credit import length_allocation, span_counts
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
from credit_studies.yardstick import LEVELS, per_problem, summary


def _slots(meta, states):
    """Map each response to its reference index and to the next reference with the same answer and grade, if any."""
    referenced = set(zip(states['akeys_p'], states['akeys_g']))
    slots = {}
    for problem, group in meta[meta.cat >= 0].groupby('prompt_id'):
        bank = group[group.g.map(lambda g: (problem, g) in referenced)].sort_values('g')
        for slot, row in enumerate(bank.itertuples()):
            category_A = bank.cat.to_numpy() == row.cat
            matches_A = np.flatnonzero(category_A & (bank.y1.to_numpy() == row.y1))
            donor = None
            if len(matches_A) > 1:
                donor = matches_A[np.searchsorted(matches_A, slot, side='right') % len(matches_A)]
            slots[problem, row.g] = slot, donor
    return slots


def _point_values(point, slot, donor, position, q_Q, unmatched, handle):
    _, cue_D, centred_AD, cats_A, grades_A, category, (absolute_D, bank_AD) = point

    def value(refs_AD, centred, cats=cats_A, grades=grades_A):
        return forecast(centred, cue_D, cats, grades, position, q_Q, unmatched,
                        category, handle, (absolute_D, refs_AD))[0]

    peer_A = np.arange(len(bank_AD)) != slot
    peers_AD = bank_AD[peer_A]
    centre_D = peers_AD.mean(0)
    ordinary = value(peers_AD, peers_AD - centre_D, cats_A[peer_A], grades_A[peer_A])
    own = value(bank_AD, centred_AD)

    changed_AD = bank_AD.copy()
    if donor is not None:
        changed_AD[slot] = bank_AD[donor]
        return ordinary, own, value(changed_AD, changed_AD - changed_AD.mean(0)), np.nan

    # Using the peer mean for the extra reference gives it exactly zero centred similarity.
    changed_AD[slot] = centre_D
    return ordinary, own, np.nan, value(changed_AD, changed_AD - centre_D)


def _endpoints(points, meta, readout0, states, mode, q_Q, handle):
    slots = _slots(meta, states)
    names = ('ordinary', 'own', 'donor', 'neutral')
    out = {name: np.full(len(points), np.nan) for name in names}
    keys = list(zip(points.prompt_id, points.g))
    t_N = points.t.to_numpy()
    before_N = (t_N < points.T1.to_numpy()) & (t_N < points['first'].to_numpy())
    for point in centred_points(points, meta, states, mode, readout0, own=True):
        i = point[0]
        if not before_N[i] or keys[i] not in slots:
            continue
        slot, donor = slots[keys[i]]
        values = _point_values(point, slot, donor, int(t_N[i]), q_Q, float(readout0['unm_grade']), handle)
        for name, value in zip(names, values):
            out[name][i] = value
    return out


def endpoint_values(points, meta, source, readout0):
    """Return point-aligned values with peer references alone or with an own, matched, or mean reference added."""
    return _endpoints(points, meta, readout0, *open_read(source, readout0))


MAIN_PAIRS = {
    'own minus ordinary': ('own', 'ordinary'),
    'allocation + own minus allocation + ordinary': ('allocation + own', 'allocation + ordinary'),
    'allocation + own minus allocation': ('allocation + own', 'allocation'),
    'allocation + ordinary minus ordinary': ('allocation + ordinary', 'ordinary'),
}


def _rank_block(changes, contrasts, measured_S, prob_S, trace_S, probs_P, draws_RP):
    """Use the same measured changes and resampled problems for every term in each rank difference."""
    result = {}
    for level, groups in zip(LEVELS, (None, trace_S)):
        per = {k: per_problem(v, measured_S, prob_S, groups) for k, v in changes.items()}
        eligible = next(iter(per.values()))
        # A resample without any eligible problems has no rank.
        draw_mask_R = np.isin(probs_P, list(eligible))[draws_RP].any(axis=1)
        draws = draws_RP[draw_mask_R]
        rows = {k: summary(scores, probs_P, draws) for k, scores in per.items()}
        for label, terms in contrasts.items():
            # Compute (a - b) - (c - d) before rounding the ranks.
            weights = (1, -1, -1, 1)
            gap = {}
            for p, (_, n) in eligible.items():
                difference = sum(w * per[k][p][0] for w, k in zip(weights, terms))
                gap[p] = difference, n
            stat = summary(gap, probs_P, draws)
            rows[label] = {'difference': stat.pop('rank'), **stat}
        if len(eligible) == 1:
            for stat in rows.values():
                stat['ci95'] = None
        result[level] = rows
    return result


def _rank_cells(points, a_S, b_S, changes, masks, frozen):
    probs_P = np.unique(points.prompt_id)
    draws_RP = evaluate._bootstrap(probs_P)
    measured_S = points.v.to_numpy()[b_S] - points.v.to_numpy()[a_S]
    prob_S = points.prompt_id.to_numpy()[a_S]
    trace_S = points.trace_id.to_numpy()[a_S]
    gap_S = points['first'].to_numpy()[a_S] - points.t.to_numpy()[b_S]
    cells = {'all': gap_S >= 0, 'near': gap_S <= 256, 'mid': (gap_S > 256) & (gap_S <= 1024),
             'far': gap_S > 1024}

    def block(selection, rows, contrasts):
        return _rank_block({k: v[selection] for k, v in rows.items()}, contrasts, measured_S[selection],
                           prob_S[selection], trace_S[selection], probs_P, draws_RP)

    main = {k: changes[k] for k in ('ordinary', 'own', 'allocation', 'allocation + ordinary', 'allocation + own')}
    pairs = MAIN_PAIRS.copy()
    if frozen is not None:
        main.update({'off own': frozen['own'], 'off ordinary': frozen['ordinary']})
        pairs['own minus ordinary, trained minus off'] = ('own', 'ordinary', 'off own', 'off ordinary')

    report = {}
    for kind, kind_S in masks.items():
        for cell, cell_S in cells.items():
            selected_S = kind_S & cell_S
            donor_S = selected_S & np.isfinite(changes['donor'])
            neutral_S = selected_S & np.isfinite(changes['neutral'])
            donor = {k: changes[k] for k in ('own', 'donor')}
            neutral = {k: changes[k] for k in ('ordinary', 'neutral', 'own')}
            report[f'{kind} | {cell}'] = {
                'coverage': {k: span_counts(points, a_S[keep]) for k, keep in
                             [('eligible', selected_S), ('with donor', donor_S), ('without donor', neutral_S)]},
                'all eligible': block(selected_S, main, pairs),
                'with donor': block(donor_S, donor, {'own minus donor': ('own', 'donor')}),
                'without donor': block(neutral_S, neutral, {'neutral minus ordinary': ('neutral', 'ordinary'),
                                                             'own minus neutral': ('own', 'neutral')}),
            }
    return report


def rank_report(points, meta, readers, off):
    a_S, b_S = evaluate.spans(points, step=4)
    common_N = np.isfinite(points.v.to_numpy())
    for values in readers.values():
        common_N &= np.isfinite(values['ordinary']) & np.isfinite(values['own'])
    keep_S = common_N[a_S] & common_N[b_S]
    a_S, b_S = a_S[keep_S], b_S[keep_S]
    answered = meta[meta.cat >= 0]
    shared = answered[answered.duplicated(['prompt_id', 'cat'], keep=False)]
    shared_keys = set(zip(shared.prompt_id, shared.g))
    starts = points.iloc[a_S]
    shared_S = np.fromiter((key in shared_keys for key in zip(starts.prompt_id, starts.g)), bool)
    masks = {'all tries': np.ones(len(a_S), bool), 'shared': shared_S, 'unique': ~shared_S}
    allocation_S = length_allocation(points, *own_and_peer_grades(points, meta), a_S, b_S)
    changes = {}
    for name, values in readers.items():
        change = {k: v[b_S] - v[a_S] for k, v in values.items()}
        change['allocation'] = allocation_S
        for k in ('ordinary', 'own'):
            change[f'allocation + {k}'] = allocation_S + change[k]
        changes[name] = change
    return {name: _rank_cells(points, a_S, b_S, change, masks, changes[off] if name != off else None)
            for name, change in changes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json', type=Path)
    parser.add_argument('readers', nargs='+', metavar='NAME=STATES_FOLDER,CHECKPOINT_PT')
    args = parser.parse_args()
    specs = dict(entry.split('=', 1) for entry in args.readers)
    off, = [name for name, spec in specs.items() if spec.endswith(',off')]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    readers = {name: endpoint_values(points, meta, spec, readout0) for name, spec in specs.items()}
    result = {
        'set': 'development',
        'sources': specs,
        'allocation and reader weights': [1, 1],
        'contrasts': {
            'own minus ordinary': 'Combined effect of the own slot, grade, counts and reference geometry.',
            'allocation + ordinary minus ordinary': 'Effect of adding the explicit outcome-by-length rule.',
            'allocation + own minus allocation + ordinary':
                'Own bank effect with explicit outcome allocation on both sides.',
            'allocation + own minus allocation':
                'Increment from the whole own-ending read given outcome allocation.',
            'own minus donor': 'Own vector versus a duplicate matched peer vector, including recentering.',
            'neutral minus ordinary': 'Adding the category, count and grade with a slot at the peer centroid.',
            'own minus neutral': 'Effect of using the own vector instead of the peer centroid.',
            'own minus ordinary, trained minus off':
                'Difference in the total own-bank effect across trained and frozen readers.'
        },
        'ranks': rank_report(points, meta, readers, off)
    }
    with args.out_json.open('x') as out:
        json.dump(result, out, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
