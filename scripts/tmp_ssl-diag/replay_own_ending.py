"""Replay own-ending controls on development score-gradient sketches.

Usage: python replay_own_ending.py OUT_JSON NAME=STATES_FOLDER,CHECKPOINT_PT ...
All GRID_W weights are fixed before replay. Each row uses replay_credit's conserved
correction, normalization, historical stratum weights, first-box loss mask, and
whole-prefix or late1024 correction window. Rows 4 and 5 add length allocation
at weight one before constructing the correction. Unsupported spans have zero
raw correction density. Centering still covers the full correction window.
All readers share the intersection of their ordinary and own endpoint support.
The donor_common panel gives every row identical donor-supported spans. It keeps
all historical tries and their original weights. A try with no support retains
plain credit. In other tries, centering shifts even unsupported tokens within
the correction window, exactly as in replay_credit.
Signed signal is the coefficient slope against sampled continuation increments.
The effective-batch multiplier is its squared ratio to plain credit, multiplied
by plain-to-rule gradient variance. Read its sign alongside the multiplier.
The three efficiency columns retain the historical, loss-weighted, and exchanged
continuation-half conventions of replay_credit. Intervals resample problems.
These compressed gradients of historical finished tries cannot establish online
learning, full-parameter gains, or behavior on unfinished and newly sampled tries.

Dimensions: N points, K stored segments, J subintervals, I tries, P problems, R draws.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import replay_credit as replay
from credit.data import A_ROOT
from own_ending_controls import endpoint_values
from own_ending_floor import own_and_peer_grades


ROWS = ('ordinary', 'own', 'allocation_ordinary', 'allocation_own', 'donor')


def credit_rows(trace, spans, first_I, donor_common, late):
    """Construct identical-support corrections using the archived conserved rule."""
    g = int(trace.g.iloc[0])
    sd = first_I.std(ddof=1)
    scale = 1 / (sd + 1e-4) if sd else 0.
    plain = (first_I[g] - first_I.mean()) * scale

    values = {name: trace['reader:' + name].to_numpy() for name in ('ordinary', 'own', 'donor')}
    eligible_K = np.isfinite(values['ordinary']) & np.isfinite(values['own'])
    eligible_K &= trace.t.to_numpy() < np.minimum(trace.T1.to_numpy(), trace['first'].to_numpy())
    if donor_common:
        eligible_K &= np.isfinite(values['donor'])
    support_K = np.r_[False, eligible_K[:-1] & eligible_K[1:], False]

    width_K = np.diff(spans.edges)
    allocation_K = width_K[1:-1] / float(trace['first'].iloc[0])
    allocation_K *= float(trace.own_grade.iloc[0] - trace.peer_grade.iloc[0])
    active_J = spans.near_J if late else spans.loss_J > 0
    lengths_J = spans.loss_J * active_J
    rows = [replay.Rule.masked('plain', 'rules', spans, plain, np.full(len(spans.index_J), plain))]

    names = ROWS if donor_common else ROWS[:-1]
    for name in names:
        reader = name.removeprefix('allocation_')
        delta_K = np.diff(values[reader])
        if name.startswith('allocation_'):
            delta_K = delta_K + allocation_K

        density_K = np.zeros(len(width_K))
        density_K[1:-1] = np.where(support_K[1:-1], delta_K / width_K[1:-1], 0.)
        density_J = density_K[spans.index_J]
        mean = lengths_J @ density_J / max(1, lengths_J.sum())
        correction_J = spans.end * scale * active_J * (density_J - mean)
        support = int(lengths_J @ support_K[spans.index_J])
        rows.append(replay.Rule.masked(name, 'rules', spans, plain, plain + correction_J, support=support))
    return rows


def collect(points, prompts, meta, sketches, donor_common, late):
    problems = points.groupby('prompt_id', sort=True)
    totals, audit = {}, []
    target_P = np.zeros(len(problems))
    for p, (pid, group) in enumerate(problems):
        members = meta.loc[pid].sort_index()
        np.testing.assert_array_equal(members.index, np.arange(8))
        first_I = members.y1.to_numpy(float)
        rewards_I = np.asarray(prompts.loc[pid, 'sample_rewards'])
        picked_I = group.drop_duplicates('trace_id').g.to_numpy(int)
        if not np.isin(rewards_I[picked_I], (0, 1)).all():
            raise ValueError(f'sketched cutoff in {pid}')
        old_I = (rewards_I == 1).astype(float)

        records = []
        for tid, trace in group.groupby('trace_id', sort=False):
            g = int(trace.g.iloc[0])
            weight = (old_I == old_I[g]).sum() / (old_I[picked_I] == old_I[g]).sum()
            spans = replay.Segments.from_trace(trace, sketches[tid], members.loc[g])
            rows = credit_rows(trace, spans, first_I, donor_common, late)

            outcomes_KC = np.stack(trace.v_out) == 1
            half_a_K, half_b_K = (half.mean(1) for half in np.split(outcomes_KC, 2, axis=1))
            peer = np.delete(old_I, g).mean()
            delta_a_K = replay.macro(half_a_K, spans.edges, peer, old_I[g], 0.)[1:]
            delta_b_K = replay.macro(half_b_K, spans.edges, peer, old_I[g], 0.)[1:]

            gradients = replay.sketch_gradients(rows, sketches[tid]['H'], weight)
            for row in rows:
                if row.name not in totals:
                    totals[row.name] = replay.ProblemTotals(row, len(problems), sketches[tid]['H'].shape[1])
                totals[row.name].add(p, row, gradients, delta_a_K, delta_b_K, spans.end, weight)
            target_P[p] += weight * (delta_b_K @ delta_a_K)
            records.append(replay.trace_record(tid, spans, rows, members.loc[g].has_box,
                                               first_I[g], old_I[g], weight))
        if sum(trace['stratum_weight'] for trace in records) < 8 - 1e-8:
            raise ValueError(f'unrepresented outcome stratum in {pid}')
        audit.append(dict(prompt_id=str(pid), tries=records))
    return totals, target_P, audit


def report_panel(totals, target_P, audit, bootstraps):
    draws_RP, _ = replay.resamples(len(audit), bootstraps)
    base = totals['plain']
    plain_PP, plain_var_R, _ = replay.plain_statistics(base, draws_RP)
    target_R = draws_RP @ target_P
    result = {}
    samples_by_name = {}
    for name, row in totals.items():
        rule_PP = replay.gram(row.first_PD, row.first_PD)
        cross_PP = replay.gram(base.first_PD, row.first_PD)
        kernels = (plain_PP, cross_PP, rule_PP)
        samples = replay.grid_samples(kernels, base.slopes, row.slopes, target_P, draws_RP)
        var_R = replay.variance(rule_PP, draws_RP)
        cross_R = replay.variance(cross_PP, draws_RP)
        samples['gradient_variance'] = replay.quadratic(plain_var_R, cross_R, var_R)
        samples_by_name[name] = samples
        result[name] = {f'{weight:g}': replay.metric_row(samples, i)
                        for i, weight in enumerate(replay.GRID_W)}

    contrasts = [('own', 'ordinary'), ('allocation_own', 'allocation_ordinary')]
    if 'donor' in totals:
        contrasts.append(('own', 'donor'))
    differences = {}
    for left, right in contrasts:
        samples = {key: samples_by_name[left][key] - samples_by_name[right][key]
                   for key in samples_by_name[left]}
        differences[f'{left} minus {right}'] = {
            f'{weight:g}': replay.metric_row(samples, i) for i, weight in enumerate(replay.GRID_W)}
    tries = [trace for problem in audit for trace in problem['tries']]
    coverage = {name: dict(tokens=sum(trace['supported_tokens'][name] for trace in tries),
                           tries=sum(trace['supported_tokens'][name] > 0 for trace in tries),
                           problems=sum(any(trace['supported_tokens'][name] > 0 for trace in problem['tries'])
                                        for problem in audit)) for name in totals if name != 'plain'}
    return dict(metrics=result, paired_differences=differences, coverage=coverage,
                total_problems=len(audit), total_tries=len(tries),
                total_loss_tokens=sum(trace['loss_tokens'] for trace in tries),
                target_signal=replay.interval(target_R))


def align_readers(readers, order_N):
    """Intersect endpoint support and align each reader's values to replay order."""
    common_N = np.all([np.isfinite(values[key]) for values in readers.values()
                       for key in ('ordinary', 'own')], axis=0)
    return {name: {key: np.where(common_N, values[key], np.nan)[order_N]
                   for key in ('ordinary', 'own', 'donor')}
            for name, values in readers.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('readers', nargs='+', metavar='NAME=STATES_FOLDER,CHECKPOINT_PT')
    parser.add_argument('--bootstraps', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    points, prompts, meta, sketches = replay.inputs({}, None)
    grades = meta.reset_index()
    points['own_grade'], points['peer_grade'] = own_and_peer_grades(points, grades)
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    sources = dict(spec.split('=', 1) for spec in args.readers)
    ordered = points.sort_index()
    loaded = {name: endpoint_values(ordered, grades, source, readout0)
              for name, source in sources.items()}
    readers = align_readers(loaded, points.index.to_numpy())
    report = dict(method=__doc__, fixed_weights=replay.GRID_W.tolist(), allocation_weight=1.,
                  seed=replay.SEED, bootstraps=args.bootstraps, readers={})
    for name, values in readers.items():
        for key, values_N in values.items():
            points['reader:' + key] = values_N
        panels = {}
        for donor_common in (False, True):
            for late in (False, True):
                label = ('donor_common' if donor_common else 'all') + ('/late1024' if late else '/whole')
                totals, target_P, audit = collect(points, prompts, meta, sketches, donor_common, late)
                panels[label] = report_panel(totals, target_P, audit, args.bootstraps)
        report['readers'][name] = dict(source=sources[name], panels=panels)
        print(f'{name}: replay complete', flush=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
