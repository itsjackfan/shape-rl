"""Fit each representation to predict value, the fraction of sampled continuations with a correct answer.
Compare held-out predictions and rank their changes between scored positions, keeping near-duplicate problems together.

The first representation is always the ordinary state at --layer, read at the prefix without an answer cue.
Each supplied score folder contributes cue states. An NPZ supplies one feature vector per unique (try ID, token
position). All heads use the same points on the old set (development problems) and receive measured success as
supervision. Each fits L2-penalized logistic regression from the state alone. The outer fold supplies held-out
predictions. Scaling and selection of the penalty use only the other folds.

Credit is predicted end value minus start value on a shared yardstick span. Sign agreement excludes zero measured
changes and gives half credit to a predicted tie. The JSON reports pointwise losses, calibration gaps, ranks and
paired differences with whole-problem intervals. The companion .txt table shows differences against the first
two representations. The JSON includes all pairs of fitted heads.

Usage: python -m credit_studies.intermediate_target.value_head_compare OUT_JSON [--layer {8,16,24,32}] NAME=SOURCE ...
SOURCE is SCORE_FOLDER:on (adapter active), SCORE_FOLDER:off (adapter off), or an NPZ with keys, t and states.

N points, D features, P problems, R bootstrap draws.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ANSCAT = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat')
from credit_studies import band_table as band  # noqa: E402

evaluate, yardstick = band.evaluate, band.yardstick
ORDINARY = 'ordinary state, released model'
USUAL = 'usual read, released model'
REFERENCE = 'baseline_cur_s1_a_u900'  # Source of adapter-off predictions for span scoring.
LAYERS = (8, 16, 24, 32)
INVERSE_PENALTIES = tuple(10.0 ** np.arange(-7, 0))  # sklearn's C: smaller is a stronger penalty
FOLDS = 5


def in_point_order(saved_keys, saved_t, saved_MD, points):
    """Rows of saved states in the order of the points; NaN where a point has none."""
    pairs = list(zip(np.asarray(saved_keys).astype(str), np.asarray(saved_t).astype(int)))
    where = {key: row for row, key in enumerate(pairs)}
    assert len(where) == len(pairs), 'a saved state is repeated'
    rows_N = np.array([where.get(key, -1) for key in zip(points.trace_id.astype(str), points.t.astype(int))])
    return np.where(rows_N[:, None] >= 0, saved_MD[np.maximum(rows_N, 0)], np.nan).astype(np.float32)


def load_states(source, points):
    if source.endswith('.npz'):
        with np.load(source, allow_pickle=True) as saved:
            return in_point_order(saved['keys'], saved['t'], saved['states'], points)
    folder, _, mode = source.rpartition(':')
    shards = [
        np.load(path, allow_pickle=True)
        for _, path in evaluate._shards(ANSCAT / 'adapter/eval_iter' / folder, 'old')
    ]
    return in_point_order(*(np.concatenate([z[key] for z in shards]) for key in ('keys', 'ts', mode)), points)


def ordinary_states(points, layer):
    """The released model's state after reading the response up to each point (no answer prompt)."""
    keys = ['row', 'trace_id', 't']
    saved = pd.read_parquet(ANSCAT / 'bench/bench_points.parquet', columns=keys)
    states = np.load(ANSCAT / 'bench/bench_states.npy', mmap_mode='r')
    assert states.shape[:2] == (len(saved), len(LAYERS)), 'bench states disagree with the saved points or layers'
    measured = np.flatnonzero(saved.row.to_numpy() >= 0)  # the other rows are synthetic start and answer rows
    offsets_N = pd.MultiIndex.from_frame(saved[keys].iloc[measured]).get_indexer(
        pd.MultiIndex.from_frame(points[keys])
    )
    assert (offsets_N >= 0).all(), 'a development point has no saved ordinary state'
    return np.asarray(states[measured[offsets_N], LAYERS.index(layer), :], dtype=np.float32)


def soft_fit(states_ND, share_N, inverse_penalty):
    """Fit logistic regression with success weight share + 1e-12 and failure weight 1 - share + 1e-12 for each row."""
    scaler = StandardScaler().fit(states_ND)
    x_ND = scaler.transform(states_ND)
    model = LogisticRegression(C=inverse_penalty, max_iter=2000)
    model.fit(np.concatenate([x_ND, x_ND]), np.repeat([1, 0], len(x_ND)),
              sample_weight=np.concatenate([share_N, 1 - share_N]) + 1e-12)
    return lambda new_ND: model.predict_proba(scaler.transform(new_ND))[:, 1]


def log_losses(share_N, predicted_N):
    predicted_N = np.clip(predicted_N, 1e-6, 1 - 1e-6)
    return -(share_N * np.log(predicted_N) + (1 - share_N) * np.log(1 - predicted_N))


def cross_fit(states_ND, share_N, fold_N):
    """Held-out predictions. In each outer fold the next fold of the training problems picks the penalty."""
    predicted_N = np.full(len(share_N), np.nan)
    chosen = []
    for fold in range(FOLDS):
        held_N, inner_N = fold_N == fold, fold_N == (fold + 1) % FOLDS
        train_N = ~held_N & ~inner_N
        losses = [
            log_losses(
                share_N[inner_N],
                soft_fit(states_ND[train_N], share_N[train_N], c)(states_ND[inner_N])
            ).mean()
            for c in INVERSE_PENALTIES
        ]
        chosen.append(INVERSE_PENALTIES[int(np.argmin(losses))])
        predicted_N[held_N] = soft_fit(states_ND[~held_N], share_N[~held_N], chosen[-1])(states_ND[held_N])
    return predicted_N, chosen


def calibration_gap(share_N, predicted_N, bins=10):
    """Sort by prediction and split as evenly as possible into bins (ten by default). Ties can cross bin boundaries.
    Average the absolute gaps between mean prediction and mean success share, giving each bin equal weight.
    Fewer points than bins leaves an empty bin and gives NaN.
    """
    groups = np.array_split(np.argsort(predicted_N), bins)
    return float(np.mean([abs(predicted_N[g].mean() - share_N[g].mean()) for g in groups]))


def problem_mean(score_N, problem_N, panel_P, draws_RP):
    """Mean of a per-point score with its bootstrap draws, resampling whole problems."""
    sums_P = (
        pd.Series(score_N).groupby(problem_N).sum()
        .reindex(panel_P, fill_value=0.).to_numpy()
    )
    counts_P = (
        pd.Series(1., index=problem_N).groupby(level=0).sum()
        .reindex(panel_P, fill_value=0.).to_numpy()
    )
    return sums_P.sum() / counts_P.sum(), sums_P[draws_RP].sum(1) / counts_P[draws_RP].sum(1)


def point_scores(values, share_N, problem_N, panel_P, draws_RP):
    """Log loss per representation, and the paired difference of each later one from each earlier one."""
    means = {
        name: problem_mean(log_losses(share_N, v_N), problem_N, panel_P, draws_RP)
        for name, v_N in values.items()
    }
    rows = {
        name: {
            'log loss': float(mean),
            'squared error': float(((values[name] - share_N) ** 2).mean()),
            'calibration gap': calibration_gap(share_N, values[name])
        }
        for name, (mean, _) in means.items()
    }
    pairs = {
        f'{later} minus {earlier}': {
            'log loss': float(means[later][0] - means[earlier][0]),
            'ci95': evaluate._q95(means[later][1] - means[earlier][1])
        }
        for earlier, later in combinations(values, 2)
    }
    return {'points': len(share_N), 'problems': int(len(np.unique(problem_N))), 'rows': rows, 'differences': pairs}


def run(sources, layer):
    points, _ = yardstick.score_points('old')
    keys, times = points.trace_id.values.astype(str), points.t.values
    groups = pd.read_parquet(ANSCAT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    assert groups.index.is_unique
    group_N = groups.group.loc[points.prompt_id].to_numpy()
    order = np.random.default_rng(0).permutation(np.unique(group_N))
    fold_N = pd.Series(np.arange(len(order)) % FOLDS, index=order).loc[group_N].to_numpy()

    states = {
        ORDINARY: ordinary_states(points, layer),
        **{name: load_states(source, points) for name, source in sources.items()}
    }
    usual = {
        USUAL: yardstick.saved_values(f"{ANSCAT / 'adapter/eval_iter' / REFERENCE / band.VALUES_FILE}:off", keys, times)
    }
    for name, source in sources.items():
        if not source.endswith('.npz'):
            folder, _, mode = source.rpartition(':')
            usual[f'usual read of {name}'] = yardstick.saved_values(
                f"{ANSCAT / 'adapter/eval_iter' / folder / band.VALUES_FILE}:{mode}", keys, times)

    # Fit on finite outcomes and states shared by every representation at or before both answer cutoffs.
    share_N = points.v.to_numpy(float)
    fit_N = (points.t.values <= points['first'].values) & (points.t.values <= points.T1.values) & np.isfinite(share_N)
    fit_N &= np.all([np.isfinite(x_ND).all(1) for x_ND in states.values()], axis=0)
    fits = Parallel(n_jobs=len(states))(
        delayed(cross_fit)(x_ND[fit_N], share_N[fit_N], fold_N[fit_N]) for x_ND in states.values())
    heads = {}
    for name, (predicted, _) in zip(states, fits):
        heads[name] = np.full(len(points), np.nan)
        heads[name][fit_N] = predicted
    fold_mean = np.array([share_N[fit_N & (fold_N != fold)].mean() for fold in range(FOLDS)])
    constant = {'training mean': fold_mean[fold_N]}

    values = {**usual, **heads}
    # Span scoring also requires finite predictions from every compared reader and head.
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], axis=0)
    span_label, spans = band.span_sets(points, finite_N)
    panel = np.unique(points.prompt_id.values)
    draws = evaluate._bootstrap(panel)
    # The reported stretch ends include both endpoints of each retained All span.
    ends_N = np.zeros(len(points), bool)
    ends_N[np.concatenate(spans['All'])] = True
    scored = {**constant, **heads}
    report = {
        'set': 'development',
        'layer of the ordinary state': layer,
        'span construction': span_label,
        'folds': FOLDS,
        'inverse penalties tried (smaller is stronger)': INVERSE_PENALTIES,
        'inverse penalty per fold': {name: chosen for name, (_, chosen) in zip(states, fits)},
        'sources': sources,
        'spans': {k: len(a) for k, (a, _) in spans.items()},
        'value at fitted points': point_scores(
            {k: v[fit_N] for k, v in scored.items()}, share_N[fit_N], points.prompt_id.values[fit_N], panel, draws
        ),
        'value at stretch ends': point_scores(
            {k: v[ends_N] for k, v in scored.items()}, share_N[ends_N], points.prompt_id.values[ends_N], panel, draws
        ),
        'sign agreement': {
            subset: {
                name: evaluate.change_score(v_N, share_N, points.prompt_id.values, a, b)[1]
                for name, v_N in values.items()
            }
            for subset, (a, b) in spans.items()
        },
        'columns': {}
    }
    for column, per in band.rank_columns(points, spans, values):
        rows = {name: yardstick.summary(scores, panel, draws) for name, scores in per.items()}
        pairs = {
            f'{later} minus {earlier}': band.comparison(per[later], per[earlier], panel, draws)
            for earlier, later in combinations(heads, 2)
        }
        report['columns'][column] = {'rows': rows, 'differences': pairs}
    return report


def table(report):
    columns = [report['columns'][key] for key in band.COLUMNS]
    fitted, ends = report['value at fitted points'], report['value at stretch ends']
    heads = list(report['inverse penalty per fold'])
    shown = [label for label in columns[0]['differences'] if label.split(' minus ')[1] in heads[:2]]
    lines = [
        f"Same value head on saved representations | development set | ordinary state at layer "
        f"{report['layer of the ordinary state']} | fitted on {fitted['points']:,} points of {fitted['problems']} problems; "
        f"{ends['points']:,} of them end a scored stretch | spans {report['spans']}",
        'Differences are shown against the first two representations; the JSON holds every pair.',
        'Entry | ' + ' | '.join(band.COLUMNS)
    ]
    for name in columns[0]['rows']:
        lines.append(' | '.join([name, *(band.format_rank(col['rows'][name]) for col in columns)]))
    for label in shown:
        lines.append(' | '.join([label, *(band.format_gap(col['differences'][label]) for col in columns)]))
    lines.append('Share of stretches with a measured change whose direction is right (a predicted tie counts half): '
                 'name | all | early')
    for name in report['sign agreement']['All']:
        lines.append(
            f"{name} | {report['sign agreement']['All'][name]:.4f} | {report['sign agreement']['Early'][name]:.4f}"
        )
    for title, block in (('all fitted points', fitted), ('stretch ends', ends)):
        lines.append(f'Value on held-out problems, {title}: name | log loss | squared error | calibration gap')
        for name, row in block['rows'].items():
            lines.append(f"{name} | {row['log loss']:.4f} | {row['squared error']:.4f} | {row['calibration gap']:.4f}")
        for label in (label for label in block['differences'] if label.split(' minus ')[1] in heads[:2]):
            gap = block['differences'][label]
            lines.append(f"{label} | log loss {gap['log loss']:+.4f} [{gap['ci95'][0]:+.4f},{gap['ci95'][1]:+.4f}]")
    lines.append('Inverse penalty C chosen in each fold (smaller is stronger): ' + '; '.join(
        f'{name}: {chosen}' for name, chosen in report['inverse penalty per fold'].items()))
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json', type=Path)
    parser.add_argument('sources', nargs='+', metavar='NAME=SOURCE')
    parser.add_argument('--layer', type=int, choices=LAYERS, default=32)
    args = parser.parse_args()
    sources = dict(spec.split('=', 1) for spec in args.sources)
    taken = {ORDINARY, USUAL, 'training mean', *(f'usual read of {name}' for name in sources)}
    if (
        len(sources) != len(args.sources)
        or taken & set(sources)
        or any(' minus ' in name for name in sources)
    ):
        parser.error('a representation name is repeated, reserved or holds " minus "')
    report = run(sources, args.layer)
    with args.out_json.open('x') as handle:
        json.dump(report, handle, indent=1, allow_nan=False)
    args.out_json.with_suffix('.txt').write_text(table(report))
    print(table(report), end='')


if __name__ == '__main__':
    main()
