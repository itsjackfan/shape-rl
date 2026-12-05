"""Score local changes on fresh responses and replay the recorded GRPO loss weights."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .value_reader import validate_records


def read_rows(path):
    with Path(path).open() as file:
        return [json.loads(line) for line in file if line.strip()]


class PredictionMap(dict):
    """Endpoint values with optional family identities retained for join validation."""
    def __init__(self, values=(), families=None):
        super().__init__(values)
        self.families = families or {}


def predicted_map(path):
    rows = read_rows(path)
    if any(type(r['end']) is not int or r['end'] < 0 for r in rows):
        raise ValueError('Prediction endpoints must be nonnegative integers')
    values = PredictionMap(
        {(r['trajectory'], r['end']): float(r['value']) for r in rows},
        {(r['trajectory'], r['end']): r['family'] for r in rows if 'family' in r})
    if len(values) != len(rows):
        raise ValueError('Duplicate prediction (trajectory, end) keys')
    if not all(np.isfinite(x) and 0 <= x <= 1 for x in values.values()):
        raise ValueError('Predicted values must be finite probabilities')
    return values


def relative_depth(before, after, length):
    return ('early', 'middle', 'late')[min(2, int(3 * (before + after) / (2 * length)))]


def credits_for_path(row, models):
    trajectory = row['trajectory']
    sites = {b['end']: b for b in row['boundaries']}
    scores = {arm: {t: pred[trajectory, t] for t in sites} for arm, pred in models.items()}
    for half in ('a', 'b'):
        scores[half] = {t: site[f'correct_{half}'] / site[f'draws_{half}'] for t, site in sites.items()}
    spans = row['spans']
    return {arm: np.array([value[end] - value[start] for start, end in spans]) for arm, value in scores.items()}


def contrasts(row, credits):
    widths = np.diff(row['spans'], axis=1).ravel()
    spans = row['spans']
    length = row.get('loss_end', row.get('factual_end', len(row['response_ids'])))
    assert len(spans) and np.all(widths > 0) and all(0 <= lo < hi <= length for lo, hi in spans)
    records = []
    for i, j in itertools.combinations(range(len(spans)), 2):
        assert spans[i][1] <= spans[j][0]
        band = 'adjacent' if spans[i][1] == spans[j][0] else 'separated'
        records.append((band, {arm: v[i] - v[j] for arm, v in credits.items()}))
    for i, (lo, hi) in enumerate(spans):
        records.append((relative_depth(lo, hi, length), {arm: v[i] for arm, v in credits.items()}))
    return records


def choice_and_size(gaps, active):
    a, b = gaps['a'], gaps['b']
    ref = (a + b) / 2
    result = {}
    for arm, pred in gaps.items():
        if arm in ('a', 'b'):
            continue
        result[arm, 'choice_pp'] = 50 * np.sign(pred * active) * ref
        result[arm, 'gap_error_reduction'] = 2 * ref * pred - pred ** 2
        result[arm, 'predicted_gap_squared'] = pred ** 2
    result['dense', 'choice_pp'] = 25 * (np.sign(a * active) * b + np.sign(b * active) * a)
    result['equal', 'choice_pp'] = 0.
    result['equal', 'gap_error_reduction'] = 0.
    result['reference', 'reproducible_gap_squared'] = a * b
    return result


def applied_alignment(row, credits, batch_size=128):
    # Centering over interior tokens cancels the full response's common restored mean.
    # The production loss multiplies by sequence importance / loss length / batch size.
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('Actor loss batch size must be a positive integer')
    if row.get('loss_batch_size', batch_size) != batch_size:
        raise ValueError('Actor record and requested loss batch sizes differ')
    widths = np.diff(row['spans'], axis=1).ravel()
    weights = widths * row['importance'] / row['loss_end'] / batch_size
    scale = (row['group_std'] != 0) / (row['group_std'] + 1e-4)
    centered = {arm: scale * (v - np.average(v, weights=widths)) for arm, v in credits.items()}
    reference = (centered['a'] + centered['b']) / 2
    result = {arm: float(weights @ (v * reference)) for arm, v in centered.items() if arm not in ('a', 'b')}
    result['dense'] = float(weights @ (centered['a'] * centered['b']))
    return result


def intervals(frame, rng, comparisons=()):
    # Family is the sampling unit; use common bootstrap draws for every paired comparison.
    array = frame.to_numpy(dtype=float)
    sample = rng.integers(len(array), size=(4000, len(array)))
    def summarize(v):
        boot = v[sample].mean(axis=1)
        return dict(mean=float(v.mean()), lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)))
    stats = {str(col): summarize(array[:, i]) for i, col in enumerate(frame.columns)}
    for first, second in [('adapted_joint', 'pooled_joint'), ('adapted_joint', 'frozen_joint'),
                          ('adapted_joint', 'adapted_outcome'),
                          ('adapted_outcome', 'frozen_outcome'),
                          ('frozen_joint', 'frozen_outcome'), ('adapted_joint', 'dense'), *comparisons]:
        if first in frame and second in frame:
            stats[f'{first} minus {second}'] = summarize((frame[first] - frame[second]).to_numpy())
    if {'adapted_joint', 'adapted_outcome', 'frozen_joint', 'frozen_outcome'} <= set(frame):
        interaction = (frame.adapted_joint - frame.adapted_outcome) - (frame.frozen_joint - frame.frozen_outcome)
        stats['adaptation by future supervision'] = summarize(interaction.to_numpy())
    return dict(families=len(frame), scores=stats)


def summarize_groups(families, rng, comparisons=()):
    return {f'{band}/{metric}': intervals(frame.droplevel(['band', 'metric']).dropna(axis=1), rng, comparisons)
            for (band, metric), frame in families.groupby(level=['band', 'metric'])}


def evaluate(manifest, models, split, output, enrollment=None, comparisons=(), actor_batch_size=128):
    all_rows = read_rows(manifest)
    validate_records(all_rows, with_targets=False)
    rows = [row for row in all_rows if row['split'] == split]
    validate_inputs(rows, models, comparisons)
    measurements, applied = [], []
    rng = np.random.default_rng(904)
    for row in rows:
        if not row['spans']:
            continue
        credits = credits_for_path(row, models)
        actor = row['split'] == 'actor'
        active = row.get('group_std', row.get('group_reward_std', 1)) != 0 and row.get('importance', 1) != 0
        for band, gaps in contrasts(row, credits):
            bands = [band, 'pairs'] if band in ('adjacent', 'separated') else [band, 'individual_spans']
            scores = choice_and_size(gaps, True)
            for (arm, metric), value in scores.items():
                for group in bands:
                    measurements.append((row['family'], row['trajectory'], group, arm, metric, value))
                if 'pairs' in bands and metric == 'choice_pp':
                    measurements.append((row['family'], row['trajectory'], 'pairs_after_group_mask',
                                         arm, metric, value * active))
        if actor:
            for arm, value in applied_alignment(row, credits, actor_batch_size).items():
                applied.append((row['seed'], row['family'], arm, value))
    data = pd.DataFrame(measurements, columns=['family', 'trajectory', 'band', 'arm', 'metric', 'value'])
    per_path = data.groupby(['family', 'trajectory', 'band', 'metric', 'arm']).value.mean()
    families = per_path.groupby(['band', 'metric', 'family', 'arm']).mean().unstack('arm')
    report = dict(split=split, rollouts=len(rows), enrolled_families=len({r['family'] for r in rows}),
                  rollouts_with_pairs=sum(len(r['spans']) >= 2 for r in rows),
                  metrics=summarize_groups(families, rng, comparisons),
                  weighting='Average comparisons within rollout, rollouts within family, and then families equally. The group-masked comparison assigns zero gain when the recorded group cannot update. Actor loss alignment also uses token lengths and recorded importance weights.')
    if enrollment is not None:
        members = pd.read_parquet(enrollment).set_index('family')
        members.index = members.index.astype(str)
        assert members.index.is_unique and all(str(r['family']) in members.index for r in rows)
        core = families.loc[families.index.get_level_values('band').isin(
            ['pairs', 'individual_spans', 'pairs_after_group_mask'])]
        report['subgroups'] = {}
        for column in ('source', 'category', 'subject'):
            if column not in members:
                continue
            for value, group in members.groupby(column):
                mask = core.index.get_level_values('family').astype(str).isin(group.index)
                report['subgroups'][f'{column}/{value}'] = summarize_groups(core.loc[mask], rng, comparisons)
    if applied:
        report['actor_loss_batch_size'] = actor_batch_size
        coeff = pd.DataFrame(applied, columns=['seed', 'family', 'arm', 'value'])
        report['actor_loss_alignment'] = {str(seed): frame.groupby('arm').value.sum().to_dict()
                                          for seed, frame in coeff.groupby('seed')}
        report['actor_family_alignment'] = intervals(coeff.groupby(['family', 'arm']).value.sum().unstack(), rng, comparisons)
    output.mkdir(parents=True, exist_ok=False)
    members = per_path.index.to_frame(index=False)[['family', 'trajectory', 'band']].drop_duplicates()
    members.to_parquet(output / 'band_members.parquet', index=False)
    families.to_parquet(output / 'families.parquet')
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['metrics'].get('pairs/choice_pp', {}), flush=True)
    return report


def validate_grading(site):
    """Check optional archived draw evidence; counts-only panels remain supported."""
    for half in ('a', 'b'):
        draws, correct = site[f'draws_{half}'], site[f'correct_{half}']
        counts = all(type(x) is int or (type(x) is float and x.is_integer()) for x in (draws, correct))
        if not counts or not (draws > 0 and 0 <= correct <= draws):
            raise ValueError('Each boundary needs two nonempty valid grading halves')
    draws = site['draws_a'] + site['draws_b']
    correct = site['correct_a'] + site['correct_b']
    if site.get('draws', draws) != draws or site.get('correct', correct) != correct:
        raise ValueError('Boundary aggregate counts differ from grading halves')
    if 'seeds' in site:
        seeds = site['seeds']
        if len(seeds) != draws or len(set(seeds)) != len(seeds):
            raise ValueError('Boundary seeds must be unique and match grading draw counts')
    if 'outcomes' in site:
        outcomes = site['outcomes']
        if len(outcomes) != draws or any(value not in (0, 1) for value in outcomes):
            raise ValueError('Boundary outcomes must be binary and match grading draw counts')
        # Archived graders store draw order: the first draws_a outcomes form half a.
        middle = int(site['draws_a'])
        if (sum(outcomes[:middle]), sum(outcomes[middle:])) != (site['correct_a'], site['correct_b']):
            raise ValueError('Boundary outcomes differ from grading half counts')


def validate_inputs(rows, models, comparisons=()):
    if not rows or not any(row['spans'] for row in rows):
        raise ValueError('Selected split has no paragraph spans')
    trajectories = [row['trajectory'] for row in rows]
    if len(set(trajectories)) != len(rows):
        raise ValueError('Manifest trajectory identities must be unique')
    if not models or {'a', 'b', 'dense', 'equal', 'reference'} & models.keys():
        raise ValueError('Supply models with names distinct from reference arms')
    for first, second in comparisons:
        if first not in models or second not in models:
            raise ValueError(f'Comparison names absent from models: {first}, {second}')
    for row in rows:
        length = row.get('loss_end', row.get('factual_end', len(row['response_ids'])))
        # Reference panels retain the full factual horizon but store only queried prefixes.
        if type(length) is not int or length <= 0:
            raise ValueError('Scoring terminal end must be a positive integer')
        if 'loss_end' in row and length > len(row['response_ids']):
            raise ValueError('Scoring terminal end must lie within the response')
        ends = [site['end'] for site in row['boundaries']]
        minimum = 0 if row['prompt_ids'] else 1
        if any(type(end) is not int or not minimum <= end <= length for end in ends):
            raise ValueError('Scoring boundaries must lie within the terminal end')
        previous = 0
        for before, after in row['spans']:
            if not previous <= before < after <= length:
                raise ValueError('Spans must be ordered and nonoverlapping')
            previous = after
        if len(set(ends)) != len(ends):
            raise ValueError('Duplicate manifest boundary')
        for site in row['boundaries']:
            validate_grading(site)
        if any(end not in ends for span in row['spans'] for end in span):
            raise ValueError('Span endpoint missing from manifest boundaries')
        for name, predictions in models.items():
            families = getattr(predictions, 'families', {})
            if any(families.get((row['trajectory'], end), row['family']) != row['family']
                   for end in ends):
                raise ValueError(f'Prediction family differs from manifest for {name}')
            if any(not np.isfinite(predictions.get((row['trajectory'], end), 0)) or
                   not 0 <= predictions.get((row['trajectory'], end), 0) <= 1 for end in ends):
                raise ValueError('Predicted values must be finite probabilities')
            missing = [(row['trajectory'], end) for end in ends
                       if (row['trajectory'], end) not in predictions]
            if missing:
                raise ValueError(f'Missing predictions for {name}: {missing[:3]}')


def remap_predictions(predictions, mapping, panel):
    """Resolve saved blind-query aliases back to a named evaluation panel."""
    result = PredictionMap()
    for row in mapping:
        if row['panel'] != panel:
            continue
        for end in row['ends']:
            key = row['trajectory'], int(end)
            source = row['replay_trajectory'], int(end)
            if key in result:
                raise ValueError(f'Duplicate mapped endpoint: {key}')
            if source not in predictions:
                raise ValueError(f'Missing replay prediction: {source}')
            family = getattr(predictions, 'families', {}).get(source)
            # Blind queries deliberately hide family identity; the alias restores it.
            result[key] = predictions[source]
            if 'family' in row or family is not None:
                result.families[key] = row.get('family', family)
    if not result:
        raise ValueError(f'No mapped endpoints for panel {panel}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', required=True)
    parser.add_argument('--actor-batch-size', type=int, default=128,
                        help='Recorded GRPO loss batch denominator (archived batches: 128)')
    parser.add_argument('--enrollment', type=Path)
    parser.add_argument('--mapping', type=Path, help='Optional blind-query alias JSONL')
    parser.add_argument('--panel', help='Panel name in --mapping')
    parser.add_argument('--model', nargs=2, action='append', required=True,
                        metavar=('NAME', 'PREDICTIONS'))
    parser.add_argument('--compare', nargs=2, action='append', default=[],
                        metavar=('FIRST', 'SECOND'))
    args = parser.parse_args(argv)
    names = [name for name, _ in args.model]
    if len(set(names)) != len(names):
        parser.error('Model names must be unique')
    if bool(args.mapping) != bool(args.panel):
        parser.error('--mapping and --panel must be supplied together')
    models = {arm: predicted_map(path) for arm, path in args.model}
    if args.mapping:
        mapping = read_rows(args.mapping)
        models = {name: remap_predictions(values, mapping, args.panel)
                  for name, values in models.items()}
    evaluate(args.manifest, models, args.split, args.output, args.enrollment, args.compare, args.actor_batch_size)


if __name__ == '__main__':
    main()
