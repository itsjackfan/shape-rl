"""Regression checks for independent grading halves and balanced aggregation."""
import json

import numpy as np
import pandas as pd
import pytest

from shape_rl.paragraph_scores import (
    applied_alignment, choice_and_size, credits_for_path, evaluate, predicted_map,
    remap_predictions, validate_inputs,
)


def record(trajectory='one', family='a'):
    return dict(trajectory=trajectory, family=family, split='test', prompt_ids=[2], response_ids=[1] * 6,
                spans=[[1, 2], [2, 4]], boundaries=[
                    dict(end=1, correct_a=0, draws_a=2, correct_b=0, draws_b=2),
                    dict(end=2, correct_a=1, draws_a=2, correct_b=2, draws_b=2),
                    dict(end=4, correct_a=2, draws_a=2, correct_b=1, draws_b=2)])


def test_credits_preserve_independent_halves_and_signed_size():
    row = record()
    credits = credits_for_path(row, {'reader': {('one', 1): .1, ('one', 2): .4,
                                               ('one', 4): .6}})
    np.testing.assert_allclose(credits['reader'], [.3, .2])
    np.testing.assert_allclose(credits['a'], [.5, .5])
    np.testing.assert_allclose(credits['b'], [1., -.5])
    result = choice_and_size({'reader': .1, 'a': 0., 'b': 1.5}, True)
    assert result['reader', 'choice_pp'] == 37.5
    assert result['reader', 'gap_error_reduction'] == pytest.approx(.14)
    assert result['reference', 'reproducible_gap_squared'] == 0
    assert result['dense', 'choice_pp'] == 0


def test_paths_then_families_have_equal_weight(tmp_path):
    rows = [record('a1', 'a'), record('a2', 'a'), record('b1', 'b')]
    predictions = {}
    for row, values in zip(rows, ([0., 1., 1.], [0., 1., 1.], [0., 0., 1.])):
        predictions.update({(row['trajectory'], end): value
                            for end, value in zip([1, 2, 4], values)})
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    report = evaluate(manifest, {'reader': predictions}, 'test', tmp_path / 'scores')
    result = report['metrics']['pairs/choice_pp']
    assert result['families'] == 2
    assert result['scores']['reader']['mean'] == 0


def test_alignment_uses_width_importance_group_scale_and_batch_denominator():
    row = dict(record(), loss_end=6, importance=2., group_std=1.)
    credits = {'a': np.array([.5, -.5]), 'b': np.array([1., 0.]),
               'reader': np.array([.25, -.25])}
    result = applied_alignment(row, credits)
    widths = np.array([1, 2])
    centered = {k: (v - np.average(v, weights=widths)) / 1.0001
                for k, v in credits.items()}
    reference = (centered['a'] + centered['b']) / 2
    expected = np.sum(widths * 2 / 6 / 128 * centered['reader'] * reference)
    assert result['reader'] == pytest.approx(expected)
    row['group_std'] = 0.
    assert applied_alignment(row, credits)['reader'] == 0


def test_duplicate_missing_and_invalid_predictions_fail(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    item = dict(trajectory='one', end=1, value=.5)
    path.write_text((json.dumps(item) + '\n') * 2)
    with pytest.raises(ValueError, match='Duplicate prediction'):
        predicted_map(path)
    with pytest.raises(ValueError, match='Missing predictions'):
        validate_inputs([record()], {'reader': {}})
    with pytest.raises(ValueError, match='identities must be unique'):
        validate_inputs([record(), record()], {'reader': {}})
    path.write_text(json.dumps(dict(item, value=float('nan'))) + '\n')
    with pytest.raises(ValueError, match='finite probabilities'):
        predicted_map(path)


def test_alias_mapping_requires_unique_complete_endpoints():
    mapping = [dict(panel='different', trajectory='one', replay_trajectory='query', ends=[1, 2])]
    predictions = {('query', 1): .25, ('query', 2): .75}
    assert remap_predictions(predictions, mapping, 'different') == {('one', 1): .25, ('one', 2): .75}
    with pytest.raises(ValueError, match='Duplicate mapped endpoint'):
        remap_predictions(predictions, mapping * 2, 'different')
    with pytest.raises(ValueError, match='Missing replay prediction'):
        remap_predictions({('query', 1): .25}, mapping, 'different')


def test_prediction_family_is_checked_after_loading_and_aliasing(tmp_path):
    path = tmp_path / 'values.jsonl'
    rows = [dict(family='wrong', trajectory='one', end=end, value=.5) for end in (1, 2, 4)]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    predictions = predicted_map(path)
    with pytest.raises(ValueError, match='family differs'):
        validate_inputs([record()], {'reader': predictions})
    mapping = [dict(family='a', panel='different', trajectory='other',
                    replay_trajectory='one', ends=[1, 2, 4])]
    remapped = remap_predictions(predictions, mapping, 'different')
    validate_inputs([record('other')], {'reader': remapped})
    with pytest.raises(ValueError, match='family differs'):
        validate_inputs([record('other', family='different-family')], {'reader': remapped})


def test_reversed_spans_and_terminal_ranges_are_rejected():
    row = record()
    predictions = {'reader': {('one', end): .5 for end in (1, 2, 4)}}
    with pytest.raises(ValueError, match='ordered and nonoverlapping'):
        validate_inputs([dict(row, spans=list(reversed(row['spans'])))], predictions)
    with pytest.raises(ValueError, match='terminal end'):
        validate_inputs([dict(row, loss_end=7)], predictions)
    with pytest.raises(ValueError, match='terminal end'):
        validate_inputs([dict(row, loss_end=3)], predictions)


def test_actor_batch_denominator_is_explicit_and_checked():
    row = dict(record(), loss_end=6, importance=2., group_std=1.)
    credits = {'a': np.array([.5, -.5]), 'b': np.array([1., 0.]),
               'reader': np.array([.25, -.25])}
    a = applied_alignment(row, credits, batch_size=128)['reader']
    assert applied_alignment(row, credits, batch_size=64)['reader'] == pytest.approx(2 * a)
    with pytest.raises(ValueError, match='positive integer'):
        applied_alignment(row, credits, batch_size=0)
    with pytest.raises(ValueError, match='batch sizes differ'):
        applied_alignment(dict(row, loss_batch_size=64), credits, batch_size=128)


def test_reference_horizon_can_extend_beyond_stored_query_prefix():
    row = dict(record(), factual_end=9)
    predictions = {'reader': {('one', end): .5 for end in (1, 2, 4)}}
    validate_inputs([row], predictions)
    with pytest.raises(ValueError, match='terminal end'):
        validate_inputs([dict(row, factual_end=3)], predictions)


def test_equal_predicted_values_give_coin_flip_credit():
    tied = choice_and_size({'reader': 0., 'a': 1., 'b': 1.}, True)
    assert tied['reader', 'choice_pp'] == 0
    assert tied['dense', 'choice_pp'] == 50
    equal_reference = choice_and_size({'reader': .5, 'a': 1., 'b': -1.}, True)
    assert equal_reference['reader', 'choice_pp'] == 0
    assert equal_reference['reader', 'gap_error_reduction'] == -.25


def test_first_chunk_scoring_accepts_root_and_rejects_missing_context(tmp_path):
    row = record()
    row['boundaries'][0]['end'] = 0
    row['spans'][0][0] = 0
    path = tmp_path / 'values.jsonl'
    values = [dict(family='a', trajectory='one', end=end, value=value)
              for end, value in [(0, .2), (2, .7), (4, .5)]]
    path.write_text(''.join(json.dumps(item) + '\n' for item in values))
    predictions = predicted_map(path)
    validate_inputs([row], {'reader': predictions})
    credits = credits_for_path(row, {'reader': predictions})
    np.testing.assert_allclose(credits['reader'], [.5, -.2])
    with pytest.raises(ValueError, match='boundaries'):
        validate_inputs([dict(row, prompt_ids=[])], {'reader': predictions})
    values[0]['end'] = -1
    path.write_text(''.join(json.dumps(item) + '\n' for item in values))
    with pytest.raises(ValueError, match='nonnegative'):
        predicted_map(path)


def test_cli_records_only_contributing_band_members(tmp_path):
    from shape_rl.paragraph_scores import main

    adjacent = record('a1', 'a')
    single = dict(record('a2', 'a'), spans=[[1, 2]])
    separated = record('b1', 'b')
    separated['boundaries'].append(dict(separated['boundaries'][-1], end=5))
    separated['spans'] = [[1, 2], [4, 5]]
    empty = dict(record('empty', 'c'), spans=[], boundaries=[])
    other = dict(record('other', 'other'), split='dev', prompt_ids=[3])
    rows = [adjacent, single, separated, empty, other]
    for row in rows:
        for site in row['boundaries']:
            site.update(draws=4, correct=site['correct_a'] + site['correct_b'], seeds=[1, 2, 3, 4],
                        outcomes=([1] * site['correct_a'] + [0] * (2 - site['correct_a'])
                                  + [1] * site['correct_b'] + [0] * (2 - site['correct_b'])))
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    values = {'a1': [0., 1., 1.], 'a2': [1., 0., 1.],
              'b1': [0., 0., 0., 1.], 'empty': [], 'other': [0., 1., 1.]}
    predictions = [dict(family=row['family'], trajectory=row['trajectory'], end=site['end'], value=value)
                   for row in rows for site, value in zip(row['boundaries'], values[row['trajectory']])]
    prediction_file = tmp_path / 'predictions.jsonl'
    prediction_file.write_text(''.join(json.dumps(row) + '\n' for row in predictions))
    output = tmp_path / 'scores'
    main([str(manifest), str(output), '--split', 'test',
          '--model', 'reader', str(prediction_file), '--model', 'control', str(prediction_file),
          '--compare', 'reader', 'control'])

    members = pd.read_parquet(output / 'band_members.parquet')
    expected = {
        'a1': {'adjacent', 'pairs', 'pairs_after_group_mask', 'early', 'middle', 'individual_spans'},
        'a2': {'early', 'individual_spans'},
        'b1': {'separated', 'pairs', 'pairs_after_group_mask', 'early', 'late', 'individual_spans'},
    }
    assert list(members.columns) == ['family', 'trajectory', 'band']
    assert not members.duplicated().any()
    assert set(members.trajectory) == set(expected)
    for trajectory, bands in expected.items():
        selected = members.loc[members.trajectory == trajectory]
        assert set(selected.band) == bands
        assert set(selected.family) == {trajectory[0]}
    report = json.loads((output / 'results.json').read_text())
    assert report['rollouts'] == 4
    assert report['enrolled_families'] == 3
    for metric, result in report['metrics'].items():
        band = metric.split('/')[0]
        assert result['families'] == members.loc[members.band == band].family.nunique()
    pairs = report['metrics']['pairs/choice_pp']['scores']
    assert pairs['reader']['mean'] == 0
    assert pairs['reader minus control'] == dict(mean=0., lo=0., hi=0.)


@pytest.mark.parametrize('change,message', [
    ({'seeds': [1, 2, 3, 3]}, 'seeds must be unique'),
    ({'seeds': [1, 2, 3]}, 'match grading draw counts'),
    ({'correct': 2}, 'aggregate counts'),
    ({'draws': 5}, 'aggregate counts'),
    ({'draws_a': 1.5}, 'valid grading halves'),
    ({'correct_b': .5}, 'valid grading halves'),
    ({'outcomes': [1, 0, 0]}, 'match grading draw counts'),
    ({'outcomes': [1, 0, 0, .5]}, 'must be binary'),
    ({'outcomes': [0, 0, 1, 0]}, 'grading half counts'),
])
def test_optional_grading_evidence_must_match_halves(change, message):
    row = record()
    row['boundaries'][0].update(correct_a=1, correct_b=0, draws=4, correct=1,
                                seeds=[1, 2, 3, 4], outcomes=[1, 0, 0, 0])
    predictions = {'reader': {('one', end): .5 for end in (1, 2, 4)}}
    validate_inputs([row], predictions)
    row['boundaries'][0].update(change)
    with pytest.raises(ValueError, match=message):
        validate_inputs([row], predictions)
