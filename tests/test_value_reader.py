"""CPU contract checks for prefix isolation, targets and checkpoint restoration."""
import copy

import pytest
import torch
from torch import nn

from shape_rl.value_reader import (
    NativeEncoder, NativeParagraphReader, boundary_spec, future_boundary_mask,
    load_reader, local_contrasts, predict_record, prepare_transitions,
    record_loss, task_support, trainable_state,
)


class CausalBlock(nn.Module):
    block_type = 'full_attention'
    hidden_size = 4

    def __init__(self):
        super().__init__()
        self.self_attn = nn.Sequential(nn.Linear(4, 4))
        self.mlp = nn.Sequential(nn.Linear(4, 4))

    def forward(self, hidden, **kwargs):
        return self.mlp(self.self_attn(hidden).cumsum(1))


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([CausalBlock()])
        self.seen = []

    def forward(self, input_ids, use_cache=False):
        self.seen.append(input_ids.tolist())
        return self.layers[0](self.embed_tokens(input_ids))


def query():
    return dict(family='question', trajectory='path', prompt_ids=[1, 2],
                response_ids=[3, 4, 5, 6, 7], boundaries=[dict(end=2), dict(end=4)])


def training_record():
    row = query()
    row.update(split='train', factual_grade=1, factual_end=5, spans=[[1, 2], [2, 4]],
               boundaries=[dict(end=1, correct=0, draws=4),
                           dict(end=2, correct=1, draws=4),
                           dict(end=4, correct=3, draws=4)])
    return row


def test_prefix_scoring_ignores_suffix_labels_and_terminal():
    model = LanguageModel()
    encoder = NativeEncoder(model)
    row = query()
    encoded = encoder.encode(row, with_targets=False)
    reader = NativeParagraphReader(encoder.block, adapted=True, split_heads=True)
    reader.check_native(encoded)
    predictions = predict_record(reader, encoded, row, include_terminal=False)
    assert model.seen == [[[1, 2, 3, 4, 5, 6]]]
    assert [item['end'] for item in predictions] == [2, 4]
    assert not encoded['future_mask'].any()
    assert not encoded['future_targets'].any()

    changed = copy.deepcopy(row)
    changed.update(response_ids=[3, 4, 5, 6, 15, 15], factual_grade=0,
                   factual_end=6, first_answer_start=1)
    assert encoder.encode(changed, with_targets=False) is encoded
    assert len(model.seen) == 1


def test_future_window_stops_before_first_answer():
    row = training_record()
    row['response_ids'] = [1] * 300
    row['boundaries'] = [dict(end=71), dict(end=72)]
    row.update(first_answer_start=200, factual_end=300)
    assert future_boundary_mask(row) == [True, False, False]
    row['first_answer_start'] = None
    assert future_boundary_mask(row) == [True, True, False]


def test_terminal_anchor_and_signed_contrasts():
    row = training_record()
    ends, targets = boundary_spec(row)
    assert ends == [1, 2, 4, 5]
    assert targets == [0, .25, .75, 1]
    contrast = local_contrasts(torch.tensor(targets), ends, row['spans'])
    torch.testing.assert_close(contrast, torch.tensor([-.25]))


def test_terminal_mask_preserves_endpoint_denominator():
    row = training_record()
    encoder = NativeEncoder(LanguageModel())
    reader = NativeParagraphReader(encoder.block, adapted=False, split_heads=True)
    encoded = encoder.encode(row)
    components, _ = record_loss(reader, encoded, row, return_components=True,
                                live_endpoints_only=True)
    values = predict_record(reader, encoded, row)
    expected = sum((item['value'] - target) ** 2
                   for item, target in zip(values[:3], [0, .25, .75])) / 4
    assert float(components['endpoint'].detach()) == pytest.approx(expected)
    components['endpoint'].backward()
    assert reader.shared[0].weight.grad is not None
    assert reader.future_shared[0].weight.grad is None
    assert reader.future.weight.grad is None


@pytest.mark.parametrize('split_heads', [False, True])
@pytest.mark.parametrize('adapted', [False, True])
def test_checkpoint_restores_archived_parameter_schema(tmp_path, adapted, split_heads):
    encoder = NativeEncoder(LanguageModel())
    encoder.model_source = '/original/model'
    reader = NativeParagraphReader(encoder.block, adapted=adapted, split_heads=split_heads)
    state = trainable_state(reader)
    checkpoint = dict(state=state, adapted=adapted, rank=8, seed=17,
                      block_index=0, native_model_source=encoder.model_source)
    if split_heads:
        checkpoint['split_heads'] = True
    path = tmp_path / 'reader-epoch4.pt'
    torch.save(checkpoint, path)
    restored = load_reader(encoder, path)
    for key, tensor in state.items():
        torch.testing.assert_close(restored.state_dict()[key], tensor)
    encoder.model_source = '/different/model'
    with pytest.raises(ValueError, match='source paths differ'):
        load_reader(encoder, path)


def test_task_weights_average_eligible_families_then_paths():
    rows = [training_record() for _ in range(3)]
    for i, row in enumerate(rows):
        row.update(family='a' if i < 2 else 'b', trajectory=str(i))
    weights, support = task_support(rows, None, metadata_only=True)
    assert weights[('a', '0')]['paragraph'] == .75
    assert weights[('b', '2')]['paragraph'] == 1.5
    assert support['future'] == dict(families=0, paths=0)


def test_transition_weight_retains_zero_live_parents():
    evidence = [dict(draw=i, seed=i, reward=int(i == 0)) for i in range(6)]
    parent = dict(family='a', split='train', parent_id='p', parent_draws=6,
                  parent_ids=[2], parent_end=1, prompt_ids=[1], evidence=evidence,
                  pooled_delta=1., children=[dict(draw=0, seed=0, reward=1,
                  target_delta=1., transition_id='edge', suffix_ids=[3], child_end=2)])
    empty = dict(parent, parent_id='empty', children=[])
    prepared = prepare_transitions([parent, empty])
    assert prepared['records'][0]['edge_weight'] == 1 / 12
    assert prepared['support']['zero_live_parents'] == 1
    assert prepared['records'][0]['target_delta'] == 1


def test_fit_and_prefix_cli(tmp_path, monkeypatch):
    import json
    from shape_rl import value_reader

    model = LanguageModel()
    encoder = NativeEncoder(model)
    model_path = tmp_path / 'model'
    encoder.model_source = str(model_path.resolve())
    train = training_record()
    dev = dict(train, family='dev', trajectory='dev', split='dev', prompt_ids=[8, 9])
    fit_output = tmp_path / 'fit'
    _, report = value_reader.fit_reader(encoder, [train, dev], fit_output,
                                        adapted=True, split_heads=True, epochs=1)
    assert report['native_check']['max_abs'] == 0
    assert (fit_output / 'reader.pt').is_file()

    class ModelWrapper:
        class Inner:
            language_model = model
        model = Inner()

    monkeypatch.setattr(value_reader, 'load_native_model', lambda *args: ModelWrapper())
    manifest = tmp_path / 'queries.jsonl'
    root = dict(query(), trajectory='root', response_ids=[], boundaries=[dict(end=0)])
    manifest.write_text(json.dumps(query()) + '\n' + json.dumps(root) + '\n')
    destination = tmp_path / 'score'
    value_reader.score_main(['--manifest', str(manifest), '--model', str(model_path),
                             '--checkpoint', str(fit_output / 'reader.pt'),
                             '--output', str(destination), '--device', 'cpu'])
    predictions = [json.loads(line) for line in
                   (destination / 'predictions.jsonl').read_text().splitlines()]
    assert [row['end'] for row in predictions] == [2, 4, 0]
    assert all(0 <= row['value'] <= 1 for row in predictions)


def test_split_identity_and_endpoint_guards():
    from shape_rl.value_reader import validate_record, validate_records
    train = training_record()
    heldout = dict(train, trajectory='different-id', split='dev')
    with pytest.raises(ValueError, match='across splits'):
        validate_records([train, heldout])
    with pytest.raises(ValueError, match='Duplicate trajectory'):
        validate_records([train, dict(train, prompt_ids=[7])])
    heldout['prompt_ids'] = [7]
    with pytest.raises(ValueError, match='unseen-family'):
        validate_records([train, heldout], unseen_splits=('dev',))
    validate_records([train, heldout])  # Known-family panels may contain different paths.
    for end in (-1, 6, 1.5):
        bad = dict(train, boundaries=[dict(end=end)])
        with pytest.raises(ValueError, match='Boundary ends'):
            validate_record(bad, with_targets=False)
    with pytest.raises(ValueError, match='Terminal end'):
        validate_record(dict(train, factual_end=6))
    with pytest.raises(ValueError, match='Duplicate manifest boundary'):
        validate_record(dict(train, boundaries=train['boundaries'] * 2))


def test_substitution_cannot_reuse_heldout_path():
    from shape_rl.value_reader import prepare_epoch_substitutions
    train = training_record()
    dev = dict(train, trajectory='dev', family='dev', split='dev', response_ids=[3, 4, 5, 6, 8])
    replacement = dict(dev, trajectory='new-train', family=train['family'], split='train')
    entries = [dict(epoch=2, slot_trajectory=train['trajectory'], record=replacement)]
    with pytest.raises(ValueError, match='across splits'):
        prepare_epoch_substitutions(entries, [train, dev], epochs=2)


@pytest.mark.parametrize('response', [[], [3, 4, 5]])
def test_root_scoring_uses_only_last_prompt_state(response):
    row = dict(query(), response_ids=response, boundaries=[dict(end=0)])
    model = LanguageModel()
    encoder = NativeEncoder(model)
    reader = NativeParagraphReader(encoder.block, adapted=False)
    encoded = encoder.encode(row, with_targets=False)
    values = predict_record(reader, encoded, row, include_terminal=False)
    assert model.seen == [[[1, 2]]]
    assert encoded['hidden'].shape[1] == 2
    assert [value['end'] for value in values] == [0]
    index = torch.tensor([1])
    expected, _ = reader(encoded['hidden'], encoded['kwargs'], index)
    assert values[0]['value'] == pytest.approx(float(expected.detach()[0]))
    assert not encoded['future_mask'].any()


def test_root_requires_a_preceding_prompt_state():
    from shape_rl.value_reader import validate_record
    row = dict(query(), prompt_ids=[], boundaries=[dict(end=0)])
    with pytest.raises(ValueError, match='Boundary ends'):
        validate_record(row, with_targets=False)
    with pytest.raises(ValueError, match='Boundary ends'):
        validate_record(dict(row, response_ids=[]), with_targets=False)


def test_first_chunk_delta_uses_root_value():
    from shape_rl.value_reader import validate_record
    row = dict(training_record(), spans=[[0, 2], [2, 4]], boundaries=[
        dict(end=0, correct=1, draws=4), dict(end=2, correct=3, draws=4),
        dict(end=4, correct=2, draws=4)])
    validate_record(row)
    ends, targets = boundary_spec(row)
    assert ends == [0, 2, 4, 5]
    # First chunk increases value by .5; second decreases it by .25.
    torch.testing.assert_close(local_contrasts(torch.tensor(targets), ends, row['spans']),
                               torch.tensor([.75]))
