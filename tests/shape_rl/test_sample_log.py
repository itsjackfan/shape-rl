"""Sample records preserve token credit and align it with each logged response."""
import json
from collections import defaultdict, deque
from types import SimpleNamespace

import pytest
import torch

from shape_rl import branches
from shape_rl.advantage import ConservedStep, SampledStep, group_relative
from shape_rl.trainer import GRPOTrainer, ShapeTrainer


def trainer_for_samples(tmp_path, monkeypatch, estimator, size=2):
    trainer = object.__new__(ShapeTrainer)
    trainer.estimator = estimator
    trainer.sampled_credit = getattr(estimator, 'samples_policy', False)
    trainer.diag = {'samples_every': 1}
    trainer.model = SimpleNamespace(training=True)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.args = SimpleNamespace(output_dir=tmp_path, seed=7)
    trainer.num_generations = trainer.num_generations_eval = 2
    trainer.accelerator = SimpleNamespace(
        process_index=0, num_processes=1, is_main_process=True, device='cpu', gather=lambda value: value)
    trainer.flop_model = None
    trainer._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
    trainer._logs = {name: deque(maxlen=size) for name in ('prompt', 'completion', 'advantages')}
    trainer._logs['rewards'] = {'correctness': deque(maxlen=size)}
    monkeypatch.setattr(GRPOTrainer, 'log', lambda *args: None)
    monkeypatch.setattr('shape_rl.trainer.gather_object', lambda rows: rows)
    return trainer


def record_batch(trainer, prefix, plain):
    count = len(plain)
    trainer._logs['prompt'].extend(f'{prefix}-prompt-{i}' for i in range(count))
    trainer._logs['completion'].extend(f'{prefix}-completion-{i}' for i in range(count))
    trainer._logs['advantages'].extend(plain.tolist())
    trainer._logs['rewards']['correctness'].extend(range(count))


def read_samples(trainer):
    trainer.log({})
    path = trainer.args.output_dir / 'samples' / f'step_{trainer.state.global_step:05d}.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_reader_samples_preserve_equal_prefix_weights_window_and_mask(tmp_path, monkeypatch):
    reader = ConservedStep('', '', weight=.5, window=600)
    monkeypatch.setattr(reader, '_read', lambda *args: [{0: .25, 256: .5, 512: .75, 768: 1.}] * 2)
    trainer = trainer_for_samples(tmp_path, monkeypatch, reader)
    rewards = torch.tensor([0., 1.])
    plain = group_relative(rewards, 2)
    mask = torch.ones(2, 900)
    mask[:, 820:] = 0
    tools = torch.ones_like(mask)
    tools[:, 400:410] = 0
    out = dict(advantages=plain, completion_mask=mask, tool_mask=tools,
               completion_ids=torch.ones_like(mask, dtype=torch.long),
               prompt_ids=torch.ones(2, 1, dtype=torch.long), prompt_mask=torch.ones(2, 1))
    record_batch(trainer, 'reader', plain)
    advantages = trainer._estimate('train', out, rewards, [{'first_box': (800, 820, '1')}] * 2)
    rows = read_samples(trainer)
    expected = [[0, 200], [200, 256], [256, 400], [410, 512], [512, 768], [768, 800], [800, 820]]
    for i, row in enumerate(rows):
        assert row['stretch_bounds'] == expected
        assert row['stretch_weights'][1] == row['stretch_weights'][2]
        for (begin, end), weight in zip(row['stretch_bounds'], row['stretch_weights'], strict=True):
            assert torch.equal(advantages[i, begin:end], torch.full((end - begin,), weight))
        assert row['advantage'] == pytest.approx(float(plain[i]), abs=1e-5)
        assert row['correctness'] == i


def test_sampled_samples_keep_unequal_boundaries_across_forwards_and_eval(tmp_path, monkeypatch):
    estimator = SampledStep('td', 1., 2, 2, 3, False, diagnostic_updates=[])
    trainer = trainer_for_samples(tmp_path, monkeypatch, estimator, size=3)
    trainer.vllm_generation = trainer.first_box = None
    trainer._gen_lengths_n = torch.tensor([8, 8])
    monkeypatch.setattr(branches, 'credit_positions', lambda *args: ([[2, 5], [2, 5]], 0))
    halves = ([{2: .5, 5: .5}] * 2, [{2: .5, 5: .5}] * 2)
    monkeypatch.setattr(branches, 'sample_values', lambda *args: (halves, [], (0,) * 8, 0.))
    rewards = torch.tensor([0., 1.])
    plain = group_relative(rewards, 2)
    out = dict(advantages=plain, completion_mask=torch.ones(2, 8), tool_mask=torch.ones(2, 8),
               completion_ids=torch.ones(2, 8, dtype=torch.long), importance_sampling_ratio=torch.ones(2, 1),
               prompt_ids=torch.ones(2, 1, dtype=torch.long), prompt_mask=torch.ones(2, 1))
    inputs = [{'first_box': (7, 8, '1'), 'prompt_id': 'p', 'answer': '1'}] * 2
    for prefix, mode in (('first', 'train'), ('validation', 'eval'), ('latest', 'train')):
        record_batch(trainer, prefix, plain)
        trainer._estimate(mode, out, rewards, inputs)
    rows = read_samples(trainer)
    assert [row['prompt'] for row in rows] == ['validation-prompt-1', 'latest-prompt-0', 'latest-prompt-1']
    assert all(row['stretch_bounds'] == [[0, 2], [2, 5], [5, 8]] for row in rows)
    assert all(row['stretch_weights'][:2] == [0., 0.] for row in rows)
    assert rows[0]['stretch_weights'][-1] > 0
    assert rows[1]['stretch_weights'][-1] < 0
    assert rows[2]['stretch_weights'][-1] > 0


def test_scalar_samples_gather_rows_in_rank_order_and_roll_over(tmp_path, monkeypatch):
    trainer = trainer_for_samples(tmp_path, monkeypatch, None, size=3)
    trainer._scoring = False
    trainer._n_scoring = 0
    trainer._repr_collect = False
    trainer._flops_local = 0.
    trainer.flop_model = SimpleNamespace(forward=lambda lengths: 0.)
    trainer._gen_lengths_n = torch.tensor([3])
    trainer._rewards_NF = torch.tensor([[0.], [1.]])
    trainer.reward_weights = torch.ones(1)
    trainer.reward_func_names = ['correctness']
    trainer.accelerator.process_index = 1
    trainer.accelerator.num_processes = 2
    remote = dict(stretch_bounds=[(0, 1)], stretch_weights=[-1.])
    monkeypatch.setattr('shape_rl.trainer.gather_object', lambda rows: [remote, *rows])
    out = dict(advantages=torch.tensor([1.]), completion_mask=torch.tensor([[1, 1, 1, 0]]),
               prompt_mask=torch.ones(1, 1))
    def score(self, inputs):
        record_batch(self, inputs[0], torch.tensor([-1., 1.]))
        return out
    monkeypatch.setattr(GRPOTrainer, '_generate_and_score_completions', score)
    trainer._score_round(['first'])
    trainer._score_round(['refill'])
    rows = read_samples(trainer)
    assert [row['prompt'] for row in rows] == ['first-prompt-1', 'refill-prompt-0', 'refill-prompt-1']
    assert [row['stretch_bounds'] for row in rows] == [[[0, 3]], [[0, 1]], [[0, 3]]]
    assert [row['stretch_weights'] for row in rows] == [[1.], [-1.], [1.]]
