"""Replay-check the live estimator on the archived first-step branch inputs."""
from pathlib import Path
from unittest.mock import patch
import json

import torch

from shape_rl.bellman_divergence import BellmanDivergence
from shape_rl.paired_credit import PairedControl
from shape_rl.witness_divergence import WitnessDivergence

here = Path(__file__).resolve().parent
policy = here.parent
root = policy.parents[1]
reader = policy / 'dense256-control/witness-future'
patch_fit = here / 'fit.json'
estimator = BellmanDivergence(
    base_model=None,
    fit=policy / 'paired256-actors/physical-fit.json',
    scalar_model=reader / 'branch-value-model.json',
    reader_plan=policy / 'bellman-divergence/production-reader-plan.json',
    bellman_fit=reader / 'bellman512/fit.json',
    conditional_fit=patch_fit,
)

results = {}
for seed in range(2):
    captures = []
    for rank in range(2):
        capture = root / f'bellman-witness-s{seed}/credit_replay/step-1-rank-{rank}.pt'
        captures.append(torch.load(capture, map_location='cpu', weights_only=False))
    rewards = torch.cat([
        (item['plain'] / item['paired']['delta'] - torch.tensor(item['paired']['offset'])).round()
        for item in captures
    ])
    replay_initial = torch.tensor(json.loads((here / f'values-s{seed}.json').read_text())['values_NC'])
    for rank, item in enumerate(captures):
        paired = item['paired']
        backup, witness = paired['bellman'], paired['divergent']
        assert backup['alpha'] == estimator.alpha
        rows = witness['rows']
        count = len(item['plain'])
        rank_slice = slice(rank * count, (rank + 1) * count)
        obs = {name: item[name] for name in ('plain', 'completion_ids')}
        obs.update(paired_replay=paired, paired_coefficient=paired['coefficient'], step=1)
        with (
            patch.object(PairedControl, 'forward', return_value=item['plain']),
            patch.object(WitnessDivergence, '_queries', return_value=(rows, [], [])),
            patch.object(estimator, '_witnesses', return_value=(witness['metadata'], [])),
            patch.object(estimator, '_margins', return_value=witness['margins']),
            patch.object(estimator, '_costs'),
        ):
            plain = estimator.forward(rewards, 8, rank_slice, obs)
        expected_initial = replay_initial[rank_slice][rows]
        actual_initial = paired['bellman']['initial_values']
        torch.testing.assert_close(actual_initial, expected_initial, rtol=0, atol=2e-7)
        expected_values = (1 - estimator.alpha) * expected_initial + estimator.alpha * backup['targets']
        expected_gap = expected_values[:, 0] - expected_values[:, 1]
        expected_coefficients = item['plain'].new_zeros((count, 2))
        expected_coefficients[rows, 0] = paired['delta'][rows] * expected_gap / (2 * 512)
        expected_coefficients[rows, 1] = -expected_coefficients[rows, 0]
        expected_difference = obs['paired_suffix_coefficients'] - expected_coefficients
        maximum_difference = expected_difference.abs().max().item()
        assert maximum_difference < 3e-10
        assert torch.equal(plain, item['plain'])
        assert torch.equal(obs['paired_coefficient'], paired['coefficient'])
        assert obs['paired_suffix_lengths'].sum().item() == len(rows) * 768 * 2
        results[f'{seed}-{rank}'] = dict(rows=len(rows),
            maximum_initial_difference=(actual_initial - expected_initial).abs().max().item(),
            maximum_suffix_coefficient_difference=maximum_difference)
print(json.dumps(results, indent=2))
