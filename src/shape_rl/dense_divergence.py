"""Eight native terminal outcomes per divergent endpoint. N local rows, C=factual/fork."""
import random

import numpy as np
import torch

from shape_rl.branches import _draw_prefixes, point_seed
from shape_rl.paired_credit import PairedControl
from shape_rl.witness_divergence import WitnessDivergence, live_at, select_witness


class DenseDivergence(WitnessDivergence):
    """Reuse the same divergent-action loss with sampled terminal values and no reader."""

    def __init__(self, fit, base_model, checkpoint=None, branch_seed=71, dense_seed=811,
                 draws=8, stop_only=True):
        PairedControl.__init__(self, fit, None, base_model, branch_seed, stop_only=True)
        if not self.physical or not stop_only or draws != 8:
            raise ValueError('Dense divergent credit requires physical control and eight draws')
        self.draws, self.dense_seed = draws, dense_seed
        self.mode, self.calibration, self.witness_reader = 'dense', None, None

    def _queries(self, rewards_N, G, local, obs, metadata, witnesses):
        rewards, lengths = rewards_N.tolist(), metadata[:, 1].tolist()
        rows = []
        for record in obs['paired_replay']['rows']:
            donor = select_witness(record['row'], rewards, lengths, G)
            paths = (record['factual_ids'], record['fork_ids'])
            if donor is not None and all(live_at(ids, obs['first_box_grader']) for ids in paths):
                rows.append(record['row'] - local.start)
        return rows, [], []

    def _margins(self, queries):
        return torch.empty((0, 2))

    def _prefix_observation(self, obs, rows, local):
        n = len(obs['plain'])
        prefixes = obs['completion_ids'].new_zeros((2 * n, 768))
        lengths = obs['completion_ids'].new_zeros(2 * n)
        records = {record['row'] - local.start: record for record in obs['paired_replay']['rows']}
        for row in rows:
            for side, key in enumerate(('factual_ids', 'fork_ids')):
                prefixes[2 * row + side] = prefixes.new_tensor(records[row][key][:768])
                lengths[2 * row + side] = 768
        return dict(obs, completion_ids=prefixes, completion_lengths=lengths,
            prompt_ids=obs['prompt_ids'].repeat_interleave(2, dim=0),
            prompt_mask=obs['prompt_mask'].repeat_interleave(2, dim=0),
            answers=[answer for answer in obs['answers'] for _ in range(2)])

    def _sample(self, obs, local, points):
        device = obs['plain'].device
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                return _draw_prefixes(obs, 2 * local.start, points,
                                      [self.draws] * len(points), self.dense_seed)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _values(self, obs, rows, local, margins):
        prefixes = self._prefix_observation(obs, rows, local)
        points = [(2 * row + side, 768) for row in rows for side in (0, 1)]
        _, cap, results, costs, flops = self._sample(prefixes, local, points)
        self.flops += flops
        values_NC = obs['plain'].new_zeros((len(obs['plain']), 2))
        records = []
        for index, position, ids, scores, outputs in results:
            row, side = divmod(index, 2)
            values_NC[row, side] = sum(scores) / self.draws
            seed = point_seed(self.dense_seed, obs['training_seed'], obs['step'],
                              2 * local.start + index, position)
            records.append(dict(row=local.start + row, side=side, request_seed=seed,
                scores=scores, lengths=[len(tokens) for tokens in ids],
                finish_reasons=[output.finish_reason for output in outputs],
                ids=ids if obs['step'] == 0 else []))
        obs['paired_replay']['dense'] = dict(draws=self.draws, seed=self.dense_seed,
            cap=cap, rows=records, costs=costs, flops=flops)

        totals = self.gather(obs['plain'].new_tensor([[*costs, flops]], dtype=torch.float64))
        names = ('dense_points', 'dense_draws', 'dense_tokens', 'dense_prefix_tokens',
                 'dense_decode_seconds', 'dense_flops')
        for index, name in enumerate(names):
            value = totals[:, index].max() if name.endswith('seconds') else totals[:, index].sum()
            self.metrics[name] = float(value)
        return values_NC[rows]

    def _costs(self, obs, queries, mask, coefficients, seconds):
        super()._costs(obs, queries, mask, coefficients, 0.)
        elapsed = self.gather(obs['plain'].new_tensor([seconds], dtype=torch.float64))
        self.metrics['dense_value_seconds'] = float(elapsed.max())
