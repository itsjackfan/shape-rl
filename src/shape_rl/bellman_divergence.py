"""Observed absorption backup for divergent actions. N rows, C=factual/fork."""
import json
from pathlib import Path

import numpy as np
import torch

from shape_rl.witness_divergence import WitnessDivergence, live_at, select_witness
from shape_rl.witness_reader import FrozenWitnessReader


class BellmanDivergence(WitnessDivergence):
    """Mix a frozen initial value with already sampled absorption at token 2304."""

    def __init__(self, bellman_fit, status_only=False, native_model=None, native_head="future", **kwargs):
        super().__init__(**kwargs)
        self.alpha = json.loads(Path(bellman_fit).read_text())['fits']['status']['alpha']
        models = json.loads(Path(kwargs['scalar_model']).read_text())['models']
        self.live_status = models['2048']['status'][0]
        self.initial_status = models['512']['status'][0]
        self.status_only = status_only
        self.native_model, self.native_head = native_model, native_head
        if native_model and status_only:
            raise ValueError("Native initial values and status-only values are mutually exclusive")
        if self.mode != 'witness':
            raise ValueError('Bellman credit requires witnessed initial values')

    def _queries(self, rewards_N, G, local, obs, metadata, witnesses):
        if not self.status_only and not self.native_model:
            return super()._queries(rewards_N, G, local, obs, metadata, witnesses)
        rewards, lengths = rewards_N.tolist(), metadata[:, 1].tolist()
        rows, queries, records = [], [], []
        for record in obs['paired_replay']['rows']:
            donor = select_witness(record['row'], rewards, lengths, G)
            paths = (record['factual_ids'], record['fork_ids'])
            if donor is None or not all(live_at(ids, obs['first_box_grader']) for ids in paths):
                continue
            row = record['row'] - local.start
            rows.append(row)
            if not self.native_model:
                continue
            prompt = obs['prompt_ids'][row][obs['prompt_mask'][row].bool()].tolist()
            for side, ids in enumerate(paths):
                query = prompt + ids[:768]
                queries.append(query)
                records.append(dict(row=record['row'], side=side, query_ids=query,
                                    candidate_offset=len(prompt)))
        if self.native_model and self.witness_reader is None:
            self.witness_reader = FrozenNativeReader(self.reader_plan['model'],
                self.reader_plan['verdict_tokens'], obs['plain'].device, self.native_model, self.native_head)
        return rows, queries, records

    def _margins(self, queries):
        if self.status_only:
            return torch.empty((0, 2))
        return super()._margins(queries)

    def _values(self, obs, rows, local, margins):
        records = {record['row'] - local.start: record for record in obs['paired_replay']['rows']}
        status = [[outcome['reward'] if outcome['absorbed'] else self.live_status
                   for outcome in records[row]['outcomes']] for row in rows]
        targets_NC = obs['plain'].new_tensor(status).reshape(-1, 2)
        initial_NC = targets_NC.new_full(targets_NC.shape, self.initial_status)
        if self.native_model:
            initial_NC = margins
        elif not self.status_only:
            initial_NC = super()._values(obs, rows, local, margins)
        values_NC = (1 - self.alpha) * initial_NC + self.alpha * targets_NC
        obs['paired_replay']['bellman'] = dict(alpha=self.alpha, status_only=self.status_only,
            live_status=self.live_status, initial_values=initial_NC.cpu(), targets=targets_NC.cpu())
        if self.native_model:
            obs['paired_replay']['bellman'].update(native_model=self.native_model, native_head=self.native_head)
        return values_NC


class FrozenNativeReader(FrozenWitnessReader):
    """Apply a frozen scalar head to final-layer mean-last64 ordinary prefix states."""

    projects_last_token = False

    def __init__(self, model, verdict_tokens, device, native_model, native_head):
        super().__init__(model, verdict_tokens, device)
        with np.load(native_model) as heads:
            self.coefficient = heads[native_head].copy()

    def _margins(self, model, queries):
        decoder = model.get_decoder().eval()
        values = []
        for query in queries:
            ids = torch.tensor([query], device=self.device)
            output = decoder(input_ids=ids, use_cache=False)
            hidden = output.last_hidden_state[0].float()
            state = hidden[-64:].mean(0).cpu().numpy()
            values.append(state @ self.coefficient)
        return torch.as_tensor(np.asarray(values), device=self.device)
