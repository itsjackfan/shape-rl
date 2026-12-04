"""Frozen review preferences on the divergent 512-token action. N rows, C=factual/fork."""
import json
import time
from pathlib import Path

import torch

from shape_rl.paired_credit import PairedControl
from shape_rl.witness_credit import gather_token_rows
from shape_rl.witness_reader import FrozenWitnessReader, make_query


def live_at(ids, grader, length=768):
    cut = ids[:length]
    return (len(ids) > length and not any(token in grader.stops for token in cut)
            and grader.boundaries([cut])[0][2] is None)


def select_witness(focal, rewards, lengths, G):
    first = focal // G * G
    donors = [row for row in range(first, first + G) if row != focal and rewards[row] == 1]
    return min(donors, key=lambda row: (lengths[row], row)) if donors else None


class WitnessDivergence(PairedControl):
    """Keep physical prefix credit; add a centered preference on observed divergent actions."""

    def __init__(self, fit, scalar_model, reader_plan, base_model, mode='witness', branch_seed=71,
                 checkpoint=None, stop_only=True):
        super().__init__(fit, None, base_model, branch_seed=branch_seed, stop_only=True)
        if not self.physical or not stop_only or mode not in ('gold', 'witness'):
            raise ValueError('Divergent review requires physical credit and gold/witness mode')
        self.mode = mode
        self.calibration = json.loads(Path(scalar_model).read_text())['models']['512'][mode]
        self.reader_plan = json.loads(Path(reader_plan).read_text())
        self.witness_reader = None
        self.kernel_verified = False

    def _margins(self, queries):
        from credit import kernels

        if not self.kernel_verified:
            kernels.setup()
            if kernels.fingerprint() != self.reader_plan['canonical_kernel']:
                raise ValueError('Witness decoder kernel table differs from the frozen reader')
        margins = self.witness_reader.margins(queries).reshape(-1, 2)
        if not self.kernel_verified:
            kernels.verify(forward_only=True)
            self.kernel_verified = True
        return margins

    def _witnesses(self, rewards_N, local, obs):
        metadata = obs['completion_ids'].new_tensor([[box[0], box[1]] for box in obs['boxes']])
        joined = self.gather(metadata.contiguous())
        witnesses = []
        for i, (ids, box) in enumerate(zip(obs['completion_ids'], metadata, strict=True)):
            tokens = ids[:int(box[0])].tolist() if rewards_N[local][i] == 1 else []
            witnesses.append(tokens if len(tokens) <= 1024 else tokens[:512] + tokens[-512:])
        return joined, gather_token_rows(witnesses, obs['plain'].device, self.gather)

    def _queries(self, rewards_N, G, local, obs, metadata, witnesses):
        if self.witness_reader is None:
            self.witness_reader = FrozenWitnessReader(self.reader_plan['model'],
                self.reader_plan['verdict_tokens'], obs['plain'].device)
        rewards, lengths = rewards_N.tolist(), metadata[:, 1].tolist()
        rows, queries, records = [], [], []
        for record in obs['paired_replay']['rows']:
            focal = record['row']
            donor = select_witness(focal, rewards, lengths, G)
            paths = [record['factual_ids'], record['fork_ids']]
            if donor is None or not all(live_at(ids, obs['first_box_grader']) for ids in paths):
                continue
            row = focal - local.start
            prompt = obs['prompt_ids'][row][obs['prompt_mask'][row].bool()].tolist()
            tokens = witnesses[donor] if self.mode == 'witness' else None
            for side, ids in enumerate(paths):
                query, offset = make_query(self.witness_reader.tokenizer, prompt, ids[:768],
                    obs['answers'][row], tokens, int(metadata[donor, 0]))
                queries.append(query)
                records.append(dict(row=focal, side=side, witness=donor,
                                    query_ids=query, candidate_offset=offset))
            rows.append(row)
        return rows, queries, records

    def forward(self, rewards_N, G, local, obs):
        plain = super().forward(rewards_N, G, local, obs)
        started = time.perf_counter()
        metadata, witnesses = self._witnesses(rewards_N, local, obs)
        rows, queries, records = self._queries(rewards_N, G, local, obs, metadata, witnesses)
        margins = self._margins(queries)
        values = self._values(obs, rows, local, margins)

        n = len(plain)
        coefficient_NC = plain.new_zeros((n, 2))
        lengths_NC = obs['completion_ids'].new_zeros((n, 2))
        ids_NT = obs['completion_ids'].new_zeros((n, 768))
        mask_NT = torch.zeros_like(ids_NT)
        ids_NT[:, 0] = obs['completion_ids'][:, 0]
        mask_NT[:, 0] = 1

        delta = obs['paired_replay']['delta'].to(plain)
        contrast = delta[rows] * (values[:, 0] - values[:, 1]).to(plain) / (2 * 512)
        coefficient_NC[rows, 0], coefficient_NC[rows, 1] = contrast, -contrast
        lengths_NC[rows] = 768
        paths = {record['row'] - local.start: record['fork_ids'] for record in obs['paired_replay']['rows']}
        for row in rows:
            ids_NT[row] = ids_NT.new_tensor(paths[row][:768])
            mask_NT[row] = 1

        obs.update(paired_suffix_ids=ids_NT, paired_suffix_mask=mask_NT,
                   paired_suffix_lengths=lengths_NC, paired_suffix_coefficients=coefficient_NC.detach())
        obs['paired_replay']['divergent'] = dict(mode=self.mode, calibration=self.calibration,
            rows=rows, margins=margins.cpu(), values=values.cpu(), coefficients=coefficient_NC.cpu(),
            queries=records if obs['step'] == 0 else [], metadata=metadata.cpu())
        self._costs(obs, queries, mask_NT, coefficient_NC, time.perf_counter() - started)
        return plain

    def _values(self, obs, rows, local, margins):
        intercept, slope = self.calibration
        return (intercept + slope * margins).clamp(0, 1)

    def _costs(self, obs, queries, mask, coefficients, seconds):
        lengths = torch.tensor([len(query) for query in queries])
        reader_flops = obs['flop_model'].forward(lengths)
        if self.witness_reader is not None:
            positions = len(lengths) if getattr(self.witness_reader, "projects_last_token", True) else 0
            reader_flops -= 2 * self.witness_reader.output_parameters * (int(lengths.sum()) - positions)
        fork_flops = 3 * obs['flop_model'].forward(obs['prompt_mask'].sum(1) + mask.sum(1))
        self.flops += reader_flops + fork_flops
        totals = self.gather(obs['plain'].new_tensor([[seconds, len(queries), int(lengths.sum()),
            reader_flops, fork_flops, float(coefficients.abs().sum())]], dtype=torch.float64))
        self.metrics['reader_seconds'] += float(totals[:, 0].max())
        self.metrics['reader_prefill_tokens'] += float(totals[:, 2].sum())
        self.metrics['reader_flops'] += float(totals[:, 3].sum())
        names = ('divergent_queries', 'divergent_prefill_tokens', 'divergent_reader_flops',
                 'divergent_backward_flops', 'divergent_absolute_token_coefficient')
        self.metrics.update({name: float(totals[:, i + 1].sum()) for i, name in enumerate(names)})
