"""Biased sibling preferences from frozen review, added to the original stop-only fork.

N global responses, n local responses, G=8 siblings, Q unique review queries.
The physical control is unchanged. The extra preference is intentionally not zero-mean.
"""
import json
from pathlib import Path
import re
import time

import torch

from shape_rl.paired_credit import PairedControl, counterfactual_delta
from shape_rl.witness_reader import FrozenWitnessReader, make_query


def gather_token_rows(rows, device, gather):
    """Gather ragged rows in rank order without requiring equal local sequence widths."""
    lengths = torch.tensor([len(row) for row in rows], device=device, dtype=torch.long)
    all_lengths = gather(lengths.contiguous())
    width = int(all_lengths.max())
    if width == 0:
        return [[] for _ in all_lengths]
    padded = torch.zeros((len(rows), width), device=device, dtype=torch.long)
    for i, row in enumerate(rows):
        padded[i, :len(row)] = torch.tensor(row, device=device, dtype=torch.long)
    joined = gather(padded.contiguous()).cpu()
    return [row[:int(length)].tolist() for row, length in zip(joined, all_lengths.cpu(), strict=True)]


def witness_candidates(completions, boxes, tokenizer):
    """Match the frozen screen, including exclusion of open but unclosed answer boxes."""
    return [len(ids) >= 256 and box[0] > 256 and not re.search(
        r'\\boxed(?![A-Za-z])', tokenizer.decode(ids[:256]))
        for ids, box in zip(completions, boxes, strict=True)]


def common_witness_pairs(rewards_N, eligible_N, event_lengths_N, G, mode):
    rewards, eligible, lengths = rewards_N.tolist(), eligible_N.tolist(), event_lengths_N.tolist()
    pairs = []
    for first in range(0, len(rewards), G):
        children = [i for i in range(first, first+G) if eligible[i]]
        for position, i in enumerate(children):
            for j in children[position+1:]:
                if rewards[i] != rewards[j]:
                    continue
                donors = [k for k in range(first, first+G) if k not in (i,j) and rewards[k] == 1]
                witness = min(donors, key=lambda k:(lengths[k], k)) if donors and mode == 'witness' else -1
                pairs.append((i,j,witness))
    return pairs


def preference_coefficients(rewards_N, lengths_N, pairs, query_rows, margins_Q, slope, G):
    """Pairwise antisymmetric preferences retain the fixed eight-response denominator."""
    contrasts = torch.zeros_like(rewards_N, dtype=torch.float64)
    for i,j,witness in pairs:
        difference = slope*(margins_Q[query_rows[i,witness]]-margins_Q[query_rows[j,witness]])
        difference = difference.clamp(-1,1)
        contrasts[i] += difference
        contrasts[j] -= difference
    delta = counterfactual_delta(rewards_N.double(), G)
    return delta*(256/lengths_N.double().clamp_min(1))*contrasts/G


class WitnessCredit(PairedControl):
    """Keep ordinary GRPO and its physical fork; add a separately identified review preference."""

    def __init__(self, fit, scalar_model, base_model, mode='witness', group_mode='homogeneous', branch_seed=71):
        super().__init__(fit, None, base_model, branch_seed=branch_seed, stop_only=True)
        if mode not in ('gold','witness') or group_mode != 'homogeneous':
            raise ValueError('Witness credit currently supports gold/witness review on homogeneous groups only')
        self.frozen = json.loads(Path(scalar_model).read_text())
        self.mode, self.group_mode = mode, group_mode
        self.slope = float(self.frozen['coefficients'][mode])
        if not self.physical or self.slope < 0:
            raise ValueError('Witness credit requires the physical stop-only baseline and a nonnegative frozen slope')
        self.witness_reader, self.kernel_verified = None, False

    def _inputs(self, rewards_N, G, local, obs):
        device = obs['plain'].device
        completions = [ids[:int(length)].tolist() for ids,length in
                       zip(obs['completion_ids'],obs['completion_lengths'],strict=True)]
        eligible = torch.tensor(witness_candidates(completions, obs['boxes'], obs['first_box_grader'].tokenizer),
                                device=device, dtype=torch.bool)
        groups = rewards_N.view(-1,G)
        homogeneous = groups.eq(groups[:, :1]).all(1).repeat_interleave(G)
        eligible &= homogeneous[local]
        metadata = torch.stack((obs['completion_mask'].sum(1).long(),
            torch.tensor([box[0] for box in obs['boxes']], device=device), eligible.long()), dim=1)
        joined = self.gather(metadata.contiguous())
        pairs = common_witness_pairs(rewards_N, joined[:,2].bool(), joined[:,0], G, self.mode)
        if not pairs:
            return joined, pairs, None

        prompts = [row[mask.bool()].tolist() for row,mask in zip(obs['prompt_ids'],obs['prompt_mask'],strict=True)]
        prefixes = [ids[:256] for ids in completions]
        witnesses = []
        for i,ids in enumerate(completions):
            prebox = ids[:int(metadata[i,1])] if rewards_N[local][i] == 1 else []
            witnesses.append(prebox if len(prebox) <= 1024 else prebox[:512]+prebox[-512:])
        gold = [list(str(answer).encode('utf-8')) for answer in obs['answers']]
        gathered = [gather_token_rows(rows, device, self.gather) for rows in (prompts,prefixes,witnesses,gold)]
        gathered[3] = [bytes(row).decode('utf-8') for row in gathered[3]]
        return joined, pairs, gathered

    def _reviews(self, pairs, inputs, metadata, local, obs):
        from credit import kernels

        prompts, prefixes, witnesses, gold = inputs
        keys = sorted({(child,witness) for i,j,witness in pairs for child in (i,j)})
        query_rows = {key:i for i,key in enumerate(keys)}
        owned = [(position,child,witness) for position,(child,witness) in enumerate(keys)
                 if local.start <= child < local.stop]
        if not self.kernel_verified:
            kernels.setup()
        if self.witness_reader is None:
            self.witness_reader = FrozenWitnessReader(self.frozen['model'], self.frozen['verdict_tokens'], obs['plain'].device)
        queries, offsets = [], []
        for _,child,witness in owned:
            tokens = None if witness == -1 else witnesses[witness]
            prebox_length = None if witness == -1 else int(metadata[witness,1])
            query, offset = make_query(self.witness_reader.tokenizer, prompts[child], prefixes[child],
                                       gold[child], tokens, prebox_length)
            queries.append(query)
            offsets.append(offset)
        margins = obs['plain'].new_zeros((1,len(keys)), dtype=torch.float64)
        if queries:
            values = self.witness_reader.margins(queries)
            margins[0,[position for position,_,_ in owned]] = values.double()
        if not self.kernel_verified:
            kernels.verify(forward_only=True)
            self.kernel_verified = True
        margins = self.gather(margins).sum(0)
        replay = None
        if obs['step'] == 0:
            replay = dict(keys=keys, margins=margins.cpu(), queries=[dict(row=child,witness=witness,
                query_ids=query,candidate_offset=offset) for (_,child,witness),query,offset in
                zip(owned,queries,offsets,strict=True)], kernel=kernels.fingerprint())
        lengths = [len(query) for query in queries]
        avoided_head = 2*self.witness_reader.output_parameters*(sum(lengths)-len(lengths))
        flops = obs['flop_model'].forward(torch.tensor(lengths))-avoided_head
        return query_rows, margins, replay, lengths, flops

    def forward(self, rewards_N, G, local, obs):
        plain = super().forward(rewards_N, G, local, obs)
        physical = obs['paired_coefficient'].clone()
        started = time.perf_counter()
        extra = torch.zeros_like(physical)
        pairs, lengths, flops, replay = [], [], 0., None
        metadata = None
        if self.slope:
            metadata, pairs, inputs = self._inputs(rewards_N, G, local, obs)
            if pairs:
                rows, margins, replay, lengths, flops = self._reviews(pairs, inputs, metadata, local, obs)
                extra = preference_coefficients(rewards_N, metadata[:,0], pairs, rows,
                    margins, self.slope, G)[local].to(physical.dtype)
        obs['paired_coefficient'] = physical+extra
        record = dict(mode=self.mode, group_mode=self.group_mode, slope=self.slope,
                      physical_coefficient=physical.cpu(), preference_coefficient=extra.cpu())
        if replay is not None:
            record.update(replay, pairs=pairs, metadata=metadata.cpu(), rewards=rewards_N.cpu())
        obs['paired_replay']['witness'] = record
        self.flops += flops
        self._metrics(obs, time.perf_counter()-started, lengths, flops, extra, pairs, local)
        return plain

    def _metrics(self, obs, seconds, lengths, flops, extra, pairs, local):
        local_pairs = sum(local.start <= i < local.stop for i,_,_ in pairs)
        costs = [seconds, len(lengths), sum(lengths), flops, float(extra.abs().sum()), local_pairs,
                 float(obs['paired_coefficient'].abs().sum()), int(extra.ne(0).sum())]
        totals = self.gather(obs['plain'].new_tensor([costs], dtype=torch.float64))
        self.metrics['reader_seconds'] += float(totals[:,0].max())
        self.metrics['reader_prefill_tokens'] += float(totals[:,2].sum())
        self.metrics['reader_flops'] += float(totals[:,3].sum())
        names = ('witness_queries','witness_prefill_tokens','witness_flops','witness_absolute_coefficient',
                 'witness_pairs','witness_combined_absolute_coefficient','witness_changed_rows')
        self.metrics.update({name:float(totals[:,i+1].sum()) for i,name in enumerate(names)})
        self.metrics['witness_seconds'] = float(totals[:,0].max())
        self.metrics['witness_slope'] = self.slope
