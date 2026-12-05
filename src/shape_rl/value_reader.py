"""Native causal block reader. B=batch, L=tokens, D=hidden, N=boundaries.

The original model supplies the block inputs and the exact native RoPE/mask.
Only the copied block and its readout participate in the reader optimization.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=5 ** 0.5)
        self.scale = 1.0

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.a), self.b)
        return self.base(x) + (self.scale * update).to(x.dtype)


def attach_lora(block, rank):
    for owner in (block.self_attn, block.mlp):
        for name, child in list(owner.named_children()):
            if isinstance(child, nn.Linear):
                setattr(owner, name, LoRALinear(child, rank))


def move_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(move_tree(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_tree(item, device) for key, item in value.items()}
    return value


def tree_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(tree_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(tree_bytes(item) for item in value.values())
    return 0


class _Captured(Exception):
    pass


def validate_record(record, with_targets=True):
    """Check token boundaries before indexing native hidden states."""
    length = len(record['response_ids'])
    minimum = 0 if record['prompt_ids'] else 1
    ends = [node['end'] for node in record['boundaries']]
    if len(set(ends)) != len(ends):
        raise ValueError('Duplicate manifest boundary')
    if any(type(end) is not int or not minimum <= end <= length for end in ends):
        raise ValueError('Boundary ends must index an existing prompt or response state')
    terminal = record.get('factual_end', length) if with_targets else length
    if type(terminal) is not int or not minimum <= terminal <= length:
        raise ValueError('Terminal end must lie within the response')
    if any(end > terminal for end in ends):
        raise ValueError('Boundary lies after the terminal end')
    if not with_targets:
        return
    start = record.get('first_answer_start')
    if start is not None and (type(start) is not int or not 0 <= start <= length):
        raise ValueError('First answer start must lie within the response')
    grade = record.get('factual_grade')
    if grade is not None and not 0 <= grade <= 1:
        raise ValueError('Terminal grade must be a probability')
    for node in record['boundaries']:
        if not (node['draws'] > 0 and 0 <= node['correct'] <= node['draws']):
            raise ValueError('Boundary targets need positive draws and valid correct counts')
    available = set(ends) | ({terminal} if grade is not None else set())
    previous = 0
    for before, after in record['spans']:
        if before not in available or after not in available or not previous <= before < after:
            raise ValueError('Spans must join ordered, nonoverlapping boundary endpoints')
        previous = after


def path_identity(record):
    content = json.dumps([record['prompt_ids'], record['response_ids']], separators=(',', ':'))
    return hashlib.sha256(content.encode()).digest()


def validate_records(records, with_targets=True, unseen_splits=()):
    """Reject ambiguous identities and cross-split paths; optionally require unseen families."""
    identities, paths, families = set(), {}, {}
    for row in records:
        validate_record(row, with_targets)
        trajectory = row['trajectory']
        if trajectory in identities:
            raise ValueError(f'Duplicate trajectory identity: {trajectory}')
        identities.add(trajectory)
        split = row.get('split', 'query')
        key = path_identity(row)
        if key in paths and paths[key] != split:
            raise ValueError('Exact prompt/response path occurs across splits')
        paths[key] = split
        families.setdefault(row['family'], set()).add(split)
    for splits in families.values():
        if len(splits) > 1 and set(unseen_splits) & splits:
            raise ValueError('An unseen-family split shares a family with another split')


class NativeEncoder:
    """Bounded RAM cache; no persistent activation files or actor mutations."""
    def __init__(self, language_model, block_index=None, cache_bytes=8_000_000_000):
        self.model = language_model.eval().requires_grad_(False)
        full = [i for i, block in enumerate(self.model.layers)
                if block.block_type == 'full_attention']
        self.block_index = full[-1] if block_index is None else block_index
        self.block = self.model.layers[self.block_index]
        assert self.block.block_type == 'full_attention'
        self.cache = OrderedDict()
        self.cache_limit = cache_bytes
        self.cache_size = 0
        self.native_meter = {'seconds': 0., 'tokens': 0, 'trajectories': 0}
        width = self.block.hidden_size
        generator = torch.Generator(device='cpu').manual_seed(731)
        self.projection = torch.randn(width, 64, generator=generator) / width ** 0.5

    def cache_key(self, record, with_targets=True):
        validate_record(record, with_targets)
        ends = boundary_ends(record, include_terminal=with_targets)
        if not ends:
            raise ValueError('Native encoding needs at least one explicit query boundary')
        response = record['response_ids']
        if not with_targets:
            response = response[:max(ends)]
        tokens = tuple(record['prompt_ids'] + response)
        target_metadata = (record.get('factual_end'), record.get('first_answer_start')) if with_targets else None
        return tokens, tuple(ends), target_metadata, with_targets

    def evict(self, key):
        self.cache_size -= tree_bytes(self.cache.pop(key))

    @torch.no_grad()
    def encode(self, record, cache=True, with_targets=True):
        key = self.cache_key(record, with_targets)
        tokens = key[0]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        captured = {}

        def pre_hook(module, args, kwargs):
            captured['hidden'] = args[0].detach()
            captured['kwargs'] = {key: value for key, value in kwargs.items()
                                  if key not in ('past_key_values', 'use_cache')}

        def post_hook(module, args, output):
            captured['original_output'] = output.detach()
            raise _Captured()

        handles = [self.block.register_forward_pre_hook(pre_hook, with_kwargs=True),
                   self.block.register_forward_hook(post_hook)]
        device = self.model.embed_tokens.weight.device
        started = synced_time(device)
        try:
            self.model(input_ids=torch.tensor([tokens], device=device), use_cache=False)
        except _Captured:
            pass
        finally:
            for handle in handles:
                handle.remove()
        self.native_meter['seconds'] += synced_time(device) - started
        self.native_meter['tokens'] += len(tokens)
        self.native_meter['trajectories'] += 1
        if not captured:
            raise RuntimeError('Native block hook did not execute')
        captured = self.compact(captured, record, with_targets)
        captured = move_tree(captured, 'cpu')
        size = tree_bytes(captured)
        if not cache:
            return captured
        if self.cache_size + size > self.cache_limit:
            raise MemoryError(f'Native activation cache exceeds {self.cache_limit} bytes')
        self.cache[key] = captured
        self.cache_size += size
        return captured


    def compact(self, captured, record, with_targets=True):
        output = captured.pop('original_output')[0]
        ends = boundary_ends(record, include_terminal=with_targets)
        indices = [len(record['prompt_ids']) + end - 1 for end in ends]
        # Use the same complete pre-answer +128 reasoning window as the archived auxiliary.
        live = future_boundary_mask(record) if with_targets else [False] * len(ends)
        targets = output.new_zeros((len(indices), 64), dtype=torch.float32)
        projection = self.projection.to(output.device)
        for j, index in enumerate(indices):
            if live[j]:
                mean = output[index + 1:index + 129].float().mean(0)
                targets[j] = F.layer_norm(mean, (mean.numel(),)) @ projection
        # Include every queried state plus regularly spaced tokens for parity.
        sample = sorted(set(indices + list(range(0, len(output), 512)) + [len(output) - 1]))
        captured.update(native_sample_indices=torch.tensor(sample, device=output.device),
                        native_sample_output=output[sample], future_targets=targets,
                        future_mask=torch.tensor(live, device=output.device))
        return captured


class NativeParagraphReader(nn.Module):
    def __init__(self, pretrained_block, adapted, rank=8, future_dim=64, seed=17, split_heads=False):
        super().__init__()
        torch.manual_seed(seed)
        self.block = copy.deepcopy(pretrained_block).requires_grad_(False)
        if adapted:
            with torch.random.fork_rng(devices=[next(pretrained_block.parameters()).device]
                                       if next(pretrained_block.parameters()).is_cuda else []):
                torch.manual_seed(seed + 1000)
                attach_lora(self.block, rank)
        width = pretrained_block.hidden_size
        device = next(pretrained_block.parameters()).device
        self.norm = nn.LayerNorm(width, device=device)
        self.shared = nn.Sequential(nn.Linear(width, 128, device=device), nn.GELU())
        self.value = nn.Linear(128, 1, device=device)
        self.future = nn.Linear(128, future_dim, device=device)
        self.adapted = adapted
        self.split_heads = split_heads
        if split_heads:
            # Cloning preserves the shared-head initialization and RNG stream.
            self.future_norm = copy.deepcopy(self.norm)
            self.future_shared = copy.deepcopy(self.shared)

    def forward(self, hidden, kwargs, indices):
        # All token mixing occurs before selecting boundary states.
        output = self.block(hidden, **kwargs)
        states = output[0, indices].float()
        features = self.shared(self.norm(states))
        future_features = (self.future_shared(self.future_norm(states))
                           if self.split_heads else features)
        return self.value(features).squeeze(-1).sigmoid(), self.future(future_features)

    @torch.no_grad()
    def check_native(self, encoded, atol=0, rtol=0):
        device = self.value.weight.device
        data = move_tree(encoded, device)
        actual = self.block(data['hidden'], **data['kwargs'])
        actual = actual[0, data['native_sample_indices']]
        expected = data['native_sample_output']
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        return {'max_abs': float((actual - expected).abs().max()),
                'atol': atol, 'rtol': rtol}


def boundary_ends(record, include_terminal=True):
    ends = {int(node['end']) for node in record['boundaries']}
    if include_terminal and record.get('factual_grade') is not None:
        ends.add(record.get('factual_end', len(record['response_ids'])))
    return sorted(ends)


def future_boundary_mask(record):
    """The exact +128 target eligibility; independent of sampled endpoint grades."""
    preanswer = record.get('first_answer_start')
    limit = (record.get('factual_end', len(record['response_ids'])) if preanswer is None
             else max(0, preanswer - 1))
    return [end + 128 <= limit for end in boundary_ends(record)]


def boundary_spec(record):
    nodes = {int(node['end']): node for node in record['boundaries']}
    terminal = record.get('factual_end', len(record['response_ids']))
    if record.get('factual_grade') is not None:
        nodes[terminal] = {'end': terminal, 'correct': float(record['factual_grade']), 'draws': 1}
    ends = sorted(nodes)
    targets = [float(nodes[end]['correct']) / float(nodes[end]['draws']) for end in ends]
    return ends, targets


def live_endpoint_ends(record):
    ends = {int(node['end']) for node in record['boundaries']}
    if record.get('factual_grade') is not None:
        ends.discard(record.get('factual_end', len(record['response_ids'])))
    return ends


def local_contrasts(values, ends, spans):
    index = {end: i for i, end in enumerate(ends)}
    deltas = torch.stack([values[index[after]] - values[index[before]]
                          for before, after in spans]) if spans else values[:0]
    if len(deltas) < 2:
        return values[:0]
    pairs = torch.triu_indices(len(deltas), len(deltas), offset=1, device=values.device)
    return deltas[pairs[0]] - deltas[pairs[1]]


def record_loss(reader, encoded, record, future_weight=1.0, local_weight=1.0,
                return_components=False, task_weights=None, live_endpoints_only=False):
    device = reader.value.weight.device
    data = move_tree(encoded, device)
    ends, targets = boundary_spec(record)
    prompt_length = len(record['prompt_ids'])
    indices = torch.tensor([prompt_length + end - 1 for end in ends], device=device)
    prediction, future_prediction = reader(data['hidden'], data['kwargs'], indices)
    target = torch.tensor(targets, device=device)
    endpoint_loss = F.mse_loss(prediction, target)
    if live_endpoints_only:
        active = live_endpoint_ends(record)
        mask = torch.tensor([end in active for end in ends], device=device)
        # Subtract terminal errors without changing any surviving error's coefficient.
        endpoint_loss = (prediction[mask] - target[mask]).square().sum() / len(ends)
    contrast = local_contrasts(prediction, ends, record['spans'])
    reference = local_contrasts(target, ends, record['spans'])
    local_loss = F.mse_loss(contrast, reference) if len(contrast) else prediction.sum() * 0

    live = data['future_mask']
    future_loss = prediction.sum() * 0
    if (future_weight or return_components) and live.any():
        future_loss = F.mse_loss(future_prediction[live], data['future_targets'][live])
    task_weights = task_weights or dict(endpoint=1., paragraph=1., future=1.)
    loss = (task_weights['endpoint'] * endpoint_loss
            + task_weights['paragraph'] * local_weight * local_loss
            + task_weights['future'] * future_weight * future_loss)
    metrics = {'endpoint_mse': float(endpoint_loss.detach()),
               'local_mse': float(local_loss.detach()), 'future_mse': float(future_loss.detach()),
               'prediction_rms': float(prediction.detach().square().mean().sqrt()),
               'contrast_rms': float(contrast.detach().square().mean().sqrt()) if len(contrast) else 0.,
               'zero_local_mse': float(reference.square().mean()) if len(reference) else None,
               'choice_gain_pp': float(50 * (contrast.detach().sign() * reference).mean())
               if len(reference) else None,
               'direction_agreement': float(((contrast.sign() == reference.sign()).float()
                                             [reference != 0]).mean())
               if torch.any(reference != 0) else None}
    if return_components:
        return {'endpoint': endpoint_loss, 'paragraph': local_loss, 'future': future_loss}, metrics
    return loss, metrics


@torch.no_grad()
def predict_record(reader, encoded, record, include_terminal=True):
    ends = boundary_ends(record, include_terminal=include_terminal)
    device = reader.value.weight.device
    indices = torch.tensor([len(record['prompt_ids']) + end - 1 for end in ends], device=device)
    data = move_tree({'hidden': encoded['hidden'], 'kwargs': encoded['kwargs']}, device)
    values, _ = reader(data['hidden'], data['kwargs'], indices)
    return [{'family': record['family'], 'trajectory': record['trajectory'],
             'end': end, 'value': float(value)} for end, value in zip(ends, values)]


def synced_time(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def task_support(records, encoder, live_endpoints_only=False, metadata_only=False):
    """Uniform sampled paths estimate each task's eligible-family/path mean."""
    eligibility = {}
    for row in records:
        eligibility[(row['family'], row['trajectory'])] = {
            'endpoint': bool(boundary_ends(row)),
            'paragraph': len(row['spans']) >= 2,
            'future': (any(future_boundary_mask(row)) if metadata_only
                       else bool(encoder.encode(row)['future_mask'].any()))}
    counts = {task: Counter(row['family'] for row in records
                            if eligibility[(row['family'], row['trajectory'])][task])
              for task in ('endpoint', 'paragraph', 'future')}
    support = {task: {'families': len(families), 'paths': sum(families.values())}
               for task, families in counts.items()}
    if live_endpoints_only:
        active = Counter(row['family'] for row in records if live_endpoint_ends(row))
        support['endpoint_live'] = {'families': len(active), 'paths': sum(active.values())}
    weights = {}
    for row in records:
        key = row['family'], row['trajectory']
        weights[key] = {task: len(records) / (len(counts[task]) * counts[task][row['family']])
                        if eligible else 0. for task, eligible in eligibility[key].items()}
    return weights, support


def prepare_transitions(groups):
    """Fixed pre-enrollment denominator includes zero-live sites and all six draws."""
    assert all(group['split'] == 'train' for group in groups)
    assert len({group['parent_id'] for group in groups}) == len(groups)
    sites = Counter(group['family'] for group in groups)
    records = []
    for group in groups:
        evidence = {item['draw']: item for item in group['evidence']}
        assert len(evidence) == 6 and group['parent_draws'] == 6
        total = sum(item['reward'] for item in evidence.values())
        for child in group['children']:
            own = evidence[child['draw']]
            assert own['seed'] == child['seed'] and own['reward'] == child['reward']
            target = own['reward'] - (total - own['reward']) / 5
            assert abs(target - child['target_delta']) < 1e-12
            assert len(group['parent_ids']) == group['parent_end']
            response = group['parent_ids'] + child['suffix_ids']
            assert len(response) == child['child_end'] > group['parent_end']
            records.append(dict(family=group['family'], trajectory=child['transition_id'],
                                parent_id=group['parent_id'], split='train',
                                prompt_ids=group['prompt_ids'], response_ids=response,
                                parent_end=group['parent_end'], child_end=child['child_end'],
                                boundaries=[dict(end=group['parent_end']), dict(end=child['child_end'])],
                                target_delta=target, pooled_delta=group['pooled_delta']))
        if group['children']:
            pooled = sum(child['target_delta'] for child in group['children']) / len(group['children'])
            assert abs(pooled - group['pooled_delta']) < 1e-12
    assert records, 'No causally eligible child edges in the transition manifest'
    assert len({row['trajectory'] for row in records}) == len(records)
    for row in records:
        row['edge_weight'] = len(records) / (len(sites) * sites[row['family']] * 6)
    return {'records': records, 'enrolled_families': sorted(sites),
            'support': {'families': len(sites), 'pre_enrolled_parents': len(groups),
                        'pre_enrolled_draws': 6 * len(groups), 'live_edges': len(records),
                        'zero_live_parents': sum(not group['children'] for group in groups)}}


def transition_loss(reader, encoded, record, pooled=False):
    """Read P and Q in one causal Q pass; no child futures or endpoint targets."""
    device = reader.value.weight.device
    data = move_tree({'hidden': encoded['hidden'], 'kwargs': encoded['kwargs']}, device)
    indices = torch.tensor([len(record['prompt_ids']) + record[key] - 1
                            for key in ('parent_end', 'child_end')], device=device)
    values, _ = reader(data['hidden'], data['kwargs'], indices)
    delta = values[1] - values[0]
    target = record['pooled_delta'] if pooled else record['target_delta']
    loss = (delta - target).square()
    return loss * record['edge_weight'], {'mse': float(loss.detach()),
                                         'prediction': float(delta.detach()), 'target': target}


def epoch_edges(transitions, seed, epoch, steps):
    """Same shuffled children once per epoch, without adding optimizer steps."""
    order = [] if transitions is None else transitions['records'].copy()
    random.Random(seed + 10000 + epoch).shuffle(order)
    return [order[i * len(order) // steps:(i + 1) * len(order) // steps] for i in range(steps)]


def trainable_state(reader):
    return {name: parameter.detach().cpu().clone()
            for name, parameter in reader.named_parameters() if parameter.requires_grad}


def initial_gradient_report(reader, encoder, records, local_weight, future_weight, count=8,
                            transitions=None, pooled=False, live_endpoints_only=False):
    """Raw and weighted task gradients on the same initial shared parameters."""
    named = [(name, parameter) for name, parameter in reader.named_parameters()
             if parameter.requires_grad and not name.startswith(('value.', 'future.'))]
    parameters = [parameter for _, parameter in named]
    weights, support = task_support(records, encoder, live_endpoints_only)
    chosen = records.copy()
    random.Random(917).shuffle(chosen)
    chosen = chosen[:count]
    sums = {task: [torch.zeros_like(p, device='cpu') for p in parameters]
            for task in ('endpoint', 'paragraph', 'future')}
    live_count = 0
    for row in chosen:
        encoded = encoder.encode(row)
        live_count += int(encoded['future_mask'].sum())
        components, _ = record_loss(reader, encoded, row, return_components=True,
                                    live_endpoints_only=live_endpoints_only)
        row_weights = weights[(row['family'], row['trajectory'])]
        for task, loss in components.items():
            weight = row_weights[task] / len(chosen)
            gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            for total, gradient in zip(sums[task], gradients):
                if gradient is not None:
                    total.add_(gradient.detach().cpu(), alpha=weight)
    if transitions is not None:
        sums['edge'] = [torch.zeros_like(p, device='cpu') for p in parameters]
        children = transitions['records'].copy()
        random.Random(919).shuffle(children)
        children = children[:count]
        for row in children:
            loss, _ = transition_loss(reader, encoder.encode(row, with_targets=False), row, pooled)
            gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
            for total, gradient in zip(sums['edge'], gradients):
                if gradient is not None:
                    total.add_(gradient.detach().cpu(), alpha=1 / len(children))
    report = {'live_endpoints_only': live_endpoints_only,
              'task_support': support, 'trajectories': len(chosen), 'live_future_boundaries': live_count,
              'families': [row['family'] for row in chosen],
              'weights': {'endpoint': 1., 'paragraph': local_weight, 'future': future_weight, 'edge': 1.}}
    if transitions is not None:
        report['edge_support'] = transitions['support']
        report['edge_sample_size'] = len(children)
        report['edge_target'] = 'pooled' if pooled else 'true'
    for group, prefix in [('block', 'block.'), ('shared_head', ('shared.', 'norm.')),
                          ('future_head', ('future_shared.', 'future_norm.'))]:
        vectors = {task: torch.cat([value.flatten() for (name, _), value in zip(named, arrays)
                                    if name.startswith(prefix)])
                   for task, arrays in sums.items()
                   if any(name.startswith(prefix) for name, _ in named)}
        if not vectors:
            continue
        stats = {task: {'norm': float(vector.norm()),
                        'rms': float(vector.square().mean().sqrt()),
                        'weighted_norm': float(vector.norm()) * report['weights'][task]}
                 for task, vector in vectors.items()}
        left, right = vectors['paragraph'], vectors['future']
        denom = left.norm() * right.norm()
        stats['paragraph_future_cosine'] = float(left @ right / denom) if denom > 0 else None
        report[group] = stats
    return report


@torch.no_grad()
def write_predictions(reader, encoder, records, path, with_targets=True):
    meter = {'seconds': 0., 'tokens': 0, 'trajectories': 0, 'empty_query_rows': 0,
             'scope': 'CPU activation transfer, copied block, and endpoint heads; excludes native prefix'}
    reader.eval()
    with Path(path).open('w') as stream:
        for row in records:
            if not boundary_ends(row, include_terminal=with_targets):
                meter['empty_query_rows'] += 1
                continue
            encoded = encoder.encode(row, with_targets=with_targets)
            started = synced_time(reader.value.weight.device)
            predictions = predict_record(reader, encoded, row, include_terminal=with_targets)
            meter['seconds'] += synced_time(reader.value.weight.device) - started
            meter['tokens'] += encoded['hidden'].shape[1]
            meter['trajectories'] += 1
            for prediction in predictions:
                stream.write(json.dumps(prediction) + '\n')
    return meter


def load_reader(encoder, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    source = checkpoint.get('native_model_source')
    if source is not None and source != getattr(encoder, 'model_source', None):
        raise ValueError('Checkpoint and original model source paths differ')
    if checkpoint['block_index'] != encoder.block_index:
        raise ValueError('Checkpoint and native encoder block indices differ')
    reader = NativeParagraphReader(encoder.block, checkpoint['adapted'],
                                   rank=checkpoint['rank'], seed=checkpoint['seed'],
                                   split_heads=checkpoint.get('split_heads', False))
    required = {name for name, parameter in reader.named_parameters() if parameter.requires_grad}
    if set(checkpoint['state']) != required:
        raise ValueError('Checkpoint does not contain exactly the trainable reader parameters')
    reader.load_state_dict(checkpoint['state'], strict=False)
    return reader.eval()


def prepare_epoch_substitutions(entries, records, epochs):
    """Replace every pair-bearing training slot; keep its family and task dimensions."""
    slots = {row['trajectory']: row for row in records
             if row['split'] == 'train' and len(row['spans']) >= 2}
    heldout_rows = [row for row in records if row['split'] != 'train']
    heldout = {row['trajectory'] for row in heldout_rows}
    result = {}
    for entry in entries:
        epoch, slot, row = entry['epoch'], entry['slot_trajectory'], entry['record']
        assert epoch in range(2, epochs + 1) and slot in slots
        original = slots[slot]
        assert row['split'] == 'train' and row['family'] == original['family']
        assert row['trajectory'] not in heldout
        assert row['prompt_ids'] == original['prompt_ids']
        assert len(row['spans']) == len(original['spans'])
        assert len(row['boundaries']) == len(original['boundaries'])
        assert (row.get('factual_grade') is None) == (original.get('factual_grade') is None)

        ends, targets = boundary_spec(row)
        assert len(ends) == len(boundary_spec(original)[0]) and all(0 <= x <= 1 for x in targets)
        assert all(before in ends and after in ends and before < after for before, after in row['spans'])
        assert max(ends) <= len(row['response_ids'])

        epoch_rows = result.setdefault(epoch, {})
        assert slot not in epoch_rows
        epoch_rows[slot] = row
    assert set(result) == set(range(2, epochs + 1))
    for replacements in result.values():
        assert set(replacements) == set(slots)
        active = [replacements.get(row['trajectory'], row) for row in records if row['split'] == 'train']
        validate_records(active + heldout_rows, unseen_splits=('dev', 'test'))
    return result


def substitution_summary(train, replacements):
    different = [row for row in train if row['trajectory'] in replacements
                 and replacements[row['trajectory']]['response_ids'] != row['response_ids']]
    return dict(slots=len(replacements), different_native_paths=len(different),
                different_paragraph_pairs=sum(len(row['spans']) * (len(row['spans']) - 1) // 2
                                              for row in different),
                families_with_different_paths=len({row['family'] for row in different}),
                endpoint_draws=sorted({node['draws'] for row in replacements.values()
                                      for node in row['boundaries']}),
                native_trajectories=sorted({row['trajectory'] for row in replacements.values()}))


def fit_reader(encoder, records, output, adapted, future_weight=1.0, epochs=4,
               lr=1e-4, seed=17, rank=8, local_weight=1.0, batch_size=8, transitions=None, pooled=False,
               live_endpoints_only=False, epoch_substitutions=None, split_heads=False):
    """Select epoch by development local-contrast MSE; emit all endpoint values."""
    validate_records(records, unseen_splits=('dev', 'test'))
    if transitions is not None:
        validate_records(records + transitions['records'], with_targets=False,
                         unseen_splits=('dev', 'test'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train = [row for row in records if row['split'] == 'train']
    dev = [row for row in records if row['split'] == 'dev']
    assert train and dev
    selection = dict(split='dev', metric='local_mse',
                     mean_reduction_order=['paragraph_pair', 'trajectory', 'family'],
                     eligible_paths=[dict(family=row['family'], trajectory=row['trajectory'])
                                     for row in dev if len(row['spans']) >= 2])
    assert selection['eligible_paths'], 'Development set needs within-response paragraph comparisons'
    substitutions = ({} if epoch_substitutions is None
                     else prepare_epoch_substitutions(epoch_substitutions, records, epochs))
    if transitions is not None:
        assert set(transitions['enrolled_families']) <= {row['family'] for row in train}
    reader = NativeParagraphReader(encoder.block, adapted, rank=rank, seed=seed,
                                   split_heads=split_heads)
    native_check = reader.check_native(encoder.encode(train[0]))
    parameters = [p for p in reader.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    history, best, best_state, best_epoch = [], float('inf'), None, None
    weights, support = task_support(train, encoder, live_endpoints_only)
    baseline_support = support
    gradient_report = initial_gradient_report(reader, encoder, train, local_weight, future_weight,
                                              transitions=transitions, pooled=pooled,
                                              live_endpoints_only=live_endpoints_only)
    (output / 'initial_gradients.json').write_text(json.dumps(gradient_report, indent=2) + '\n')
    retained_cache = set(encoder.cache) if substitutions else None
    checkpoint_meta = dict(adapted=adapted, future_weight=future_weight, rank=rank, seed=seed,
                           training_families=list(dict.fromkeys(row['family'] for row in train)),
                           split_heads=split_heads,
                           live_endpoints_only=live_endpoints_only,
                           block_index=encoder.block_index, batch_size=batch_size, local_weight=local_weight,
                           native_model_source=getattr(encoder, 'model_source', None),
                           transition_target=('pooled' if pooled else 'true') if transitions else None)
    rng = random.Random(seed)
    for epoch in range(epochs + 1):
        train_metrics = []
        replacements = substitutions.get(epoch, {})
        if replacements:
            active = [replacements.get(row['trajectory'], row) for row in train]
            weights, support = task_support(active, encoder, live_endpoints_only, metadata_only=True)
        if epoch:
            reader.train()
            order = train.copy()
            rng.shuffle(order)
            steps = (len(order) + batch_size - 1) // batch_size
            child_batches = epoch_edges(transitions, seed, epoch, steps)
            for step, start in enumerate(range(0, len(order), batch_size)):
                batch = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                batch_metrics = []
                for slot in batch:
                    row = replacements.get(slot['trajectory'], slot)
                    cache_key = encoder.cache_key(row) if substitutions else None
                    loss, metrics = record_loss(reader, encoder.encode(row), row,
                                                future_weight, local_weight,
                                                task_weights=weights[(row['family'], row['trajectory'])],
                                                live_endpoints_only=live_endpoints_only)
                    (loss / len(batch)).backward()
                    if substitutions:
                        task_weights = weights[(row['family'], row['trajectory'])]
                        metrics.update(slot_trajectory=slot['trajectory'], trajectory=row['trajectory'],
                                       task_weights=task_weights, weighted_loss=float(loss.detach()))
                        if cache_key not in retained_cache:
                            encoder.evict(cache_key)
                    batch_metrics.append(metrics)
                edge_stats = []
                for row in child_batches[step]:
                    edge_loss, edge_metric = transition_loss(
                        reader, encoder.encode(row, with_targets=False), row, pooled)
                    (edge_loss / len(child_batches[step])).backward()
                    edge_stats.append(edge_metric['mse'])
                grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                before = reader.shared[0].weight.detach().clone()
                optimizer.step()
                train_metrics.append({'trajectories': batch_metrics, 'grad_norm': float(grad),
                                      'edge_count': len(edge_stats),
                                      'edge_raw_mse': sum(edge_stats) / len(edge_stats) if edge_stats else None,
                                      'shared_update_norm': float((reader.shared[0].weight.detach() - before).norm()),
                                      'shared_weight_norm': float(reader.shared[0].weight.detach().norm())})
        reader.eval()
        with torch.no_grad():
            dev_metrics = [record_loss(reader, encoder.encode(row), row,
                                       future_weight, local_weight)[1] for row in dev]
        by_family = {}
        for row, metrics in zip(dev, dev_metrics):
            if len(row['spans']) >= 2:
                if not math.isfinite(metrics['local_mse']):
                    raise ValueError(f'Nonfinite development local MSE at epoch {epoch}: '
                                     f"{row['family']}, {row['trajectory']}")
                by_family.setdefault(row['family'], []).append(metrics['local_mse'])
        assert by_family, 'Development set needs within-response paragraph comparisons'
        score = sum(sum(items) / len(items) for items in by_family.values()) / len(by_family)
        history.append({'epoch': epoch, 'dev_local_mse': score, 'train': train_metrics,
                        'dev': dev_metrics})
        if substitutions:
            history[-1].update(task_support=support, substitutions=substitution_summary(train, replacements),
                               active_loss_weights=dict(endpoint=1., paragraph=local_weight,
                                                        future=future_weight, transition=1. if transitions else 0.))
        print(json.dumps({'epoch': epoch, 'dev_local_mse': score}), flush=True)
        state = trainable_state(reader)
        if score < best:
            best = score
            best_state = state
            best_epoch = epoch
        if transitions is not None:
            torch.save(dict(checkpoint_meta, state=state, epoch=epoch, development_only=True),
                       output / f'reader-epoch{epoch}.pt')
        (output / 'history.json').write_text(json.dumps(history) + '\n')
    reader.load_state_dict(best_state, strict=False)
    torch.save(dict(checkpoint_meta, state=best_state, epoch=best_epoch,
                    best_dev_local_mse=best, selection=selection), output / 'reader.pt')
    inference_meter = write_predictions(reader, encoder, records, output / 'predictions.jsonl')
    report = {'native_check': native_check, 'best_dev_local_mse': best,
              'best_epoch': best_epoch, 'selection': selection,
              'training_families': checkpoint_meta['training_families'],
              'live_endpoints_only': live_endpoints_only,
              'parameters': sum(p.numel() for p in parameters), 'cache_bytes': encoder.cache_size,
              'reader_inference': inference_meter, 'batch_size': batch_size, 'task_support': baseline_support,
              'edge_support': None if transitions is None else transitions['support']}
    if substitutions:
        report['epoch_substitutions'] = {
            'sha256': hashlib.sha256(json.dumps(epoch_substitutions, sort_keys=True).encode()).hexdigest(),
            'epochs': {epoch: substitution_summary(train, rows) for epoch, rows in substitutions.items()},
            'cache': 'Retain original cache; evict each non-original substituted native input after its slot'}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return reader, report


def load_native_model(path, device='cuda'):
    import transformers
    config = transformers.AutoConfig.from_pretrained(path, local_files_only=True)
    architecture = getattr(transformers, config.architectures[0])
    return architecture.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                       attn_implementation='sdpa').to(device).eval()


def train_main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Train native paragraph values from tokenized manifests.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--actor-manifest')
    parser.add_argument('--transition-manifest')
    parser.add_argument('--epoch-substitutions', nargs=2, action='append', default=[],
                        metavar=('ARM', 'JSONL'), help='Epoch 2+ standard records keyed by original train slot')
    parser.add_argument('--checkpoint-root', help='Predict only from ARM/reader.pt; never fit or select')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--cache-gb', type=float, default=100.)
    parser.add_argument('--future-weight', type=float, default=1.)
    parser.add_argument('--local-weight', type=float, default=1.)
    parser.add_argument('--live-endpoints-only', action='store_true',
                        help='Mask terminal calibration errors; preserve historical sampling and denominators')
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    validate_records(records, with_targets=not args.checkpoint_root,
                     unseen_splits=() if args.checkpoint_root else ('dev', 'test'))
    transitions = None
    if args.transition_manifest:
        assert not args.checkpoint_root, 'Transition supervision cannot enter predict-only mode'
        groups = [json.loads(line) for line in Path(args.transition_manifest).read_text().splitlines()]
        transitions = prepare_transitions(groups)
        assert set(transitions['enrolled_families']) <= {row['family'] for row in records
                                                        if row['split'] == 'train'}
        del groups
    if args.arms is None:
        args.arms = (['adapted_joint', 'pooled_joint', 'adapted_outcome', 'frozen_joint'] if transitions
                     else ['frozen_joint', 'adapted_joint', 'frozen_outcome', 'adapted_outcome'])
    substitutions = {}
    for arm, path in args.epoch_substitutions:
        assert not args.checkpoint_root and arm in args.arms and arm not in substitutions
        substitutions[arm] = [json.loads(line) for line in Path(path).read_text().splitlines()]
        prepare_epoch_substitutions(substitutions[arm], records, args.epochs)
    actors = []
    if args.actor_manifest:
        actors = [json.loads(line) for line in Path(args.actor_manifest).read_text().splitlines()]
    children = [] if transitions is None else transitions['records']
    validate_records(records + actors + children, with_targets=False,
                     unseen_splits=() if args.checkpoint_root else ('dev', 'test'))
    model = load_native_model(args.model, args.device)
    encoder = NativeEncoder(model.model.language_model, cache_bytes=int(args.cache_gb * 1e9))
    encoder.model_source = str(Path(args.model).resolve())
    children = [] if transitions is None else transitions['records']
    estimate = sum(len(row['prompt_ids']) + len(row['response_ids'])
                   for row in records + actors + children)
    estimate *= encoder.block.hidden_size * 2
    print(json.dumps({'estimated_hidden_bytes': estimate, 'cache_limit': encoder.cache_limit}), flush=True)
    if estimate > encoder.cache_limit:
        raise MemoryError('Manifest exceeds activation cache allowance before encoding')
    for index, row in enumerate(records + actors):
        if args.checkpoint_root and not row['boundaries']:
            continue
        encoder.encode(row, with_targets=not args.checkpoint_root)
        if index % 20 == 0:
            print(json.dumps({'encoded': index + 1, 'cache_bytes': encoder.cache_size}), flush=True)
    for index, row in enumerate(children):
        encoder.encode(row, with_targets=False)
        if index % 100 == 0:
            print(json.dumps({'encoded_edges': index + 1, 'cache_bytes': encoder.cache_size}), flush=True)
    for arm in args.arms:
        if arm not in ('frozen_joint', 'adapted_joint', 'frozen_outcome', 'adapted_outcome',
                       'pooled_joint', 'narrow_joint', 'adapted_split_joint'):
            raise ValueError(arm)
        if arm == 'pooled_joint' and transitions is None and not args.checkpoint_root:
            raise ValueError('Pooled arm requires transition supervision')
        destination = Path(args.output) / arm
        if args.checkpoint_root:
            destination.mkdir(parents=True, exist_ok=False)
            reader = load_reader(encoder, Path(args.checkpoint_root) / arm / 'reader.pt')
            meter = write_predictions(reader, encoder, records, destination / 'predictions.jsonl',
                                      with_targets=False)
            (destination / 'inference.json').write_text(json.dumps(meter, indent=2) + '\n')
        else:
            reader, report = fit_reader(encoder, records, destination,
                                        adapted=arm.startswith('adapted') or arm in ('pooled_joint', 'narrow_joint'),
                                        future_weight=args.future_weight if arm.endswith('joint') else 0.,
                                        epochs=args.epochs, lr=args.lr, seed=args.seed,
                                        rank=args.rank, local_weight=args.local_weight,
                                        batch_size=args.batch_size, transitions=transitions, pooled=arm == 'pooled_joint',
                                        live_endpoints_only=args.live_endpoints_only,
                                        epoch_substitutions=substitutions.get(arm),
                                        split_heads=arm == 'adapted_split_joint')
        if actors:
            meter = write_predictions(reader, encoder, actors, destination / 'actor_predictions.jsonl',
                                      with_targets=not args.checkpoint_root)
            (destination / 'actor_inference.json').write_text(json.dumps(meter, indent=2) + '\n')
        del reader
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
    (Path(args.output) / 'native_inference.json').write_text(
        json.dumps(encoder.native_meter, indent=2) + '\n')


def score_main(argv=None):
    """Score explicit prefix boundaries without labels, terminal anchors or futures."""
    import argparse
    parser = argparse.ArgumentParser(description=score_main.__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-gb', type=float, default=8.)
    args = parser.parse_args(argv)

    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    validate_records(records, with_targets=False)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_native_model(args.model, args.device)
    encoder = NativeEncoder(model.model.language_model,
                            block_index=checkpoint['block_index'],
                            cache_bytes=int(args.cache_gb * 1e9))
    encoder.model_source = str(Path(args.model).resolve())
    reader = load_reader(encoder, args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    meter = write_predictions(reader, encoder, records, output / 'predictions.jsonl',
                              with_targets=False)
    (output / 'inference.json').write_text(json.dumps(meter, indent=2) + '\n')
    (output / 'native_inference.json').write_text(
        json.dumps(encoder.native_meter, indent=2) + '\n')


def main():
    import sys
    if sys.argv[1:2] == ['score']:
        score_main(sys.argv[2:])
    else:
        train_main(sys.argv[1:])


if __name__ == '__main__':
    main()
