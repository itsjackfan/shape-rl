"""Multiply GRPO advantages by predicted or sampled chunk-success changes.

N: global responses.
T: response tokens.
"""
from functools import wraps
from itertools import pairwise
import json
from pathlib import Path
import time

import torch

from shape_rl.advantage import AdvantageEstimator, group_relative
from shape_rl.stretch_boundaries import stretch_boundaries


def reader_costs(forward):
    @wraps(forward)
    def measured(self, rewards_N, G, local, obs):
        started = time.perf_counter()
        self.flops = 0.
        result = forward(self, rewards_N, G, local, obs)
        costs = self.gather(result.new_tensor([[time.perf_counter() - started, self.flops]]))
        self.metrics.update(credit_seconds=float(costs[:, 0].max()),
                            credit_flops=float(costs[:, 1].sum()))
        return result
    return measured


class ChunkWeight(AdvantageEstimator):
    needs_rollouts = True

    def __init__(self, checkpoint, reward_mode, rule, stop_mode, early_factor=0.6, answer_factor=1.2, scale=1.0):
        super().__init__()
        self.checkpoint = checkpoint
        self.reward_mode, self.rule, self.stop_mode = reward_mode, rule, stop_mode
        self.early_factor, self.answer_factor, self.scale = early_factor, answer_factor, scale
        self.reader = None

    @reader_costs
    @torch.inference_mode()
    def forward(self, rewards_N, G, local, obs):
        sparse_N = 2 * rewards_N - 1 if self.reward_mode == 'signed' else rewards_N
        advantage_N = group_relative(sparse_N, G)[local]
        weights_NT = torch.ones_like(obs['completion_mask'], dtype=advantage_N.dtype)
        shift_NT = torch.zeros_like(weights_NT)
        grader = obs['first_box_grader']
        rows = []
        for row, (start, _, answer) in enumerate(obs['boxes']):
            length = int(obs['completion_lengths'][row])
            ids = obs['completion_ids'][row, :length].tolist()
            content = ids[:start] if answer is not None else ids[:-1] if ids[-1] in grader.stops else ids
            ends = [0, *(mark.end for mark in stretch_boundaries(content, grader.tokenizer))]
            rows.append((ids, content, ends, answer))
        values_by_row = self.values(obs, local, rows, advantage_N, rewards_N, G)
        for row, (ids, content, ends, answer) in enumerate(rows):
            values = values_by_row[row]
            if values:
                for begin, end in pairwise(ends):
                    credit = values[end] - values[begin]
                    if self.rule == 'additive':
                        shift_NT[row, begin:end] = self.scale * credit
                        continue
                    weight = credit if self.rule == 'direct' else credit.exp()
                    if self.rule in ('direct', 'signed_exp'):
                        weight = weight * sparse_N[local][row]
                    weights_NT[row, begin:end] = weight
            # Early stop means an explicit stop without a recognized answer, not a length cap.
            if self.stop_mode in ('early', 'both') and answer is None and ids[-1] in grader.stops:
                weights_NT[row] *= self.early_factor
            if self.stop_mode in ('answer', 'both') and answer is not None:
                weights_NT[row] *= self.answer_factor
        return (advantage_N[:, None] + shift_NT) * weights_NT * obs['completion_mask']

    def values(self, obs, local, rows, advantage_N, rewards_N, G):
        if self.reader is None:
            self.reader = FrozenChunkReader(self.checkpoint, obs['plain'].device)
        result = []
        for row, (_, content, ends, _) in enumerate(rows):
            values = {}
            if len(ends) > 1 and advantage_N[row] != 0:
                prompt = obs['prompt_ids'][row][obs['prompt_mask'][row].bool()].tolist()
                values = self.reader.values(prompt, content, ends)
                self.flops += self.reader.flops
            result.append(values)
        return result


class SampledChunkWeight(ChunkWeight):
    samples_policy = True

    def __init__(self, reward_mode, rule, stop_mode, draws=8, branch_seed=71,
                 early_factor=0.6, answer_factor=1.2, scale=1.0):
        super().__init__(None, reward_mode, rule, stop_mode, early_factor, answer_factor, scale)
        self.draws, self.branch_seed = draws, branch_seed

    def values(self, obs, local, rows, advantage_N, rewards_N, G):
        """Share continuation sampling evenly across ranks. The empty prefix takes the group mean reward."""
        from accelerate.utils import gather_object
        from vllm import SamplingParams
        from shape_rl.branches import point_seed

        generation, grader = obs['generation'], obs['first_box_grader']
        decoding = dict(repetition_penalty=generation.repetition_penalty, temperature=generation.temperature,
                        top_p=generation.top_p, top_k=generation.top_k, min_p=generation.min_p or 0.)
        decoding.update(generation.generation_kwargs)
        cap = decoding.pop('max_tokens', generation.max_completion_length)
        requests = []
        for row, (_, content, ends, _) in enumerate(rows):
            if len(ends) > 1 and advantage_N[row] != 0:
                prompt = obs['prompt_ids'][row][obs['prompt_mask'][row].bool()].tolist()
                requests += [(local.start + row, end, prompt + content[:end], obs['answers'][row])
                             for end in ends if 0 < end < cap]
        # Deal requests round-robin from the longest remaining budget so both engines decode similar token counts.
        everything = sorted(gather_object(requests), key=lambda request: (request[1], request[0]))
        mine = everything[obs['rank']::obs['world']]
        params = [SamplingParams(**decoding, n=self.draws, max_tokens=cap - end, logprobs=None, detokenize=False,
                                 seed=point_seed(self.branch_seed, obs['training_seed'], obs['step'], row, end))
                  for row, end, _, _ in mine]
        started = time.perf_counter()
        outputs = generation.llm.generate([dict(prompt_token_ids=ids) for _, _, ids, _ in mine],
                                          sampling_params=params, use_tqdm=False) if mine else []
        seconds = time.perf_counter() - started
        results, lengths, generated = [], [], 0
        for (row, end, ids, answer), output in zip(mine, outputs, strict=True):
            suffixes = [draw.token_ids for draw in sorted(output.outputs, key=lambda draw: draw.index)]
            prefix = ids[len(ids) - end:]
            scores = grader.grade_ids([prefix + list(suffix) for suffix in suffixes], [answer] * self.draws)
            results.append((row, end, sum(scores) / self.draws))
            generated += sum(map(len, suffixes))
            lengths.extend(len(ids) + len(suffix) for suffix in suffixes)
        self.flops = obs['flop_model'].forward(torch.tensor(lengths, dtype=torch.float64))

        baseline_N = rewards_N.view(-1, G).mean(1).repeat_interleave(G)
        values = [{} for _ in rows]
        for row, (_, _, ends, _) in enumerate(rows):
            if len(ends) > 1 and advantage_N[row] != 0:
                values[row][0] = baseline_N[local.start + row]
                if ends[-1] == cap:
                    values[row][cap] = rewards_N[local.start + row]
        for row, end, value in gather_object(results):
            if local.start <= row < local.stop:
                values[row - local.start][end] = obs['plain'].new_tensor(value)
        folder = Path(obs['output_dir']) / 'credits'
        folder.mkdir(exist_ok=True)
        with (folder / f"step_{obs['step'] + 1:05d}_rank_{obs['rank']}.jsonl").open('w') as stream:
            for row, (_, _, ends, answer) in enumerate(rows):
                if values[row]:
                    stream.write(json.dumps(dict(global_row=local.start + row, reward=float(rewards_N[local.start + row]),
                                                 ends=ends, boxed=answer is not None,
                                                 values={str(end): float(v) for end, v in values[row].items()})) + '\n')
        costs = obs['plain'].new_tensor([[len(mine), len(lengths), generated, sum(lengths) - generated, seconds]],
                                        dtype=torch.float64)
        totals = self.gather(costs)
        self.metrics = dict(zip(('branch_points', 'branch_draws', 'branch_tokens', 'branch_prefix_tokens'),
                                totals[:, :4].sum(0).tolist()))
        self.metrics['branch_decode_seconds'] = float(totals[:, 4].max())
        self.metrics['branch_decode_skew_seconds'] = float(totals[:, 4].max() - totals[:, 4].min())
        return values


class FrozenChunkReader:
    def __init__(self, checkpoint, device):
        from shape_rl.flops import _no_zero3
        from shape_rl.value_reader import NativeEncoder, load_native_model, load_reader

        metadata = torch.load(checkpoint, map_location='cpu', weights_only=True)
        source = metadata['native_model_source']
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []), _no_zero3():
            self.model = load_native_model(source, device)
            self.encoder = NativeEncoder(self.model.model.language_model, cache_bytes=0)
            self.encoder.model_source = source
            self.reader = load_reader(self.encoder, checkpoint).requires_grad_(False)
        blocks = [*self.encoder.model.layers[:self.encoder.block_index + 1], self.reader.block]
        self.parameters = sum(p.numel() for block in blocks for p in block.parameters())
        self.full_attention = sum(block.block_type == 'full_attention' for block in blocks)
        config = self.model.config.get_text_config()
        self.attention_width = config.num_attention_heads * config.head_dim
        self.head_parameters = sum(p.numel() for name, p in self.reader.named_parameters()
                                   if not name.startswith('block.'))

    def values(self, prompt, response, ends):
        from shape_rl.value_reader import move_tree

        record = dict(prompt_ids=prompt, response_ids=response,
                      boundaries=[dict(end=end) for end in ends])
        encoded = self.encoder.encode(record, cache=False, with_targets=False)
        device = self.reader.value.weight.device
        inputs = move_tree(dict(hidden=encoded['hidden'], kwargs=encoded['kwargs']), device)
        indices_N = torch.tensor([len(prompt) + end - 1 for end in ends], device=device)
        values_N, _ = self.reader(inputs['hidden'], inputs['kwargs'], indices_N)
        length = len(prompt) + max(ends)
        self.flops = (2 * self.parameters * length
                      + 2 * self.full_attention * self.attention_width * length * (length + 1)
                      + 2 * self.head_parameters * len(ends))
        return dict(zip(ends, values_N, strict=True))
