"""Paired-future control variate. N responses, G siblings, T response tokens."""
import json
import time
from pathlib import Path

import torch

from shape_rl.advantage import AdvantageEstimator
from shape_rl.branches import _draw_prefixes


def counterfactual_coefficients(rewards_N, G):
    """Change only the focal binary reward, retaining all other sampled siblings."""
    rewards_NG = rewards_N.view(-1, G).repeat_interleave(G, dim=0)
    focal_N = torch.arange(len(rewards_N), device=rewards_N.device) % G
    rows_N = torch.arange(len(rewards_N), device=rewards_N.device)
    coefficients = []
    for outcome in (0., 1.):
        hypothetical_NG = rewards_NG.clone()
        hypothetical_NG[rows_N, focal_N] = outcome
        coefficients.append((outcome - hypothetical_NG.mean(1)) / (hypothetical_NG.std(1) + 1e-4))
    return coefficients


def counterfactual_delta(rewards_N, G):
    zero, one = counterfactual_coefficients(rewards_N, G)
    return one - zero


def prefix_loss(logps_nT, coefficient_n, mask_nT, accumulation=1):
    """Average every response, including zero corrections; suffix weights never enter."""
    mask = mask_nT[:, :256]
    means = (logps_nT[:, :256] * mask).sum(1) / mask.sum(1).clamp_min(1)
    return -(coefficient_n.detach() * means).mean() / accumulation


def prefix_eligible(ids, grader, cap):
    prefix = ids[:256]
    return (len(ids) > 256 and cap > 256
            and not any(token in grader.stops for token in prefix)
            and grader.boundaries([prefix])[0][2] is None)


def physical_forecast(absorbed, reward, length, offset, live_reward, live_inverse):
    """Forecast the ordinary length-normalized coefficient in first-256-token units."""
    if absorbed:
        return 256 * (reward + offset) / length
    return live_reward + offset * live_inverse


class PairedControl(AdvantageEstimator):
    needs_rollouts = True
    samples_policy = True

    def __init__(self, fit, checkpoint, base_model, branch_seed=71, stop_only=False):
        super().__init__()
        self.fitted = json.loads(Path(fit).read_text())
        self.physical = self.fitted.get('form', 'raw') == 'physical'
        self.checkpoint, self.base_model = checkpoint, base_model
        self.branch_seed, self.stop_only, self.reader = branch_seed, stop_only, None
        if self.physical:
            coefficients = self.fitted['stop_only'] if stop_only else self.fitted
            self.weights = [float(coefficients['beta_stop']), float(coefficients['beta_hidden'])]
            self.hidden = self.weights[1] != 0
            if stop_only and self.hidden:
                raise ValueError('Stop-only physical correction requires a fit with beta_hidden=0')
        else:
            self.weights = [float(self.fitted['lambda']), 0.]
            self.hidden = not stop_only

    def _components(self, obs, row, response, ended, offset):
        grader = obs['first_box_grader']
        _, length, argument = grader.boundaries([response])[0]
        absorbed = ended or argument is not None or any(token in grader.stops for token in response)
        reward = grader.grade_ids([response], [obs['answers'][row]])[0] if absorbed else None
        if self.physical:
            value = physical_forecast(absorbed, reward, length, offset,
                                      self.fitted['live_reward_inverse_length'], self.fitted['live_inverse_length'])
            return [value, 0.], absorbed, reward, length
        value = reward if absorbed else (self.fitted['live_value'] if self.stop_only else 0.)
        return [value, 0.], absorbed, reward, length

    def select_rows(self, rewards_N, G, local, obs, eligible):
        return eligible

    def forward(self, rewards_N, G, local, obs):
        plain = obs['plain']
        generation = obs['generation']
        cap = generation.generation_kwargs.get('max_tokens', generation.max_completion_length)
        completions = [ids[:int(length)].tolist() for ids, length in
                       zip(obs['completion_ids'], obs['completion_lengths'], strict=True)]
        eligible = [prefix_eligible(ids, obs['first_box_grader'], cap) for ids in completions]
        selected = self.select_rows(rewards_N, G, local, obs, eligible)
        points = [(i, 256) for i, keep in enumerate(selected) if keep]
        devices = [plain.device] if plain.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            _, _, draws, costs, self.flops = _draw_prefixes(
                obs, local.start, points, [1] * len(points), self.branch_seed, horizon=2048)

        zero, one = counterfactual_coefficients(rewards_N, G)
        delta = (one - zero)[local]
        offsets = (zero[local] / delta).tolist()

        factual, fork = plain.new_zeros((len(plain), 2)), plain.new_zeros((len(plain), 2))
        started, lengths, head_flops, records = time.perf_counter(), [], 0., []
        live_pairs, live_targets = [], []
        for i, _, ids, _, outputs in draws:
            original = completions[i][:min(cap, 2304)]
            factual_ended = len(completions[i]) <= 2304 or len(original) == cap
            fork_ended = outputs[0].finish_reason == 'stop' or len(ids[0]) == cap
            outcomes = []
            for target, response, ended in ((factual, original, factual_ended), (fork, ids[0], fork_ended)):
                value, absorbed, reward, length = self._components(obs, i, response, ended, offsets[i])
                target[i] = plain.new_tensor(value)
                outcomes.append(dict(absorbed=absorbed, reward=reward, length=length))
                if self.hidden and not absorbed:
                    prompt = obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist()
                    live_pairs.append((prompt, response))
                    live_targets.append((target, i))
            records.append(dict(row=local.start + i, factual_ids=original, fork_ids=ids[0],
                                factual_ended=factual_ended, fork_ended=fork_ended, outcomes=outcomes,
                                fork_finish_reason=outputs[0].finish_reason))

        if live_pairs:
            from shape_rl.paired_reader import FrozenLaterReader
            if self.reader is None:
                self.reader = FrozenLaterReader(self.checkpoint, self.base_model, plain.device)
            values, lengths, head_flops = self.reader.values(live_pairs)
            for (target, row), value in zip(live_targets, values, strict=True):
                target[row, int(self.physical)] = value - self.fitted['live_f_mean'] if self.physical else value

        reader_flops = obs['flop_model'].forward(torch.tensor(lengths)) + head_flops
        self.flops += reader_flops
        correction = delta * ((fork - factual) * plain.new_tensor(self.weights)).sum(1)
        obs['paired_coefficient'] = correction.detach()
        obs['paired_replay'] = dict(rows=records, factual=factual.cpu(), fork=fork.cpu(),
                                    delta=delta.cpu(), offset=offsets, coefficient=correction.cpu(), fit=self.fitted,
                                    weights=self.weights, physical=self.physical, stop_only=self.stop_only)
        local_cost = [*costs, time.perf_counter() - started, sum(lengths), reader_flops,
                      sum(selected), correction.abs().sum().item()]
        totals = self.gather(plain.new_tensor([local_cost], dtype=torch.float64))
        names = ('branch_points', 'branch_draws', 'branch_tokens', 'branch_prefix_tokens',
                 'branch_decode_seconds', 'reader_seconds', 'reader_prefill_tokens', 'reader_flops',
                 'paired_children', 'paired_absolute_correction')
        self.metrics = {name: float(totals[:, j].max() if name.endswith('seconds') else totals[:, j].sum())
                        for j, name in enumerate(names)}
        self.metrics['paired_beta_stop'], self.metrics['paired_beta_hidden'] = self.weights
        return plain
