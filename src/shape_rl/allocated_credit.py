"""Causal per-prefix allocation of the frozen physical stop-only fork.

N global responses, n local responses, G=8 siblings, D=2560 native coordinates,
P=17/23/29 gate features. Peer observations are reward, loss length and raw length.
"""
from collections import Counter
from hashlib import blake2b
import json
from pathlib import Path
import time

import numpy as np
import torch

from shape_rl.paired_credit import PairedControl
from shape_rl.peer_step import FrozenPeerFeatures


def allocation_features(prefixes_NT, hidden_ND, observations_N3, eligible_N,
                        prompt_length_N, G, priors, width):
    """Exclude the focal outcome before computing every peer statistic."""
    observed = observations_N3.double().cpu().numpy()
    eligible = eligible_N.cpu().numpy()
    prompts = prompt_length_N.cpu().numpy()
    counts = [Counter(row) for row in prefixes_NT.cpu().tolist()]
    norms = np.sqrt([sum(n*n for n in row.values()) for row in counts])
    hidden = hidden_ND.double().cpu().numpy().copy()
    if width == 29:
        hidden /= np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
    result = np.zeros((len(observed), width))

    for focal in np.flatnonzero(eligible):
        first = focal//G*G
        peers = [i for i in range(first, first+G) if i != focal]
        reward, length, raw_length = observed[peers].T
        other_sum = reward.sum()
        possible = [(outcome-(other_sum+outcome)/G) /
                    (np.sqrt((other_sum+outcome)*(G-other_sum-outcome)/(G*(G-1)))+1e-4)
                    for outcome in (0., 1.)]
        delta = possible[1]-possible[0]
        c, d2 = possible[0]/delta, delta**2
        terminal = 256*(reward+c)/np.maximum(length, 1)
        absorbed = length <= 2304
        backup = np.where(absorbed, terminal, priors[0]+c*priors[1])
        cost = np.clip(raw_length-256, 0, 2048)/2048
        values = np.stack((terminal, backup, terminal*backup, backup**2, cost, cost**2), axis=1)
        mt, mb, mtb, mb2, mc, mc2 = values.mean(0)
        var_b, cov_tb = mb2-mb*mb, mtb-mt*mb
        result[focal, :17] = [1., c, d2, np.log1p(prompts[focal]), reward.mean(),
            absorbed.mean(), np.log1p(length).mean(), mt, mb, mtb, mb2, mc, mc2,
            var_b, cov_tb, d2*var_b, d2*cov_tb]
        support = [i for i in peers if eligible[i]]
        if width == 17 or len(support) < 2:
            continue
        selected_values = values[eligible[peers]]
        lexical = np.array([sum(n*counts[i][token] for token, n in counts[focal].items()) /
                            (norms[focal]*norms[i]) for i in support])
        result[focal, 17:23] = rank_channels(lexical, selected_values)
        if width == 29:
            result[focal, 23:] = rank_channels(hidden[focal]@hidden[support].T, selected_values)
    return result



def rank_channels(similarity, channels):
    """Integer centered tie ranks cancel constant peer channels exactly."""
    less = (similarity[:, None] > similarity[None, :]).sum(1)
    ties = (similarity[:, None] == similarity[None, :]).sum(1)
    numerator = 2*less+ties-len(similarity)
    return numerator@(channels-channels[0])/max(np.abs(numerator).sum(), 1)


def fixed_gate(scores, threshold, tie_probability, seed, training_seed, step, first_row):
    """Tie randomness has no outcome, suffix, batch-rank or paid-count input."""
    selected = scores > threshold
    for i in np.flatnonzero(scores == threshold):
        key = f'allocated-credit-gate/{seed}/{training_seed}/{step}/{first_row+i}/256'.encode()
        uniform = int.from_bytes(blake2b(key, digest_size=8).digest(), 'little')/2**64
        selected[i] = uniform < tie_probability
    return selected


class AllocatedControl(PairedControl):
    """Buy a single unchanged physical fork only when its frozen causal gate selects it."""

    def __init__(self, deployment, arm, fit, base_model, branch_seed=71, gate_seed=93017):
        super().__init__(fit, None, base_model, branch_seed=branch_seed, stop_only=True)
        self.deployment = json.loads(Path(deployment).read_text())
        self.arm, self.gate_seed = arm, gate_seed
        self.gate = self.deployment['arms'][arm]
        priors = [self.fitted['live_reward_inverse_length'], self.fitted['live_inverse_length']]
        if not self.physical or self.deployment['beta'] != self.weights[0]:
            raise ValueError('Allocation requires the frozen physical stop-only coefficient')
        if self.deployment['priors'] != priors:
            raise ValueError('Allocation priors must match the frozen physical fit')
        if self.deployment['representation'] != 'last64':
            raise ValueError('Allocation requires canonical last64 features')
        with np.load(self.deployment['model_path']) as stored:
            self.mean = stored[f'{arm}_mean'].copy()
            self.scale = stored[f'{arm}_scale'].copy()
            self.matrix = stored[f'{arm}_coef'].copy()
        if self.matrix.shape != (self.gate['width'], 2) or self.gate['width'] not in (17, 23, 29):
            raise ValueError('Allocation gate has an incompatible feature contract')
        self.feature_reader, self.kernel_verified = None, False

    def select_rows(self, rewards_N, G, local, obs, eligible):
        started = time.perf_counter()
        device = obs['plain'].device
        keep = torch.tensor(eligible, device=device, dtype=torch.bool)
        prefixes = torch.zeros((len(keep), 256), device=device, dtype=torch.long)
        copied = min(obs['completion_ids'].shape[1], 256)
        prefixes[:, :copied] = obs['completion_ids'][:, :copied]
        hidden = torch.zeros((len(keep), 2560), device=device, dtype=torch.float32)
        lengths = []
        if self.gate['width'] == 29:
            hidden, lengths = self._features(obs, keep, hidden)
        observations = torch.stack((rewards_N[local].double(), obs['completion_mask'].sum(1).double(),
                                    obs['completion_lengths'].double()), dim=1)
        gathered = [self.gather(x.contiguous()) for x in
                    (prefixes, hidden, observations, keep, obs['prompt_mask'].sum(1))]
        features = allocation_features(*gathered, G, self.deployment['priors'], self.gate['width'])[local]
        predictions = ((features-self.mean)/self.scale)@self.matrix
        scores = predictions[:, 0]/np.clip(predictions[:, 1], 1, 2048)
        selected = fixed_gate(scores, self.gate['threshold'], self.gate['tie_probability'],
                              self.gate_seed, obs['training_seed'], obs['step'], local.start)
        selected &= np.asarray(eligible)
        self.selection_record = dict(arm=self.arm, features=features, predictions=predictions,
            scores=scores, eligible=eligible, selected=selected, gate=self.gate, gate_seed=self.gate_seed,
            first_row=local.start, raw_completion_lengths=obs['completion_lengths'].detach().cpu(),
            physical_beta=self.weights[0])
        self.selection_cost = [time.perf_counter()-started, sum(lengths),
            obs['flop_model'].forward(torch.tensor(lengths))+2*len(keep)*self.matrix.size,
            sum(eligible), int(selected.sum())]
        return selected.tolist()

    def _features(self, obs, keep, hidden):
        from credit import kernels

        if not self.kernel_verified:
            kernels.setup()
        lengths = []
        if keep.any():
            if self.feature_reader is None:
                self.feature_reader = FrozenPeerFeatures(self.deployment['base_model'], hidden.device)
            pairs = [(obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist(),
                      obs['completion_ids'][i, :256].tolist()) for i in keep.nonzero().flatten().tolist()]
            hidden[keep], lengths = self.feature_reader.features(pairs)
        if not self.kernel_verified:
            kernels.verify(forward_only=True)
            self.kernel_verified = True
        return hidden, lengths

    def forward(self, rewards_N, G, local, obs):
        result = super().forward(rewards_N, G, local, obs)
        obs['paired_replay']['allocation'] = self.selection_record
        costs = self.gather(obs['plain'].new_tensor([self.selection_cost], dtype=torch.float64))
        seconds, tokens, flops, eligible, paid = costs.sum(0).tolist()
        self.flops += self.selection_cost[2]
        self.metrics['reader_seconds'] += float(costs[:, 0].max())
        self.metrics['reader_prefill_tokens'] += tokens
        self.metrics['reader_flops'] += flops
        self.metrics['allocation_eligible'], self.metrics['allocation_paid'] = eligible, paid
        self.metrics['allocation_fraction'] = paid/eligible if eligible else 0.
        return result
