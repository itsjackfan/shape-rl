"""Biased early-token shaping from shared-support sibling success differences.

N global responses, n local responses, G=8 siblings, T response tokens,
D=2560 frozen hidden coordinates, C=1 lexical or C=2 lexical/geometric slopes.
"""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from trl.trainer.utils import nanstd

from shape_rl.advantage import AdvantageEstimator, group_relative
from shape_rl.early_control import FrozenEarlyForecast
from shape_rl.paired_credit import prefix_eligible


class FrozenPeerFeatures(FrozenEarlyForecast):
    """Reuse the production causal reader without loading a physical-moment head."""

    def __init__(self, base_model, device):
        self.selection = {'base_model': base_model}
        self.representation = 'last64'
        self.device, self.batch_size, self.base = device, 1, None


def rank_difference(first, second, rewards):
    """Subtract rational rank transfers before division, preserving exact zero contrasts."""
    weights, denominators = [], []
    for similarity in (first, second):
        less = (similarity[:, None] > similarity[None, :]).sum(1)
        ties = (similarity[:, None] == similarity[None, :]).sum(1)
        weight = 2*less+ties-len(similarity)
        weights.append(weight)
        denominators.append(max(int(np.abs(weight).sum()), 1))
    first_denominator, second_denominator = denominators
    contrast = weights[0]*second_denominator-weights[1]*first_denominator
    numerator = int(contrast@np.asarray(rewards, dtype=np.int64))
    return numerator/(first_denominator*second_denominator)


def pair_differences(prefixes_NT, hidden_ND, rewards_N, eligible_N, G, slopes):
    """Predict i minus j using only the same eligible siblings outside both i and j."""
    result = np.zeros((len(rewards_N), G))
    if not slopes:
        return rewards_N.new_tensor(result, dtype=torch.float64)
    counts = [Counter(row) for row in prefixes_NT.cpu().tolist()]
    norms = np.sqrt([sum(n*n for n in row.values()) for row in counts])
    rewards = rewards_N.double().cpu().numpy()
    eligible = eligible_N.cpu().numpy()
    hidden = None
    if len(slopes) == 2:
        hidden = hidden_ND.double().cpu().numpy().copy()
        hidden /= np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)

    for first in range(0, len(rewards), G):
        children = [i for i in range(first, first+G) if eligible[i]]
        for a, i in enumerate(children):
            for j in children[a+1:]:
                support = [k for k in children if k not in (i, j)]
                if len(support) < 2:
                    continue
                lexical = []
                for query in (i, j):
                    lexical.append(np.array([sum(n*counts[k][token] for token, n in counts[query].items()) /
                                             (norms[query]*norms[k]) for k in support]))
                difference = slopes[0]*rank_difference(*lexical, rewards[support])
                if hidden is not None:
                    difference += slopes[1]*rank_difference(hidden[i]@hidden[support].T,
                                                           hidden[j]@hidden[support].T, rewards[support])
                result[i, j-first] = difference
                result[j, i-first] = -result[i, j-first]
    return rewards_N.new_tensor(result, dtype=torch.float64)


def peer_coefficients(rewards_N, eligible_N, differences_NG, G, weight):
    """Replace eligible pair reward contrasts before the ordinary GRPO denominator."""
    grouped_PG = rewards_N.view(-1, G)
    rewards_PG = grouped_PG.double()
    eligible_PG = eligible_N.view(-1, G)
    pairs_PGG = eligible_PG[:, :, None] & eligible_PG[:, None, :]
    observed_PGG = rewards_PG[:, :, None]-rewards_PG[:, None, :]
    residual_PGG = differences_NG.view(-1, G, G)-observed_PGG
    std_P = nanstd(grouped_PG, dim=1)
    denominator_P = (std_P+1e-4).double()
    correction_PG = weight/G*(residual_PGG*pairs_PGG).sum(2)/denominator_P[:, None]
    correction_PG[std_P == 0] = 0
    return correction_PG.flatten()


class PeerStep(AdvantageEstimator):
    """Change only early token advantages; ordinary TRL loss weighting remains intact."""

    needs_rollouts = True
    # Reuse rollout lengths, first-box grading and first-update replay, without drawing forks.
    samples_policy = True
    widths = {'nohidden': 0, 'lexical': 1, 'geometry': 2}

    def __init__(self, deployment, arm='geometry'):
        super().__init__()
        self.fitted = json.loads(Path(deployment).read_text())
        self.arm, self.reader = arm, None
        self.slopes = tuple(map(float, self.fitted['slopes'][arm]))
        self.weight = float(self.fitted['shrinkage'][arm])
        if len(self.slopes) != self.widths[arm] or not 0 <= self.weight <= 1:
            raise ValueError('Peer-step fit requires the arm slopes and shrinkage in [0,1]')
        if self.fitted['representation'] != 'last64':
            raise ValueError('Peer-step geometry requires the canonical last64 representation')

    def forward(self, rewards_N, G, local, obs):
        from accelerate.utils import gather_object
        from credit import kernels

        plain_n, mask_nT = obs['plain'], obs['completion_mask']
        assert G == 8 and rewards_N.isfinite().all() and ((rewards_N == 0) | (rewards_N == 1)).all()
        torch.testing.assert_close(plain_n, group_relative(rewards_N, G)[local], atol=1e-6, rtol=1e-5)
        prompt_keys = gather_object(obs['prompt_keys'])
        assert all(len(set(prompt_keys[i:i+G])) == 1 for i in range(0, len(prompt_keys), G))
        generation = obs['generation']
        cap = generation.generation_kwargs.get('max_tokens', generation.max_completion_length)
        completions = [ids[:int(length)].tolist() for ids, length in
                       zip(obs['completion_ids'], obs['completion_lengths'], strict=True)]
        eligible_n = plain_n.new_tensor([prefix_eligible(ids, obs['first_box_grader'], cap)
                                        for ids in completions], dtype=torch.bool)
        prefixes_nT = torch.zeros((len(plain_n), 256), device=plain_n.device, dtype=torch.long)
        selected = eligible_n.nonzero().flatten().tolist()
        pairs = [(obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist(), completions[i][:256])
                 for i in selected]
        if pairs:
            prefixes_nT[eligible_n] = torch.tensor([prefix for _, prefix in pairs], device=plain_n.device)

        started, lengths = time.perf_counter(), []
        hidden_nD = torch.zeros((len(plain_n), 2560), device=plain_n.device)
        if self.arm == 'geometry' and self.weight and pairs:
            if self.reader is None:
                self.reader = FrozenPeerFeatures(self.fitted['base_model'], plain_n.device)
            hidden_nD[eligible_n], lengths = self.reader.features(pairs)
        if self.arm == 'geometry' and self.weight:
            kernels.verify(forward_only=True)
        seconds = time.perf_counter()-started
        self.flops = float(obs['flop_model'].forward(torch.tensor(lengths))) if lengths else 0.

        # Every rank makes the same collectives, including ranks with no eligible local row.
        prefixes_NT = self.gather(prefixes_nT.contiguous())
        eligible_N = self.gather(eligible_n.contiguous())
        hidden_ND = self.gather(hidden_nD.contiguous()) if self.arm == 'geometry' else None
        slopes = self.slopes if self.weight else ()
        differences_NG = pair_differences(prefixes_NT, hidden_ND, rewards_N, eligible_N, G, slopes)
        correction_N = peer_coefficients(rewards_N, eligible_N, differences_NG, G, self.weight)
        correction_n = correction_N[local].to(plain_n.dtype)
        result_nT = plain_n[:, None].expand_as(mask_nT).clone()
        result_nT[:, :256] += correction_n[:, None]
        if 'sample_positions' in obs:
            obs['sample_positions'].extend([[256] if e else [] for e in eligible_n.tolist()])

        obs['paired_replay'] = dict(mechanism='peer_step', arm=self.arm, weight=self.weight,
            slopes=self.slopes, rewards=rewards_N.detach().cpu(), eligible=eligible_N.cpu(),
            differences=differences_NG.cpu(), correction=correction_n.cpu(),
            hidden=hidden_ND.cpu() if hidden_ND is not None and obs['step'] == 0 else None)
        cost = self.gather(plain_n.new_tensor([[seconds, sum(lengths), self.flops]], dtype=torch.float64))
        self.metrics = dict(branch_draws=0., branch_tokens=0., reader_seconds=float(cost[:, 0].max()),
            reader_prefill_tokens=float(cost[:, 1].sum()), reader_flops=float(cost[:, 2].sum()),
            peer_eligible=float(eligible_N.sum()), peer_lambda=self.weight,
            peer_adjustment_rms=float(correction_N.square().mean().sqrt()),
            peer_adjustment_max=float(correction_N.abs().max()))
        return result_nT
