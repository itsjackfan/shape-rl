"""Causal early forecast with independent half-rate audits.

N global responses, n local responses, G siblings, D=2560 native coordinates,
P=7 metadata coordinates, C=2 physical moments (256R/L and 256/L).
"""
from collections import Counter, defaultdict
from hashlib import blake2b
import json
from pathlib import Path
import time

import numpy as np
import torch

from shape_rl.advantage import AdvantageEstimator
from shape_rl.branches import _draw_prefixes
from shape_rl.paired_credit import PairedControl, counterfactual_coefficients, prefix_eligible

METADATA = ['intercept', 'loo_BR', 'loo_BL', 'loo_reward', 'loo_absorbed', 'loo_log_length', 'log_prompt_tokens']


def physical_moments(reward_n, length_n, priors_C):
    length_n = length_n.double()
    absorbed_n = length_n.le(2304)
    inverse_n = 256/length_n.clamp_min(1)
    return torch.stack((torch.where(absorbed_n, inverse_n*reward_n, priors_C[0]),
                        torch.where(absorbed_n, inverse_n, priors_C[1])), dim=1)


def peer_metadata(values_N5, G, local, prompt_length_n):
    """Exclude the focal row before reduction, including when a group spans ranks."""
    indices = torch.arange(G, device=values_N5.device).expand(G, -1)
    peers = indices[~torch.eye(G, dtype=torch.bool, device=values_N5.device)].view(G, G-1)
    groups_PG5 = values_N5.view(-1, G, 5)
    means_N5 = groups_PG5[:, peers].mean(2).flatten(0, 1)
    return torch.cat((torch.ones_like(prompt_length_n[:, None]), means_N5[local],
                      prompt_length_n.log1p()[:, None]), dim=1)



def peer_rank_features(prefixes_NT, hidden_ND, moments_NC, eligible_N, G):
    """Centered average-tie cosine ranks transfer only eligible nonfocal sibling observations."""
    tokens = prefixes_NT.cpu().tolist()
    hidden = hidden_ND.double().cpu().numpy().copy()
    moments = moments_NC.double().cpu().numpy()
    eligible = eligible_N.cpu().numpy()
    hidden /= np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
    counts = [Counter(row) for row in tokens]
    norms = np.sqrt([sum(n*n for n in row.values()) for row in counts])
    result = np.zeros((len(tokens), 4))
    for focal in np.flatnonzero(eligible):
        first = focal//G*G
        peers = [i for i in range(first, first+G) if i != focal and eligible[i]]
        if len(peers) < 2:
            continue
        lexical = np.array([sum(n*counts[i][token] for token, n in counts[focal].items()) /
                            (norms[focal]*norms[i]) for i in peers])
        geometry = hidden[focal]@hidden[peers].T
        result[focal, :2] = rank_transfer(lexical, moments[peers])
        result[focal, 2:] = rank_transfer(geometry, moments[peers])
    return moments_NC.new_tensor(result)


def rank_transfer(similarity, observations):
    """Average ranks, centered and normalized by their absolute sum."""
    ranks = (similarity[:, None] > similarity[None, :]).sum(1).astype(float)
    ranks += .5*(similarity[:, None] == similarity[None, :]).sum(1)
    ranks -= ranks.mean()
    return ranks@observations/max(np.abs(ranks).sum(), 1.)


def audit_rows(eligible_n, seed, training_seed, step, first_row):
    """Independent hash-domain Bernoulli(1/2), with no response-derived inputs."""
    selected = []
    for row, eligible in enumerate(eligible_n.tolist(), first_row):
        key = f'early-control-audit/{seed}/{training_seed}/{step}/{row}/256'.encode()
        value = int.from_bytes(blake2b(key, digest_size=8).digest(), 'little')
        selected.append(eligible and value < 2**63)
    return eligible_n.new_tensor(selected)


def audited_forecast(prediction_n, fork_n, audited_n, probability):
    return prediction_n+audited_n.to(prediction_n.dtype)*(fork_n-prediction_n)/probability


class FrozenEarlyForecast:
    """Use canonical standalone endpoint extraction and the frozen linear readout."""

    def __init__(self, fit, selection, device, batch_size=1):
        with np.load(fit) as stored:
            self.native_DC = torch.tensor(stored['native'], device=device, dtype=torch.float64)
            self.metadata_PC = torch.tensor(stored['metadata'], device=device, dtype=torch.float64)
            self.priors_C = torch.tensor(stored['priors'], device=device, dtype=torch.float64)
        self.selection = selection
        self.representation = selection.get('representation', 'endpoint')
        if self.representation not in ('endpoint', 'last64'):
            raise ValueError('Unknown early hidden representation')
        self.device, self.batch_size, self.base = device, batch_size, None
        if self.native_DC.shape != (2560, 2) or self.metadata_PC.shape != (7, 2):
            raise ValueError('Early forecast requires the frozen native2560 and metadata7 contract')
        if selection['metadata_columns'] != METADATA:
            raise ValueError('Early forecast metadata ordering differs from the fitted model')

    def _decoder(self):
        from shape_rl.flops import _no_zero3
        from shape_rl.hidden import load_model

        if self.base is None:
            devices = [self.device] if torch.device(self.device).type == 'cuda' else []
            with torch.random.fork_rng(devices=devices), _no_zero3():
                self.base = load_model(self.selection['base_model'], dtype=torch.bfloat16).to(self.device)
            self.base.requires_grad_(False)
        return self.base.get_decoder()

    @torch.inference_mode()
    def features(self, pairs):
        decoder = self._decoder()
        buckets = defaultdict(list)
        for row, (prompt, prefix) in enumerate(pairs):
            if len(prefix) != 256:
                raise ValueError('Early native features require exactly256 response tokens')
            buckets[len(prompt)+256].append(row)
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                return self._features(decoder, pairs, buckets)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def _features(self, decoder, pairs, buckets):
        result_nD = torch.empty((len(pairs), 2560), device=self.device, dtype=torch.float32)
        for length, rows in buckets.items():
            for start in range(0, len(rows), self.batch_size):
                indices = rows[start:start+self.batch_size]
                result_nD[indices] = self._batch_features(decoder, pairs, indices, length)
        return result_nD, [len(prompt)+256 for prompt, _ in pairs]

    def _batch_features(self, decoder, pairs, indices, length):
        ids = torch.tensor([pairs[i][0]+pairs[i][1] for i in indices], device=self.device)
        positions = torch.tensor([[len(pairs[i][0])-1, length-1] for i in indices], device=self.device)
        captured = []

        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if self.representation == 'last64':
                captured.append(decoder.norm(hidden[:, -64:]).float().mean(1))
            else:
                selected = hidden[torch.arange(len(indices), device=self.device)[:, None], positions]
                captured.append(decoder.norm(selected).float()[:, 1])

        handle = decoder.layers[31].register_forward_hook(hook)
        try:
            decoder(input_ids=ids, use_cache=False)
        finally:
            handle.remove()
        return captured[0]

    @torch.inference_mode()
    def predict(self, pairs, metadata_nP):
        if self.native_DC.any():
            hidden_nD, lengths = self.features(pairs)
            prediction_nC = hidden_nD.double()@self.native_DC
        else:
            prediction_nC = metadata_nP.new_zeros((len(pairs), 2))
            lengths = []
        prediction_nC += metadata_nP.double()@self.metadata_PC
        head_flops = 2*len(pairs)*(self.native_DC.numel()+self.metadata_PC.numel())
        return prediction_nC, lengths, head_flops


class EarlyControl(PairedControl):
    """Retain ordinary GRPO and replace only the paired fork by an unbiased half-audited forecast."""

    def __init__(self, fit, calibration, branch_seed=71, audit_seed=93017,
                 audit_probability=.5, reader_batch_size=1):
        AdvantageEstimator.__init__(self)
        if audit_probability != .5:
            raise ValueError('Online early control is authorized only for q=0.5; q=0 is offline-only')
        if reader_batch_size != 1:
            raise ValueError('Frozen early coordinates require standalone batch1 extraction')
        self.selection = json.loads(Path(calibration).read_text())
        self.weight = float(self.selection['coefficients']['half_hidden'])
        self.fit, self.reader_batch_size = fit, reader_batch_size
        self.branch_seed, self.audit_seed, self.probability = branch_seed, audit_seed, audit_probability
        self.physical, self.stop_only, self.reader = True, True, None
        with np.load(fit) as stored:
            priors = stored['priors'].tolist()
        if priors != self.selection['priors']:
            raise ValueError('Early forecast physical priors differ from its calibration')
        self.fitted = dict(live_reward_inverse_length=priors[0], live_inverse_length=priors[1])

    def forward(self, rewards_N, G, local, obs):
        plain = obs['plain']
        priors = plain.new_tensor([self.fitted['live_reward_inverse_length'],
                                  self.fitted['live_inverse_length']], dtype=torch.float64)
        length = obs['completion_mask'].sum(1).double()
        moments_nC = physical_moments(rewards_N[local].double(), length, priors)
        values_n5 = torch.cat((moments_nC, rewards_N[local, None].double(),
                              length.le(2304)[:, None].double(), length.log1p()[:, None]), dim=1)
        metadata_nP = peer_metadata(self.gather(values_n5.contiguous()), G, local,
                                   obs['prompt_mask'].sum(1).double())
        zero, one = counterfactual_coefficients(rewards_N, G)
        delta_n = (one-zero)[local].double()
        offset_n = zero[local].double()/delta_n
        factual_n = torch.zeros_like(offset_n)

        generation = obs['generation']
        cap = generation.generation_kwargs.get('max_tokens', generation.max_completion_length)
        completions = [ids[:int(n)].tolist() for ids, n in
                       zip(obs['completion_ids'], obs['completion_lengths'], strict=True)]
        eligible_n = plain.new_tensor([prefix_eligible(ids, obs['first_box_grader'], cap)
                                       for ids in completions], dtype=torch.bool)
        audited_n = audit_rows(eligible_n, self.audit_seed, obs['training_seed'], obs['step'], local.start)
        selected = eligible_n.nonzero().flatten().tolist()
        factual_moments_nC = moments_nC.clone()
        for i in selected:
            short = completions[i][:min(cap, 2304)]
            ended = len(completions[i]) <= 2304 or len(short) == cap
            component, absorbed, reward, loss_length = self._components(
                obs, i, short, ended, float(offset_n[i]))
            factual_n[i] = component[0]
            factual_moments_nC[i] = (priors if not absorbed else
                priors.new_tensor([256*reward/loss_length, 256/loss_length]))

        pairs = [(obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist(), completions[i][:256]) for i in selected]
        prediction_n = torch.zeros_like(factual_n)
        started, lengths, head_flops = time.perf_counter(), [], 0.
        factual_n4 = torch.cat((factual_moments_nC, rewards_N[local, None].double(),
                                length[:, None]/16384), dim=1)
        context = dict(obs=obs, G=G, local=local, eligible=eligible_n, moments=factual_moments_nC)
        forecasts, lengths, head_flops = self._prediction(
            pairs, metadata_nP[eligible_n], factual_n4[eligible_n], context)
        prediction_n[eligible_n] = forecasts[:, 0]+offset_n[eligible_n]*forecasts[:, 1]
        reader_seconds = time.perf_counter()-started
        reader_flops = obs['flop_model'].forward(torch.tensor(lengths))+head_flops

        points = [(i, 256) for i in audited_n.nonzero().flatten().tolist()]
        devices = [plain.device] if plain.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            _, _, draws, costs, branch_flops = _draw_prefixes(
                obs, local.start, points, [1]*len(points), self.branch_seed, horizon=2048)
        fork_n, records = torch.zeros_like(factual_n), []
        for i, _, ids, _, outputs in draws:
            ended = outputs[0].finish_reason == 'stop' or len(ids[0]) == cap
            component, absorbed, reward, loss_length = self._components(obs, i, ids[0], ended, float(offset_n[i]))
            fork_n[i] = component[0]
            records.append(dict(row=local.start+i, fork_ids=ids[0], absorbed=absorbed,
                                reward=reward, loss_length=loss_length, finish_reason=outputs[0].finish_reason))
        substitute_n = audited_forecast(prediction_n, fork_n, audited_n, self.probability)
        correction_n = (self.weight*delta_n*(substitute_n-factual_n)*eligible_n).to(plain.dtype)
        obs['paired_coefficient'] = correction_n.detach()
        obs['paired_replay'] = dict(mechanism='early_half_audited', rows=records, weight=self.weight,
            probability=self.probability, audited=audited_n.cpu(), eligible=eligible_n.cpu(),
            metadata=metadata_nP.cpu(), prediction=prediction_n.cpu(), factual=factual_n.cpu(),
            fork=fork_n.cpu(), substitute=substitute_n.cpu(), delta=delta_n.cpu(), offset=offset_n.cpu(),
            coefficient=correction_n.cpu())
        self.flops = reader_flops+branch_flops
        self._cost_metrics(plain, costs, reader_seconds, lengths, reader_flops, eligible_n, audited_n)
        return plain

    def _prediction(self, pairs, metadata, factual, context=None):
        if not pairs:
            return metadata.new_zeros((0, 2)), [], 0.
        if self.reader is None:
            self.reader = FrozenEarlyForecast(self.fit, self.selection, metadata.device, self.reader_batch_size)
        return self.reader.predict(pairs, metadata)

    def _cost_metrics(self, plain, costs, seconds, lengths, flops, eligible, audited):
        values = [*costs, seconds, sum(lengths), flops, int(eligible.sum()), int(audited.sum())]
        gathered = self.gather(plain.new_tensor([values], dtype=torch.float64))
        names = ('branch_points', 'branch_draws', 'branch_tokens', 'branch_prefix_tokens',
                 'branch_decode_seconds', 'reader_seconds', 'reader_prefill_tokens', 'reader_flops',
                 'early_eligible', 'early_audited')
        self.metrics = {name:float(gathered[:, i].max() if name.endswith('seconds') else gathered[:, i].sum())
                        for i, name in enumerate(names)}
        count = self.metrics['early_eligible']
        self.metrics['early_audit_fraction'] = self.metrics['early_audited']/count if count else 0.
        self.metrics['early_lambda'] = self.weight


class PosteriorEarlyControl(EarlyControl):
    """Impute the independent fork using factual outcomes and optional causal hidden scores."""

    widths = {'factual': 11, 'factual_hidden': 13}

    def __init__(self, deployment, arm='factual_hidden', **kwargs):
        if arm not in self.widths:
            raise ValueError(f'Posterior arm must be one of {tuple(self.widths)}')
        frozen = json.loads(Path(deployment).read_text())
        super().__init__(frozen['early_model'], frozen['early_selection'], **kwargs)
        self.arm, self.weight = arm, float(frozen['coefficients'][arm])
        with np.load(frozen['posterior_model']) as stored:
            self.posterior_PC = torch.from_numpy(stored[arm].copy())
            if stored['priors'].tolist() != self.selection['priors']:
                raise ValueError('Posterior physical priors differ from the early forecast')
        if self.posterior_PC.shape != (self.widths[arm], 2):
            raise ValueError('Posterior matrix width differs from the selected feature contract')

    def _prediction(self, pairs, metadata, factual, context=None):
        inputs = [metadata.double(), factual.double()]
        lengths, flops = [], 0.
        if self.arm == 'factual_hidden':
            early, lengths, flops = super()._prediction(pairs, metadata, factual)
            inputs.append(early)
        design = torch.cat(inputs, dim=1)
        matrix = self.posterior_PC.to(device=metadata.device, dtype=torch.float64)
        return design@matrix, lengths, flops+2*len(pairs)*matrix.numel()


class PeerPosteriorControl(PosteriorEarlyControl):
    """Transfer sibling physical observations by lexical or frozen hidden similarity."""

    widths = {'lexical': 13, 'geometry': 15}

    def __init__(self, deployment, arm='geometry', **kwargs):
        super().__init__(deployment, arm, **kwargs)
        self.selection = dict(self.selection, representation='last64')

    def forward(self, rewards_N, G, local, obs):
        result = super().forward(rewards_N, G, local, obs)
        obs['paired_replay'].update(peer_arm=self.arm, peer_features=self.peer_n4.detach().cpu())
        return result

    def _prediction(self, pairs, metadata, factual, context=None):
        eligible, moments = context['eligible'], context['moments']
        prefixes = torch.zeros((len(eligible), 256), device=metadata.device, dtype=torch.long)
        hidden = torch.zeros((len(eligible), 2560), device=metadata.device, dtype=torch.float32)
        lengths = []
        if pairs:
            prefixes[eligible] = torch.tensor([prefix for _, prefix in pairs], device=metadata.device)
            if self.arm == 'geometry':
                if self.reader is None:
                    self.reader = FrozenEarlyForecast(self.fit, self.selection, metadata.device)
                hidden[eligible], lengths = self.reader.features(pairs)

        global_values = [self.gather(x.contiguous()) for x in (prefixes, hidden, moments, eligible)]
        peers = peer_rank_features(*global_values, context['G'])
        self.peer_n4 = peers[context['local']]
        width = 2 if self.arm == 'lexical' else 4
        design = torch.cat((metadata.double(), factual.double(), self.peer_n4[eligible, :width]), dim=1)
        matrix = self.posterior_PC.to(device=metadata.device, dtype=torch.float64)
        return design@matrix, lengths, 2*len(pairs)*matrix.numel()
