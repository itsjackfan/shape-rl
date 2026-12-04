"""Frozen, answer-blind prefix values for the existing temporal-difference rule.

n local responses, T response tokens, D frozen decoder width. Each response uses
one teacher-forced frozen decoder pass through its last requested boundary.
"""
import time

import torch
from trl.trainer.utils import nanstd

from shape_rl.advantage import StepCredit
from shape_rl.predictive_adapter import load_reader, prefix_features
from shape_rl.sampled_credit import sampled_metrics, td_coefficients


class FrozenPrefixReader:
    def __init__(self, checkpoint, base_model, device):
        from shape_rl.flops import _no_zero3
        from shape_rl.hidden import load_model

        self.adapter, self.metadata = load_reader(checkpoint, device)
        contract = self.metadata['feature_contract']
        if (contract['layer'], contract['context_tokens'], contract['block_tokens']) != (20, 2048, 128):
            raise ValueError('Reader feature contract differs from the supported layer and block layout')
        if base_model is not None and base_model != contract['model']:
            raise ValueError('Frozen base model differs from the reader training checkpoint')
        with _no_zero3():
            self.base = load_model(contract['model'], dtype=torch.bfloat16).to(device)
        self.base.requires_grad_(False)
        self.decoder = self.base.get_decoder()
        self.device = device

    @torch.inference_mode()
    def values(self, prompt, response, positions):
        if not positions:
            return {}, 0, 0.
        ids = torch.tensor([prompt + response[:max(positions)]], device=self.device)
        result = []

        def capture(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            normalized = self.decoder.norm(hidden)
            for position in positions:
                context, mask, endpoint = prefix_features(
                    normalized, ids.new_tensor([len(prompt)]), ids.new_tensor([position]))
                result.append(self.adapter.predict(context, mask, endpoint).item())

        handle = self.decoder.layers[19].register_forward_hook(capture)
        try:
            self.decoder(input_ids=ids, use_cache=False)
        finally:
            handle.remove()
        # Dense projections plus both attention products. Decoder costs are separate.
        parameters = sum(p.numel() for p in self.adapter.encoder.parameters())
        parameters += sum(p.numel() for p in self.adapter.value.parameters())
        width = self.adapter.encoder.position.shape[-1]
        adapter_flops = len(positions) * (2 * parameters * 17 + 4 * width * 17**2)
        return dict(zip(positions, result, strict=True)), ids.numel(), float(adapter_flops)


class HiddenStep(StepCredit):
    """Use frozen prefix values with exactly the sampled-credit TD coefficients."""
    samples_policy = True

    def __init__(self, checkpoint, base_model, weight, boundary_rule='paragraph',
                 grid=512, target=1024, window=256, sparse_calibration=None,
                 sparse_mode='greedy', branch_seed=71, preserve_response_mean=False,
                 token_normalize_residual=False, first_cut_prior=None, group_root_only=False):
        from shape_rl.stretch_boundaries import validate_rule

        super().__init__(weight)
        validate_rule(boundary_rule, target, window)
        if first_cut_prior not in (None, 'reader', 'group'):
            raise ValueError('First-cut prior must be reader, group, or None')
        if first_cut_prior is not None and sparse_calibration is None:
            raise ValueError('First-cut posterior requires the locked sparse calibration')
        if group_root_only and (sparse_calibration is not None or first_cut_prior is not None):
            raise ValueError('Group-root control requires no sparse calibration or first-cut prior')
        self.checkpoint, self.base_model = checkpoint, base_model
        self.boundary_rule, self.grid = boundary_rule, grid
        self.target, self.boundary_window = target, window
        self.reader = None
        self.sparse_calibration, self.sparse_mode = sparse_calibration, sparse_mode
        self.branch_seed, self.correction = branch_seed, None
        self.preserve_response_mean = preserve_response_mean or token_normalize_residual
        self.token_normalize_residual = token_normalize_residual
        self.first_cut_prior = first_cut_prior
        self.group_root_only = group_root_only

    def _first_cut_rows(self, obs, positions, mixed, G, local):
        zero = obs['plain'].new_tensor([not cuts for cuts in positions], dtype=torch.long)
        all_zero = self.gather(zero.contiguous())
        others = (all_zero.view(-1, G).sum(1).repeat_interleave(G) - all_zero)[local]
        selected = []
        for i, cuts in enumerate(positions):
            alive = obs['boxes'][i][0] > 256 and int(obs['completion_lengths'][i]) > 256
            selected.append(bool(mixed[i] and alive and 256 not in cuts and 2 * others[i] > G - 1))
        return selected, others.tolist()

    def _values(self, obs, positions, eligible):
        rows, lengths, adapter_flops = [], [], 0.
        for i, cuts in enumerate(positions):
            if not eligible[i] or not cuts or not self.weight:
                rows.append({})
                continue
            if self.reader is None:
                self.reader = FrozenPrefixReader(self.checkpoint, self.base_model, obs['plain'].device)
            prompt = obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist()
            response = obs['completion_ids'][i].tolist()
            values, length, flops = self.reader.values(prompt, response, cuts)
            rows.append(values)
            lengths.append(length)
            adapter_flops += flops
        self.flops = obs['flop_model'].forward(torch.tensor(lengths)) + adapter_flops
        return rows, sum(lengths), adapter_flops

    def forward(self, rewards_N, G, local, obs):
        from shape_rl.branches import credit_positions

        plain_n, mask_nT = obs['plain'], obs['completion_mask']
        grouped = rewards_N.view(-1, G)
        std_n = nanstd(grouped, dim=1).repeat_interleave(G)[local]
        means_n = grouped.mean(1).repeat_interleave(G)[local]
        positions, _ = credit_positions(obs, self.boundary_rule, self.grid, self.target, self.boundary_window)
        selected, others = [], []
        if self.first_cut_prior is not None and self.weight:
            selected, others = self._first_cut_rows(obs, positions, std_n.ne(0), G, local)
            positions = [sorted([*cuts, 256]) if chosen else cuts
                         for cuts, chosen in zip(positions, selected, strict=True)]
        started = time.perf_counter()
        if self.group_root_only:
            rows = [{t: root for t in cuts} if eligible and self.weight else {}
                    for cuts, root, eligible in zip(positions, means_n.tolist(), std_n.ne(0).tolist())]
            self.flops, tokens, adapter_flops = 0., 0, 0.
        else:
            rows, tokens, adapter_flops = self._values(obs, positions, std_n.ne(0).tolist())
        early = {i: rows[i].pop(256) for i, chosen in enumerate(selected) if chosen}
        seconds = time.perf_counter() - started
        feature_flops = self.flops
        sparse = {}
        if self.sparse_calibration and self.weight:
            from shape_rl.sparse_credit import SparseCorrection
            if self.correction is None:
                self.correction = SparseCorrection(
                    self.sparse_calibration, self.checkpoint, self.sparse_mode, self.branch_seed)
            obs['training'] = self.training
            device = plain_n.device
            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                rows, sparse, extra = self.correction.apply(
                    obs, local.start, rows, means_n.tolist(), rewards_N[local].tolist())
                if self.first_cut_prior is not None:
                    early_metrics, early_flops = self.correction.first_cut(
                        obs, local.start, rows, early, means_n.tolist(), others, self.first_cut_prior)
                    sparse.update({name: sparse.get(name, 0.) + value for name, value in early_metrics.items()})
                    extra += early_flops
            self.flops += extra
        adv_nT, support_nT = td_coefficients(
            plain_n, std_n, mask_nT, obs['boxes'], rows, rewards_N[local], means_n, self.weight)
        if self.preserve_response_mean:
            length_n = mask_nT.sum(1).float()
            local_mean_n = adv_nT.sum(1) / length_n.clamp_min(1)
            adv_nT = adv_nT + (plain_n - local_mean_n)[:, None] * mask_nT
            if self.token_normalize_residual:
                # GRPO divides every response by its length. Use one token denominator for the local term.
                mean_length = self.gather(length_n.contiguous()).mean().clamp_min(1)
                ordinary_nT = plain_n[:, None] * mask_nT
                adv_nT = ordinary_nT + (adv_nT - ordinary_nT) * (length_n / mean_length)[:, None]
        if 'sample_positions' in obs:
            obs['sample_positions'].extend(map(list, rows))
        self.metrics = sampled_metrics(
            adv_nT, plain_n, mask_nT, support_nT, obs['boxes'], obs['try_weights'], self.gather)
        costs = self.gather(plain_n.new_tensor([[seconds, tokens, feature_flops, adapter_flops]], dtype=torch.float64))
        self.metrics.update(reader_seconds=float(costs[:, 0].max()),
                            reader_prefill_tokens=float(costs[:, 1].sum()),
                            reader_flops=float(costs[:, 2].sum()),
                            adapter_flops=float(costs[:, 3].sum()))
        if sparse:
            self._sparse_metrics(sparse, plain_n)
        return adv_nT

    def _sparse_metrics(self, sparse, reference):
        names = sorted(sparse)
        values = self.gather(reference.new_tensor([[sparse[k] for k in names]], dtype=torch.float64))
        for j, name in enumerate(names):
            column = values[:, j]
            aggregate = column.max() if name.endswith('_seconds') else column.sum()
            self.metrics[name] = float(aggregate)
            for rank, value in enumerate(values[:, j].tolist()):
                self.metrics[f'rank_{rank}/{name}'] = value
        paid = self.metrics['sparse_paid_points']
        draws = self.metrics['branch_draws'] - self.metrics.get('first_cut_draws', 0.)
        self.metrics['paid_prediction_bias'] = self.metrics['sparse_bias_sum'] / paid if paid else float('nan')
        self.metrics['paid_prediction_brier'] = self.metrics['sparse_brier_sum'] / draws if draws else float('nan')
