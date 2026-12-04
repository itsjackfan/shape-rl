"""Exchangeable suffix control. N responses, T completion tokens, C=factual/fork."""
import torch

from shape_rl.paired_credit import PairedControl


def suffix_loss(logps_NT, lengths_N, coefficient_N, accumulation=1):
    """Sum only sampled tokens after 256; coefficients already contain beta*d/256."""
    positions_T = torch.arange(logps_NT.shape[1], device=logps_NT.device)
    mask_NT = (positions_T >= 256) & (positions_T < lengths_N[:, None])
    sums_N = (logps_NT * mask_NT).sum(1)
    return -(coefficient_N.detach() * sums_N).mean() / accumulation


class PairedSuffix(PairedControl):
    """Keep the physical shared-prefix control and add the matched suffix difference."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.physical or not self.stop_only:
            raise ValueError('PairedSuffix requires the frozen physical stop-only fit')

    def forward(self, rewards_N, G, local, obs):
        plain = super().forward(rewards_N, G, local, obs)
        replay = obs['paired_replay']
        n = len(plain)
        lengths_NC = torch.zeros((n, 2), dtype=torch.long, device=plain.device)
        # Ineligible rows retain a harmless real token so every rank executes the same model calls.
        forks = [row[:1].tolist() for row in obs['completion_ids']]
        for record in replay['rows']:
            row = record['row'] - local.start
            for side, key in enumerate(('factual_ids', 'fork_ids')):
                length = min(len(record[key]), record['outcomes'][side]['length'], 2304)
                lengths_NC[row, side] = length
            forks[row] = record['fork_ids'][:int(lengths_NC[row, 1])]

        width = max(map(len, forks))
        ids_NT = obs['completion_ids'].new_zeros((n, width))
        mask_NT = ids_NT.new_zeros((n, width))
        for row, ids in enumerate(forks):
            ids_NT[row, :len(ids)] = ids_NT.new_tensor(ids)
            mask_NT[row, :len(ids)] = 1
        values_NC = torch.stack((replay['factual'][:, 0], replay['fork'][:, 0]), dim=1).to(plain)
        signs_C = plain.new_tensor([-1., 1.])
        coefficient_NC = self.weights[0] * replay['delta'].to(plain)[:, None] * values_NC * signs_C / 256
        obs.update(paired_suffix_ids=ids_NT, paired_suffix_mask=mask_NT,
                   paired_suffix_lengths=lengths_NC, paired_suffix_coefficients=coefficient_NC.detach())
        replay['suffix_lengths'] = lengths_NC.cpu()
        replay['suffix_coefficients'] = coefficient_NC.detach().cpu()
        self.flops += 3 * obs['flop_model'].forward(obs['prompt_mask'].sum(1) + mask_NT.sum(1))
        return plain
