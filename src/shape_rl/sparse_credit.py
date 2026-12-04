"""Condition frozen prefix values on a fixed-budget set of native policy draws.

Each panel is one trajectory with fixed observed group mean and terminal reward.
The entire rank-local generation batch shares a budget chosen before sampling.
"""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from shape_rl.branches import point_seed, sample_point_values
from shape_rl.credit_allocation import calibrated, choose_counts, posterior, prior_at, uniform_counts


def file_digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def allocation_path(obs, folder):
    directory = Path(obs['output_dir']) / folder
    directory.mkdir(exist_ok=True)
    job = os.getenv('SLURM_JOB_ID', 'local')
    restart = os.getenv('SLURM_RESTART_COUNT', '0')
    return directory / f"update-{obs['step'] + 1:05d}-rank-{obs['rank']}-{job}-{restart}.json"


class SparseCorrection:
    def __init__(self, path, checkpoint, mode, seed):
        self.config = json.loads(Path(path).read_text())
        if self.config['checkpoint_sha256'] != file_digest(checkpoint):
            raise ValueError('Sparse calibration names a different frozen reader')
        if mode not in ('greedy', 'uniform'):
            raise ValueError('Sparse allocation must be greedy or uniform')
        self.mode, self.seed = mode, seed
        self.identity = dict(path=str(path), sha256=file_digest(path))

    def _plan(self, rows, means, rewards):
        priors, contrasts, indices = [], [], []
        for i, row in enumerate(rows):
            if not row:
                continue
            cuts = sorted(row)
            values = np.array([means[i], *[row[t] for t in cuts], rewards[i]], dtype=float)
            known = np.zeros(len(values), dtype=bool)
            known[[0, -1]] = True
            prior = prior_at(values, np.arange(len(values)) - 1, known, self.config['prior'])
            priors.append(prior)
            contrasts.append(np.diff(np.eye(len(values)), axis=0) / np.sqrt(len(values) - 1))
            indices.append((i, cuts))
        costs = sum(p[3][1:-1].sum() for p in priors)
        direct = self.config['direct_k'] * costs
        limit = self.config['budget_scale'] * direct / self.config['reduction']
        return priors, contrasts, indices, direct, limit

    def apply(self, obs, first_row, rows, means, rewards):
        started = time.perf_counter()
        priors, contrasts, indices, direct, limit = self._plan(rows, means, rewards)
        maximum = self.config['max_count']
        if self.mode == 'greedy':
            counts = choose_counts(priors, contrasts, limit, maximum)
        else:
            seed = point_seed(self.seed, obs['training_seed'], obs['step'], first_row, -1)
            counts = uniform_counts(priors, limit, maximum, seed)
        requests = [{} for _ in rows]
        for (i, cuts), count in zip(indices, counts, strict=True):
            requests[i] = {t:int(n) for t, n in zip(cuts, count[1:-1], strict=True)}
        outcomes, costs, flops = sample_point_values(obs, first_row, requests, self.seed)

        records, bias, squared_error, paid = [], 0., 0., 0
        for (i, cuts), prior, count in zip(indices, priors, counts, strict=True):
            observed = np.zeros((len(count), maximum), dtype=float)
            for j, t in enumerate(cuts, start=1):
                values = outcomes[i].get(t, [])
                observed[j, :len(values)] = values
                if values:
                    bias += prior[0][j] - np.mean(values)
                    squared_error += sum((prior[0][j] - np.asarray(values))**2)
                    paid += 1
            updated = posterior(prior, count, observed)
            rows[i] = dict(zip(cuts, updated[1:-1].tolist(), strict=True))
            records.append(dict(global_row=first_row + i, prompt_id=obs['prompt_keys'][i], positions=cuts,
                                counts=count[1:-1].tolist(), prior=prior[0][1:-1].tolist(),
                                posterior=updated[1:-1].tolist(), outcomes=[outcomes[i].get(t, []) for t in cuts]))
        predicted = sum(p[3] @ n for p, n in zip(priors, counts, strict=True))
        prefix_tokens = sum(int(obs['prompt_mask'][i].sum()) + t for i, cuts in indices for t in cuts)
        metrics = dict(sparse_batch_tries=len(rows), sparse_eligible_tries=len(indices),
                       sparse_eligible_points=sum(len(cuts) for _, cuts in indices),
                       sparse_paid_points=paid, sparse_bias_sum=float(bias), sparse_brier_sum=float(squared_error),
                       sparse_budget_tokens=limit, sparse_predicted_tokens=float(predicted),
                       sparse_mc8_predicted_tokens=direct,
                       mc8_branch_draws=self.config['direct_k'] * sum(len(cuts) for _, cuts in indices),
                       mc8_nominal_prefill_tokens=self.config['direct_k'] * prefix_tokens,
                       branch_points=costs[0], branch_draws=costs[1],
                       branch_tokens=costs[2], branch_prefix_tokens=costs[3], branch_decode_seconds=costs[4],
                       branch_seconds=time.perf_counter() - started, branch_flops=flops)
        if obs.get('training', True):
            self._save(obs, records, metrics)
        return rows, metrics, flops

    def first_cut(self, obs, first_row, rows, raw, means, others, mode):
        """Condition independent scalar priors without changing the full-path plan."""
        started = time.perf_counter()
        seed = f'{self.seed}/first-cut-256'
        requests = [{256: 1} if i in raw else {} for i in range(len(rows))]
        outcomes, costs, flops = sample_point_values(obs, first_row, requests, seed)
        fitted = self.config['prior']
        eta = fitted['eta']
        records = []
        for i, score in raw.items():
            reader = float(calibrated(np.asarray(score), fitted['calibration']))
            center = reader if mode == 'reader' else means[i]
            outcome, = outcomes[i][256]
            value = (1 - eta) * center + eta * outcome
            rows[i][256] = value
            records.append(dict(local_row=i, global_row=first_row + i, prompt_id=obs['prompt_keys'][i],
                                position=256, outcome=outcome, raw_reader=score, prior=center,
                                posterior=value, root=means[i], other_zero_cut_siblings=others[i],
                                seed=point_seed(seed, obs['training_seed'], obs['step'], first_row + i, 256)))
        seconds = time.perf_counter() - started
        metrics = dict(branch_points=costs[0], branch_draws=costs[1], branch_tokens=costs[2],
                       branch_prefix_tokens=costs[3], branch_decode_seconds=costs[4],
                       branch_seconds=seconds, branch_flops=flops,
                       first_cut_points=costs[0], first_cut_draws=costs[1], first_cut_tokens=costs[2],
                       first_cut_prefix_tokens=costs[3], first_cut_decode_seconds=costs[4],
                       first_cut_seconds=seconds, first_cut_flops=flops)
        if obs.get('training', True):
            with allocation_path(obs, 'first_cut_allocations').open('x') as handle:
                json.dump(dict(calibration=self.identity, mode=mode, eta=eta, seed_domain=seed,
                               training_seed=obs['training_seed'], metrics=metrics, rows=records), handle)
        return metrics, flops

    def _save(self, obs, records, metrics):
        with allocation_path(obs, 'sparse_allocations').open('x') as handle:
            json.dump(dict(calibration=self.identity, mode=self.mode, branch_seed=self.seed,
                           training_seed=obs['training_seed'], metrics=metrics, rows=records,
                           calibration_scope='Paid endpoints only; bias is pre-observation prediction minus draw mean'), handle)
