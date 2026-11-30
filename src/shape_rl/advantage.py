"""Estimate per-response and per-token advantages from rewards and rollout observations.

N global tries, n local tries, G tries per prompt, T completion tokens, P prompt groups.
Rows g*G through (g+1)*G-1 belong to prompt g. The local slice selects this process's rows."""
from itertools import pairwise

import torch
from torch import nn
from trl.trainer.utils import nanstd


def group_relative(rewards_N, G: int):
    """Subtract the prompt group's mean reward and divide by its sample standard deviation plus 1e-4."""
    r_PG = rewards_N.view(-1, G)
    a_PG = r_PG - r_PG.nanmean(1, keepdim=True)
    a_PG = a_PG / (nanstd(r_PG, dim=1).unsqueeze(1) + 1e-4)
    return a_PG.flatten()


class AdvantageEstimator(nn.Module):
    """Return an advantage per try (n,) or token (n, T). Report local estimator work in flops
    and scalar diagnostics in metrics."""

    def __init__(self):
        super().__init__()
        self.flops, self.metrics, self.gather = 0.0, {}, lambda x: x

    def forward(self, rewards_N, G: int, local: slice, obs: dict) -> torch.Tensor:
        raise NotImplementedError


class ZeroAdvantage(AdvantageEstimator):
    def forward(self, rewards_N, G, local, obs):
        return torch.zeros_like(rewards_N[local])


class StepCredit(AdvantageEstimator):
    """Spread each value change evenly over its span, the tokens between scored positions.
    For a span [b,e), each token receives q = (value[e] - value[b]) / (e - b). Other tokens start at q = 0.
    On active tokens the correction is L * (q - mean_active(q)), where L counts all loss tokens in the try.
    A window restricts active tokens to the specified width before the first box and requires a box.
    Clip by shrinking all corrections in the try together, then multiply by weight / (group reward std + 1e-4).
    A constant-reward group gets zero correction. Adding the correction preserves the try's mean advantage."""
    needs_rollouts = True

    def __init__(self, weight, window=None, clip=None):
        super().__init__()
        self.weight, self.window, self.clip = weight, window, clip

    def _coefficients(self, plain_n, std_n, mask_nT, boxes, values, spans):
        if self.weight == 0:
            plain_nT = plain_n[:, None] * mask_nT
            return plain_nT, torch.zeros_like(plain_nT), torch.zeros_like(mask_nT, dtype=torch.bool)

        q_nT = torch.zeros_like(mask_nT, dtype=plain_n.dtype)
        support_nT = torch.zeros_like(mask_nT, dtype=torch.bool)
        active_nT = mask_nT.bool().clone()
        for i, ((start, _, arg), row, neighbors) in enumerate(zip(boxes, values, spans, strict=True)):
            if self.window is not None:
                active_nT[i, :max(0, start - self.window)] = False
                active_nT[i, start if arg is not None else 0:] = False
            for begin, end in neighbors:
                if begin in row and end in row:
                    q_nT[i, begin:end] = (row[end] - row[begin]) / (end - begin)
                    support_nT[i, begin:end] = True

        L_n1 = mask_nT.sum(1, keepdim=True)
        mean_n1 = (q_nT * active_nT).sum(1, keepdim=True) / active_nT.sum(1, keepdim=True).clamp(min=1)
        delta_nT = L_n1 * (q_nT - mean_n1) * active_nT
        if self.clip is not None:
            peak_n1 = delta_nT.abs().amax(1, keepdim=True)
            delta_nT *= self.clip / peak_n1.clamp(min=max(self.clip, 1e-30))
        delta_nT *= (self.weight * (std_n != 0) / (std_n + 1e-4))[:, None]
        return plain_n[:, None] * mask_nT + delta_nT, delta_nT, support_nT & active_nT


class ConservedStep(StepCredit):
    """Estimate prefix values with a reader, a trained adapter and readout that forecast answer categories.
    Compute credit from the change in value between adjacent scored positions on a fixed token grid."""
    def __init__(self, checkpoint, readout, weight, window=None, clip=None):
        super().__init__(weight, window, clip)
        self.checkpoint, self.readout = checkpoint, readout
        self.reader = None

    def coefficients(self, plain_n, std_n, mask_nT, boxes, values):
        from credit.estimator import STEP

        spans = (((end - STEP, end) for end in row) for row in values)
        return self._coefficients(plain_n, std_n, mask_nT, boxes, values, spans)

    def _read(self, obs, rewards_N, G, local):
        from accelerate.utils import gather_object
        from credit import kernels
        from credit.reader import GridReader, unmatched_grades

        n = local.stop - local.start
        if obs["smoke"]:
            assert obs["world"] == 2 and G == 8 and n % G, "reader smoke needs two ranks splitting an eight-try group"
        rows = []
        for i, (start, _, arg) in enumerate(obs["boxes"]):
            prompt = obs["prompt_ids"][i][obs["prompt_mask"][i].bool()].tolist()
            prefix = obs["completion_ids"][i, :start].tolist()
            row = (prompt, prefix, arg, float(rewards_N[local][i]))
            rows.append((local.start + i, row))
        indexed = gather_object(rows)
        identities, rows = zip(*indexed)
        if obs["smoke"]:
            assert list(identities) == list(range(len(rows))), "rollout gather changed row identities"
        groups = {i: rows[i:i + G] for i in range(0, len(rows), G)}
        for group in groups.values():
            assert all(r[0] == group[0][0] for r in group), "TRL generation group spans distinct prompts"
        priors = unmatched_grades(groups)
        rank = obs["rank"]
        device = rewards_N.device
        if self.reader is None:
            self.reader = GridReader(self.checkpoint, self.readout, device, obs["flop_model"])
        self.reader.flops = 0.
        shards, errors = [], []
        for g, (i, group) in enumerate(groups.items()):
            if g % obs["world"] != rank:
                continue
            values, differences = self.reader.values(group, priors[i], smoke=obs["smoke"] and not errors)
            errors.extend(differences)
            shards.extend(zip(identities[i:i + G], values))

        kernels.verify(forward_only=True)  # Only the reader's forward kernels run here.
        if shards and not any(tuner.cache for tuner in kernels._tuners()):
            raise RuntimeError("no pinned FLA kernel executed on this reader rank")
        if obs["smoke"]:
            measured = gather_object(errors)
            if not measured or not all(error <= 0.01 for error in measured):
                raise ValueError(f"offline/online smoke requires common values within 0.01: {measured}")
        self.flops = self.reader.flops
        result = sorted(gather_object(shards))
        returned = result[local]
        if obs["smoke"]:
            assert [i for i, _ in returned] == list(range(local.start, local.stop)), "reader returned other rows"
            split_start = n // G * G
            split_rows = list(range(split_start, split_start + G))
            observed = [i for i, _ in returned if i in split_rows]
            print(f"[smoke rank {rank}] split_group_rows={split_rows} returned_rows={observed}", flush=True)
        return [values for _, values in returned]

    def forward(self, rewards_N, G, local, obs):
        import time
        from accelerate.utils import pad_across_processes

        mask_nT, plain_n = obs["completion_mask"], obs["plain"]
        device = plain_n.device
        smoke = obs["smoke"]
        if smoke:
            assert self.weight != 0, "reader smoke requires a nonzero correction weight"
            torch.cuda.reset_peak_memory_stats(device)
            initial_memory = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        rows = self._read(obs, rewards_N, G, local) if self.weight else [{} for _ in plain_n]
        seconds = time.perf_counter() - start if self.weight else 0.
        if "sample_positions" in obs:
            obs["sample_positions"].extend(map(list, rows))
        std_n = nanstd(rewards_N.view(-1, G), dim=1).repeat_interleave(G)[local]
        adv_nT, delta_nT, support_nT = self.coefficients(plain_n, std_n, mask_nT, obs["boxes"], rows)

        abs_K = delta_nT[mask_nT.bool()].abs()
        all_K = self.gather(pad_across_processes(abs_K, dim=0, pad_index=-1))
        all_K = all_K[all_K >= 0]
        quantiles = all_K.quantile(all_K.new_tensor([.5, .9, .99, 1.])).tolist()
        self.metrics = dict(zip(("correction_p50", "correction_p90", "correction_p99", "correction_max"), quantiles))
        plain_nT = plain_n[:, None] * mask_nT
        sums = torch.stack([support_nT.sum(), mask_nT.sum(), adv_nT.square().sum(), plain_nT.square().sum()])
        supported, tokens, second, base = self.gather(sums[None]).sum(0).tolist()
        timing = plain_n.new_tensor([seconds, self.flops], dtype=torch.float64)
        costs = self.gather(timing[None])
        coverage = supported / max(1, tokens) if self.weight else float("nan")
        self.metrics.update(supported_share=coverage, second_moment_ratio=second/base if base else float("nan"),
                            reader_seconds=float(costs[:, 0].max()), reader_flops=float(costs[:, 1].sum()))
        if smoke:
            assert supported > 0 and quantiles[-1] > 0, "reader smoke needs a supported nonzero correction"
            zero = ConservedStep(self.checkpoint, self.readout, weight=0)
            zero_nT, _, _ = zero.coefficients(plain_n, std_n, mask_nT, obs["boxes"], rows)
            zero_equal = torch.equal(zero_nT, plain_nT) and torch.equal(plain_n, group_relative(rewards_N, G)[local])
            means_n = adv_nT.sum(1) / mask_nT.sum(1).clamp(min=1)
            torch.testing.assert_close(means_n, plain_n, atol=1e-5, rtol=1e-5)
            assert zero_equal, "TRL and weight-zero GRPO coefficients differ"
            peak = torch.cuda.max_memory_allocated(device) - initial_memory
            print(f"[smoke rank {obs['rank']}] mean_error={(means_n-plain_n).abs().max():.3g} "
                  f"weight_zero_equal={zero_equal} reader_extra_peak_GiB={peak/2**30:.2f} {self.metrics}", flush=True)
        return adv_nT


class DeltaWeight(AdvantageEstimator):
    """Weight each paragraph's tokens by a frozen reader's predicted change d in the chance of a correct answer.
    Paragraphs after the first and before the first box get w = max(0, 1 + scale * s * d). With sign_aware, s is the
    sign of the try's group-relative advantage, so a helpful paragraph gains credit in a good try and loses blame in a
    bad one. Otherwise s = 1. All other tokens keep w = 1. The token advantage is the try's advantage times w."""
    needs_rollouts = True

    def __init__(self, checkpoint, scale=1.0, sign_aware=True, batch_size=4):
        super().__init__()
        self.checkpoint, self.scale, self.sign_aware, self.batch_size = checkpoint, scale, sign_aware, batch_size
        self.reader = None

    def forward(self, rewards_N, G, local, obs):
        import time

        mask_nT, plain_n = obs["completion_mask"], obs["plain"]
        if self.reader is None:
            from credit.delta_reader import DeltaReader

            self.reader = DeltaReader(self.checkpoint, plain_n.device, obs["flop_model"], self.batch_size)
        start = time.perf_counter()
        delta_nT = torch.zeros_like(mask_nT, dtype=plain_n.dtype)
        read_nT = torch.zeros_like(mask_nT, dtype=torch.bool)
        for i, (box, _, _) in enumerate(obs["boxes"]):
            prompt = obs["prompt_ids"][i][obs["prompt_mask"][i].bool()].tolist()
            for begin, end, delta in self.reader.deltas(prompt, obs["completion_ids"][i, :box].tolist()):
                delta_nT[i, begin:end], read_nT[i, begin:end] = delta, True
        self.flops, self.reader.flops = self.reader.flops, 0.
        sign_n1 = torch.sign(plain_n)[:, None] if self.sign_aware else 1.
        weight_nT = (1 + self.scale * sign_n1 * delta_nT).clamp(min=0)
        loss_nT = mask_nT.bool()
        read = read_nT.sum().clamp(min=1)
        weights = weight_nT[loss_nT]
        # Spread of the predicted deltas inside one try, averaged over tries with a prediction.
        count_n = read_nT.sum(1).clamp(min=1)
        centred_nT = (delta_nT - (delta_nT.sum(1) / count_n)[:, None]) * read_nT
        within_n = (centred_nT.square().sum(1) / count_n).sqrt()
        good_nT, bad_nT = read_nT & (plain_n > 0)[:, None], read_nT & (plain_n < 0)[:, None]
        self.metrics = dict(mean_weight=weights.mean(), weight_std=weights.std(), weight_min=weights.min(),
                            weight_max=weights.max(), read_share=read_nT[loss_nT].float().mean(),
                            mean_delta=delta_nT.sum() / read, mean_abs_delta=delta_nT.abs().sum() / read,
                            delta_within_std=within_n.sum() / read_nT.any(1).sum().clamp(min=1),
                            delta_good=delta_nT[good_nT].sum() / good_nT.sum().clamp(min=1),
                            delta_bad=delta_nT[bad_nT].sum() / bad_nT.sum().clamp(min=1),
                            good_token_share=good_nT.sum() / read, bad_token_share=bad_nT.sum() / read,
                            reader_seconds=time.perf_counter() - start)
        return plain_n[:, None] * weight_nT * mask_nT


class SampledStep(StepCredit):
    """Estimate credit from two sets of continuations per prefix. Equal-reward groups get zero correction
    but can still contribute to the fixed-prefix diagnostic."""
    samples_policy = True

    def __init__(self, rule, weight, n, grid, branch_seed, sample_flat_groups,
                 boundary_rule="fixed", target=1024, window=256, diagnostic_updates=None, max_steps=None):
        from omegaconf import ListConfig
        from shape_rl.stretch_boundaries import validate_rule

        super().__init__(weight)
        if rule not in ("td", "conserved") or n < 2 or n % 2 or grid <= 0:
            raise ValueError("sampled credit needs td or conserved, an even draw count >= 2, and a positive grid")
        self.rule, self.n, self.grid, self.branch_seed = rule, n, grid, branch_seed
        validate_rule(boundary_rule, target, window)
        self.boundary_rule, self.target, self.boundary_window = boundary_rule, target, window
        self.sample_flat_groups = sample_flat_groups
        if diagnostic_updates is not None:
            message = ("objective.estimator.diagnostic_updates must be null or a list of distinct integers "
                       f"in 1..max_steps (max_steps={max_steps})")
            if not isinstance(diagnostic_updates, (list, ListConfig)):
                raise ValueError(message)
            if any(type(step) is not int or max_steps is None or not 1 <= step <= max_steps
                   for step in diagnostic_updates):
                raise ValueError(message)
            if len(set(diagnostic_updates)) != len(diagnostic_updates):
                raise ValueError(message)
        self.diagnostic_updates = diagnostic_updates

    def forward(self, rewards_N, G, local, obs):
        import time
        from accelerate.utils import gather_object
        from shape_rl.branches import credit_positions, sample_values, save_calibration
        from shape_rl.sampled_credit import calibration_metrics, sampled_metrics, split_half, td_coefficients

        plain_n, mask_nT, boxes = obs["plain"], obs["completion_mask"], obs["boxes"]
        grouped = rewards_N.view(-1, G)
        std_n = nanstd(grouped, dim=1).repeat_interleave(G)[local]
        draw_n = (std_n != 0) | self.sample_flat_groups
        halves = ([{} for _ in boxes], [{} for _ in boxes])
        diagnostic = self.weight != 0 and self.training and (
            self.diagnostic_updates is None or obs["step"] + 1 in self.diagnostic_updates)
        counts, self.flops = (0, 0, 0, 0, 0, 0, 0, 0.), 0.
        start = time.perf_counter()
        positions, open_displays = credit_positions(
            obs, self.boundary_rule, self.grid, self.target, self.boundary_window
        )
        if self.weight:
            device = plain_n.device
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                halves, records, counts, self.flops = sample_values(
                    obs, local.start, draw_n.tolist(), positions, self.n, self.branch_seed,
                    diagnostic, rewards_N[local].tolist() if diagnostic else (),
                )
        seconds = time.perf_counter() - start if self.weight else 0.
        values = [{t: (v + b[t]) / 2 for t, v in a.items()} for a, b in zip(*halves)]
        if "sample_positions" in obs:
            obs["sample_positions"].extend(map(list, values))
        args = (plain_n, std_n, mask_nT, boxes, values)
        if self.rule == "td":
            means_n = grouped.mean(1).repeat_interleave(G)[local]
            adv_nT, support_nT = td_coefficients(*args, rewards_N[local], means_n, self.weight)
        else:
            adv_nT, _, support_nT = self._coefficients(*args, map(pairwise, positions))

        self.metrics = sampled_metrics(adv_nT, plain_n, mask_nT, support_nT, boxes, obs["try_weights"], self.gather)
        drawn = "all_groups" if self.sample_flat_groups else "nonflat_groups"
        agreement = split_half(halves, boxes, draw_n, self.gather)
        self.metrics.update({f"split_half/{drawn}/{k}": v for k, v in agreement.items()})
        if diagnostic:
            save_calibration(records, obs["output_dir"], obs["step"] + 1, obs["rank"])
            residual = calibration_metrics(gather_object(records))
            self.metrics.update({f"own_residual/fixed_512/{k}": v for k, v in residual.items()})

        grid_counts = [len(ends) for ends in positions]
        nonflat = sum(count for count, std in zip(grid_counts, std_n.tolist()) if std != 0)
        local_costs = [open_displays, sum(grid_counts), nonflat, *counts, seconds]
        costs = self.gather(plain_n.new_tensor([local_costs], dtype=torch.float64))
        names = ("open_display_tries", "grid_points", "nonflat_grid_points", "sampled_grid_points", "diagnostic_points",
                 "diagnostic_extra_points", "sampled_points", "branch_draws", "branch_tokens",
                 "branch_prefix_tokens", "branch_decode_seconds", "branch_seconds")
        for rank, row in enumerate(costs.tolist()):
            self.metrics.update({f"rank_{rank}/{name}": value for name, value in zip(names, row)})

        totals = torch.cat((
            costs[:, :-2].sum(0),
            costs[:, -2:].amax(0)
        )).tolist()
        self.metrics.update(zip(names, totals))
        gpu_seconds = len(costs) * self.metrics["branch_decode_seconds"]
        self.metrics["branch_tokens_per_gpu_second"] = (
            self.metrics["branch_tokens"] / gpu_seconds
            if gpu_seconds else 0.
        )
        return adv_nT
