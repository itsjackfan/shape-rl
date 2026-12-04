"""A try is a sampled response. A span runs between two scored prefix lengths. Its credit is the change in value,
the estimated chance of success, between those prefixes. Compare values from disjoint draws at each prefix.

n local tries, T completion tokens, S spans, P distinct prompts, G tries per group, K summary statistics."""
from itertools import pairwise

import torch


def td_coefficients(plain_n, std_n, mask_nT, boxes, values, rewards_n, means_n, weight):
    """Mix the original advantage with each span's value change divided by (group reward standard deviation + 1e-4).
    Each token gets the full scaled change, starting from the group mean and ending at the observed reward.
    The final span includes the first box through its exclusive end. A constant-reward group gets zero span credit.
    Return the mixed advantage and a support mask. At zero weight, return the masked original and an all-false mask.
    Otherwise the mask marks valid tokens between two sampled prefixes. The initial mean and final reward
    do not count as sampled endpoints."""
    plain_nT = plain_n[:, None] * mask_nT
    support_nT = torch.zeros_like(mask_nT, dtype=torch.bool)
    if weight == 0:
        return plain_nT, support_nT

    td_nT = torch.zeros_like(plain_nT)
    scale_n = (std_n != 0) / (std_n + 1e-4)
    for i, ((start, end, _), row) in enumerate(zip(boxes, values)):
        begin, before = 0, means_n[i]
        for stop in sorted(row):
            if 0 < stop < start:
                td_nT[i, begin:stop] = (row[stop] - before) * scale_n[i]
                # Only interior spans have sampled values at both ends.
                support_nT[i, begin:stop] = begin > 0
                begin, before = stop, row[stop]
        td_nT[i, begin:end] = (rewards_n[i] - before) * scale_n[i]

    td_nT *= mask_nT
    adv_nT = (1 - weight) * plain_nT + weight * td_nT
    return adv_nT, support_nT & mask_nT.bool()


def _correlation(x_S, y_S):
    x_S, y_S = x_S - x_S.mean(), y_S - y_S.mean()
    return (x_S @ y_S) / (x_S.norm() * y_S.norm())


def _ranks(x_S):
    _, index_S, counts = torch.unique(x_S, sorted=True, return_inverse=True, return_counts=True)
    ranks = counts.cumsum(0) - (counts + 1) / 2
    return ranks[index_S]


def split_half(halves, boxes, keep_n, gather=lambda x: x):
    """Compare value changes from disjoint draws using within-try rank correlation and pooled linear correlation.
    Use only spans between two sampled prefixes in a kept try. An early span ends more than 1,024 tokens before
    the first box starts, or before the try ends if it has no box. All other eligible spans are late.
    Compute Spearman within each try using average ranks for ties. A try needs at least two spans per subset.
    A constant half has undefined correlation. Average only defined correlations, weighting each try equally.
    Pool spans for Pearson correlation within each distance band. For pooled r, report the Spearman–Brown
    extrapolation 2r / (1 + r). Its interpretation as full-draw reliability assumes two comparable halves with
    independent errors of equal variance. Each zero-increment share counts unchanged values in its own half."""
    sums = torch.zeros(3, 11, dtype=torch.float64, device=keep_n.device)
    kept = [(a, b, box) for a, b, box, keep in zip(*halves, boxes, keep_n.tolist()) if keep]
    for a, b, (start, _, _) in kept:
        spans = list(pairwise(sorted(t for t in a if t < start)))
        changes_S2 = torch.tensor(
            [[a[end] - a[begin], b[end] - b[begin]] for begin, end in spans],
            dtype=torch.float64, device=keep_n.device,
        ).reshape(-1, 2)
        early_S = torch.tensor([start - end > 1024 for _, end in spans], dtype=torch.bool, device=keep_n.device)

        for cell, selected_S in enumerate((early_S, ~early_S, torch.ones_like(early_S))):
            x_S, y_S = changes_S2[selected_S].unbind(1)
            if len(x_S) >= 2:
                sums[cell, 8] += 1
                rank = _correlation(_ranks(x_S), _ranks(y_S))
                if rank.isfinite():
                    sums[cell, 6] += rank
                    sums[cell, 7] += 1

            if cell == 2:  # Only within-try ranking uses the union of early and late spans.
                continue
            sums[cell, :6] += torch.stack((
                x_S.new_tensor(len(x_S)),
                x_S.sum(), y_S.sum(),
                x_S.square().sum(), y_S.square().sum(),
                (x_S * y_S).sum(),
            ))
            sums[cell, 9:] += torch.stack(((x_S == 0).sum(), (y_S == 0).sum()))

    sums = gather(sums[None]).sum(0)
    rank_sum, defined, eligible = sums[2, 6:9]
    metrics = dict(all_within_try_spearman=float(rank_sum / defined),
                   all_defined_tries=float(defined), all_eligible_tries=float(eligible))
    for cell, name in enumerate(("early", "late")):
        count, sx, sy, xx, yy, xy, rank, tries, eligible, zero_a, zero_b = sums[cell]
        covariance = xy - sx * sy / count
        denominator = ((xx - sx.square() / count) * (yy - sy.square() / count)).clamp(min=0).sqrt()
        pearson = covariance / denominator
        metrics.update({
            f"{name}_pearson": float(pearson),
            f"{name}_pearson_full_n": float(2 * pearson / (1 + pearson)),
            f"{name}_within_try_spearman": float(rank / tries),
            f"{name}_stretches": float(count),
            f"{name}_defined_tries": float(tries),
            f"{name}_eligible_tries": float(eligible),
            f"{name}_zero_increment_share_a": float(zero_a / count),
            f"{name}_zero_increment_share_b": float(zero_b / count),
        })
    return metrics


def _cluster_mean_error(totals_PK, count_P):
    """Return means and cluster-robust standard errors. Weight each try equally and cluster by distinct prompt."""
    count = count_P.sum()
    used = (count_P > 0).sum()
    mean_K = totals_PK.sum(0) / count
    spread_K = (totals_PK - mean_K * count_P[:, None]).square().sum(0) * used / (used - 1)
    return mean_K, spread_K.sqrt() / count


def calibration_metrics(rows):
    """Compare the trainer reward, the original response graded again, and mean success of its sampled continuations.
    mean is the average trainer reward minus the mean restart score for that try. The other two differences
    split it into the change from grading the original again and the change from restarting at its prefix.
    Pool tries from all processes by prompt when computing standard errors."""
    groups = {}
    mismatches = 0
    unknown_finishes = 0
    for row in rows:
        trainer, original = row["trainer_reward"], row["original"]["score"]
        restart = sum(draw["score"] for draw in row["draws"]) / len(row["draws"])
        totals = groups.setdefault(row["prompt_id"], [0., 0., 0., 0])
        totals[0] += trainer - restart
        totals[1] += trainer - original
        totals[2] += original - restart
        totals[3] += 1
        mismatches += trainer != original
        unknown_finishes += row["original"]["finish_reason"] == "unknown"
        unknown_finishes += sum(draw["finish_reason"] == "unknown" for draw in row["draws"])

    grouped = torch.tensor(list(groups.values()), dtype=torch.float64).reshape(-1, 4)
    means, errors = _cluster_mean_error(grouped[:, :3], grouped[:, 3])
    return dict(mean=float(means[0]), standard_error=float(errors[0]), prefixes=len(rows), tries=len(rows),
                groups=len(groups), grader_mismatches=mismatches, unknown_finish_reasons=unknown_finishes,
                trainer_minus_original=float(means[1]), trainer_minus_original_standard_error=float(errors[1]),
                original_minus_restarts=float(means[2]), original_minus_restarts_standard_error=float(errors[2]))


def sampled_metrics(adv_nT, plain_n, mask_nT, support_nT, boxes, try_weights_n, gather=lambda x: x):
    """Summarize token advantages before and after sequence weighting and length normalization.
    For a try with sequence weight w and L loss tokens, the applied coefficient is w * advantage / max(L, 1).
    Credit shares use absolute mass. supported_share counts tokens with two sampled endpoints, while
    credit_supported_share weights those tokens by absolute advantage. Applied mass uses the absolute loss
    coefficients. Surviving credit counts mass on tries with nonzero w. Effective samples = (sum w)^2 / sum(w^2)
    when the weights have nonzero squared sum."""
    mask_nT = mask_nT.to(adv_nT.dtype)
    length_n = mask_nT.sum(1).clamp(min=1)
    loss_nT = adv_nT * try_weights_n[:, None] / length_n[:, None]
    applied_nT = loss_nT.abs() * mask_nT
    mass_nT = adv_nT.abs() * mask_nT
    box_nT = torch.zeros_like(mask_nT)
    for i, (start, end, _) in enumerate(boxes):
        box_nT[i, start:end] = 1

    stats = torch.stack((
        mask_nT.sum(), (adv_nT * mask_nT).sum(), (adv_nT.square() * mask_nT).sum(),
        (loss_nT * mask_nT).sum(), (loss_nT.square() * mask_nT).sum(),
        mass_nT.sum(), adv_nT.abs().sum(), (mass_nT * support_nT).sum(),
        (mass_nT * box_nT).sum(), (mass_nT * (try_weights_n != 0)[:, None]).sum(),
        (mass_nT * try_weights_n[:, None]).sum(), support_nT.sum(),
        try_weights_n.sum(), try_weights_n.square().sum(),
        (plain_n[:, None].square() * mask_nT).sum(),
        applied_nT.sum(), (applied_nT * support_nT).sum(),
    )).double()

    stats = gather(stats[None]).sum(0)
    tokens, first, second, loss_first, loss_second = stats[:5]
    mass, total_mass, supported_mass, box_mass, surviving_mass, weighted_mass = stats[5:11]
    supported, weight_sum, weight_square, plain_second, applied, applied_supported = stats[11:]

    metrics = {
        "coefficient_variance": float((second / tokens - (first / tokens).square()).clamp(min=0)),
        "loss_coefficient_variance": float((loss_second / tokens - (loss_first / tokens).square()).clamp(min=0)),
        "second_moment_ratio": float(second / plain_second),
        "credit_loss_token_share": float(mass / total_mass),
        "credit_supported_share": float(supported_mass / mass),
        "applied_supported_credit_mass": float(applied_supported),
        "applied_supported_credit_share": float(applied_supported / applied),
        "credit_box_share": float(box_mass / mass),
        "credit_surviving_try_share": float(surviving_mass / mass),
        "importance_weighted_credit_ratio": float(weighted_mass / mass),
        "supported_share": float(supported / tokens),
        "try_weight_effective_samples": float(weight_sum.square() / weight_square.clamp(min=1e-30)),
    }
    return metrics


def first_cut_coefficients(plain_n, std_n, mask_nT, root_n, child_n, rewards_n, eligible_n):
    """Center two raw TD coefficients over valid tokens, then restore the ordinary response mean."""
    early_n = (child_n - root_n) / (std_n + 1e-4)
    late_n = (rewards_n - child_n) / (std_n + 1e-4)
    raw_nT = late_n[:, None].expand_as(mask_nT).clone()
    raw_nT[:, :256] = early_n[:, None]
    raw_nT *= mask_nT
    mean_n = raw_nT.sum(1) / mask_nT.sum(1).clamp_min(1)
    return (plain_n[:, None] + (raw_nT - mean_n[:, None]) * eligible_n[:, None]) * mask_nT


def save_first_cut(obs, first_row, group_size, draws, roots, children, rewards, std, eligible, advantage, seed):
    """Save fresh grades, seed identities and coefficients; first-update replay holds exact token tensors."""
    import hashlib
    import json
    import os
    from pathlib import Path
    from shape_rl.branches import point_seed

    rows = []
    mask = obs['completion_mask']
    for i, raw in enumerate(draws):
        prompt = obs['prompt_ids'][i][obs['prompt_mask'][i].bool()].tolist()
        prefix = obs['completion_ids'][i, :256].tolist()
        active = mask[i].bool()
        coefficients = advantage[i][active]
        rows.append(dict(
            global_row=first_row + i, group=(first_row + i) // group_size,
            prompt_id=obs['prompt_keys'][i], eligible=bool(eligible[i]), draws=raw,
            seeds={t: point_seed(seed, obs['training_seed'], obs['step'], first_row + i, t) for t in raw},
            prefix_sha256=hashlib.sha256(json.dumps([prompt, prefix]).encode()).hexdigest(),
            root=float(roots[i]), child=float(children[i]), reward=float(rewards[i]),
            std=float(std[i]), plain=float(obs['plain'][i]),
            valid_early=int(mask[i, :256].sum()), valid_late=int(mask[i, 256:].sum()),
            coefficient_min=float(coefficients.min()) if coefficients.numel() else None,
            coefficient_max=float(coefficients.max()) if coefficients.numel() else None,
        ))
    folder = Path(obs['output_dir']) / 'first_cut_allocations'
    folder.mkdir(exist_ok=True)
    attempt = f"{os.getenv('SLURM_JOB_ID', 'local')}-{os.getenv('SLURM_RESTART_COUNT', '0')}"
    path = folder / f"update-{obs['step'] + 1:05d}-rank-{obs['rank']}-{attempt}.json"
    generation = obs['generation']
    cap = generation.generation_kwargs.get('max_tokens', generation.max_completion_length)
    with path.open('x') as handle:
        json.dump(dict(update=obs['step'] + 1, rank=obs['rank'], horizon=cap, rows=rows), handle)
