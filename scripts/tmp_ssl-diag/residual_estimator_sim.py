"""Task 4 diagnostic residual at one fixed prefix per eligible try.

The two-futures case enumerates every own ending and four continuation draws exactly. A correct box immediately
following token 512 and a later wrong box are equally likely. The old eventual-box grid excludes the immediate
box and reports -0.5. The prefix-only rule retains both futures and has exact mean zero.
The Monte Carlo cases retain hidden future length and flat groups, using the production prompt-clustered error.
Simulation alarm rates are projections under this model, not empirical smoke acceptance probabilities.
"""
from itertools import product

import numpy as np
import torch

from shape_rl.sampled_credit import _cluster_mean_error


def own_residual(values, rewards_n, group_n, groups):
    """One own-reward residual per eligible fixed-position prefix, with prompt-clustered error.

    Eligibility depends only on the first 512 tokens. Conditional on those tokens, own reward and each fresh
    continuation have the same expectation under a correct sampler. Thus their difference has conditional mean
    zero. All eligible tries, including flat groups, receive equal weight. Conditioning on the eligible prefixes
    fixes the denominator without selecting on their futures. Groups are the independent units for the error.
    """
    count_n = rewards_n.new_tensor([value is not None for value in values], dtype=torch.float64)
    value_n = rewards_n.new_tensor([0. if value is None else value for value in values], dtype=torch.float64)
    rows_n2 = torch.stack((count_n * rewards_n.double() - value_n, count_n), 1)
    sums_P2 = rows_n2.new_zeros(groups, 2).index_add_(0, group_n, rows_n2)
    residual_P, count_P = sums_P2.unbind(1)
    mean, error = _cluster_mean_error(residual_P[:, None], count_P)
    return {"mean": float(mean[0]), "standard_error": float(error[0]),
            "prefixes": float(count_P.sum()), "tries": float(count_P.sum()), "groups": float((count_P > 0).sum())}


def two_futures():
    outcomes = list(product((0., 1.), repeat=5))
    rewards = torch.tensor([row[0] for row in outcomes])
    values = [sum(row[1:]) / 4 for row in outcomes]
    groups = torch.arange(len(outcomes))
    fixed = own_residual(values, rewards, groups, len(outcomes))
    box_starts = [512 if reward == 1 else 1024 for reward in rewards]
    eventual_values = [value if 512 < start else None for value, start in zip(values, box_starts)]
    eventual = own_residual(eventual_values, rewards, groups, len(outcomes))
    return {"eventual_box_mean": eventual["mean"], "fixed_512_mean": fixed["mean"],
            "fixed_512_tries": fixed["tries"]}


def residuals(short_p, long_p, prompts=20000, G=8, seed=0):
    rng = np.random.default_rng(seed)
    short_PG = rng.random((prompts, G)) < .5
    probability_PG = np.where(short_PG, short_p, long_p)
    rewards_PG = rng.random((prompts, G)) < probability_PG
    # Type and future length are hidden at the shared diagnostic prefix.
    values_PG = rng.binomial(4, (short_p + long_p) / 2, (prompts, G)) / 4
    result = own_residual(values_PG.ravel().tolist(), torch.tensor(rewards_PG.ravel(), dtype=torch.float32),
                          torch.arange(prompts).repeat_interleave(G), prompts)
    return result


def smoke_update(rng, P=16, G=8):
    rewards, values = [], []
    for _ in range(P):
        easy = rng.random() < .5
        short_p = rng.uniform(.6, 1.) if easy else rng.uniform(0., .6)
        long_p = rng.uniform(.2, .9) if easy else rng.uniform(0., .3)
        long_p = short_p if rng.random() < .3 else long_p
        for _ in range(G):
            eligible = rng.random() < .8  # selected before the hidden future and its reward
            probability = short_p if rng.random() < .5 else long_p
            rewards.append(float(rng.random() < probability))
            values.append(rng.binomial(4, (short_p + long_p) / 2) / 4 if eligible else None)
    return own_residual(values, torch.tensor(rewards), torch.arange(P * G) // G, P)


def gate_false_alarm(repeats=2000, seed=0):
    rng = np.random.default_rng(seed)
    alarms, errors = [], []
    for _ in range(repeats):
        updates = [smoke_update(rng) for _ in range(2)]
        count_U = np.array([u["prefixes"] for u in updates])
        mean_U = np.array([u["mean"] for u in updates])
        error_U = np.array([u["standard_error"] for u in updates])
        mean = (mean_U * count_U).sum() / count_U.sum()
        error = np.sqrt(((error_U * count_U) ** 2).sum()) / count_U.sum()
        alarms.append([*(abs(mean_U) > 2 * error_U), abs(mean) > 2 * error])
        errors.extend(error_U)
    per_update, combined = np.mean(alarms, 0)[:2].mean(), np.mean(alarms, 0)[2]
    return {"per_update": per_update, "combined": combined, "median_error": float(np.median(errors))}


if __name__ == "__main__":
    print("two_futures_exact", two_futures())
    for short_p, long_p in ((.9, .1), (.95, .6)):
        print(short_p, long_p, {k: round(float(v), 4) for k, v in residuals(short_p, long_p).items()})
    print("alarm_rate_projection", {k: round(float(v), 4) for k, v in gate_false_alarm().items()})
