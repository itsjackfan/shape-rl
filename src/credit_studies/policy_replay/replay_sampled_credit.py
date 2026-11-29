"""Estimate gradient efficiency when four sampled continuations estimate the chance of success at each scored position.
Each half of the samples supplies credit for one replay and the signal target for the other.

The fixed grid uses stored pre-box positions at multiples of 256 and requires adjacent grid endpoints for a
conserved correction. The irregular-grid rule divides a value change by the actual token distance between stored
neighbors. Temporal-difference credit uses the same irregular values and repeats each increment over its span.
The stored continuation grades use the last box. Gradient loss ends at the first box close.

OUT_JSON reports each four-draw replay and their mean. The mean averages slope numerators and the two separate
gradient variances before computing efficiency. This retains noise from sampling four continuations per point.
Each slope convention uses its own plain baseline. One cancels the loss-length division and the other retains it.
Rule differences share problem-bootstrap draws. Coverage includes the pooled supported share of loss tokens and
the mean of that share across tries.

Usage: python -m credit_studies.policy_replay.replay_sampled_credit OUT_JSON [--bootstraps DRAWS]

I responses, J intervals, K points or segments, T tokens, C continuations, P problems, D sketch buckets, R draws.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from credit_studies.policy_replay import replay_credit as replay
from shape_rl.advantage import ConservedStep


WEIGHTS = (0.1, 0.2, 0.5, 1.)
CONVENTIONS = ("historical", "loss_weighted")
HALVES = ("first_four", "second_four", "mean_of_n4_realizations")


def conserved(values_K, spans, plain, std, weight):
    """Average the token corrections over each stored interval before projecting them onto the gradient sketch."""
    row = {
        int(t): float(v) for t, v in zip(spans.edges[1:-1], values_K)
        if t % 256 == 0 and t < spans.start and np.isfinite(v)
    }
    mask_IT = torch.arange(int(spans.edges[-1]))[None] < spans.end
    estimator = ConservedStep("", "", weight=weight)
    advantage_IT, _, support_IT = estimator.coefficients(
        torch.tensor([plain]), torch.tensor([std]), mask_IT,
        [(spans.start, spans.end, None)], [row])

    bounds_J = np.r_[0, np.cumsum(spans.width_J)]
    cumulative_T = np.r_[0., advantage_IT[0].double().numpy().cumsum()]
    advantage_J = np.diff(cumulative_T[bounds_J]) / spans.width_J
    return advantage_J, int(support_IT.sum())


def sampled_rows(trace, spans, first_I):
    g = int(trace.g.iloc[0])
    mean, std = first_I.mean(), first_I.std(ddof=1)
    scale = 1 / (std + 1e-4) if std else 0.
    plain = (first_I[g] - mean) * scale
    outcomes_KC = np.stack(trace.v_out)
    assert outcomes_KC.shape == (16, 8)
    a_K, b_K = [half.mean(1) for half in np.split(outcomes_KC == 1, 2, axis=1)]
    eligible_K = spans.edges[1:-1] < spans.start
    a_K, b_K = (np.where(eligible_K, values, np.nan) for values in (a_K, b_K))
    for weight in WEIGHTS:
        a_J, support = conserved(a_K, spans, plain, std, weight)
        b_J, _ = conserved(b_K, spans, plain, std, weight)
        yield replay.Rule.masked(f"sampled_n4_conserved_w{weight:g}", "alternative_rules",
                                 spans, plain, a_J, b_J, support=support)
        a_J, support = replay.reader_rule(a_K, spans, plain, scale * weight, late=False)
        b_J, _ = replay.reader_rule(b_K, spans, plain, scale * weight, late=False)
        yield replay.Rule.masked(f"sampled_n4_conserved_historical_grid_w{weight:g}",
                                 "alternative_rules", spans, plain, a_J, b_J, support=support)
    a_J = replay.value_forms(a_K, spans, first_I[g], mean, scale)["td"]
    b_J = replay.value_forms(b_K, spans, first_I[g], mean, scale)["td"]
    sampled_t = spans.edges[1:-1][eligible_K]
    support = int(sampled_t[-1] - sampled_t[0]) if len(sampled_t) > 1 else 0
    yield replay.Rule.masked("sampled_n4_td", "alternative_rules", spans, plain, a_J, b_J,
                             support=support)


def trace_rows(trace, readers, spans, first_I, old_I):
    controls = replay.trace_rows(trace, readers, spans, first_I, old_I)
    rows = [row for row in controls if row.name in ("plain", "legacy_measured_full")]
    return rows + list(sampled_rows(trace, spans, first_I))


def noisy_statistics(row, draws_RP):
    """Average the two gradient variances, each estimated using a separate set of four continuations."""
    first_R = replay.variance(replay.gram(row.first_PD, row.first_PD), draws_RP)
    second_R = replay.variance(replay.gram(row.second_PD, row.second_PD), draws_RP)
    return first_R, second_R, (first_R + second_R) / 2


def slope_numerators(rows, end):
    """Keep separate signal estimates for each sample half before summing over responses of different lengths."""
    target = next(row for row in rows if row.name == "legacy_measured_full")
    delta_a_K, delta_b_K = target.first_K[1:], target.second_K[1:]
    result = {}
    for row in rows:
        if row.name != "plain" and not row.name.startswith("sampled_n4_"):
            continue
        second_K = row.first_K if row.second_K is None else row.second_K
        first = row.first_K[1:] @ delta_b_K
        second = second_K[1:] @ delta_a_K
        result[row.name] = {
            "loss_weighted_first_four": first,
            "loss_weighted_second_four": second,
            "historical_first_four": first * end,
            "historical_second_four": second * end,
        }
    return result


def aggregate_slopes(totals, audit, by_trace):
    """Apply response weights within each problem before resampling whole problems."""
    for name, row in totals.items():
        if name == "plain" or name.startswith("sampled_n4_"):
            row.slopes = {
                f"{convention}_{half}": np.zeros(len(audit)) for convention in CONVENTIONS for half in HALVES[:2]
            }

    for p, problem in enumerate(audit):
        for trace in problem["tries"]:
            for name, numerators in by_trace[trace["trace_id"]].items():
                for key, value in numerators.items():
                    totals[name].slopes[key][p] += trace["stratum_weight"] * value


def collect():
    by_trace = {}

    def build(trace, readers, spans, first_I, old_I):
        rows = trace_rows(trace, readers, spans, first_I, old_I)
        by_trace[str(trace.trace_id.iloc[0])] = slope_numerators(rows, spans.end)
        return rows

    totals, target_P, audit = replay.collect({}, None, row_builder=build)
    aggregate_slopes(totals, audit, by_trace)
    return totals, target_P, audit


def analyze(totals, target_P, draws_RP):
    base = totals["plain"]
    plain_var_R = replay.variance(replay.gram(base.first_PD, base.first_PD), draws_RP)
    plain = replay.slope_sums(base.slopes, draws_RP)
    target_R = draws_RP @ target_P
    samples = {}
    for name, row in totals.items():
        if name != "plain" and not name.startswith("sampled_n4_"):
            continue
        variances = ((plain_var_R,) * 3 if name == "plain"
                     else noisy_statistics(row, draws_RP))
        slopes = replay.slope_sums(row.slopes, draws_RP)
        samples[name] = {}
        for convention in CONVENTIONS:
            first_R, second_R = (slopes[f"{convention}_{half}"] for half in HALVES[:2])
            base_first_R, base_second_R = (plain[f"{convention}_{half}"] for half in HALVES[:2])
            numerators = (first_R, second_R, (first_R + second_R) / 2)
            baselines = (base_first_R, base_second_R, (base_first_R + base_second_R) / 2)
            samples[name][convention] = {}
            for half, numerator_R, baseline_R, var_R in zip(HALVES, numerators, baselines, variances):
                slope_R = replay.positive_ratio(numerator_R, target_R)
                base_R = replay.positive_ratio(baseline_R, target_R)
                samples[name][convention][half] = {
                    "signed_slope": slope_R,
                    "efficiency": replay.positive_ratio(slope_R, base_R) ** 2
                                  * replay.positive_ratio(plain_var_R, var_R),
                    "variance_over_plain": replay.positive_ratio(var_R, plain_var_R),
                }

    reports = {
        name: {
            convention: {half: replay.metric_row(metrics) for half, metrics in halves.items()}
            for convention, halves in conventions.items()
        }
        for name, conventions in samples.items()
    }

    differences = {}
    for left, right in combinations(samples, 2):
        paired = {}
        for convention in CONVENTIONS:
            paired[convention] = {}
            for half in HALVES:
                difference = {
                    key: samples[left][convention][half][key] - samples[right][convention][half][key]
                    for key in ("signed_slope", "efficiency")
                }
                paired[convention][half] = replay.metric_row(difference)
        differences[f"{left}_minus_{right}"] = dict(left=left, right=right, metrics=paired)
    return reports, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstraps", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    totals, target_P, audit = collect()
    assert sum(len(row["tries"]) for row in audit) == 925
    draws_RP, _ = replay.resamples(len(audit), args.bootstraps)
    rows, differences = analyze(totals, target_P, draws_RP)
    report = dict(method=__doc__, draws_per_point=4, seed=replay.SEED,
                  bootstraps=args.bootstraps, summary=replay.coverage(audit),
                  rows=rows, paired_rule_differences=differences, per_problem=audit)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
