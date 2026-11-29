"""Estimate how token credit changes policy gradients using saved score-function sketches and sampled continuations.
Relative efficiency is the squared signal-slope ratio times the ratio of baseline to credit-rule gradient variance.

Each try (one sampled response) has a score-function sketch H[k] for each stored segment k. For masked rules its
coefficient is the sum of active token credits in k divided by the full segment width and the try's loss length E.
The mask ends at the first box close. A partially masked segment still uses the full H[k]. Each sketched try has
weight (number of tries with its outcome) / (number selected with that outcome) within the problem.

Measured values count correct last-box continuations, including timeouts as failures. Macro increments use the
full-response reward and boundaries. Token-sum controls also use the full unmasked gradient. Baseline and
temporal-difference rules end at the first-box reward. Saved values can use peer states past a peer's box.
Reader corrections divide adjacent value changes by token distance, then center over all active tokens or the last
1,024 tokens before the box. This preserves the try's total credit before optional clipping.

The slope numerator sums products of segment coefficients and measured continuation increments, omitting the
initial segment. Its denominator sums products of the two independent four-draw increment estimates. Both sums
use the same outcome-group weights. When the coefficients use continuation samples, the target uses the other half.
The default slope cancels the loss division by E. The loss-weighted slope keeps 1/E. The swapped-halves slope
reverses which draws supply credit and target. All three efficiencies use the same gradient variance and resamples.
They estimate signal and noise in the saved sketches. Squaring the slope ratio removes its sign.

The JSON reports fixed rules, weight sweeps and held-out selection for each reader and window. Intervals resample
whole problems, except norm and cosine intervals, which use a delete-one-problem jackknife. --output-dir also saves
per-try support and mask boundaries. --regression compares report fields with a supplied JSON.

Usage: python -m credit_studies.policy_replay.replay_credit NAME=VALUES_NPZ[:KEY] ... [OPTIONS]
KEY defaults to on for adapter predictions. Use off for frozen predictions.

N points, I tries, C continuations, K segments, J intervals, D buckets, P problems, R draws, W weights, M totals, G rows
"""
import argparse
import json
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, CF, score_points
from credit_studies.yardstick import saved_values


BENCH = A_ROOT.parent / 'step_bench'
MACRO_CUTS = {'measured_full': 0., 'measured_after75': 0.75}
GRID_W = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.])
SEED = 20261126
SPLIT_BOOTSTRAPS = 1000
HISTORICAL = 'efficiency'
LOSS_WEIGHTED = 'efficiency_loss_weighted'
SWAPPED = 'efficiency_swapped_halves'
EFFICIENCIES = (HISTORICAL, LOSS_WEIGHTED, SWAPPED)


def inputs(readers, limit):
    points, grades = score_points('old')
    keys_N, t_N = points.trace_id.to_numpy(str), points.t.to_numpy()
    for tag, spec in readers.items():
        values_N = saved_values(spec, keys_N, t_N)
        if values_N.shape != t_N.shape:  # A scalar would broadcast to every point.
            raise ValueError(f'{tag}: {values_N.shape} values for {t_N.shape} points')
        points['reader:' + tag] = values_N

    pids = sorted(points.prompt_id.unique())[:limit]
    points = points[points.prompt_id.isin(pids)].sort_values(['trace_id', 't'])
    filt = [('prompt_id', 'in', pids)]
    cols = ['prompt_id', 'sample_rewards']
    files = sorted((CF / 'rollout').glob('s*.prompts.parquet'))
    prompts = pd.concat([pd.read_parquet(f, columns=cols, filters=filt) for f in files])
    prompts = prompts.drop_duplicates('prompt_id').set_index('prompt_id')

    cols = ['prompt_id', 'g', 'E', 'has_box', 'n_resp']
    meta = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet', columns=cols)
    meta = meta.merge(grades, validate='one_to_one').set_index(['prompt_id', 'g'])
    flags = pd.read_parquet(A_ROOT / 'flags.parquet').query("where == 'bench'")
    for r in flags.itertuples():
        if r.ans_old != r.ans_new:
            raise ValueError('box correction changes the stored grade')
        meta.loc[(r.prompt_id, r.g), 'E'] = r.E_new

    sketches = {}
    for path in sorted(BENCH.glob('sketch_[0-9].pt')):
        shard = torch.load(path, mmap=True, map_location='cpu', weights_only=False)
        if sketches.keys() & shard.keys():
            raise ValueError(f'duplicate trace in {path}')
        sketches.update(shard)
    tids = set(points.trace_id)
    if not tids <= sketches.keys() or (limit is None and tids != sketches.keys()):
        raise ValueError('sketch and point trace IDs disagree')
    return points, prompts, meta, sketches


@dataclass
class Segments:
    edges: np.ndarray
    start: int
    end: int
    index_J: np.ndarray
    width_J: np.ndarray
    loss_J: np.ndarray
    near_J: np.ndarray

    @classmethod
    def from_trace(cls, trace, sketch, meta):
        edges = np.asarray(sketch['edges'])
        start, end, total = int(trace.T1.iloc[0]), int(meta.E), int(sketch['T'])
        np.testing.assert_array_equal(edges, np.r_[0, trace.t, total])
        if not (0 <= start <= end <= total == meta.n_resp and end > 0 and sketch['H'].shape == (17, 65536)):
            raise ValueError(f'inconsistent boundaries for {trace.trace_id.iloc[0]}')
        bounds = np.unique(np.r_[edges, max(0, start - 1024), start, end])
        left_J, width_J = bounds[:-1], np.diff(bounds)
        index_J = np.searchsorted(edges[1:], left_J, side='right')
        near_J = (left_J >= start - 1024) & (left_J < start) & bool(meta.has_box)
        return cls(edges, start, end, index_J, width_J, width_J * (left_J < end), near_J)

    def project(self, advantage_J):
        """Average over the entire stored segment, counting tokens after the loss cutoff as zero."""
        total_K = np.bincount(self.index_J, weights=self.loss_J * advantage_J)
        return total_K / np.diff(self.edges)

    def mass(self, advantage_J, projected_K, plain):
        """Return near and total absolute mass for intended credit, projected credit and the correction to plain."""
        intended_J = self.loss_J * abs(advantage_J)
        applied_J = self.width_J * abs(projected_K[self.index_J])
        correction_J = self.loss_J * abs(advantage_J - plain)
        return np.array([x for w_J in (intended_J, applied_J, correction_J)
                         for x in (w_J @ self.near_J, w_J.sum())])


@dataclass
class Rule:
    name: str
    section: str
    first_K: np.ndarray
    second_K: np.ndarray | None = None
    mass_M: np.ndarray | None = None
    support: int | None = None

    @classmethod
    def masked(cls, name, section, spans, plain, first_J, second_J=None, support=None):
        first_K = spans.project(first_J)
        second_K = None if second_J is None else spans.project(second_J) / spans.end
        mass_M = None
        if section == 'rules':
            if second_J is None:
                mass_M = spans.mass(first_J, first_K, plain)
            else:
                mean_J = (first_J + second_J) / 2
                mass_M = spans.mass(mean_J, spans.project(mean_J), plain)
        return cls(name, section, first_K / spans.end, second_K, mass_M, support)

    def slopes(self, delta_a_K, delta_b_K, end, weight):
        """Measured coefficients and their scoring targets always use opposite halves."""
        b_K = self.first_K if self.second_K is None else self.second_K
        forward = b_K[1:] @ delta_a_K
        reverse = self.first_K[1:] @ delta_b_K
        if self.section == 'historical_token_sum':
            return {HISTORICAL: weight * forward, LOSS_WEIGHTED: weight * (forward / end),
                    SWAPPED: weight * reverse}
        historical = weight * end * forward if self.section == 'alternative_rules' else weight * (forward * end)
        return {HISTORICAL: historical, LOSS_WEIGHTED: weight * forward,
                SWAPPED: weight * (reverse * end)}


def macro(values_K, edges, peer, outcome, cut):
    ends_K = np.r_[values_K, outcome]
    delta_K = np.diff(ends_K, prepend=peer)
    cross = np.searchsorted(edges[1:-1], cut * edges[-1])
    delta_K[:cross+1] = ends_K[cross] - peer
    return delta_K


def reader_rule(reads_K, spans, plain, scale, late):
    width_K = np.diff(spans.edges)
    q_K = np.zeros(len(width_K))
    supported_K = np.zeros(len(q_K), bool)
    finite_K = np.isfinite(reads_K)
    supported_K[1:-1] = finite_K[:-1] & finite_K[1:] & (spans.edges[2:-1] <= spans.start)
    q_K[1:-1] = np.where(supported_K[1:-1], np.diff(reads_K) / width_K[1:-1], 0)

    active_J = spans.near_J if late else spans.loss_J > 0
    lengths_J = spans.loss_J * active_J
    q_J = q_K[spans.index_J]
    mean = np.dot(lengths_J, q_J) / max(1, lengths_J.sum())
    correction_J = (spans.end * scale) * active_J * (q_J - mean)
    np.testing.assert_allclose(spans.loss_J @ correction_J, 0, atol=2e-8)
    return plain + correction_J, int(lengths_J @ supported_K[spans.index_J])


def value_forms(values_K, spans, outcome, group_mean, scale):
    """Hold each finite value until the next read. Temporal-difference credit repeats each change across its span."""
    reads = np.flatnonzero(np.isfinite(values_K) & (spans.edges[1:-1] <= spans.start))
    held_K = np.r_[group_mean, values_K[reads]]
    index_J = np.searchsorted(reads + 1, spans.index_J, side='right')
    changes_K = np.diff(np.r_[held_K, outcome])
    return {'baseline': (outcome - held_K[index_J]) * scale, 'td': changes_K[index_J] * scale}


def reader_rows(tag, values_K, spans, plain, scale):
    for suffix in ('', '_late1024'):
        name = tag + suffix
        adv_J, support = reader_rule(values_K, spans, plain, scale, bool(suffix))
        yield Rule.masked(name, 'rules', spans, plain, adv_J, support=support)
        for cap in (1, 3):
            clipped_J = plain + np.clip(adv_J - plain, -cap, cap)
            yield Rule.masked(f'{name}_clip{cap}', 'alternative_rules', spans, plain, clipped_J)


def measured_rows(a_K, b_K, spans, plain, scale, peer, old_reward, reward, mean):
    for name, cut in MACRO_CUTS.items():
        raw_a_K = macro(a_K, spans.edges, peer, old_reward, cut)
        raw_b_K = macro(b_K, spans.edges, peer, old_reward, cut)
        yield Rule('legacy_' + name, 'historical_token_sum', raw_a_K, raw_b_K)
        scaled_a_J = raw_a_K[spans.index_J] * (7 / 8) * scale
        scaled_b_J = raw_b_K[spans.index_J] * (7 / 8) * scale
        yield Rule.masked(name, 'rules', spans, plain, scaled_a_J, scaled_b_J)

    a = value_forms(a_K, spans, reward, mean, scale)
    b = value_forms(b_K, spans, reward, mean, scale)
    for kind in a:
        yield Rule.masked('measured_' + kind, 'alternative_rules', spans, plain, a[kind], b[kind])


def trace_rows(trace, readers, spans, first_I, old_I):
    g = int(trace.g.iloc[0])
    mean, sd = first_I.mean(), first_I.std(ddof=1)
    scale = 1 / (sd + 1e-4) if sd else 0.
    plain = (first_I[g] - mean) * scale
    peer = np.delete(old_I, g).mean()
    ones_K = np.ones(len(spans.edges) - 1)
    rows = [
        Rule.masked('plain', 'rules', spans, plain, np.full(len(spans.index_J), plain)),
        Rule('reference', 'reference', ones_K * (first_I[g] - np.delete(first_I, g).mean())),
        Rule('legacy_plain', 'historical_token_sum', ones_K * (old_I[g] - peer)),
    ]
    reads = {tag: trace['reader:' + tag].to_numpy() for tag in readers}
    for tag, values_K in reads.items():
        rows.extend(reader_rows(tag, values_K, spans, plain, scale))
    for tag, values_K in reads.items():
        for kind, adv_J in value_forms(values_K, spans, first_I[g], mean, scale).items():
            rows.append(Rule.masked(f'{tag}_{kind}', 'alternative_rules', spans, plain, adv_J))

    outcomes_KC = np.stack(trace.v_out)
    if outcomes_KC.shape != (16, 8):
        raise ValueError('expected eight independent continuations per state')
    a_K, b_K = (half.mean(axis=1) for half in np.split(outcomes_KC == 1, 2, axis=1))
    rows.extend(measured_rows(a_K, b_K, spans, plain, scale, peer, old_I[g], first_I[g], mean))
    if len({row.name for row in rows}) != len(rows):
        raise ValueError('reader names collide with generated rule names')
    return rows


class ProblemTotals:
    """One named rule's gradient paths and slope numerators, summed within each problem."""

    def __init__(self, row, problems, buckets):
        self.section = row.section
        self.sweep = row.support is not None
        self.first_PD = torch.zeros(problems, buckets, dtype=torch.float32)
        self.second_PD = None if row.second_K is None else torch.zeros_like(self.first_PD)
        self.slopes = {key: np.zeros(problems) for key in EFFICIENCIES}
        self.mass_PM = None if row.mass_M is None else np.zeros((problems, len(row.mass_M)))

    def add(self, p, row, gradients, delta_a_K, delta_b_K, end, weight):
        self.first_PD[p] += gradients[row.name, 'A']
        if self.second_PD is not None:
            self.second_PD[p] += gradients[row.name, 'B']
        if self.mass_PM is not None:
            self.mass_PM[p] += row.mass_M * (weight / end)
        for key, value in row.slopes(delta_a_K, delta_b_K, end, weight).items():
            self.slopes[key][p] += value


def sketch_gradients(rows, sketch_KD, weight):
    paths = {}
    for row in rows:
        paths[row.name, 'A'] = row.first_K
        if row.second_K is not None:
            paths[row.name, 'B'] = row.second_K
    coefficients_GK = torch.tensor(np.stack(list(paths.values())), dtype=torch.float32)
    gradients_GD = (weight / 8) * (coefficients_GK @ sketch_KD)
    return dict(zip(paths, gradients_GD.unbind(), strict=True))


def add_trace(totals, p, problems, rows, sketch_KD, end, weight):
    main = [r for section in ('rules', 'reference', 'historical_token_sum') for r in rows if r.section == section]
    alternatives = [r for r in rows if r.section == 'alternative_rules']
    gradients = sketch_gradients(main, sketch_KD, weight)
    gradients.update(sketch_gradients(alternatives, sketch_KD, weight))

    full = next(row for row in rows if row.name == 'legacy_measured_full')
    delta_a_K, delta_b_K = full.first_K[1:], full.second_K[1:]
    for row in rows:
        if row.name not in totals:
            totals[row.name] = ProblemTotals(row, problems, sketch_KD.shape[1])
        totals[row.name].add(p, row, gradients, delta_a_K, delta_b_K, end, weight)
    return weight * (delta_b_K @ delta_a_K)


def trace_record(tid, spans, rows, has_box, first, old, weight):
    return dict(trace_id=str(tid), T=int(spans.edges[-1]), loss_tokens=spans.end, box_start=spans.start,
                has_box=bool(has_box), near_tokens=int(spans.loss_J @ spans.near_J),
                supported_tokens={r.name: r.support for r in rows if r.support is not None},
                mask_splits_segment=spans.end not in spans.edges,
                window_splits_segment=max(0, spans.start - 1024) not in spans.edges,
                first_grade=int(first), historical_grade=int(old), stratum_weight=float(weight))


def collect(readers, limit, row_builder=trace_rows):
    points, prompts, meta, sketches = inputs(readers, limit)
    problems = points.groupby('prompt_id', sort=True)
    target_P = np.zeros(len(problems))
    totals, audit = {}, []
    for p, (pid, group) in enumerate(problems):
        rewards_I = np.asarray(prompts.loc[pid, 'sample_rewards'])
        members = meta.loc[pid].sort_index()
        np.testing.assert_array_equal(members.index, np.arange(8))
        first_I = members.y1.to_numpy(float)
        picked_I = group.drop_duplicates('trace_id').g.to_numpy(int)
        if not np.isin(rewards_I[picked_I], (0, 1)).all():
            raise ValueError(f'sketched cutoff in {pid}')
        old_I = (rewards_I == 1).astype(float)
        records = []
        for tid, trace in group.groupby('trace_id', sort=False):
            g = int(trace.g.iloc[0])
            weight = (old_I == old_I[g]).sum() / (old_I[picked_I] == old_I[g]).sum()
            spans = Segments.from_trace(trace, sketches[tid], members.loc[g])
            rows = row_builder(trace, readers, spans, first_I, old_I)
            target_P[p] += add_trace(totals, p, len(problems), rows, sketches[tid]['H'], spans.end, weight)
            records.append(trace_record(tid, spans, rows, members.loc[g].has_box, first_I[g], old_I[g], weight))

        if sum(t['stratum_weight'] for t in records) < 8 - 1e-8:
            raise ValueError(f'unrepresented outcome stratum in {pid}')
        audit.append(dict(prompt_id=str(pid), historical_cutoffs=int((rewards_I < 0).sum()),
                          grade_disagreements=int((old_I != first_I).sum()), uniform=bool(first_I.std() == 0),
                          tries=records))
    return totals, target_P, audit


def resamples(problems, bootstraps):
    chances_P = np.full(problems, 1 / problems)
    rng = np.random.default_rng(SEED)
    draws_RP = rng.multinomial(problems, chances_P, size=bootstraps)
    split_rng = np.random.default_rng(SEED)
    # Advance by a fixed draw count so the problem splits do not depend on --bootstraps.
    split_rng.multinomial(problems, chances_P, size=SPLIT_BOOTSTRAPS)
    halves = [(split_rng.permutation(problems) < problems // 2).astype(float) for _ in range(16)]
    return np.vstack([np.ones(problems), draws_RP]), halves


def gram(x_PD, y_PD):
    return (x_PD @ y_PD.T).numpy().astype(float)


def variance(kernel_PP, draws_RP):
    count_R = draws_RP.sum(axis=1)
    norm_R = ((draws_RP @ kernel_PP) * draws_RP).sum(axis=1)
    return (draws_RP @ kernel_PP.diagonal() - norm_R / count_R) / (count_R - 1)


def positive_ratio(x, y):
    x, y = np.broadcast_arrays(x, y)
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def interval(values_R, jack=False):
    vals_R = values_R[1:]
    good_R = np.isfinite(vals_R)
    point = float(values_R[0]) if np.isfinite(values_R[0]) else None
    ci = None
    if point is not None and good_R.all():
        if jack:
            se = np.sqrt((len(vals_R) - 1) * np.var(vals_R))
            ci = [point - 1.96 * se, point + 1.96 * se]
        else:
            ci = np.quantile(vals_R, [0.025, 0.975]).tolist()
    return dict(value=point, ci95=ci, undefined_resamples=int((~good_R).sum()))


def delete_sums(kernel_PP, a_P, b_P):
    """Bilinear sum and its delete-one values. Both sides delete the same problem."""
    row_P = a_P * (kernel_PP @ b_P)
    col_P = b_P * (a_P @ kernel_PP)
    total = row_P.sum()
    return np.r_[total, total - row_P - col_P + a_P * b_P * kernel_PP.diagonal()]


def geometry(xx_PP, xy_PP, yy_PP, halves):
    cosines = []
    for half_P in halves:
        for left_P in (half_P, 1 - half_P):
            right_P = 1 - left_P
            xx_R = delete_sums(xx_PP, left_P, left_P)
            yy_R = delete_sums(yy_PP, right_P, right_P)
            cross_R = delete_sums(xy_PP, left_P, right_P)
            cosines.append(positive_ratio(cross_R, np.sqrt(np.maximum(0, xx_R * yy_R))))
    return np.mean(cosines, axis=0)


def metric_samples(numerators, plain, target, var, plain_var):
    scores = {}
    for key in EFFICIENCIES:
        slope = positive_ratio(numerators[key], target)
        plain_slope = positive_ratio(plain[key], target)
        scores[key] = positive_ratio(slope, plain_slope) ** 2 * positive_ratio(plain_var, var)
        if key == HISTORICAL:
            scores['signed_slope'] = slope
    scores['variance_over_plain'] = positive_ratio(var, plain_var)
    return scores


JACKKNIFE = {'heldout_cosine', 'cosine_minus_plain', 'same_sample_cosine_to_plain',
             'mean_gradient_norm_over_plain'}


def metric_row(samples, column=None):
    return {key: interval(values if column is None else values[:, column], key in JACKKNIFE)
            for key, values in samples.items()}


def slope_sums(slopes, draws_RP):
    return {key: draws_RP @ values_P for key, values_P in slopes.items()}


def plain_statistics(base, draws_RP):
    kernel_PP = gram(base.first_PD, base.first_PD)
    return kernel_PP, variance(kernel_PP, draws_RP), slope_sums(base.slopes, draws_RP)


def quadratic(plain_R, cross_R, rule_R):
    """Quadratic form of the gradient (1-w) plain + w rule."""
    return (plain_R[:, None] * (1-GRID_W)**2 + cross_R[:, None] * (2*GRID_W*(1-GRID_W))
            + rule_R[:, None] * GRID_W**2)


def grid_samples(kernels, plain, rule, target_P, draws_RP):
    pv_R, cross_R, rv_R = (variance(kernel_PP, draws_RP) for kernel_PP in kernels)
    var_RW = quadratic(pv_R, cross_R, rv_R)
    base = {key: values_R[:, None] for key, values_R in slope_sums(plain, draws_RP).items()}
    endpoint = slope_sums(rule, draws_RP)
    mixed = {key: base[key] * (1 - GRID_W) + endpoint[key][:, None] * GRID_W for key in base}
    target_R = draws_RP @ target_P
    return metric_samples(mixed, base, target_R[:, None], var_RW, pv_R[:, None])


def select_weights(train, test):
    """Choose a mixture weight by training efficiency, then score all three efficiency measures on held-out problems."""
    eff_RW = np.round(train[HISTORICAL], 12)  # Roundoff ties favor the smallest mixture weight.
    eligible_RW = np.isfinite(eff_RW) & (train['signed_slope'] > 0)
    choice_R = np.argmax(np.where(eligible_RW, eff_RW, -np.inf), axis=1)
    valid_R = eligible_RW.any(axis=1)
    heldout = {key: np.where(valid_R, test[key][np.arange(len(choice_R)), choice_R], np.nan)
               for key in EFFICIENCIES}
    return heldout, choice_R, valid_R


def crossfit(kernels, plain, rule, target_P, draws_RP, halves):
    heldout = {key: [] for key in EFFICIENCIES}
    choices, counts, bootstrap_counts = [], Counter(), Counter()
    for half_P in halves:
        folds = []
        for side_P in (half_P == 1, half_P == 0):
            sub = [k[np.ix_(side_P, side_P)] for k in kernels]
            base = {key: v_P[side_P] for key, v_P in plain.items()}
            row = {key: v_P[side_P] for key, v_P in rule.items()}
            with np.errstate(divide='ignore', invalid='ignore'):
                folds.append(grid_samples(sub, base, row, target_P[side_P], draws_RP[:, side_P]))

        split_weights = []
        for train, test in (folds, folds[::-1]):
            scores, choice_R, valid_R = select_weights(train, test)
            for key in heldout:
                heldout[key].append(scores[key])
            selected = float(GRID_W[choice_R[0]]) if valid_R[0] else None
            split_weights.append(selected)
            counts[selected] += 1
            bootstrap_counts.update(GRID_W[choice_R[1:][valid_R[1:]]])
            bootstrap_counts[None] += int((~valid_R[1:]).sum())
        choices.append(split_weights)

    report = metric_row({key: np.mean(scores, axis=0) for key, scores in heldout.items()})
    report.update(chosen_weights_by_split=choices, chosen_weight_counts=weight_counts(counts),
                  bootstrap_chosen_weight_counts=weight_counts(bootstrap_counts))
    return report


def weight_counts(counts):
    return {**{f'{w:g}': counts[w] for w in GRID_W}, 'none_qualifies': counts[None]}


def sweep(kernels, plain, rule, target_P, draws_RP, halves):
    samples = grid_samples(kernels, plain, rule, target_P, draws_RP)
    one_P = draws_RP[0]
    plain_R, cross_R, rule_R = [delete_sums(k, one_P, one_P) for k in kernels]
    norm_RW = quadratic(plain_R, cross_R, rule_R)
    samples['mean_gradient_norm_over_plain'] = np.sqrt(positive_ratio(norm_RW, plain_R[:, None]))
    grid = {f'{w:g}': metric_row(samples, i) for i, w in enumerate(GRID_W)}
    return grid, crossfit(kernels, plain, rule, target_P, draws_RP, halves)


def weight_shares(mass_PM, draws_RP):
    mass_RM = draws_RP @ mass_PM
    return {name: positive_ratio(mass_RM[:, i], mass_RM[:, i+1])
            for name, i in [('near_intended_weight_share', 0), ('near_abs_weight_share', 2),
                            ('near_intended_correction_share', 4)]}


def token_sum_controls(totals, target_R, draws_RP):
    _, plain_var_R, plain = plain_statistics(totals['legacy_plain'], draws_RP)
    controls = {}
    for name in MACRO_CUTS:
        row = totals['legacy_' + name]
        var_R = variance(gram(row.first_PD, row.second_PD), draws_RP)
        samples = metric_samples(slope_sums(row.slopes, draws_RP), plain, target_R, var_R, plain_var_R)
        metrics = metric_row({key: samples[key] for key in EFFICIENCIES})
        controls[name] = {**metrics[HISTORICAL], LOSS_WEIGHTED: metrics[LOSS_WEIGHTED], SWAPPED: metrics[SWAPPED]}
    return controls


def analyze(totals, target_P, draws_RP, halves):
    result = {key: {} for key in ('rules', 'alternative_rules', 'weight_sweep', 'cross_fitted')}
    one_P = draws_RP[0]
    target_R = draws_RP @ target_P
    result['historical_token_sum'] = token_sum_controls(totals, target_R, draws_RP)
    base = totals['plain']
    plain_PD, ref_PD = base.first_PD, totals['reference'].first_PD
    plain_PP, pv_R, plain = plain_statistics(base, draws_RP)
    ref_PP = gram(ref_PD, ref_PD)
    pn_R = delete_sums(plain_PP, one_P, one_P)
    plain_angle_R = geometry(plain_PP, gram(plain_PD, ref_PD), ref_PP, halves)
    result['heldout_reference_self_cosine'] = interval(geometry(ref_PP, ref_PP, ref_PP, halves), jack=True)
    plain_share_R = weight_shares(base.mass_PM, draws_RP)['near_abs_weight_share']

    for name, row in totals.items():
        if row.section not in ('rules', 'alternative_rules'):
            continue
        grad_PD = row.first_PD if row.second_PD is None else (row.first_PD + row.second_PD) / 2
        grad_PP = gram(grad_PD, grad_PD)
        covariance_PP = grad_PP if row.second_PD is None else gram(row.first_PD, row.second_PD)
        var_R = variance(covariance_PP, draws_RP)
        samples = metric_samples(slope_sums(row.slopes, draws_RP), plain, target_R, var_R, pv_R)
        norm_R = delete_sums(grad_PP, one_P, one_P)
        samples['mean_gradient_norm_over_plain'] = np.sqrt(positive_ratio(norm_R, pn_R))
        if row.section == 'rules':
            angle_R = geometry(grad_PP, gram(grad_PD, ref_PD), ref_PP, halves)
            same_R = delete_sums(gram(grad_PD, plain_PD), one_P, one_P)
            samples.update(heldout_cosine=angle_R, cosine_minus_plain=angle_R - plain_angle_R,
                           same_sample_cosine_to_plain=positive_ratio(same_R, np.sqrt(norm_R * pn_R)))
            samples.update(weight_shares(row.mass_PM, draws_RP))
            samples['near_share_minus_plain'] = samples['near_abs_weight_share'] - plain_share_R
        result[row.section][name] = metric_row(samples)
        if row.sweep:
            kernels = (plain_PP, gram(plain_PD, grad_PD), grad_PP)
            grid, fitted = sweep(kernels, base.slopes, row.slopes, target_P, draws_RP, halves)
            result['weight_sweep'][name], result['cross_fitted'][name] = grid, fitted
    return result


def coverage(audit):
    tries = [t for p in audit for t in p['tries']]
    lengths_I = np.array([t['loss_tokens'] for t in tries])
    shares = {}
    for name in tries[0]['supported_tokens']:
        counts_I = np.array([t['supported_tokens'][name] for t in tries])
        shares[name] = dict(pooled=counts_I.sum()/lengths_I.sum(), mean_per_try=np.mean(counts_I/lengths_I),
                            no_support_tries=int((counts_I == 0).sum()))
    return dict(problems=len(audit), tries=len(tries), loss_tokens=int(lengths_I.sum()),
                stored_tokens=sum(t['T'] for t in tries), supported_loss_token_share=shares,
                near_tokens=sum(t['near_tokens'] for t in tries),
                mask_cuts_segment=sum(t['mask_splits_segment'] for t in tries),
                uniform_groups=sum(p['uniform'] for p in audit),
                unsketched_cutoffs=sum(p['historical_cutoffs'] for p in audit),
                first_grade_disagreements_all_eight=sum(p['grade_disagreements'] for p in audit))


def interpretation(readers, grid, fitted):
    """Report the maximum over weights on all problems. Cross-fitted intervals describe selection on training folds."""
    best = {}
    for tag in readers:
        candidates = [(row[HISTORICAL]['value'], name, w) for name in (tag, tag + '_late1024')
                      for w, row in grid[name].items() if row[HISTORICAL]['value'] is not None]
        if candidates:
            _, name, w = max(candidates, key=lambda x: x[0])
            best[tag] = dict(window=name, weight=float(w), **{k: grid[name][w][k] for k in EFFICIENCIES},
                             crossfit_for_window=fitted[name][HISTORICAL],
                             crossfit_for_window_loss_weighted=fitted[name][LOSS_WEIGHTED],
                             crossfit_for_window_swapped_halves=fitted[name][SWAPPED])
    return dict(best_on_full_sample=best)


def reader_spec(spec):
    name, sep, values = spec.partition('=')
    if not (name and sep and values.partition(':')[0]):
        raise argparse.ArgumentTypeError('expected NAME=VALUES_NPZ[:KEY]')
    return name, values


def reader_identity(spec):
    if isinstance(spec, list):
        folder, key = spec
        return str(A_ROOT / 'adapter' / folder / 'score_old.values.npz'), key
    path, _, key = spec.partition(':')
    return str(Path(path).resolve()), key or 'on'


def compare_leaves(actual, expected, path):
    if isinstance(expected, dict):
        for key, value in expected.items():
            yield from compare_leaves(actual[key], value, f'{path}/{key}')
    elif isinstance(expected, list):
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            yield from compare_leaves(a, e, f'{path}/{i}')
    else:
        yield path, actual, expected


def exact_field(path, expected):
    fields = path.split('/')
    if isinstance(expected, int) or fields[0] in ('summary', 'per_problem', 'heldout_reference_self_cosine'):
        return True
    return any(field in JACKKNIFE or field in ('variance_over_plain', 'chosen_weights_by_split', 'weight')
               for field in fields)


def regression(report, path):
    """Print the largest absolute difference in each saved block, including the selected weights."""
    saved = json.loads(path.read_text())
    failures = []
    for block, expected in saved.items():
        if block in ('method', 'extension_method', 'regression', 'seconds'):
            continue
        actual = report[block]
        if block == 'interpretation':
            expected = {'best_on_full_sample': expected['best_on_full_sample']}
        if block == 'reader_files':
            expected = {k: reader_identity(v) for k, v in expected.items()}
            actual = {k: reader_identity(v) for k, v in actual.items()}

        largest, where = 0., ''
        for key, a, e in compare_leaves(actual, expected, block):
            if isinstance(e, (float, int)) and isinstance(a, (float, int)):
                diff = abs(a - e)
                if diff > largest:
                    largest, where = diff, key
                matches = (a == e) if exact_field(key, e) else np.isclose(a, e, rtol=1e-6, atol=1e-8)
            else:
                matches = a == e
            if not matches and (not failures or failures[-1][0] != block):
                failures.append((block, key, a, e))
        print(f'{block}: max absolute difference {largest:.12g} {where}', flush=True)
    if failures:
        raise ValueError(f'regression differences (block, field, observed, saved): {failures}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('readers', nargs='+', type=reader_spec, metavar='NAME=VALUES_NPZ[:KEY]')
    parser.add_argument('--limit-problems', type=int, help='use the first sorted problem IDs')
    parser.add_argument('--bootstraps', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=int(os.getenv('SLURM_CPUS_PER_TASK', '1')))
    parser.add_argument('--output-dir', type=Path, help='write replay_credit_JOBID.json with per-try coverage')
    parser.add_argument('--regression', type=Path, metavar='JSON', help='compare saved fields after replay')
    args = parser.parse_args()
    readers = dict(args.readers)
    if len(readers) != len(args.readers):
        parser.error('reader names must be unique')
    if (args.limit_problems is not None and args.limit_problems < 4) or args.bootstraps < 2:
        parser.error('need at least four problems and two resamples')
    output = None
    if args.output_dir:
        output = args.output_dir / f"replay_credit_{os.getenv('SLURM_JOB_ID', 'local')}.json"
        if args.regression and output.resolve() == args.regression.resolve():
            parser.error('output would overwrite the regression reference')

    torch.set_num_threads(args.threads)
    start = time.monotonic()
    totals, target_P, audit = collect(readers, args.limit_problems)
    draws_RP, halves = resamples(len(audit), args.bootstraps)
    report = analyze(totals, target_P, draws_RP, halves)
    report.update(subset=args.limit_problems, summary=coverage(audit), bootstraps=args.bootstraps,
                  seed=SEED, reader_files=readers, method=__doc__, seconds=time.monotonic()-start)
    report['interpretation'] = interpretation(readers, report['weight_sweep'], report['cross_fitted'])
    report['extension_method'] = (
        'Each fixed reader and window selects a weight on each training half. The selector maximizes '
        'finite historical efficiency at positive signed slope. Ties favor the smallest weight. '
        'All three columns use that weight on the opposite half. An empty choice is undefined. '
        'Counts cover both directions of 16 splits, separately for the point and bootstrap draws. '
        'Intervals resample whole prompt IDs and repeat selection. Norms and cosines use a delete-one '
        'jackknife. Replay clipping caps each normalized token correction and can change the try mean.')
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    report['per_problem'] = audit
    if output:
        output.write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
        print(output)
    if args.regression:
        regression(report, args.regression)


if __name__ == '__main__':
    main()
