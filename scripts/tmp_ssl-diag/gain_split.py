"""Split each saved arm's value change on a span into three movers: the scored try's own cue state, the mean of the
other tries' cue states at the same position (centring), and the position term of the readout.

Usage: PYTHONPATH=<repo>/src python gain_split.py OUT_JSON

Within one checkpoint a point's value is V(own, centre, t) (credit.evaluate._value); the answer references stay fixed
for a try. Across a span a -> b the three-factor Shapley split averages each mover's marginal change over the six
orders, so the three parts add to V_b - V_a exactly; the two-factor split (own against centre plus position) averages
two orders. The centre factor is the whole peer mean at each end, so a change in which peers are present belongs to it.
Each part is scored like the counted change score: per-problem Spearman rank against the measured change, weighted by
spans, on the problems both arms of a pair share, with the scorer's own problem resamples.

Dimensions: N points, S spans, P problems, R resamples, A references, D features.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from credit import evaluate
from credit.data import comp_points, score_points

ADAPTER = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter')
READOUT0 = ADAPTER / 'v2/readout0.pt'
CHECKPOINTS = {  # extraction folder -> the checkpoint its saved scores used (job logs 62325797, 62500437, 62503136, 62991377)
    'adapted': 'adapted/best.pt', 'adapted_s1': 'adapted_s1/best.pt', 'spr': 'spr/best.pt',
    'spr1_s1': 'spr1_s1/best.pt', 'spr_s1': 'spr_s1/best.pt', 'adapted_u900': 'adapted/checkpoint.pt',
    'spr_u900': 'spr/checkpoint.pt', 'spr1_s1_u900': 'spr1_s1/checkpoint.pt', 'spr_s1_u900': 'spr_s1/checkpoint.pt',
}
PAIRS = [  # (A, B, label); the saved comparison is eval/pair_<A>_vs_<B>.json
    ('spr', 'adapted', 'counted, seed 0: self-prediction minus answer-only'),
    ('spr1_s1', 'adapted_s1', 'counted, seed 1: self-prediction (fixed end weight) minus answer-only'),
    ('spr_s1', 'adapted_s1', 'counted, seed 1: self-prediction (original end weight) minus answer-only'),
    ('spr_u900', 'adapted_u900', 'update 900, seed 0: self-prediction minus answer-only'),
    ('spr1_s1_u900', 'adapted_s1', 'update 900, seed 1: self-prediction (fixed end weight) minus answer-only'),
    ('spr_s1_u900', 'adapted_s1', 'update 900, seed 1: self-prediction (original end weight) minus answer-only'),
]
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]  # (own, centre, position): 0 = span start
PARTS = ['total', 'own', 'centre', 'position', 'own (two-factor)', 'centre and position (two-factor)']


class Arm:
    """Per-point movers of one extraction read: own state, peer mean and reference context."""

    def __init__(self, folder, kind, points, meta, readout, eval_root=ADAPTER / 'eval', checkpoint=None):
        shards = [np.load(path, allow_pickle=True) for _, path in evaluate._shards(eval_root / folder, 'comp')]
        states = {k: np.concatenate([z[k] for z in shards]) for k in ('keys', 'ts', 'akeys_p', 'akeys_g', kind, 'a' + kind)}
        for shard in shards:
            shard.close()
        self.handle = None  # the coverage handle, read with the arm's own numbers only (as credit.evaluate does)
        if kind == 'on':
            saved = torch.load(checkpoint or ADAPTER / 'runs' / CHECKPOINTS[folder], weights_only=False,
                               map_location='cpu')
            self.q_Q, self.handle = saved['readout'].numpy(), saved.get('handle')
        else:
            self.q_Q = np.asarray(readout['params'])
        self.unm = float(readout['unm_grade'])
        xmu_D, xsd_D, amu_D, asd_D = (np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd', 'amu', 'asd'))
        std_ND = (states[kind].astype(np.float32) - xmu_D) / xsd_D
        anchor_AD = (states['a' + kind].astype(np.float32) - amu_D) / asd_D
        self.t_N = points.t.values.astype(int)
        n = len(points)
        self.own_ND = np.full((n, std_ND.shape[1]), np.nan, np.float32)
        self.centre_ND = np.full_like(self.own_ND, np.nan)
        self.context_N = np.full(n, -1)
        self.contexts = []
        self._fill(points, meta, states, std_ND, anchor_AD)

    def _fill(self, points, meta, states, std_ND, anchor_AD):
        """The peer rule and reference centring of credit.evaluate._values for the competition set."""
        prob_N, tries_N = points.prompt_id.values, points.g.values.astype(int)
        srow = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states['keys'], states['ts']))}
        rows_N = np.array([srow.get((str(k), int(t)), -1) for k, t in zip(points.trace_id.values, self.t_N)])
        arow = {(p, int(g)): row for row, (p, g) in enumerate(zip(states['akeys_p'], states['akeys_g']))}
        cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
        y_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
        for problem, ix_N in pd.Series(np.arange(len(points))).groupby(prob_N):
            ix_N = ix_N.values
            answered = [g for g in sorted(g for (p, g) in arow if p == problem) if cat_of.get((problem, g), -1) >= 0]
            if len(answered) < 2:
                continue
            anchors_AD = np.stack([anchor_AD[arow[(problem, g)]] for g in answered])
            context_of = {}
            for row in ix_N:
                if rows_N[row] < 0:
                    continue
                i = int(tries_N[row])
                peers = [peer for peer in ix_N if int(tries_N[peer]) != i and rows_N[peer] >= 0
                         and cat_of.get((problem, int(tries_N[peer])), -1) >= 0 and self.t_N[peer] == self.t_N[row]]
                others = [k for k, g in enumerate(answered) if g != i]
                if not peers or not others:
                    continue
                if i not in context_of:
                    centered_AD = anchors_AD[others] - anchors_AD[others].mean(0)
                    categories_A = np.array([cat_of[(problem, answered[k])] for k in others])
                    grades_A = np.array([y_of[(problem, answered[k])] for k in others])
                    context_of[i] = len(self.contexts)
                    self.contexts.append((centered_AD, categories_A, grades_A))
                self.own_ND[row] = std_ND[rows_N[row]]
                self.centre_ND[row] = np.mean([std_ND[rows_N[peer]] for peer in peers], 0)
                self.context_N[row] = context_of[i]

    def value(self, own, centre, at):
        """V with the own state of row own, the peer mean of row centre, and the position of row at."""
        centered_AD, categories_A, grades_A = self.contexts[self.context_N[own]]
        x_D = self.own_ND[own] - self.centre_ND[centre]
        return evaluate._value(centered_AD, x_D, categories_A, grades_A, self.t_N[at], self.q_Q, self.unm, self.handle)

    def values(self):
        return np.array([self.value(n, n, n) if self.context_N[n] >= 0 else np.nan for n in range(len(self.t_N))])

    def parts(self, a_S, b_S):
        """Span parts, NaN where an end has no value; each row of the result is one entry of PARTS."""
        out_FS = np.full((len(PARTS), len(a_S)), np.nan)
        valued_S = (self.context_N[a_S] >= 0) & (self.context_N[b_S] >= 0)
        out_FS[:, valued_S] = self._parts(a_S[valued_S], b_S[valued_S])
        return out_FS

    def _parts(self, a_S, b_S):
        assert (self.context_N[a_S] == self.context_N[b_S]).all()  # one try, one reference context
        f = {}
        for corner in CORNERS:
            ends = [(a_S, b_S)[c] for c in corner]
            f[corner] = np.array([self.value(o, c, u) for o, c, u in zip(*ends)])
        own = (2 * (f[1, 0, 0] - f[0, 0, 0]) + (f[1, 1, 0] - f[0, 1, 0]) + (f[1, 0, 1] - f[0, 0, 1])
               + 2 * (f[1, 1, 1] - f[0, 1, 1])) / 6
        centre = (2 * (f[0, 1, 0] - f[0, 0, 0]) + (f[1, 1, 0] - f[1, 0, 0]) + (f[0, 1, 1] - f[0, 0, 1])
                  + 2 * (f[1, 1, 1] - f[1, 0, 1])) / 6
        position = (2 * (f[0, 0, 1] - f[0, 0, 0]) + (f[1, 0, 1] - f[1, 0, 0]) + (f[0, 1, 1] - f[0, 1, 0])
                    + 2 * (f[1, 1, 1] - f[1, 1, 0])) / 6
        total = f[1, 1, 1] - f[0, 0, 0]
        own2 = ((f[1, 0, 0] - f[0, 0, 0]) + (f[1, 1, 1] - f[0, 1, 1])) / 2
        return np.stack([total, own, centre, position, own2, total - own2])


def per_problem(d_S, dy_S, prob_S, shared):
    """(rank, spans) per shared problem; a part constant within a problem ranks 0 (no ordering)."""
    per, flat = {}, 0
    for p in shared:
        m_S = prob_S == p
        if np.ptp(d_S[m_S]) > 0:
            per[p] = (float(spearmanr(d_S[m_S], dy_S[m_S])[0]), int(m_S.sum()))
        else:
            per[p], flat = (0.0, int(m_S.sum())), flat + 1
    return per, flat


def weighted(per, probs_P, draws_RP):
    rho_P = np.array([per.get(p, (0.0, 0))[0] for p in probs_P])
    count_P = np.array([per.get(p, (0.0, 0))[1] for p in probs_P], float)
    boot_R = (rho_P[draws_RP] * count_P[draws_RP]).sum(1) / np.maximum(count_P[draws_RP].sum(1), 1)
    return float((rho_P * count_P).sum() / count_P.sum()), boot_R


def describe(parts_FS, dy_S, prob_S, shared, probs_P, draws_RP):
    """Rank, interval and size of each part; every summary uses the spans of the shared problems only."""
    out, ranks, boots = {}, {}, {}
    in_shared_S = np.isin(prob_S, list(shared))
    total_ms = float((parts_FS[0][in_shared_S] ** 2).mean())
    for name, d_S in zip(PARTS, parts_FS):
        per, flat = per_problem(d_S, dy_S, prob_S, shared)
        ranks[name], boots[name] = weighted(per, probs_P, draws_RP)
        out[name] = {
            'rank': round(ranks[name], 4), 'ci95': evaluate._q95(boots[name]),
            'mean square / total mean square': round(float((d_S[in_shared_S] ** 2).mean()) / total_ms, 4),
            'mean': round(float(d_S[in_shared_S].mean()), 5),
            'problems where the part is constant (ranked 0, spans kept as weight)': flat,
        }
    return out, ranks, boots


def check_saved_pair(a, b, values, saved, points, probs_P, draws_RP):
    """Raise unless the recomputed values give the saved paired comparison in every cell."""
    y_N, prob_N = points.v.values, points.prompt_id.values
    finite_N = np.isfinite(saved[a]['on']) & np.isfinite(saved[b]['on'])
    saved_pair = json.loads((ADAPTER / 'eval' / f'pair_{a}_vs_{b}.json').read_text())
    for _, span_label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, 'comp'):
        for bin_name, mask_S in bins:
            totals = {s: evaluate.change_score(values[s], y_N, prob_N, a_S[mask_S], b_S[mask_S]) for s in (a, b)}
            difference, delta_R, count = evaluate.paired_shared(totals[a][2], totals[b][2], probs_P, draws_RP)
            want = saved_pair[span_label][bin_name]
            if want['A minus B']['mean'] is None:
                if count:
                    raise ValueError(f'{a} vs {b} {span_label} {bin_name}: saved no shared problem, recomputed {count}')
                continue
            got = [round(totals[a][0], 4), round(totals[b][0], 4), round(difference, 4), evaluate._q95(delta_R), count]
            expected = [want['A']['rank'], want['B']['rank'], want['A minus B']['mean'], want['A minus B']['ci95'],
                        want['A minus B']['shared_problems']]
            if got != expected:
                raise ValueError(f'{a} vs {b} {span_label} {bin_name}: recomputed {got}, saved {expected}')
    print(f'saved comparison reproduced: {a} vs {b}', flush=True)


def main():
    out_json = Path(sys.argv[1])
    points, meta = score_points('comp')
    reference = comp_points()
    assert (points.trace_id.values == reference.trace_id.values).all()
    assert (points.t.values == reference.t.values).all()
    readout = torch.load(READOUT0, weights_only=False)
    y_N, prob_N = points.v.values, points.prompt_id.values
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    arms, saved, result = {}, {}, {'reproduction': {}, 'pairs': {}}
    for folder in CHECKPOINTS:
        with np.load(ADAPTER / 'eval' / folder / 'score_comp.values.npz', allow_pickle=True) as z:
            assert (z['keys'].astype(str) == points.trace_id.values.astype(str)).all()
            assert (z['t'] == points.t.values).all()
            saved[folder] = {k: z[k].astype(float) for k in ('on', 'off')}
        for kind in ('on', 'off'):
            arm = Arm(folder, kind, points, meta, readout)
            recomputed_N, saved_N = arm.values(), saved[folder][kind]
            same_finite = bool((np.isfinite(recomputed_N) == np.isfinite(saved_N)).all())
            gap = float(np.nanmax(np.abs(recomputed_N - saved_N)))
            result['reproduction'][f'{folder} {kind}'] = {'same finite points': same_finite, 'max abs difference': gap}
            print(f'reproduced {folder} {kind}: same finite {same_finite}, max abs difference {gap:.2e}', flush=True)
            if not same_finite or gap > 0:
                raise ValueError(f'{folder} {kind}: recomputed values differ from the saved scores')
            arms[folder, kind] = arm
    values = {folder: arms[folder, 'on'].values() for folder in CHECKPOINTS}
    for a, b, label in PAIRS:
        check_saved_pair(a, b, values, saved, points, probs_P, draws_RP)
    span_sets = {step: evaluate.spans(points, step) for step in (4, 1)}
    parts = {}  # (folder, kind, step) -> parts of every span of that step, NaN where an end has no value
    for (folder, kind), arm in arms.items():
        for step, (a_S, b_S) in span_sets.items():
            parts[folder, kind, step] = arm.parts(a_S, b_S)
            assert np.allclose(np.nansum(parts[folder, kind, step][1:4], 0),
                               np.nan_to_num(parts[folder, kind, step][0]), atol=1e-9)
        print(f'split {folder} {kind}', flush=True)
    for a, b, label in PAIRS:
        finite_N = np.isfinite(saved[a]['on']) & np.isfinite(saved[b]['on'])
        saved_pair = json.loads((ADAPTER / 'eval' / f'pair_{a}_vs_{b}.json').read_text())
        pair_out = {}
        for step, span_label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, 'comp'):
            assert (a_S == span_sets[step][0]).all() and (b_S == span_sets[step][1]).all()
            for bin_name, mask_S in bins:
                sa_S, sb_S = a_S[mask_S], b_S[mask_S]
                dy_S, prob_S = y_N[sb_S] - y_N[sa_S], prob_N[sa_S]
                totals = {s: evaluate.change_score(values[s], y_N, prob_N, sa_S, sb_S) for s in (a, b)}
                shared = set(totals[a][2]) & set(totals[b][2])
                if not shared:
                    pair_out.setdefault(span_label, {})[bin_name] = {'spans': int(mask_S.sum()), 'shared problems': 0}
                    continue
                cell = {'spans': int(mask_S.sum()), 'shared problems': len(shared),
                        'reproduced': {'A rank': round(totals[a][0], 4), 'B rank': round(totals[b][0], 4),
                                       'A minus B': round(evaluate.paired_shared(totals[a][2], totals[b][2], probs_P,
                                                                                 draws_RP)[0], 4),
                                       'saved': saved_pair[span_label][bin_name]}}
                ranks, boots = {}, {}
                for side, folder in (('A', a), ('B', b)):
                    for kind in ('on', 'off'):
                        parts_FS = parts[folder, kind, step][:, mask_S]
                        assert np.isfinite(parts_FS).all()
                        key = side if kind == 'on' else f'{side}, adapter off'
                        cell[key], ranks[key], boots[key] = describe(parts_FS, dy_S, prob_S, shared, probs_P,
                                                                     draws_RP)
                for x, y in (('A', 'B'), ('A, adapter off', 'B, adapter off')):
                    cell[f'{x} minus {y}'] = {
                        name: {'mean': round(ranks[x][name] - ranks[y][name], 4),
                               'ci95': evaluate._q95(boots[x][name] - boots[y][name])} for name in PARTS}
                pair_out.setdefault(span_label, {})[bin_name] = cell
                print(f'{label} | {span_label} | {bin_name}: ' + ', '.join(
                    f"{name} {cell['A minus B'][name]['mean']:+.4f}" for name in PARTS), flush=True)
        result['pairs'][label] = {'A': a, 'B': b, **pair_out}
        out_json.write_text(json.dumps(result, indent=1))

if __name__ == '__main__':
    main()
