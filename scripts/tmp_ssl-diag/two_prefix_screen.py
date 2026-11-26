"""Two-prefix assignment screen on frozen cue states: no training, no fitted coefficient in the verdict.

Usage: PYTHONPATH=<repo>/src python two_prefix_screen.py OUT_JSON {checking,training}

At one position t, take two tries i, j of a problem whose answer categories differ, a = cat(i) and b = cat(j). Drop
both from the reference bank and from centring, then score each prefix against the bank's answer categories as
training does (credit.estimator.group_terms): standardized cue state minus the mean of the other tries at t, cosine
with each reference minus the bank's reference mean, averaged within a category. The proposed loss is
-log[p_i(a) p_j(b) / (p_i(a) p_j(b) + p_i(b) p_j(a))]. With one bank and one position for both prefixes, the count
terms and normalizers of the readout cancel, so the log-odds of the right assignment is (q0 + q1 u) D with
    D = [s_i(a) - s_j(a)] - [s_i(b) - s_j(b)]   both answers in the bank,
    D = s_i(a) - s_j(a)                          only a in the bank (the unseen slot has no score),
    D = s_j(b) - s_i(b)                          only b in the bank.
The sign of D is the assignment; readout0's position factor q0 + q1 u (> 0 below ~100k tokens) gives the log-odds.
Pairs whose answers are both outside the bank map to one slot and carry no assignment; they are skipped.

Reads: (1) positions, binned by the nearer try's distance to its first written answer; (2) 1,024-token spans with the
same pair valid at both ends, binned by that distance at the span's end, as in the counted change score; (3) the
ending control, the same D computed from the two tries' answer states (reference states) instead of prefixes.
Intervals resample problems (1,000 draws; a draw without a contributing problem is left out, and the third number
of each interval counts the draws used); pair-positions reuse
tries, so they are not independent. A try without a recorded first written answer uses its end (credit.data.pool);
each read is repeated on the pairs whose two first answers were both recorded. Standardization uses readout0's saved
statistics, as training does.

Dimensions: N state rows, J tries, K bank references, C categories, D features, R resamples.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, pool
from credit.train import _Order

CACHE = A_ROOT / 'cache_cue'
READOUT0 = A_ROOT / 'adapter/v2/readout0.pt'
SPAN = 1024
BINS = ['<=256', '257-1024', '>1024']
SUBSETS = ['both answers in the bank', 'one answer in the bank']


def bin_of(gap):
    return BINS[0] if gap <= 256 else BINS[1] if gap <= 1024 else BINS[2]


def unit(x_KD):
    return x_KD / np.maximum(np.linalg.norm(x_KD, axis=-1, keepdims=True), 1e-12)  # F.normalize's epsilon


def assignment(x_i_D, x_j_D, refs_KD, cats_K, a, b):
    """D for prefixes already centred; refs are the bank's standardized answer states, cats their categories."""
    r_KD = unit(refs_KD - refs_KD.mean(0))
    cos_2K = unit(np.stack([x_i_D, x_j_D])) @ r_KD.T
    score = {c: cos_2K[:, cats_K == c].mean(1) for c in set(cats_K.tolist()) & {a, b}}
    if a in score and b in score:
        return (score[a][0] - score[a][1]) - (score[b][0] - score[b][1]), SUBSETS[0]
    if a in score:
        return score[a][0] - score[a][1], SUBSETS[1]
    return score[b][1] - score[b][0], SUBSETS[1]


def problem_pairs(data, p, q_Q, stats, observed_J):
    """Rows (problem, t, i, j, subset, bin, D, log-odds, observed) for positions, and the ending control's rows."""
    problem = data.problems[p]
    xmu, xsd, amu, asd = stats
    kept_J = problem.try_rows_J
    cat_of = dict(zip(kept_J.tolist(), data.meta.cat.values[kept_J].tolist()))
    ref_of = dict(zip(kept_J.tolist(), ((data.states_ND[problem.reference_rows_J].astype(np.float32) - amu) / asd)))
    first_of = dict(zip(kept_J.tolist(), problem.first_J.tolist()))
    positions, endings = [], []
    for i, j in combinations(sorted(cat_of), 2):
        a, b = cat_of[i], cat_of[j]
        bank = [k for k in cat_of if k not in (i, j)]
        if a == b or not ({a, b} & {cat_of[k] for k in bank}):
            continue
        refs_KD, cats_K = np.stack([ref_of[k] for k in bank]), np.array([cat_of[k] for k in bank])
        mean_D = refs_KD.mean(0)
        d, subset = assignment(ref_of[i] - mean_D, ref_of[j] - mean_D, refs_KD, cats_K, a, b)
        observed = bool(observed_J[i] and observed_J[j])
        endings.append((p, -1, i, j, subset, 'ending', d, np.nan, observed))
        for t, group in problem.groups.items():
            tries_N = data.tri_N[group.rows_N]
            loss_of = dict(zip(tries_N.tolist(), group.loss_N.tolist()))
            if not (loss_of.get(i) and loss_of.get(j)) or len(tries_N) < 3:
                continue
            std_ND = (data.states_ND[group.rows_N].astype(np.float32) - xmu) / xsd
            row_of = dict(zip(tries_N.tolist(), range(len(tries_N))))
            centre_D = std_ND[[row_of[k] for k in row_of if k not in (i, j)]].mean(0)
            d, subset = assignment(std_ND[row_of[i]] - centre_D, std_ND[row_of[j]] - centre_D, refs_KD, cats_K, a, b)
            gap = min(first_of[i], first_of[j]) - t
            u = np.log1p(t / 256)
            positions.append((p, t, i, j, subset, bin_of(gap), d, (q_Q[0] + q_Q[1] * u) * d, observed))
    return positions, endings


def right(d_N):
    """1 for the right assignment, 0 for the wrong one, half for a tie."""
    return np.where(d_N > 0, 1.0, np.where(d_N == 0, 0.5, 0.0))


def summarize(frame, draws_RP, probs_P):
    """Accuracy of the sign, assignment loss in nats against log 2, with problem-resampled intervals."""
    index_N = np.searchsorted(probs_P, frame.problem.values)
    correct_N = right(frame.D.values)
    per_problem_P = frame.assign(c=correct_N).groupby('problem').c.mean()
    out = {'pair-positions': int(len(frame)), 'problems': int(frame.problem.nunique()),
           'pair-positions with a first answer position taken from the try end': int((~frame.observed).sum()),
           'accuracy': round(float(correct_N.mean()), 4),
           'accuracy, problems weighted equally': round(float(per_problem_P.mean()), 4),
           'accuracy ci95': _ci(correct_N, index_N, draws_RP, len(probs_P))}
    if frame.logodds.notna().all():
        loss_N = np.logaddexp(0.0, -frame.logodds.values)
        out['loss reduction against log 2 (nats)'] = round(float(np.log(2) - loss_N.mean()), 5)
        out['loss reduction ci95'] = _ci(np.log(2) - loss_N, index_N, draws_RP, len(probs_P))
    return out


def movement(frame, draws_RP, probs_P, first_of):
    """Spans t -> t + 1,024 with the same pair valid at both ends: does the right assignment grow?"""
    later = frame.assign(t=frame.t - SPAN).set_index(['problem', 't', 'i', 'j'])
    start = frame.set_index(['problem', 't', 'i', 'j'])
    both = start.join(later[['D', 'logodds']], rsuffix='_end', how='inner').reset_index()
    end_gap_N = np.array([min(first_of[i], first_of[j]) for i, j in zip(both.i, both.j)]) - (both.t.values + SPAN)
    both['end bin'] = [bin_of(g) for g in end_gap_N]
    out = {}
    for (subset, end_bin), cell in both.groupby(['subset', 'end bin']):
        index_N = np.searchsorted(probs_P, cell.problem.values)
        delta_N = (cell.D_end - cell.D).values
        up_N = np.where(delta_N > 0, 1.0, np.where(delta_N == 0, 0.5, 0.0))
        right_start_N, right_end_N = right(cell.D.values), right(cell.D_end.values)
        out[f'{subset} | span ends {end_bin} tokens before'] = {
            'spans': int(len(cell)), 'problems': int(cell.problem.nunique()),
            'spans with a first answer position taken from the try end': int((~cell.observed).sum()),
            'mean change of D': round(float(delta_N.mean()), 5),
            'mean change of D ci95': _ci(delta_N, index_N, draws_RP, len(probs_P)),
            'share moving toward the right assignment': round(float(up_N.mean()), 4),
            'share ci95': _ci(up_N, index_N, draws_RP, len(probs_P)),
            'accuracy at start': round(float(right_start_N.mean()), 4),
            'accuracy at end': round(float(right_end_N.mean()), 4),
            'accuracy change ci95': _ci(right_end_N - right_start_N, index_N, draws_RP, len(probs_P)),
            'mean change of log-odds (readout0 scale)': round(float((cell.logodds_end - cell.logodds).mean()), 5),
        }
    return out


def _ci(x_N, index_N, draws_RP, n_problems):
    """Pair-weighted mean over resampled problems; draws that contain no contributing problem are left out."""
    sum_P = np.bincount(index_N, weights=x_N, minlength=n_problems)
    count_P = np.bincount(index_N, minlength=n_problems).astype(float)
    count_R = count_P[draws_RP].sum(1)
    boot_R = sum_P[draws_RP].sum(1)[count_R > 0] / count_R[count_R > 0]
    return [round(float(np.percentile(boot_R, 2.5)), 5), round(float(np.percentile(boot_R, 97.5)), 5), int(len(boot_R))]


def main():
    out_json, which = Path(sys.argv[1]), sys.argv[2]
    data = pool(CACHE)
    readout = torch.load(READOUT0, weights_only=False)
    q_Q = np.asarray(readout['params'])
    stats = [np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd', 'amu', 'asd')]
    written = pd.read_parquet(A_ROOT / 'readout/written.parquet').set_index(['prompt_id', 'g'])
    keys = pd.MultiIndex.from_arrays([data.meta.prompt_id.values, data.meta.g.values])
    observed_J = np.nan_to_num(written.t_written.reindex(keys).values, nan=-1) >= 0  # the rule of credit.data.pool
    train = sorted(p for p, v in data.problems.items() if v.split == 'train')
    held = sorted(p for p, v in data.problems.items() if v.split != 'train')
    # train._Order's checking set
    problems = _Order._sample(held, 200, 1234) if which == 'checking' else train
    columns = ['problem', 't', 'i', 'j', 'subset', 'bin', 'D', 'logodds', 'observed']
    positions, endings = [], []
    for p in problems:
        rows, ends = problem_pairs(data, p, q_Q, stats, observed_J)
        positions += rows
        endings += ends
    frame, ending = pd.DataFrame(positions, columns=columns), pd.DataFrame(endings, columns=columns)
    probs_P = np.array(sorted(problems))
    draws_RP = np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))
    first_of = dict(enumerate(data.first_J.tolist()))
    with_prefix = set(zip(frame.problem, frame.i, frame.j))
    ending['has a prefix position'] = [key in with_prefix for key in zip(ending.problem, ending.i, ending.j)]
    out = {'problems': which, 'problem count': len(problems), 'readout0 coefficients': q_Q.tolist()}
    for label, keep_frame, keep_ending in (('all pairs', frame, ending),
                                           ('both first answers recorded', frame[frame.observed],
                                            ending[ending.observed])):
        block = {'positions': {}, 'ending control, all pairs': {}, 'ending control, pairs with a prefix position': {},
                 'spans': movement(keep_frame, draws_RP, probs_P, first_of)}
        for subset in SUBSETS:
            for name in BINS:
                cell = keep_frame[(keep_frame.subset == subset) & (keep_frame.bin == name)]
                if len(cell):
                    block['positions'][f'{subset} | nearer answer {name} tokens ahead'] = summarize(cell, draws_RP,
                                                                                                  probs_P)
            for key, cell in (('ending control, all pairs', keep_ending[keep_ending.subset == subset]),
                              ('ending control, pairs with a prefix position',
                               keep_ending[(keep_ending.subset == subset) & keep_ending['has a prefix position']])):
                if len(cell):
                    block[key][subset] = summarize(cell, draws_RP, probs_P)
        out[label] = block
    out_json.write_text(json.dumps(out, indent=1))
    frame.to_parquet(out_json.with_suffix('.positions.parquet'))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()
