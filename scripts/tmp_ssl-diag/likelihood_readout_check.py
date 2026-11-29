"""Frozen answer likelihood against frozen cue-state similarity, at equal readout form and equal fitting. (CPU)

Usage: PYTHONPATH=<repo>/src python likelihood_readout_check.py OUT_DIR

Kaden (2026-11-27): force the model to write each answer after the cue and measure its log likelihood. Its frozen form
is anscat/bench/belief.parquet (cat_belief.py, job 61659548): after "\\n\\nSo the final answer is \\boxed{" each
distinct first answer a of the other stored tries is scored by s(a) = log P(a + "}" | prefix + cue)
- log P(a + "}" | prompt + cue). Its readout V_belief has no fitted number; the ordinary cue-state reader (adapter-off
states of eval_iter/ext_spr_s1, readout0) has five. Here both get the same fitted readout.

Points: the development ("old") points that the ordinary reader values (credit.evaluate._values, rebuilt by
coverage_credit.centred_points). Per point, over the answer categories of the other answered tries:
    similarity  mean over the category's tries of the cosine of the centred cue state with the centred answer
                reference states, as credit.evaluate._value;
    likelihood  log of the mean over the category's tries of exp(s(answer of the try)), as saved (no peer centring).
                Tries with one rendering share one s; a category's several renderings enter as often as tries wrote
                them. With likelihood coefficient 1, log-count coefficient 1 and no unseen class, a category's
                probability is then the sum over its tries of softmax_j s(a_j): the readout contains V_belief
                exactly, which a mean of s (the similarity's rule) would not. The two rules differ only on categories
                with several renderings (40 of 659 on this set);
    count       number of other answered tries in the category;
    position    u = log1p(t / 256).
Readout (credit.estimator.Readout.numpy_logits plus an unseen position slope): category logit = sum over the
variant's features f of (a_f + a'_f u) f + (b + b' u) log count; unseen logit = c + c' u. Variants: likelihood_only,
similarity_only, both, counts_position_only. [*readout0 params, 0] in similarity_only is the ordinary reader.
Fit: mean over points of the cross-entropy of the try's own first-answer category, the unseen class when no other
answered try gives it (as readout0's fit in cat_adapter.py, job 62147647); L-BFGS from zero in float64, no penalty (the
logits are linear in the coefficients, so the loss is convex). Fit points: answered tries at t < first, where nothing
of the answer has been read. Five folds over the near-duplicate groups of cache/pool.parquet, dealt in a seed-0
order; every point is forecast with the coefficients fitted without its group. No grade enters a fit.
Value: sum over categories of p x the mean grade of its tries + p(unseen) x readout0's unm_grade.
Values are written at t <= first, the yardstick's "before" cells (their spans may end at first), so those cells keep
the spans the ordinary reader was scored on; tries without an answer get values but enter no fit or loss.
Writes OUT_DIR/likelihood_readout.values.npz (keys, t, one array per variant; belief_unfitted = saved V_belief,
reader_original = the ordinary reader with readout0) and OUT_DIR/likelihood_readout.json (coefficients per fold,
held-out forecast loss with paired problem-bootstrap intervals, checks); prints the yardstick.py command.
Asserted: reader_original rebuilt through this readout equals score_old.values.npz['off']; V_belief recomputed from
the parsed scores and grades equals the saved column.

Dimensions: N points, A other answered tries, C answer categories (padded), K slots (C and the unseen class),
Q coefficients, D features, P problems, R resamples.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from coverage_credit import centred_points, open_read
from credit import evaluate
from credit.data import A_ROOT, score_points

STATES = A_ROOT / 'adapter/eval_iter/ext_spr_s1'
VARIANTS = {'likelihood_only': ('likelihood',), 'similarity_only': ('similarity',),
            'both': ('similarity', 'likelihood'), 'counts_position_only': ()}
BASELINES = ('similarity_only', 'counts_position_only')
FOLDS = 5


def record(row, t, x_D, centred_AD, categories_A, grades_A, likelihood_A, own):
    """(row, u, similarity_C, likelihood_C, count_C, grade_C, target, V_belief) over np.unique(categories_A); target is
    the own category's slot, C for the unseen class, -1 for a try without an answer."""
    cosine_A = (centred_AD @ x_D) / (np.linalg.norm(centred_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
    candidates_C = np.unique(categories_A)
    member_CA = candidates_C[:, None] == categories_A
    count_C = member_CA.sum(1).astype(float)
    similarity_C, grade_C = (np.array([x_A[member_A].mean() for member_A in member_CA]) for x_A in (cosine_A, grades_A))
    likelihood_C = logsumexp(np.where(member_CA, likelihood_A, -np.inf), axis=1) - np.log(count_C)
    target = -1 if own < 0 else int(np.searchsorted(candidates_C, own)) if own in candidates_C else len(candidates_C)
    weight_A = np.exp(likelihood_A - likelihood_A.max())
    belief = float((weight_A / weight_A.sum() * grades_A).sum())
    return row, np.log1p(t / 256), similarity_C, likelihood_C, count_C, grade_C, target, belief


def point_records(points, meta, states, readout0, answer_of, scores_N):
    """record() for every point the ordinary reader values; scores_N: per point {answer: s(answer)}."""
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    answered = {}
    for p, g in sorted(zip(states['akeys_p'], states['akeys_g'].astype(int))):
        if cat_of.get((p, g), -1) >= 0:
            answered.setdefault(p, []).append(g)
    for row, x_D, centred_AD, categories_A, grades_A, own, _ in centred_points(points, meta, states, 'off', readout0):
        problem, i = points.prompt_id.values[row], int(points.g.values[row])
        tries_A = [g for g in answered[problem] if g != i]  # centred_points' references, in its order
        assert [cat_of[(problem, g)] for g in tries_A] == categories_A.tolist()
        likelihood_A = np.array([scores_N[row][answer_of[(problem, g)]] for g in tries_A])
        yield record(row, int(points.t.values[row]), x_D, centred_AD, categories_A, grades_A, likelihood_A, own)


def pad(records):
    """Slot arrays of records: candidates padded to the widest point, the unseen class in the last slot."""
    rows, u, similarity, likelihood, count, grade, target, belief = zip(*records)
    width = max(map(len, count))

    def padded(arrays, fill=0.):
        out_NC = np.full((len(arrays), width), fill)
        for n, x_C in enumerate(arrays):
            out_NC[n, :len(x_C)] = x_C
        return out_NC

    return dict(row=np.array(rows), u=np.array(u), similarity=padded(similarity), likelihood=padded(likelihood),
                log_count=np.log(padded(count, 1.)), named=padded([np.ones(len(c)) for c in count]) > 0,
                grade=padded(grade), belief=np.array(belief),
                target=np.array([width if k == len(c) else k for k, c in zip(target, count)]))


def coefficient_names(features):
    return [name for f in features for name in (f, f'{f} x position')] + [
        'log count', 'log count x position', 'unseen', 'unseen x position']


def design(table, features):
    """X_NKQ in the order of coefficient_names(features), and the slot mask."""
    u_N1 = table['u'][:, None]
    named_NCQ = np.stack([x_NC for f in (*features, 'log_count') for x_NC in (table[f], u_N1 * table[f])], -1)
    count, width, terms = named_NCQ.shape
    X_NKQ = np.zeros((count, width + 1, terms + 2))
    X_NKQ[:, :width, :terms] = named_NCQ
    X_NKQ[:, width, terms:] = np.c_[np.ones(count), table['u']]
    return X_NKQ, np.c_[table['named'], np.ones(count, bool)]


def log_forecast(X_NKQ, mask_NK, theta_Q):
    logits_NK = np.where(mask_NK, X_NKQ @ theta_Q, -np.inf)
    return logits_NK - logsumexp(logits_NK, axis=1, keepdims=True)


def fit(X_NKQ, mask_NK, target_N):
    """Coefficients that minimize the mean cross-entropy of the targets, and the optimizer's report."""
    rows_N = np.arange(len(target_N))
    chosen_Q = X_NKQ[rows_N, target_N].sum(0)

    def objective(theta_Q):
        logp_NK = log_forecast(X_NKQ, mask_NK, theta_Q)
        gradient_Q = np.einsum('nk,nkq->q', np.exp(logp_NK), X_NKQ) - chosen_Q
        return -logp_NK[rows_N, target_N].mean(), gradient_Q / len(rows_N)

    result = minimize(objective, np.zeros(X_NKQ.shape[-1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 10_000, 'ftol': 1e-13, 'gtol': 1e-9})
    return result.x, {'training points': len(rows_N), 'training loss': round(float(result.fun), 6),
                      'converged': bool(result.success), 'largest gradient': float(np.abs(result.jac).max())}


def group_folds(group_N, seed=0):
    """Fold of every point: its near-duplicate group's place in a seeded random order, modulo FOLDS."""
    order = np.random.default_rng(seed).permutation(np.unique(group_N))
    fold_of = dict(zip(order, np.arange(len(order)) % FOLDS))
    return np.array([fold_of[g] for g in group_N])


def cross_fit(X_NKQ, mask_NK, target_N, fit_N, fold_N):
    """Held-out log forecast of every point and, per fold, the coefficients fitted on the other folds' fit points."""
    logp_NK, folds = np.zeros(mask_NK.shape), []
    for k in range(FOLDS):
        train_N, held_N = fit_N & (fold_N != k), fold_N == k
        theta_Q, report = fit(X_NKQ[train_N], mask_NK[train_N], target_N[train_N])
        logp_NK[held_N] = log_forecast(X_NKQ[held_N], mask_NK[held_N], theta_Q)
        folds.append((theta_Q, report))
    return logp_NK, folds


def value(logp_NK, grade_NC, unseen_grade):
    p_NK = np.exp(logp_NK)
    return (p_NK[:, :-1] * grade_NC).sum(1) + p_NK[:, -1] * unseen_grade


def loss_report(losses, prob_N):
    """Mean loss per read (points weighted equally) and every read minus each baseline, with 95% intervals over
    problem resamples (credit.evaluate._bootstrap); losses: read name -> loss per point."""
    probs_P, problem_N = np.unique(prob_N, return_inverse=True)
    draws_RP, count_P = evaluate._bootstrap(probs_P), np.bincount(problem_N)
    means = {}
    for name, loss_N in losses.items():
        total_P = np.bincount(problem_N, loss_N)
        means[name] = (total_P.sum() / count_P.sum(), total_P[draws_RP].sum(1) / count_P[draws_RP].sum(1))
    out = {'points': len(prob_N), 'problems': len(probs_P)}
    out.update({name: {'loss': round(m, 4), 'ci95': evaluate._q95(boot_R)} for name, (m, boot_R) in means.items()})
    for base in BASELINES:
        for name in [name for name in losses if name != base]:
            out[f'{name} minus {base}'] = {'mean': round(means[name][0] - means[base][0], 4),
                                           'ci95': evaluate._q95(means[name][1] - means[base][1])}
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    points, meta = score_points('old')
    answers = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet')
    answer_of = {(p, int(g)): a for p, g, a in zip(answers.prompt_id, answers.g, answers.ans)}
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    states, _, q_Q, _ = open_read(f'{STATES},off', readout0)
    belief = pd.read_parquet(A_ROOT / 'bench/belief.parquet').set_index(['trace_id', 't'])
    belief = belief.loc[list(zip(points.trace_id, points.t))]
    scores_N = [ast.literal_eval(s) for s in belief.scores]
    table = pad(list(point_records(points, meta, states, readout0, answer_of, scores_N)))

    row_N, unm, target_N = table['row'], float(readout0['unm_grade']), table['target']
    t_N, first_N, prob_N = points.t.values[row_N], points['first'].values[row_N], points.prompt_id.values[row_N]
    fit_N, write_N = (target_N >= 0) & (t_N < first_N), t_N <= first_N
    fit_rows = np.flatnonzero(fit_N)
    groups = pd.read_parquet(A_ROOT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    fold_N = group_folds(groups.group.loc[prob_N].values)

    with np.load(STATES / 'score_old.values.npz', allow_pickle=True) as z:
        saved_N = z['off'].astype(float)
    X_NKQ, mask_NK = design(table, ('similarity',))
    reader_NK = log_forecast(X_NKQ, mask_NK, np.r_[q_Q, 0.])
    values = {'reader_original': value(reader_NK, table['grade'], unm),
              'belief_unfitted': belief.V_belief.values[row_N]}
    same = set(row_N) == set(np.flatnonzero(np.isfinite(saved_N)))
    reader_gap = float(np.abs(values['reader_original'] - saved_N[row_N]).max())
    belief_gap = float(np.abs(table['belief'] - values['belief_unfitted']).max())
    checks = {'same points as the saved ordinary reader': same, 'largest difference from the saved ordinary reader':
              reader_gap, 'largest difference of recomputed V_belief from the saved column': belief_gap}
    print(checks, flush=True)
    assert same and reader_gap < 1e-6 and belief_gap < 1e-9

    losses = {'reader_original': -reader_NK[fit_rows, target_N[fit_rows]]}
    coefficients = {'reader_original': dict(zip(coefficient_names(('similarity',)), np.r_[q_Q, 0.].tolist()))}
    for name, features in VARIANTS.items():
        X_NKQ, mask_NK = design(table, features)
        logp_NK, folds = cross_fit(X_NKQ, mask_NK, target_N, fit_N, fold_N)
        values[name] = value(logp_NK, table['grade'], unm)
        losses[name] = -logp_NK[fit_rows, target_N[fit_rows]]
        named = [dict(zip(coefficient_names(features), theta_Q.round(6).tolist())) for theta_Q, _ in folds]
        coefficients[name] = [{'held-out fold': k, **named[k], **report} for k, (_, report) in enumerate(folds)]

    npz = out / 'likelihood_readout.values.npz'
    arrays = {name: np.full(len(points), np.nan) for name in values}
    for name, v_N in values.items():
        arrays[name][row_N[write_N]] = v_N[write_N]
    np.savez(npz, keys=points.trace_id.to_numpy(str), t=points.t.values, **arrays)

    unseen_F = target_N[fit_rows] == table['named'].shape[1]
    kinds = {'all fit points': np.ones(len(fit_rows), bool), 'own answer given by another try': ~unseen_F,
             'own answer unseen': unseen_F}
    held = {kind: loss_report({name: loss_N[mask_F] for name, loss_N in losses.items()}, prob_N[fit_rows][mask_F])
            for kind, mask_F in kinds.items()}
    renderings = answers[answers.cat >= 0].groupby(['prompt_id', 'cat']).ans.nunique()
    population = {'points': len(points), 'valued by the ordinary reader': len(row_N),
                  'written (t <= first)': int(write_N.sum()), 'fit points (answered try, t < first)': len(fit_rows),
                  'problems': len(np.unique(prob_N)),
                  'fit points per held-out fold': np.bincount(fold_N[fit_rows], minlength=FOLDS).tolist(),
                  'share of fit points whose answer is unseen': round(float(unseen_F.mean()), 4),
                  'categories with several renderings': f'{int((renderings > 1).sum())} of {len(renderings)}'}
    (out / 'likelihood_readout.json').write_text(json.dumps({
        'population': population, 'checks': checks,
        'coefficients (reader_original: readout0, not refitted)': coefficients,
        'held-out forecast loss, nats per point (reader_original: readout0, fitted on its own training set)': held,
    }, indent=1))

    for name, row in held['all fit points'].items():
        if name in losses:
            print(f"{name}: held-out loss {row['loss']:.4f} {row['ci95']}", flush=True)
    entries = ' '.join(f'{name}={npz}:{name}' for name in values)
    src, yardstick = Path(evaluate.__file__).parents[1], Path(__file__).with_name('yardstick.py')
    print(f'\nyardstick: PYTHONPATH={src} python {yardstick} {out / "likelihood_readout.yardstick.json"} old '
          f'{",".join(BASELINES)} {entries}')


if __name__ == '__main__':
    main()
