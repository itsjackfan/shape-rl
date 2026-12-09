"""Scorecard for signed chunk credit. E=chunks, Q=questions, B=bootstrap draws.

Every statistic averages eligible chunks within a question, then weights eligible questions equally.
"""
import numpy as np


def question_mean(values_E, q_E, keep_E=None):
    """Mean over questions of the within-question mean of values on kept chunks."""
    keep = np.ones(len(values_E), bool) if keep_E is None else keep_E
    _, g = np.unique(q_E[keep], return_inverse=True)
    return float(np.mean(np.bincount(g, values_E[keep]) / np.bincount(g))) if keep.any() else float('nan')


def scores(pred_E, y_E, q_E):
    right = (pred_E * y_E > 0).astype(float)
    gain, loss = y_E > 0, y_E < 0
    out = dict(rmse=100 * np.sqrt(question_mean((pred_E - y_E)**2, q_E)), gain_recall=100 * question_mean(right, q_E, gain),
               loss_recall=100 * question_mean(right, q_E, loss), nonzero_accuracy=100 * question_mean(right, q_E, gain | loss),
               mean_abs_pred=100 * question_mean(abs(pred_E), q_E), mean_abs_label=100 * question_mean(abs(y_E), q_E),
               predicted_zero_on_nonzero=int(((pred_E == 0) & (gain | loss)).sum()), chunks=len(y_E), questions=len(set(q_E)))
    out['balanced_accuracy'] = (out['gain_recall'] + out['loss_recall']) / 2
    return out


def two_size(pred_E, ref_pred_E, ref_y_E, ref_q_E):
    """Same signs as pred, one fixed size per predicted sign. The sizes minimize the question-equal squared error of the reference
    (training-side, held-out) predictions: a chunk weighs one over the number of chunks of its question."""
    _, inverse, counts = np.unique(ref_q_E, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    size = lambda m: float((w[m] * ref_y_E[m]).sum() / w[m].sum()) if m.any() else 0.0
    up, down = size(ref_pred_E > 0), size(ref_pred_E < 0)
    return np.where(pred_E > 0, up, np.where(pred_E < 0, down, 0.0)), dict(gain_size=up, loss_size=down)


def bootstrap(stat, group_E, draws=2000, seed=0, question_E=None, full=False):
    """Percentile interval of stat(index array, question labels) under resampling of whole groups.
    Questions keep their identity inside a drawn group (question_E; default: a group is one question), and a group drawn twice
    counts as new questions. full=True also returns the draws."""
    rng = np.random.default_rng(seed)
    groups, g = np.unique(group_E, return_inverse=True)
    members = [np.flatnonzero(g == i) for i in range(len(groups))]
    qi = np.unique(group_E if question_E is None else question_E, return_inverse=True)[1]
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([members[i] for i in pick])
        occurrence = np.repeat(np.arange(len(pick)), [len(members[i]) for i in pick])
        values.append(stat(idx, occurrence * (qi.max() + 1) + qi[idx]))
    values = np.array(values, float)
    lo, hi = np.nanquantile(values, [.025, .975], axis=0)
    return (lo, hi, values) if full else (lo, hi)


def paired(pred_E, other_E, y_E, q_E, group_E, draws=2000):
    """Candidate minus comparator for RMSE and direction, with whole-group bootstrap intervals."""
    names = ['rmse', 'gain_recall', 'loss_recall', 'balanced_accuracy', 'nonzero_accuracy']

    def stat(idx, relabel):
        a, b = scores(pred_E[idx], y_E[idx], relabel), scores(other_E[idx], y_E[idx], relabel)
        return [a[n] - b[n] for n in names]

    point = stat(np.arange(len(y_E)), np.unique(q_E, return_inverse=True)[1])
    lo, hi = bootstrap(stat, group_E, draws, question_E=q_E)
    return {n: dict(difference=float(p), low=float(l), high=float(h)) for n, p, l, h in zip(names, point, lo, hi)}


def dense_fraction(pred_E, first_E, second_E, q_E, group_E, draws=2000):
    """(MSE_zero - MSE_reader) / (MSE_zero - MSE_first64), all scored against the second measurement."""
    def stat(idx, relabel):
        zero = question_mean(second_E[idx]**2, relabel)
        reader = question_mean((pred_E[idx] - second_E[idx])**2, relabel)
        first = question_mean((first_E[idx] - second_E[idx])**2, relabel)
        return [(zero - reader) / (zero - first) if zero > first else np.nan, zero, reader, first]

    point = stat(np.arange(len(q_E)), np.unique(q_E, return_inverse=True)[1])
    lo, hi, values = bootstrap(stat, group_E, draws, question_E=q_E, full=True)
    gain = values[:, 1] - values[:, 3]   # what the first 64 draws remove from the squared error of zero: the denominator
    return dict(fraction=float(point[0]), low=float(lo[0]), high=float(hi[0]), rmse_zero=100 * point[1]**.5,
                rmse_reader=100 * point[2]**.5, rmse_first64=100 * point[3]**.5, chunks=len(q_E), questions=len(set(q_E)),
                denominator=float(point[1] - point[3]), denominator_low=float(np.quantile(gain, .025)), denominator_high=float(np.quantile(gain, .975)),
                draws_without_a_positive_denominator=int((gain <= 0).sum()))


def calibration(pred_E, y_E, q_E, edges):
    """Mean predicted and mean measured credit inside score ranges whose edges were set on tuning questions."""
    which = np.digitize(pred_E, edges)
    return [dict(low=float(edges[i - 1]) if i else None, high=float(edges[i]) if i < len(edges) else None,
                 chunks=int((which == i).sum()), predicted=100 * question_mean(pred_E, q_E, which == i),
                 measured=100 * question_mean(y_E, q_E, which == i)) for i in range(len(edges) + 1)]
