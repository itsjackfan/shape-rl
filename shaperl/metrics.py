"""Measured values and credit, and the share of the true credit an estimate recovers.

The first half of the continuations at each chunk end is what an estimator may use; the second half only measures the
true credit.
"""
import numpy as np


def values(record, start, stop, letter=None):
    """Share of the outcomes start:stop at every chunk end that give the letter (by default the correct answer), and
    the rollout's own answer at the end."""
    letter = letter or record['answer']
    share = lambda letters: np.mean([c == letter for c in letters[start:stop]])
    final = float(record['letter'] == letter)
    return np.array([share(record['question_rollouts'])] + [share(c) for c in record['continuations']] + [final])


def credits(records, start, stop):
    return np.concatenate([np.diff(values(r, start, stop)) for r in records])


def half(records):
    return len(records[0]['continuations'][0]) // 2


def chunk_questions(records):
    return np.concatenate([[r['question']] * (len(r['ends']) + 1) for r in records])


def question_mean(x, questions):
    _, index = np.unique(questions, return_inverse=True)
    return float(np.mean(np.bincount(index, x) / np.bincount(index)))


def true_credit(records, index=None):
    """Measured credit and question of the chosen chunks, and E[c^2] estimated without bias from the two halves."""
    target, first, q = credits(records, half(records), None), credits(records, 0, half(records)), chunk_questions(records)
    i = np.arange(len(q)) if index is None else index
    return target[i], q[i], question_mean(first[i] * target[i], q[i])


def scale(pred, records):
    """Least-squares shrinkage of a prediction toward the measured credit."""
    target, q, _ = true_credit(records)
    return question_mean(pred * target, q) / question_mean(pred**2, q)


def share(pred, records, index=None):
    """Share of the true credit recovered, 1 - E[(pred - c)^2] / E[c^2]."""
    target, q, power = true_credit(records, index)
    p = pred if index is None else pred[index]
    return (2 * question_mean(p * target, q) - question_mean(p**2, q)) / power


def dense_share(records, index=None):
    """Share recovered by the values measured with all continuations: one minus their sampling noise."""
    def variance(letters, answer):
        v = np.mean([c == answer for c in letters])
        return v * (1 - v) / (len(letters) - 1)

    noise = []
    for r in records:
        var = [variance(r['question_rollouts'], r['answer'])] + [variance(c, r['answer']) for c in r['continuations']] + [0.]
        noise += [a + b for a, b in zip(var[:-1], var[1:])]
    _, q, power = true_credit(records, index)
    noise = np.array(noise) if index is None else np.array(noise)[index]
    return 1 - question_mean(noise, q) / power


def cost(records, counts):
    """Continuations per chunk end, counted in generated tokens."""
    used = sum(sum(sum(t[:n]) for t, n in zip(r['continuation_tokens'], c)) for r, c in zip(records, counts))
    total = sum(sum(map(sum, r['continuation_tokens'])) for r in records)
    return len(records[0]['continuation_tokens'][0]) * used / total
