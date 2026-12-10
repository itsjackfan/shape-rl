"""Fit the credit estimator on the training split.

    python -m shaperl.fit --data data --forecasts data/forecasts.pt --budget 7 --output estimator.json

The first half of the continuations at each chunk end is what an estimator may use; the second half only measures
the true credit.
"""
import argparse

import numpy as np
import torch

from shaperl.credit import Estimator, endpoints, key, reward, value_features, value_read
from shaperl.data import LETTERS, read_jsonl
from shaperl.hmm import LEVELS

JUMPS = (.03, .1, .2, .4, .8)


def values(record, start, stop, of=None):
    """Share of the outcomes start:stop at every chunk end that give the letter of (default: the correct answer),
    and the rollout's own answer at the end."""
    letter = of or record['answer']
    share = lambda letters: np.mean([c == letter for c in letters[start:stop]])
    final = float(record['letter'] == letter)
    return np.array([share(record['question_rollouts'])] + [share(c) for c in record['continuations']] + [final])


def credits(records, start, stop):
    return np.concatenate([np.diff(values(r, start, stop)) for r in records])


def half(records):
    return len(records[0]['continuations'][0]) // 2


def question_mean(x, questions):
    _, index = np.unique(questions, return_inverse=True)
    return float(np.mean(np.bincount(index, x) / np.bincount(index)))


def chunk_questions(records):
    return np.concatenate([[r['question']] * (len(r['ends']) + 1) for r in records])


def scale(pred, records):
    """Least-squares shrinkage of a prediction toward the measured credit."""
    target, q = credits(records, half(records), None), chunk_questions(records)
    return question_mean(pred * target, q) / question_mean(pred**2, q)


def logistic(X, y, l2=1e-2):
    """Weights w of y = sigmoid(X w) under cross-entropy with soft targets."""
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (p - y) + l2 * w)
    return w


def calibrate(records, forecasts, letter_of):
    """Value map g: logistic regression of the measured value on the forecast of letter_of(record) and prefix length."""
    rows = [r for r in records if letter_of(r) in LETTERS[:r['options']]]
    X = np.concatenate([value_features(np.asarray(forecasts[key(r)])[:, LETTERS.index(letter_of(r))], len(r['prompt_ids']) + endpoints(r))
                        for r in rows])
    return list(logistic(X, np.concatenate([values(r, 0, None, of=letter_of(r)) for r in rows])))


def read_scale(records, forecasts, weights, letter_of):
    """Scale m of the credit read, by least squares against the measured credit."""
    rows = [r for r in records if letter_of(r) in LETTERS[:r['options']]]
    return scale(np.concatenate([np.diff(value_read(weights, r, forecasts[key(r)], letter_of(r))) for r in rows]), rows)


def tune(estimator, records, forecasts, counts):
    """Weight of the broad component and the final shrinkage, chosen by the share of true credit on the training split."""
    best = None
    for jump in JUMPS:
        estimator.jump, estimator.shrink = jump, 1.
        pred = np.concatenate(estimator(records, forecasts, counts)[0])
        estimator.shrink = scale(pred, records)
        result = share(estimator.shrink * pred, records)
        if best is None or result > best[0]:
            best = (result, jump, estimator.shrink)
    _, estimator.jump, estimator.shrink = best
    return estimator


def true_credit(records, index=None):
    """Measured credit, question of each chunk, and E[c^2] estimated without bias from two independent halves of the
    continuations, over the chosen chunks."""
    target, first, q = credits(records, half(records), None), credits(records, 0, half(records)), chunk_questions(records)
    i = np.arange(len(q)) if index is None else index
    return target[i], q[i], question_mean(first[i] * target[i], q[i])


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


def fit(records, forecasts, continuations=0, budget=None, pilot=3, use_reader=True):
    answer, own = (lambda r: r['answer']), (lambda r: r['letter'])
    reference_map, own_map = calibrate(records, forecasts, answer), calibrate(records, forecasts, own)
    right, wrong = ([r for r in records if reward(r) == g] for g in (1, 0))
    measured = np.concatenate([values(r, 0, None) for r in records])
    histogram = np.bincount(np.round(measured * (len(LEVELS) - 1)).astype(int), minlength=len(LEVELS)) + 1.
    estimator = Estimator(
        reference_map=reference_map, reference_scale=read_scale(records, forecasts, reference_map, answer),
        own_map=own_map, own_scales=[read_scale(right, forecasts, own_map, own), read_scale(wrong, forecasts, own_map, own)],
        mean_tokens=float(np.mean(np.concatenate([np.diff(endpoints(r)) for r in records]))), mean_abs_read=1.,
        prior=list(histogram / histogram.sum()), use_reader=use_reader, cap=half(records), pilot=pilot if budget else continuations)
    estimator.mean_abs_read = float(np.mean(np.abs(np.concatenate([estimator.credit_read(r, forecasts[key(r)]) for r in records]))))
    tune(estimator, records, forecasts, [[estimator.pilot] * len(r['ends']) for r in records])
    if budget is None:
        return estimator
    remaining = np.concatenate([len(r['tokens']) - np.array(r['ends']) for r in records])
    lengths = np.concatenate([np.mean(r['continuation_tokens'], 1) for r in records])
    slope, start = np.polyfit(remaining, lengths, 1)
    estimator.length_line = [float(start), float(slope), float(lengths.mean())]
    low, high = 1e-10, 1.
    for _ in range(40):
        estimator.threshold = np.sqrt(low * high)
        spent = cost(records, estimator(records, forecasts)[1])
        low, high = (estimator.threshold, high) if spent > budget else (low, estimator.threshold)
    estimator.threshold = high
    return tune(estimator, records, forecasts, [list(c) for c in estimator(records, forecasts)[1]])


def main(args):
    records = [r for r in read_jsonl(f'{args.data}/measured.jsonl') if r['split'] == 'train']
    estimator = fit(records, torch.load(args.forecasts, weights_only=False), args.continuations, args.budget, args.pilot)
    estimator.save(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--forecasts', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--continuations', type=int, default=0, help='continuations at every chunk end, without a budget')
    parser.add_argument('--budget', type=float, help='mean continuations per chunk end for adaptive sampling')
    parser.add_argument('--pilot', type=int, default=3)
    main(parser.parse_args())
