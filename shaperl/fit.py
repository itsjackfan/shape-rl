"""Fit the credit estimator on the training split.

    python -m shaperl.fit --data data --forecasts data/forecasts.pt --budget 7.7 --output estimator.json
"""
import argparse

import numpy as np
import torch

from shaperl.credit import Estimator, endpoints, key, reward, value_features, value_read
from shaperl.data import LETTERS, read_jsonl
from shaperl.hmm import LEVELS
from shaperl.metrics import cost, half, scale, share, values

JUMPS = (.03, .1, .2, .4, .8)


def correct_answer(record):
    return record['answer']


def own_answer(record):
    return record['letter']


def logistic(X, y, l2=1e-2):
    """Weights w of y = sigmoid(X w) under cross-entropy with soft targets."""
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (p - y) + l2 * w)
    return w


def calibrate(records, forecasts, answer_of):
    """Value map g: logistic regression of the measured value on the forecast of answer_of(record) and prefix length."""
    rows = [r for r in records if answer_of(r) in LETTERS[:r['options']]]
    features = lambda r: value_features(np.asarray(forecasts[key(r)])[:, LETTERS.index(answer_of(r))], len(r['prompt_ids']) + endpoints(r))
    X, y = np.concatenate([features(r) for r in rows]), np.concatenate([values(r, 0, None, answer_of(r)) for r in rows])
    return list(logistic(X, y))


def read_scale(records, forecasts, weights, answer_of):
    """Scale m of the credit read, by least squares against the measured credit."""
    rows = [r for r in records if answer_of(r) in LETTERS[:r['options']]]
    return scale(np.concatenate([np.diff(value_read(weights, r, forecasts[key(r)], answer_of(r))) for r in rows]), rows)


def value_prior(records):
    """Histogram of the measured values over the levels, with one pseudo-count per level."""
    measured = np.concatenate([values(r, 0, None) for r in records])
    counts = np.bincount(np.round(measured * (len(LEVELS) - 1)).astype(int), minlength=len(LEVELS)) + 1.
    return list(counts / counts.sum())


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


def threshold(estimator, records, forecasts, budget):
    """Smallest threshold at which adaptive sampling spends at most budget continuations per chunk end."""
    low, high = 1e-10, 1.
    for _ in range(40):
        estimator.threshold = np.sqrt(low * high)
        spent = cost(records, estimator(records, forecasts)[1])
        low, high = (estimator.threshold, high) if spent > budget else (low, estimator.threshold)
    return high


def fit(records, forecasts, continuations=0, budget=None, pilot=3, use_reader=True):
    """Estimator using the reader (or not) with a fixed number of continuations per chunk end, or with adaptive
    sampling under a budget."""
    reference_map, own_map = calibrate(records, forecasts, correct_answer), calibrate(records, forecasts, own_answer)
    right, wrong = ([r for r in records if reward(r) == g] for g in (1, 0))
    estimator = Estimator(
        reference_map=reference_map, reference_scale=read_scale(records, forecasts, reference_map, correct_answer),
        own_map=own_map, own_scales=[read_scale(rs, forecasts, own_map, own_answer) for rs in (right, wrong)],
        mean_tokens=float(np.mean(np.concatenate([np.diff(endpoints(r)) for r in records]))), mean_abs_read=1.,
        prior=value_prior(records), use_reader=use_reader, cap=half(records), pilot=pilot if budget else continuations)
    estimator.mean_abs_read = float(np.mean(np.abs(np.concatenate([estimator.credit_read(r, forecasts[key(r)]) for r in records]))))
    tune(estimator, records, forecasts, [[estimator.pilot] * len(r['ends']) for r in records])
    if budget is None:
        return estimator
    remaining = np.concatenate([len(r['tokens']) - np.array(r['ends']) for r in records])
    lengths = np.concatenate([np.mean(r['continuation_tokens'], 1) for r in records])
    slope, start = np.polyfit(remaining, lengths, 1)
    estimator.length_line = [float(start), float(slope), float(lengths.mean())]
    estimator.threshold = threshold(estimator, records, forecasts, budget)
    return tune(estimator, records, forecasts, estimator(records, forecasts)[1])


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
