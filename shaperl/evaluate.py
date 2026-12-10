"""Share of the true chunk credit recovered on the test split by each estimate (Table 1).

    python -m shaperl.evaluate --data data --forecasts data/forecasts.pt
"""
import argparse

import numpy as np
import torch

from shaperl.credit import key, reward
from shaperl.data import read_jsonl
from shaperl.fit import chunk_questions, cost, dense_share, fit, scale, share


def grpo(records):
    """GRPO's advantage spread over the chunks of a rollout in proportion to their tokens."""
    out = []
    for r in records:
        size = np.diff([0] + r['ends'] + [len(r['tokens'])])
        out.append((reward(r) - np.mean([g == r['answer'] for g in r['group']])) * size / size.sum())
    return np.concatenate(out)


def interval(statistic, records, draws=1000, seed=0):
    """95% interval of a statistic of chunk indices under resampling of whole fields."""
    fields = np.concatenate([[r['field']] * (len(r['ends']) + 1) for r in records])
    members = [np.flatnonzero(fields == f) for f in np.unique(fields)]
    rng = np.random.default_rng(seed)
    resampled = (np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(draws))
    return np.percentile([statistic(index) for index in resampled], [2.5, 97.5])


def main(args):
    data = read_jsonl(f'{args.data}/measured.jsonl')
    forecasts = torch.load(args.forecasts, weights_only=False)
    train, test = ([r for r in data if r['split'] == s] for s in ('train', 'test'))
    k, rows = args.continuations, {}

    def add(name, statistic, spent=0.):
        rows[name] = (spent, statistic(None), *interval(statistic, test))

    def add_prediction(name, pred, spent=0.):
        add(name, lambda index: share(pred, test, index), spent)

    add_prediction('GRPO (uniform credit)', scale(grpo(train), train) * grpo(test))
    add_prediction('Filter, no reader', np.concatenate(fit(train, forecasts, use_reader=False)(test, forecasts)[0]))
    estimator = fit(train, forecasts)
    add_prediction('Reader, no filter', np.concatenate([estimator.credit_read(r, forecasts[key(r)]) for r in test]))
    add_prediction('Reader + filter', np.concatenate(estimator(test, forecasts)[0]))
    sampled = lambda rs: np.concatenate([np.diff(sampled_values(r, k)) for r in rs])
    add_prediction(f'Sampling alone ({k} per chunk end)', scale(sampled(train), train) * sampled(test),
                   cost(test, [[k] * len(r['ends']) for r in test]))
    for name, options in (('Filter, no reader, sampling', dict(continuations=k, use_reader=False)),
                          ('Reader + filter, sampling', dict(continuations=k)),
                          ('Reader + filter, adaptive', dict(budget=args.budget))):
        pred, counts = fit(train, forecasts, **options)(test, forecasts)
        add_prediction(name, np.concatenate(pred), cost(test, counts))
    dense = len(test[0]['continuations'][0])
    add(f'Dense credit ({dense} per chunk end)', lambda index: dense_share(test, index), dense)

    print(f'{len(test)} test rollouts of {len(set(chunk_questions(test)))} questions')
    print(f'{"estimate":40s} {"cost":>6s} {"share":>7s}   95% interval')
    for name, (spent, value, low, high) in rows.items():
        print(f'{name:40s} {spent:6.2f} {value:7.3f}   [{low:.3f}, {high:.3f}]')


def sampled_values(record, k):
    """Value at every chunk end from k continuations alone, the group at the question and the reward at the end."""
    letters = [record['group']] + [c[:k] for c in record['continuations']]
    return np.array([np.mean([c == record['answer'] for c in x]) if x else 0. for x in letters] + [reward(record)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--forecasts', required=True)
    parser.add_argument('--continuations', type=int, default=8)
    parser.add_argument('--budget', type=float, default=7.7)
    main(parser.parse_args())
