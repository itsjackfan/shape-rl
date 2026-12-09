"""Re-weight saved sampled-8 rollouts under each GRPO weighting scheme without retraining.

Reads <run>/samples/step_*.jsonl (reward per response, group order) and <run>/credits/step_*_rank_*.jsonl
(success rate at each paragraph boundary). Recomputes the group-relative advantage, applies every scheme to each
paragraph, and reports token-weighted statistics of the resulting advantage relative to plain GRPO.

Usage: python scripts/tmp_weight/offline_weights.py RUN_DIR [--cap 16384]
"""
import argparse
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

G, EARLY, ANSWER = 8, 0.6, 1.2
SCHEMES = {
    'grpo': lambda a, s, c: a,
    'binary-exp-early': lambda a, s, c: a * math.exp(c),
    'binary-exp-both': lambda a, s, c: a * math.exp(c),
    'signed-direct-early': lambda a, s, c: a * s * c,
    'signed-direct-both': lambda a, s, c: a * s * c,
    'additive-binary-early': lambda a, s, c: a + c,
    'additive-signed-early': lambda a, s, c: a + s * c,
}


def group_relative(rewards):
    mean = sum(rewards) / G
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (G - 1))
    return [(r - mean) / (std + 1e-4) for r in rewards]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--cap', type=int, default=16384)
    args = parser.parse_args()
    chunks = []  # (scheme-independent) one record per paragraph with credit, advantage, stop factor
    responses = 0
    for sample_file in sorted((args.run / 'samples').glob('step_*.jsonl')):
        step = sample_file.stem.split('_')[1]
        rows = [json.loads(line) for line in sample_file.open()]
        credits = {}
        for credit_file in (args.run / 'credits').glob(f'step_{step}_rank_*.jsonl'):
            for line in credit_file.open():
                record = json.loads(line)
                credits[record['global_row']] = record
        rewards = [float(row['correctness']) for row in rows]
        advantages = [a for g in range(0, len(rows), G) for a in group_relative(rewards[g:g + G])]
        for index, row in enumerate(rows):
            record = credits.get(index)
            if record is None or abs(advantages[index]) < 1e-6:
                continue
            assert record['reward'] == rewards[index]
            responses += 1
            length = row['stretch_bounds'][-1][1]
            stopped_early = not record['boxed'] and length < args.cap
            factors = dict(early=EARLY if stopped_early else 1., answer=ANSWER if record['boxed'] else 1.)
            values = {int(k): v for k, v in record['values'].items()}
            for begin, end in pairwise(record['ends']):
                chunks.append(dict(advantage=advantages[index], sign=2 * rewards[index] - 1, tokens=end - begin,
                                   credit=values[end] - values[begin], factors=factors, reward=rewards[index]))

    tokens = sum(c['tokens'] for c in chunks)
    absolute = [abs(c['credit']) for c in chunks]
    print(f"responses with credit: {responses}   paragraphs: {len(chunks)}   tokens: {tokens}")
    print(f"chunk |credit|: mean {sum(absolute) / len(absolute):.3f}   >=0.25: {sum(a >= .25 for a in absolute) / len(absolute):.2f}"
          f"   >=0.5: {sum(a >= .5 for a in absolute) / len(absolute):.2f}   zero: {sum(a == 0 for a in absolute) / len(absolute):.2f}")
    aligned = [c for c in chunks if c['credit'] != 0]
    agree = sum(c['tokens'] for c in aligned if (c['advantage'] > 0) == (c['credit'] > 0)) / sum(c['tokens'] for c in aligned)
    print(f"GRPO sign agrees with chunk credit on {100 * agree:.1f}% of credited tokens "
          f"(correct responses: {100 * sum(c['tokens'] for c in aligned if c['reward'] == 1 and c['credit'] > 0) / sum(c['tokens'] for c in aligned if c['reward'] == 1):.1f}%,"
          f" failed: {100 * sum(c['tokens'] for c in aligned if c['reward'] == 0 and c['credit'] < 0) / sum(c['tokens'] for c in aligned if c['reward'] == 0):.1f}%)\n")

    base = {}
    header = f"{'scheme':24s} {'|adv| vs GRPO':>13s} {'sign flips':>10s} {'near-zero':>9s} {'mass on |credit|>=.25':>21s} {'credit-aligned mass':>19s}"
    print(header)
    for name, rule in SCHEMES.items():
        stop = 'both' if name.endswith('both') else 'early' if name.endswith('early') else None
        weighted = []
        for c in chunks:
            factor = 1. if stop is None else (c['factors']['early'] * (c['factors']['answer'] if stop == 'both' else 1.))
            weighted.append(rule(c['advantage'], c['sign'], c['credit']) * factor)
        mass = sum(abs(w) * c['tokens'] for w, c in zip(weighted, chunks))
        base.setdefault('mass', mass)
        flips = sum(c['tokens'] for w, c in zip(weighted, chunks) if w * c['advantage'] < 0) / tokens
        zero = sum(c['tokens'] for w, c in zip(weighted, chunks) if abs(w) < 0.05) / tokens
        strong = sum(abs(w) * c['tokens'] for w, c in zip(weighted, chunks) if abs(c['credit']) >= .25) / mass
        align = sum(abs(w) * c['tokens'] for w, c in zip(weighted, chunks)
                    if c['credit'] != 0 and (w > 0) == (c['credit'] > 0)) / \
            sum(abs(w) * c['tokens'] for w, c in zip(weighted, chunks) if c['credit'] != 0)
        print(f"{name:24s} {mass / base['mass']:13.2f} {100 * flips:9.1f}% {100 * zero:8.1f}% {100 * strong:20.1f}% {100 * align:18.1f}%")


if __name__ == '__main__':
    main()
