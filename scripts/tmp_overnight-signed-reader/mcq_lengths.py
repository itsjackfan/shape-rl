"""Lengths of the sampled endings, and what a shorter limit on an ending would cost and lose. Z=prefixes.

Writes ROOT/ending-lengths.jsonl (pid, lengths: new tokens of each of the 64 endings; for the question alone, of the 64 rollouts).
With --table, on the fitting side only (outcomes of no other side are read): per limit on new tokens, the tokens spent as a share
of the full endings, and the share of right endings and of all endings that the limit cuts off.
  mcq_lengths.py --root DIR [--table]
"""
import argparse
import json
from pathlib import Path

import numpy as np

CAPS = (256, 384, 512, 768, 1024, 1536, 2048, 4096)


def main(args):
    rows = {}
    for folder in ('root', 'endings'):
        for f in sorted((args.root/folder).glob('part-*.jsonl')):
            for r in map(json.loads, f.open()):
                rows[r['rid']] = [len(d) for d in r['draws']]
    (args.root/'ending-lengths.jsonl').write_text(''.join(json.dumps(dict(pid=p, lengths=l)) + '\n' for p, l in rows.items()))
    print(json.dumps(dict(prefixes=len(rows), mean_tokens=float(np.mean([np.mean(l) for l in rows.values()])))), flush=True)
    if not args.table:
        return
    questions = {q['qid']: q for q in map(json.loads, (args.root/'questions.jsonl').open())}
    n, right = [], []
    for r in map(json.loads, (args.root/'graded.jsonl').open()):
        q = questions[r['pid'].split(':')[0]]
        if q['side'] == 'fit' and r['pid'].count(':') == 2 and not r['pid'].endswith(':final'):
            n.append(rows[r['pid']])
            right.append([c == q['gold'] for c in r['letters']])
    n, right = np.array(n, float), np.array(right)
    print(json.dumps(dict(fitting_interior_prefixes=len(n), mean_tokens=float(n.mean()), right=float(right.mean()),
                          quantiles_of_right_endings={q: float(np.quantile(n[right], q)) for q in (.5, .9, .95, .99)},
                          quantiles_of_other_endings={q: float(np.quantile(n[~right], q)) for q in (.5, .9, .95, .99)})), flush=True)
    for cap in CAPS:
        print(json.dumps(dict(cap=cap, tokens_spent=float(np.minimum(n, cap).sum() / n.sum()), right_cut=float((n[right] > cap).mean()), all_cut=float((n > cap).mean()))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--table', action='store_true')
    main(parser.parse_args())
