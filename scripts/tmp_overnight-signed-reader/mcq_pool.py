"""Screening pool for the multiple-choice domain: SuperGPQA questions without calculation, a fixed number per field in hash
order. Whole fields go to fitting or to evaluation by hash (one field in three is held out).
  mcq_pool.py --source JSONL --output JSONL [--per-field 21] [--skip N --side held-out --requests JSONL]   (a later cohort)
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

LETTERS = 'ABCDEFGHIJ'
CHAT = '<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'   # the policy's chat format, thinking off
ASK = '\n\nPlease reason step by step, and put the letter of your final answer within \\boxed{}.'


def h(*parts):
    return int(hashlib.sha256('/'.join(parts).encode()).hexdigest()[:12], 16)


def main(args):
    by_field = defaultdict(list)
    for line in args.source.open():
        r = json.loads(line)
        n = len(r['options'])
        if r['is_calculation'] or not 4 <= n <= len(LETTERS) or r['answer_letter'] not in LETTERS[:n] or len(r['question']) > 2000:
            continue
        options = '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(r['options']))
        by_field[r['field']].append(dict(
            qid=r['uuid'], field=r['field'], discipline=r['discipline'], difficulty=r['difficulty'], options=n, gold=r['answer_letter'],
            side='held-out' if h('mcq-side', r['field']) % 3 == 0 else 'fit',
            prompt=CHAT.format(content=r['question'] + '\n\n' + options + ASK)))
    rows = [r for rs in by_field.values() for r in sorted(rs, key=lambda r: h('mcq-pool', r['qid']))[args.skip:args.skip + args.per_field]
            if args.side in (None, r['side'])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    if args.requests:
        args.requests.write_text(''.join(json.dumps(dict(rid=r['qid'], prompt=r['prompt'], n=8, seed=args.seed + i * 1000)) + '\n' for i, r in enumerate(rows)))
    count = lambda key: {k: sum(r[key] == k for r in rows) for k in sorted({r[key] for r in rows})}
    print(json.dumps(dict(questions=len(rows), fields=len(by_field), side=count('side'), discipline=count('discipline'),
                          held_out_fields=sorted({r['field'] for r in rows if r['side'] == 'held-out'})), indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-field', type=int, default=21)
    parser.add_argument('--skip', type=int, default=0, help='questions per field, in hash order, that an earlier pool took')
    parser.add_argument('--side', choices=('fit', 'held-out'), help='keep the fields of one side only')
    parser.add_argument('--requests', type=Path, help='also write the screening requests (8 rollouts per question)')
    parser.add_argument('--seed', type=int, default=2026150000000)
    main(parser.parse_args())
