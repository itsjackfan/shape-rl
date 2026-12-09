"""Score the trained feature readers of mcq_ssl.py against measured chunk credit, beside the frozen cue read. E=chunks.

Per reader: the direct credit read (change of the value fitted on the fitting side) and, with --plans, every outcome plan of
answer_smooth.py with and without the reads. A forecast reader's value is its probability of the reference letter; a value
reader reads no reference.
  mcq_score.py --root DIR --reads DIR --readers DIR --output JSON [--plans NAME ...]
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from answer_smooth import evaluate
from mcq_data import load
from mcq_eval import HELD, direct, letter_features

LETTERS = 'ABCDEFGHIJ'


def features(D, reads, readers):
    """z[reader name][prefix] = the inputs of the reader's value map."""
    parts = [torch.load(f) for f in sorted(reads.glob('part-*.pt'))]
    pid = [p for part in parts for p in part['pid']]
    R = SimpleNamespace(at={p: i for i, p in enumerate(pid)}, logp=torch.cat([p['letter_logp_ZCO'] for p in parts]).numpy(),
                        tokens=[t for p in parts for t in p['tokens']])
    length = {p: np.log1p(R.tokens[i]) / 10 for p, i in R.at.items()}
    logit = lambda v: float(np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) / 4)
    feats = {'frozen cue read, told the reference': letter_features(D, R, lambda q: q['gold'])}
    for f in sorted(readers.glob('*.pt')):
        saved = torch.load(f, weights_only=False)
        gold = [LETTERS.index(D.questions[p.split(':')[0]]['gold']) for p in saved['pid']]
        v = saved['probs'][torch.arange(len(gold)), torch.tensor(gold)] if saved['head'] == 'forecast' else saved['value']
        name = f"{f.stem} ({'told the reference' if saved['head'] == 'forecast' else 'no reference'})"
        feats[name] = {p: [logit(x), length[p]] for p, x in zip(saved['pid'], v.tolist())}
        if saved['head'] == 'forecast':
            feats[name + ' + frozen cue read'] = {p: feats['frozen cue read, told the reference'][p][:-1] + z for p, z in feats[name].items()}
    told = [n for n in feats if n.endswith('(told the reference)')]
    if len(told) > 1:   # every forecast reader of the folder in one value map
        feats['all readers (told the reference)'] = {p: [feats[n][p][0] for n in told] + [length[p]] for p in feats[told[0]]}
        feats['all readers (told the reference) + frozen cue read'] = {p: feats['frozen cue read, told the reference'][p][:-1] + z for p, z in feats['all readers (told the reference)'].items()}
    return feats


def main(args):
    D = load(args.root)
    feats = features(D, args.reads, args.readers)
    out = dict(direct={})
    for name, z in feats.items():
        c = direct(D, z)
        out['direct'][name] = c
        print(json.dumps({name: dict(held_out_share=c['held_out_share'], balanced={s: c[s]['balanced'] for s in HELD},
                                     skill={s: c[s]['skill'] for s in HELD})}, default=float), flush=True)
    for name in args.plans or ():
        out[name] = evaluate(D, feats[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reads', type=Path, required=True)
    parser.add_argument('--readers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plans', nargs='*', help='reader names to run through the outcome plans')
    main(parser.parse_args())
