"""Apply saved feature readers (mcq_ssl.py) to the prefixes of a new cohort, and merge the cohort with the fitting side of the
first one so that the scorers fit their maps on the fitting side and score the new cohort.

  merge  ROOT/questions.jsonl, paths.jsonl, graded.jsonl = the fitting side of --first plus everything of --cohort; ROOT/reads =
         links to the extraction parts of both
  apply  for every saved reader in --readers: ROOT/readers/<arm>.pt with the saved cross-fitted reads of the fitting side and the
         mean of the saved models on the cohort's prefixes
  mcq_apply.py --first DIR --cohort DIR --readers DIR --root DIR
"""
import argparse
import json
from pathlib import Path

import torch

from mcq_ssl import Reader, inputs, read


def main(args):
    rows = lambda root, name: [json.loads(l) for l in (root/name).open()]
    first, cohort = rows(args.first, 'questions.jsonl'), rows(args.cohort, 'questions.jsonl')
    fit = {q['qid'] for q in first if q['side'] == 'fit'}
    assert not {q['qid'] for q in first} & {q['qid'] for q in cohort}
    (args.root/'reads').mkdir(parents=True, exist_ok=True)
    (args.root/'readers').mkdir(exist_ok=True)
    (args.root/'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in first + cohort))
    for name, key in (('paths.jsonl', 'qid'), ('graded.jsonl', 'pid')):   # measured credit: the fitting side of the first cohort and the new cohort
        keep = [r for r in rows(args.first, name) if r[key].split(':')[0] in fit] + rows(args.cohort, name)
        (args.root/name).write_text(''.join(json.dumps(r) + '\n' for r in keep))
    for k, f in enumerate(sorted((args.first/'extract').glob('part-*.pt')) + sorted((args.cohort/'extract').glob('part-*.pt'))):
        link = args.root/'reads'/f'part-{k:02d}.pt'
        if not link.exists():
            link.symlink_to(f)
    questions = {q['qid']: q for q in rows(args.root, 'questions.jsonl')}
    parts = [torch.load(f) for f in sorted((args.cohort/'extract').glob('part-*.pt'))]
    pid, qid = [p for r in parts for p in r['pid']], [q for r in parts for q in r['qid']]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    nopt = torch.tensor([questions[q]['options'] for q in qid], device=dev)
    for f in sorted(args.readers.glob('*.pt')):
        saved = torch.load(f, weights_only=False)
        X = torch.cat([r['cue_state_ZLD' if saved['cue'] else 'state_ZLD'] for r in parts]).flatten(1).to(dev)
        lp = torch.cat([r['letter_logp_ZCO'][:, 0] for r in parts]).to(dev) if saved['cue'] else None
        x, lp = inputs(X, saved['mean'].to(dev), saved['sd'].to(dev), lp, torch.arange(len(X), device=dev))
        probs, value = torch.zeros(len(pid), 11, device=dev), torch.zeros(len(pid), device=dev)
        for state in saved['models']:
            net = Reader(x.shape[1]).to(dev).eval()
            net.load_state_dict(state)
            with torch.inference_mode():
                p, v = read(net, x, lp, nopt)
            probs += p / len(saved['models'])
            value += v / len(saved['models'])
        torch.save(dict(arm=saved['arm'], head=saved['head'], pid=saved['pid'] + pid, probs=torch.cat([saved['probs'], probs.cpu()]),
                        value=torch.cat([saved['value'], value.cpu()])), args.root/'readers'/f.name)
        print(json.dumps(dict(reader=f.stem, first_prefixes=len(saved['pid']), cohort_prefixes=len(pid))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('first', 'cohort', 'readers', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
