"""Score one-pass reads of the multiple-choice domain against measured chunk credit. E=chunks, Z=prefixes, C=cues, O=options.

  forecast   do the option-letter probabilities after an answer cue match the distribution of the 64 sampled final answers?
  told       value reads from the forecast probability of the reference letter (outside the handoff's reader rule), and from the
             Yes-against-No answer of the judge question that names it: the direct credit read (change of the fitted value), and
             every outcome plan of answer_smooth.py with and without the reads, beside GRPO's own per-token credit
  consensus  the same forecast read at the most common letter of the policy's eight ungraded rollouts from the question alone
             (no reference and no grade anywhere)
  sampler    k graded endings per endpoint, the difference of their means shrunk by a factor fitted on the fitting side
  states     ridge reads of the plain states without any answer: change of state -> credit, and state -> value -> change
All shares are of the true credit signal (smoother.py), on the two held-out panels of whole fields together.
  mcq_eval.py --root DIR --reads DIR --output JSON
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from answer_eval import card, held_out_share, skill, within
from answer_smooth import evaluate, logistic, sigmoid
from layer_map import FOLDS, fold_of, ridge_path
from mcq_data import load
from scorecard import question_mean
from size_study2 import ridge_read

HELD, KS = ('development', 'test'), (1, 2, 4, 8, 32)


def forecast_table(D, R, place):
    """Per cue and place on the path: agreement of the letter forecast with the sampled final answers."""
    out = {}
    for c, cue in enumerate(R.cues + ['no cue']):
        for where in ('question alone', 'interior', 'whole rollout'):
            rows = []
            for pid, w in place.items():
                letters, grades = D.d[pid]
                n = D.questions[pid.split(':')[0]]['options']
                share = np.array([(letters == l).mean() for l in 'ABCDEFGHIJ'[:n]])
                if w != where or share.sum() == 0:
                    continue
                logp = (R.bare if cue == 'no cue' else R.logp[:, c])[R.at[pid], :n]
                p, top = np.exp(logp) / np.exp(logp).sum(), int(share.argmax())
                rows.append((p.argmax() == top, p[top], share[top] / share.sum(), .5 * abs(p - share / share.sum()).sum(), np.exp(logp).sum(),
                             p['ABCDEFGHIJ'.index(D.questions[pid.split(':')[0]]['gold'])], grades.mean()))
            a = np.array(rows, float)
            out[f'{cue} / {where}'] = dict(prefixes=len(a), top_letter_agrees=a[:, 0].mean(), forecast_of_leading_letter=a[:, 1].mean(),
                                          sampled_share_of_leading_letter=a[:, 2].mean(), total_variation=a[:, 3].mean(), mass_on_letters=a[:, 4].mean(),
                                          corr_reference_letter_with_value=float(np.corrcoef(a[:, 5], a[:, 6])[0, 1]),
                                          r2_reference_letter_as_value=float(1 - np.mean((a[:, 5] - a[:, 6])**2) / a[:, 6].var()))
    return out


def letter_features(D, R, letter_of):
    """z[prefix] = the forecast log-odds of one letter per cue (clipped), and the prefix length."""
    z = {}
    for pid, i in R.at.items():
        q = D.questions[pid.split(':')[0]]
        n, k = q['options'], 'ABCDEFGHIJ'.index(letter_of(q))
        p = np.exp(R.logp[i, :, :n])
        p = np.clip(p[:, k] / p.sum(1), 1e-4, 1 - 1e-4)
        z[pid] = list(np.log(p / (1 - p)) / 4) + [np.log1p(R.tokens[i]) / 10]
    return z


def direct_pred(D, z):
    """Credit per side as the change of a value fitted on the fitting side's endpoints, scaled on the fitting side; and the two maps."""
    fit_ids = sorted({pid for c in D.ids['fit'] for pid in c})
    w = logistic(np.array([z[i] for i in fit_ids]), np.array([D.d[i][1].mean() for i in fit_ids]))
    value = lambda ids: sigmoid(np.array([z[i] for i in ids]), w)
    p = {s: value([r['after_id'] for r in rs]) - value([r['before_id'] for r in rs]) for s, rs in D.side.items()}
    sc = question_mean(p['fit'] * D.y['fit'], D.q['fit']) / question_mean(p['fit']**2, D.q['fit'])
    return {s: sc * v for s, v in p.items()}, dict(value_map=[float(x) for x in w], scale=sc)


def direct(D, z):
    return card(D, direct_pred(D, z)[0])


def state_reads(D, S_ZLD, at, layers):
    out, fold = {}, torch.tensor([fold_of(x) for x in D.q['fit']])
    ids = sorted({pid for c in D.ids['fit'] for pid in c})
    v, vf = torch.tensor([D.d[i][1].mean() for i in ids]), torch.tensor([fold_of(i.split(':')[0]) for i in ids])
    for l, layer in enumerate(layers):
        S = lambda pids: torch.stack([S_ZLD[at[i], l].float() for i in pids])
        x = {s: S([r['after_id'] for r in rs]) - S([r['before_id'] for r in rs]) for s, rs in D.side.items()}
        out[f'layer {layer}, change of state'] = card(D, ridge_read(x, D.y, fold, D.q['fit']))
        xv = S(ids)
        oof = torch.zeros(13, len(ids), dtype=torch.float64)
        for f in range(FOLDS):
            oof[:, vf == f] = ridge_path(xv[vf != f], v[vf != f], xv[vf == f])
        b = int(((oof - v)**2).mean(1).argmin())
        pos, o = {p: i for i, p in enumerate(ids)}, oof[b].numpy()
        p = dict(fit=np.array([o[pos[r['after_id']]] - o[pos[r['before_id']]] for r in D.side['fit']]))
        for s in HELD:
            full = ridge_path(xv, v, torch.cat([S([r['after_id'] for r in D.side[s]]), S([r['before_id'] for r in D.side[s]])]))[b].numpy()
            p[s] = full[:len(full) // 2] - full[len(full) // 2:]
        sc = question_mean(p['fit'] * D.y['fit'], D.q['fit']) / question_mean(p['fit']**2, D.q['fit'])
        out[f'layer {layer}, value read'] = dict(card(D, {s: sc * x_ for s, x_ in p.items()}), value_r2_out_of_fold=float(1 - ((oof[b] - v)**2).mean() / v.var()))
    return out


def main(args):
    D = load(args.root)
    parts = [torch.load(f) for f in sorted(args.reads.glob('part-*.pt'))]
    pid = [p for part in parts for p in part['pid']]
    R = SimpleNamespace(at={p: i for i, p in enumerate(pid)}, cues=parts[0]['cues'], layers=parts[0]['layers'],
                        logp=torch.cat([p['letter_logp_ZCO'] for p in parts]).numpy(), bare=torch.cat([p['bare_logp_ZO'] for p in parts]).numpy(),
                        told=torch.cat([p['told_Z'] for p in parts]).numpy(), tokens=[t for p in parts for t in p['tokens']],
                        state=torch.cat([p['state_ZLD'] for p in parts]), cue_state=torch.cat([p['cue_state_ZLD'] for p in parts]))
    place = {}
    for s in D.side:
        for c in D.ids[s]:
            place.update({p: 'interior' for p in c[1:-1]})
            place[c[-1]] = 'whole rollout'
    for s in D.side:
        for c in D.ids[s]:
            place[c[0]] = 'question alone'
    out = dict(data={s: dict(chunks=len(rs), questions=len(set(D.q[s])), fields=len(set(D.group[s])), rollouts=len(D.ch[s]), signal=D.signal[s],
                             mean_abs_credit=float(abs(D.y[s]).mean())) for s, rs in D.side.items()})
    print(json.dumps(out), flush=True)
    out['forecast'] = forecast_table(D, R, place)
    print(json.dumps(dict(forecast=out['forecast']), default=float), flush=True)

    out['sampler'] = {}
    for k in KS:
        p = {s: np.array([D.d[r['after_id']][1][:k].mean() - D.d[r['before_id']][1][:k].mean() for r in rs]) for s, rs in D.side.items()}
        sc = question_mean(p['fit'] * D.T['fit'], D.q['fit']) / question_mean(p['fit']**2, D.q['fit'])
        out['sampler'][f'{k} graded endings per endpoint'] = dict(card(D, {s: sc * v for s, v in p.items()}), shrink=sc)
    print(json.dumps(dict(sampler={k: v['held_out_share'] for k, v in out['sampler'].items()}), default=float), flush=True)

    gold = letter_features(D, R, lambda q: q['gold'])
    judge = {p: [R.told[i] / 5, np.log1p(R.tokens[i]) / 10] for p, i in R.at.items()}
    both = {p: gold[p][:-1] + judge[p] for p in gold}
    out['direct'] = {'forecast of the reference letter': direct(D, gold), 'judge told the reference letter': direct(D, judge), 'both': direct(D, both)}
    consensus = {}
    for q in D.questions:
        seen = Counter(l for l in D.d[q][0][:8] if l != '-') if q in D.d else Counter()
        consensus[q] = seen.most_common(1)[0] if seen else ('A', 0)
    out['consensus_right'] = {s: float(np.mean([consensus[q][0] == D.questions[q]['gold'] for q in set(D.q[s])])) for s in D.side}
    cons = letter_features(D, R, lambda q: consensus[q['qid']][0])
    cons = {p: z + [consensus[p.split(':')[0]][1] / 8] for p, z in cons.items()}
    out['direct']['forecast of the consensus letter'] = direct(D, cons)
    print(json.dumps(dict(consensus_right=out['consensus_right'], direct={k: dict(held_out_share=v['held_out_share'], **{s: v[s]['balanced'] for s in HELD})
                                                                             for k, v in out['direct'].items()}), default=float), flush=True)
    out['states'] = dict(plain=state_reads(D, R.state, R.at, R.layers), at_cue=state_reads(D, R.cue_state, R.at, R.layers))
    print(json.dumps(dict(states={a: {k: v['held_out_share'] for k, v in b.items()} for a, b in out['states'].items()}), default=float), flush=True)
    out['told the reference letter'] = evaluate(D, gold)
    out['told the reference letter, forecast and judge'] = evaluate(D, both)
    told = dict(answers={q: c[0] for q, c in consensus.items()}, share={q: c[1] / 8 for q, c in consensus.items()})
    out['consensus letter, no grade'] = evaluate(SimpleNamespace(**vars(D)), cons, told)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
