"""Can the cue state move the forecast's 'answer no other try reached' slot? A check on frozen cue states.

Usage: PYTHONPATH=<repo>/src python unseen_slot_check.py OUT_JSON

Uses the training geometry (credit.estimator.group_terms) and readout0. For every loss point it compares the unseen
slot's probability under the full forecast with the forecast from counts and position alone (all cosines 0), and
reports the count-weighted mean cosine (centred references sum to zero, so this sits near 0). Also counts how often
the target is the unseen slot, by distance to the first answer, on training and checking problems.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, pool
from credit.estimator import Readout, group_terms, std_refs
from credit.train import _Order

BINS = ['<=256', '257-1024', '>1024']


def main():
    out_json = Path(sys.argv[1])
    data = pool(A_ROOT / 'cache_cue')
    r0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    stats = [torch.tensor(np.asarray(r0[k], np.float32)) for k in ('xmu', 'xsd', 'amu', 'asd')]
    readout = Readout(r0['params'])
    held = sorted(p for p, v in data.problems.items() if v.split != 'train')
    sets = {'checking': _Order._sample(held, 200, 1234),
            'training': sorted(p for p, v in data.problems.items() if v.split == 'train')}
    out = {}
    for name, problems in sets.items():
        rows = []
        for p in problems:
            problem = data.problems[p]
            cats = torch.tensor(pd.factorize(data.meta.cat.values[problem.try_rows_J])[0])
            refs = std_refs(torch.tensor(data.states_ND[problem.reference_rows_J].astype(np.float32)), *stats[2:])
            pos = {int(r): i for i, r in enumerate(problem.try_rows_J)}
            for t, group in problem.groups.items():
                own = torch.tensor([pos[int(data.tri_N[r])] for r in group.rows_N])
                mask = torch.tensor(group.loss_N)
                states = torch.tensor(data.states_ND[group.rows_N].astype(np.float32))
                score, count, target, u, _ = group_terms(states, own, mask, t, refs, cats, *stats[:2])
                with torch.no_grad():
                    p_full = torch.softmax(readout.logits(score, count, u, fixed=True), -1)[:, -1]
                    p_count = torch.softmax(readout.logits(torch.zeros_like(score), count, u, fixed=True), -1)[:, -1]
                weighted = (score * count).sum(1) / count.sum(1)
                unseen = target == score.shape[1]
                gaps = data.first_J[data.tri_N[group.rows_N[group.loss_N]]] - t
                for k in range(len(own[mask])):
                    rows.append((p, BINS[0] if gaps[k] <= 256 else BINS[1] if gaps[k] <= 1024 else BINS[2],
                                 bool(unseen[k]), float(p_full[k]), float(p_count[k]), float(weighted[k])))
        frame = pd.DataFrame(rows, columns=['problem', 'bin', 'unseen', 'p_full', 'p_count', 'weighted'])
        ratio = frame.p_full / frame.p_count
        block = {}
        for b in BINS:
            cell = frame[frame.bin == b]
            r = ratio[frame.bin == b]
            block[b] = {
                'loss points': int(len(cell)), 'problems': int(cell.problem.nunique()),
                'share with the unseen slot as target': round(float(cell.unseen.mean()), 4),
                'unseen probability, full / counts and position: median': round(float(r.median()), 4),
                '5th and 95th percentiles': [round(float(r.quantile(0.05)), 4), round(float(r.quantile(0.95)), 4)],
                'max': round(float(r.max()), 4),
                'median unseen probability (counts and position)': round(float(cell.p_count.median()), 4),
                'count-weighted mean cosine: median absolute': round(float(cell.weighted.abs().median()), 5),
            }
        out[name] = block
        print(name, json.dumps(block, indent=1), flush=True)
    out_json.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
