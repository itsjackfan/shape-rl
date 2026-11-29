"""Frozen future-target checks. N: eligible rows, D: hidden width, K: peer tries."""
import argparse
import json
import math
from pathlib import Path

import torch

from credit.data import A_ROOT, pool
from credit.estimator import future_log_weights
from credit.train import _Order


@torch.no_grad()
def summarize(data, problems, stats):
    totals = dict(label_entropy=0., uniform_cross_entropy=0.,
                  answer_cross_entropy=0., ordinary_cross_entropy=0.)
    rows, problem_count = 0, 0
    xmu_D, xsd_D, amu_D, asd_D = stats
    for problem in problems:
        problem_rows = 0
        for group in data.problems[problem].groups.values():
            loss_rows_N = group.rows_N[group.loss_N]
            bank = data.future.bank(loss_rows_N)
            if bank is None:
                continue
            selected_N, labels = bank
            selected_rows_N = loss_rows_N[selected_N]
            labels_ND = torch.as_tensor(labels, dtype=torch.float32)
            cues_ND = torch.as_tensor(data.states_ND[selected_rows_N], dtype=torch.float32)
            reference_rows_N = data.t1_row_J[data.tri_N[selected_rows_N]]
            answers_ND = torch.as_tensor(data.states_ND[reference_rows_N], dtype=torch.float32)
            queries_ND = (cues_ND - xmu_D) / xsd_D

            log_label_NK = future_log_weights(labels_ND, labels_ND)
            label_NK = log_label_NK.exp()
            answer_NK = future_log_weights(queries_ND, (answers_ND - amu_D) / asd_D)
            ordinary_NK = future_log_weights(queries_ND, labels_ND)
            totals['label_entropy'] -= float((label_NK * log_label_NK).sum())
            totals['uniform_cross_entropy'] += len(labels) * math.log(len(labels) - 1)
            totals['answer_cross_entropy'] -= float((label_NK * answer_NK).sum())
            totals['ordinary_cross_entropy'] -= float((label_NK * ordinary_NK).sum())
            problem_rows += len(labels)
        rows += problem_rows
        problem_count += int(problem_rows > 0)
    return dict(rows=rows, problems=problem_count,
                **{key: value / rows if rows else None for key, value in totals.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=A_ROOT / 'cache_cue')
    parser.add_argument('--readout0', type=Path, default=A_ROOT / 'adapter/v2/readout0.pt')
    parser.add_argument('--future-label', choices=('single', 'mean512'), default='single')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = pool(args.cache, 512, args.future_label)
    readout = torch.load(args.readout0, map_location='cpu', weights_only=False)
    stats = [torch.as_tensor(readout[key], dtype=torch.float32) for key in ('xmu', 'xsd', 'amu', 'asd')]
    training = sorted(p for p, problem in data.problems.items() if problem.split == 'train')
    held_out = sorted(p for p, problem in data.problems.items() if problem.split != 'train')
    checking = _Order._sample(held_out, 200, 1234)
    for split, problems in [('checking', checking), ('training', training)]:
        result = summarize(data, problems, stats)
        print(json.dumps(dict(split=split, label=args.future_label, sharpness=0.2, **result)), flush=True)


if __name__ == '__main__':
    main()
