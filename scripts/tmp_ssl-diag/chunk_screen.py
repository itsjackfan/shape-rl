"""Screen of the chunk arm's input on frozen states (one GPU, no training): does the frozen model's reading of a
chunk ALONE explain the later change of the frozen peer scores, and does the real chunk do so better than another
try's chunk?

Usage: PYTHONPATH=<repo>/src python chunk_screen.py OUT_DIR [SPAN]

For every loss point (try i, position a) whose try also has a loss point at b = a + SPAN (default 256 tokens):
    y_a, y_b   the frozen cue state's cosines with the try's frozen peer directions at a and b (Pass._frozen_targets,
               the chunk arm's targets);
    c          the cue state after the frozen model reads response[a:b] alone (Encoder.read_alone), centred on the
               other tries' read-alone states of that position and compared with the same peer directions.
Linear models of the change y_b - y_a per (point, peer), fitted on training problems and scored on checking problems,
squared error in units of 0.1^2 (the arm's loss unit):
    earlier       a0 + b1 y_a
    real chunk    a0 + b1 y_a + b2 cos(c_i, peer)
    swapped       the real-chunk model fed the chunk of another try at the same problem and position (rolled by one)
    same try      the real-chunk model fed another chunk of the SAME try (another start, so no overlap; chosen at
                  random with a fixed seed), scored on the rows that have one, beside the real chunk on those rows.
                  It keeps the try's identity and removes the chunk's timing (Codex's control, 2026-11-26).
Intervals resample checking problems. Also writes OUT_DIR/chunk_stats.npz, the coordinate-wise mean and sd of the
read-alone states of the training problems used (the arm's standardization), and verifies the fast kernels.

Dimensions: E eligible points of one position, J tries, D features, M (point, peer) rows.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from credit import kernels
from credit.data import A_ROOT, load_tries, pool
from credit.encoder import Encoder
from credit.estimator import Pass, centred_points
from credit.train import _Order

FIT, HELD = 150, 80


def problem_rows(ps, p, span, alone_states, rng):
    """Per (point, peer) of one problem: y_a, real cosine, swapped cosine, y_b - y_a, same-try cosine (NaN where the
    try has no other eligible chunk). Appends the read-alone states to alone_states when it is a list."""
    problem, dev = ps.data.problems[p], ps.encoder.dev
    tries = problem.try_rows_J.tolist()
    pos = {i: n for n, i in enumerate(tries)}
    unit_JJD, scores = ps._frozen_targets(problem, problem.groups, pos, dev)
    eligible = {t: [o for o in scores[t] if o in scores.get(t + span, {})] for t in sorted(scores)}
    eligible = {t: owners for t, owners in eligible.items() if len(owners) >= 2}
    unit = {}
    for t, owners in eligible.items():
        alone_ED = ps.encoder.read_alone([ps.ids(tries[o])[1][t:t + span] for o in owners])
        if alone_states is not None:
            alone_states.append(alone_ED.cpu())
        unit.update(zip(((o, t) for o in owners), F.normalize(centred_points(alone_ED, *ps.stats[:2]), dim=-1)))
    starts = {}
    for owner, t in unit:
        starts.setdefault(owner, []).append(t)
    rows = []
    for t, owners in eligible.items():
        owner_E = torch.tensor(owners, device=dev)
        chunk_ED = torch.stack([unit[o, t] for o in owners])
        others = [[s for s in starts[o] if abs(s - t) >= span] for o in owners]  # no overlap with the real chunk
        other_ED = torch.stack([unit[o, int(rng.choice(s))] if s else torch.full_like(chunk_ED[0], float('nan'))
                                for o, s in zip(owners, others)])
        cosines = [torch.einsum('ed,ejd->ej', x_ED, unit_JJD[owner_E]) for x_ED in (chunk_ED, chunk_ED.roll(1, 0), other_ED)]
        earlier_EJ = torch.stack([scores[t][o] for o in owners])
        later_EJ = torch.stack([scores[t + span][o] for o in owners])
        peer_EJ = torch.ones_like(earlier_EJ, dtype=torch.bool)
        peer_EJ[torch.arange(len(owners)), owner_E] = False
        columns = [x[peer_EJ] for x in (earlier_EJ, cosines[0], cosines[1], later_EJ - earlier_EJ, cosines[2])]
        rows.append(torch.stack(columns, 1).cpu())
    return torch.cat(rows).numpy() if rows else np.zeros((0, 5))


def least_squares(features_MF, target_M):
    design_MF = np.column_stack([np.ones(len(features_MF)), features_MF])
    return np.linalg.lstsq(design_MF, target_M, rcond=None)[0]


def predicted(weights, features_MF):
    return weights[0] + features_MF @ weights[1:]


def main():
    out, span = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 256
    out.mkdir(parents=True, exist_ok=True)
    data = pool(A_ROOT / 'cache_cue')
    readout = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    train = sorted(p for p, v in data.problems.items() if v.split == 'train')
    held = sorted(p for p, v in data.problems.items() if v.split != 'train')
    fit = train[::max(1, len(train) // FIT)][:FIT]
    sampled = _Order._sample(held, 200, 1234)  # the training runs' checking problems
    checking = sorted(np.random.default_rng(1234).choice(sampled, HELD, replace=False).tolist())
    prompts = sorted(set(data.meta.prompt_id.values[np.isin(data.pcode_J, fit + checking)]))
    tries = load_tries(prompts, set(data.meta.source.values))
    encoder = Encoder()
    stats = [torch.tensor(readout[k], device=encoder.dev) for k in ('xmu', 'xsd', 'amu', 'asd')]
    ps = Pass(data, encoder, tries, 'adapted', *stats)
    alone_fit, rng = [], np.random.default_rng(0)
    fit_M4 = np.concatenate([problem_rows(ps, p, span, alone_fit, rng) for p in fit])
    held_rows = {p: problem_rows(ps, p, span, None, rng) for p in checking}
    kernels.verify()
    alone_ND = torch.cat(alone_fit).float()
    np.savez(out / 'chunk_stats.npz', mean=alone_ND.mean(0).numpy(), sd=alone_ND.std(0).numpy())

    earlier = least_squares(fit_M4[:, :1], fit_M4[:, 3])
    chunk = least_squares(fit_M4[:, :2], fit_M4[:, 3])
    problems = [p for p in checking if len(held_rows[p])]
    errors = {name: [] for name in ('no change', 'earlier', 'real chunk', 'swapped chunk',
                                    'real chunk, rows with a same-try chunk', 'same-try chunk')}
    same_count = []
    for p in problems:
        rows_M4 = held_rows[p]
        target_M, has_M = rows_M4[:, 3], np.isfinite(rows_M4[:, 4])
        reads = {'no change': np.zeros(len(target_M)), 'earlier': predicted(earlier, rows_M4[:, :1]),
                 'real chunk': predicted(chunk, rows_M4[:, :2]), 'swapped chunk': predicted(chunk, rows_M4[:, [0, 2]]),
                 'same-try chunk': predicted(chunk, np.nan_to_num(rows_M4[:, [0, 4]]))}
        squared = {name: ((read_M - target_M) / 0.1) ** 2 for name, read_M in reads.items()}
        for name in ('no change', 'earlier', 'real chunk', 'swapped chunk'):
            errors[name].append(squared[name].sum())
        errors['real chunk, rows with a same-try chunk'].append(squared['real chunk'][has_M].sum())
        errors['same-try chunk'].append(squared['same-try chunk'][has_M].sum())
        same_count.append(has_M.sum())
    count_P, same_P = np.array([len(held_rows[p]) for p in problems], float), np.array(same_count, float)
    draws_RP = np.random.default_rng(0).integers(len(problems), size=(1000, len(problems)))

    def mean_ci(sum_P, rows_P=None):
        rows_P = count_P if rows_P is None else rows_P
        boot_R = sum_P[draws_RP].sum(1) / rows_P[draws_RP].sum(1)
        return [round(float(sum_P.sum() / rows_P.sum()), 5),
                [round(float(np.percentile(boot_R, q)), 5) for q in (2.5, 97.5)]]

    sums = {name: np.array(values) for name, values in errors.items()}
    same = {name: mean_ci(sums[name], same_P) for name in ('real chunk, rows with a same-try chunk', 'same-try chunk')}
    same['real chunk minus same-try chunk'] = mean_ci(sums['real chunk, rows with a same-try chunk']
                                                      - sums['same-try chunk'], same_P)
    same['rows'] = int(same_P.sum())
    for name in ('real chunk, rows with a same-try chunk', 'same-try chunk'):
        del sums[name]
    result = {'span (tokens)': span, 'fit problems': len(fit), 'fit rows': int(len(fit_M4)),
              'checking problems': len(problems), 'checking rows': int(count_P.sum()),
              'read-alone states for the statistics': int(len(alone_ND)),
              'coefficients, earlier (intercept, y_a)': earlier.round(5).tolist(),
              'coefficients, chunk (intercept, y_a, chunk cosine)': chunk.round(5).tolist(),
              'held-out squared error': {name: mean_ci(sum_P) for name, sum_P in sums.items()},
              'real chunk minus earlier': mean_ci(sums['real chunk'] - sums['earlier']),
              'real chunk minus swapped chunk': mean_ci(sums['real chunk'] - sums['swapped chunk']),
              'same-try control': same,
              'kernels': kernels.fingerprint()}
    (out / f'chunk_screen_{span}.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    main()
