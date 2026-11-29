"""Two-prefix assignment margins at both ends of a span, centred on the same peers (CPU, frozen cue states).

Usage: PYTHONPATH=<repo>/src python fixed_peer_margins.py OUT_DIR SPAN

The two-prefix screen centres each prefix on the mean of the other tries present at that position. Tries end at
different lengths, so across a span t -> t + SPAN the centre can move only because peers dropped out. Here both ends
use the peers present at both positions (the two scored tries excluded), so the change of the margin D comes from the
states alone. Everything else follows two_prefix_screen.problem_pairs: the bank, the standardization, the orientation
of D (D > 0 favours the right assignment) and the pairs kept.

Writes OUT_DIR/{training,checking}.spans.parquet with one row per pair and span start: problem, t, i, j, subset,
D_a, D_b, end_bin (the nearer first answer's distance at the span's end), peers at the start and peers kept.
Self-check, printed: on spans that lose no peer, D_a and D_b must equal the screen's saved margins.

Dimensions: N state rows of one position, K bank references, D features.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, pool
from credit.train import _Order
from two_prefix_screen import CACHE, READOUT0, assignment, bin_of

SCREEN = A_ROOT / 'adapter/diag/two_prefix_2026-11-25'
COLUMNS = ['problem', 't', 'i', 'j', 'subset', 'D_a', 'D_b', 'end_bin', 'peers at start', 'peers kept']


def positions_of(data, problem, xmu, xsd):
    """Per position: which tries have a loss point there, and every present try's standardized state."""
    out = {}
    for t, group in problem.groups.items():
        tries_N = data.tri_N[group.rows_N].tolist()
        std_ND = (data.states_ND[group.rows_N].astype(np.float32) - xmu) / xsd
        out[t] = dict(zip(tries_N, group.loss_N.tolist())), dict(zip(tries_N, std_ND))
    return out


def problem_spans(data, p, stats, span):
    problem = data.problems[p]
    xmu, xsd, amu, asd = stats
    kept_J = problem.try_rows_J.tolist()
    cat_of = dict(zip(kept_J, data.meta.cat.values[kept_J].tolist()))
    ref_of = dict(zip(kept_J, (data.states_ND[problem.reference_rows_J].astype(np.float32) - amu) / asd))
    first_of = dict(zip(kept_J, problem.first_J.tolist()))
    at = positions_of(data, problem, xmu, xsd)
    rows = []
    for i, j in combinations(sorted(cat_of), 2):
        a, b = cat_of[i], cat_of[j]
        bank = [k for k in cat_of if k not in (i, j)]
        if a == b or not ({a, b} & {cat_of[k] for k in bank}):
            continue
        refs_KD, cats_K = np.stack([ref_of[k] for k in bank]), np.array([cat_of[k] for k in bank])
        for t in sorted(at):
            if t + span not in at:
                continue
            (loss_a, x_a), (loss_b, x_b) = at[t], at[t + span]
            if not (loss_a.get(i) and loss_a.get(j) and loss_b.get(i) and loss_b.get(j)):
                continue
            peers = [k for k in x_a if k in x_b and k not in (i, j)]
            if not peers:
                continue
            margins = []
            for x in (x_a, x_b):
                centre_D = np.mean([x[k] for k in peers], 0)
                margins.append(assignment(x[i] - centre_D, x[j] - centre_D, refs_KD, cats_K, a, b))
            (d_a, subset), (d_b, _) = margins
            gap = min(first_of[i], first_of[j]) - (t + span)
            rows.append((p, t, i, j, subset, d_a, d_b, bin_of(gap), len(x_a) - 2, len(peers)))
    return rows


def self_check(frame, which, span):
    """Largest gap to the screen's saved margins on spans whose two ends have the same peers as the screen used."""
    saved = pd.read_parquet(SCREEN / f'{which}.positions.parquet').set_index(['problem', 't', 'i', 'j']).D
    same = frame[frame['peers at start'] == frame['peers kept']]
    keys = [same.problem, same.t, same.i, same.j]
    gap_a = np.abs(same.D_a.values - saved.reindex(pd.MultiIndex.from_arrays(keys)).values)
    keys[1] = same.t + span
    gap_b = np.abs(same.D_b.values - saved.reindex(pd.MultiIndex.from_arrays(keys)).values)
    print(f'{which}: {len(frame)} spans, {len(same)} lose no peer; largest gap to the saved margins '
          f'{np.nanmax(gap_a):.2e} (start), {np.nanmax(gap_b):.2e} (end); unmatched {int(np.isnan(gap_a).sum())}',
          flush=True)


def main():
    out_dir, span = Path(sys.argv[1]), int(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pool(CACHE)
    readout = torch.load(READOUT0, weights_only=False)
    stats = [np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd', 'amu', 'asd')]
    train = sorted(p for p, v in data.problems.items() if v.split == 'train')
    held = sorted(p for p, v in data.problems.items() if v.split != 'train')
    for which, problems in (('training', train), ('checking', _Order._sample(held, 200, 1234))):  # the screen's sets
        rows = [row for p in problems for row in problem_spans(data, p, stats, span)]
        frame = pd.DataFrame(rows, columns=COLUMNS)
        frame.to_parquet(out_dir / f'{which}.spans.parquet')
        self_check(frame, which, span)


if __name__ == '__main__':
    main()
