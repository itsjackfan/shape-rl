"""Measure how well a ridge regression predicts the endpoint or mean hidden state over the next 512 tokens.
Compare raw forecasts with forecasts that center the target alone or both input and target.
Keep windows with finite span means for both targets. Hold out one fifth of training groups for penalty selection.

N windows, D state width. LAYER must have cached window means.

Usage: python -m credit_studies.next_state.target_check OUT_JSON LAYER SHARD ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit_studies.next_state import chunk_states as cs
from credit.data import A_ROOT

LAYERS = (8, 16, 24, 32)
PENALTIES = 10.0 ** np.arange(-3, 3.5, 0.5)


def group_mean(values_ND, keys):
    frame = pd.DataFrame(values_ND)
    return (
        frame.groupby(keys).transform('sum').to_numpy(),
        frame.groupby(keys)[0].transform('size').to_numpy()
    )


def ridge_r2(x_ND, y_ND, train_N, tune_N, check_N):
    """Fit ridge weights with the penalty scaled by the number of fit rows. Choose the penalty with highest tuning R².
    On checking rows, R² = 1 - MSE(forecast) / MSE(fit-set target mean). An edge flag marks either grid endpoint.
    """
    fit_N = train_N & ~tune_N
    mx, my = x_ND[fit_N].mean(0), y_ND[fit_N].mean(0)
    xc = (x_ND[fit_N] - mx).astype(np.float64)
    values, vectors = np.linalg.eigh(xc.T @ xc)
    projected = vectors.T @ (xc.T @ (y_ND[fit_N] - my).astype(np.float64))

    def r2(rows_N, penalty):
        weights = vectors @ (projected / (values + penalty * fit_N.sum())[:, None])
        error = (((x_ND[rows_N] - mx) @ weights + my - y_ND[rows_N]) ** 2).mean()
        return float(1 - error / ((y_ND[rows_N] - my) ** 2).mean())

    tuned = [r2(tune_N, p) for p in PENALTIES]
    best = int(np.argmax(tuned))
    return {'R2 on checking problems': r2(check_N, PENALTIES[best]), 'penalty': float(PENALTIES[best]),
            'penalty at the edge of the range': best in (0, len(PENALTIES) - 1), 'checking rows': int(check_N.sum())}


def main(out, layer, shards):
    SLOT = LAYERS.index(layer)
    parts = []
    for shard in shards:
        rows = cs.shard_windows(shard)
        states = np.load(cs.PLAIN / f'states_{shard}.npy', mmap_mode='r')
        means = np.load(A_ROOT / f'cache_plain_mean512_l{layer}/states_{shard}.npy', mmap_mode='r')
        # A cached mean covers the 512 tokens ending at its row, so the future window uses the later row.
        stretch = np.asarray(means[rows.later.to_numpy()], dtype=np.float32)
        keep = np.isfinite(stretch).all(1)
        parts.append((rows[keep], np.asarray(states[rows.prefix.to_numpy()[keep], SLOT], dtype=np.float32),
                      np.asarray(states[rows.later.to_numpy()[keep], SLOT], dtype=np.float32), stretch[keep]))

    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    now_ND, endpoint_ND, stretch_ND = (np.concatenate([p[k] for p in parts]) for k in (1, 2, 3))
    problem, attempt = rows.prompt_id.to_numpy(), (rows.prompt_id.astype(str) + '/' + rows.g.astype(str)).to_numpy()
    train_N = (rows.split == 'train').to_numpy()
    problems = np.unique(problem[train_N])
    groups = np.unique(rows.group.to_numpy()[train_N])  # Keep near-duplicate problems together when tuning.
    tune_N = train_N & np.isin(rows.group.to_numpy(), np.random.default_rng(0).permutation(groups)[: len(groups) // 5])
    check_N = ~train_N

    def centred(values_ND):
        """Return centered values and an eligibility mask for each of two references, in order.
        The first averages all windows from other tries of the problem. The second averages other windows of this try.
        Each window has equal weight. An empty reference makes the row ineligible for that comparison.
        """
        all_sum, all_n = group_mean(values_ND, problem)
        own_sum, own_n = group_mean(values_ND, attempt)
        others = (all_sum - own_sum) / np.maximum(all_n - own_n, 1)[:, None]
        own = (own_sum - values_ND) / np.maximum(own_n - 1, 1)[:, None]
        return values_ND - others, (all_n - own_n) > 0, values_ND - own, own_n > 1

    report = {'layer': layer, 'shards': shards, 'windows': len(rows), 'training problems': int(len(problems)),
              'checking problems': int(len(np.unique(problem[check_N]))), 'targets': {}}
    now_other, has_other, now_own, has_own = centred(now_ND)
    for name, target_ND in (
        ('single state 512 tokens later', endpoint_ND),
        ('mean state over the next 512 tokens', stretch_ND)
    ):
        t_other, _, t_own, _ = centred(target_ND)
        report['targets'][name] = {
            'as it is': ridge_r2(now_ND, target_ND, train_N, tune_N, check_N),
            'minus the other tries of the problem': ridge_r2(
                now_ND[has_other], t_other[has_other], train_N[has_other], tune_N[has_other], check_N[has_other]
            ),
            'minus the try\'s own other windows': ridge_r2(
                now_ND[has_own], t_own[has_own], train_N[has_own], tune_N[has_own], check_N[has_own]
            ),
            'both sides minus the try\'s own other windows': ridge_r2(
                now_own[has_own], t_own[has_own], train_N[has_own], tune_N[has_own], check_N[has_own]
            ),
            'both sides minus the other tries of the problem': ridge_r2(
                now_other[has_other], t_other[has_other], train_N[has_other], tune_N[has_other], check_N[has_other]
            ),
        }
    Path(out).write_text(json.dumps(report, indent=1))
    for name, block in report['targets'].items():
        print(name)
        for kind, result in block.items():
            print(
                f"  {kind}: R2 {result['R2 on checking problems']:+.3f} (penalty {result['penalty']:g}"
                f"{', at the edge' if result['penalty at the edge of the range'] else ''}; {result['checking rows']:,} rows)"
            )


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3:]])
