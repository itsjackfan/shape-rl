"""Compare ridge forecasts from the current hidden state, the following 512 tokens in isolation, and both inputs.
Forecast layer-16 and layer-32 endpoints and the layer-32 span mean. Compare the last token and mean of the isolated
text at the target layer. Centered targets subtract the mean over finite windows of other tries of the same problem.
Standardize inputs on fit rows. Choose the ridge penalty on one fifth of training groups. Report R² on checking
problems relative to always predicting the fit-set target mean, with the chosen penalty and a flag for grid endpoints.

N windows, D state width.

Usage: python -m credit_studies.next_state.text_check OUT_JSON CHUNKS_DIR SHARD ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit_studies.next_state import chunk_states as cs
from credit.data import A_ROOT

PENALTIES = 10.0 ** np.arange(-3, 3.5, 0.5)
SLOT = {16: 1, 32: 3}


def ridge_r2(x_ND, y_ND, train_N, tune_N, check_N):
    fit_N = train_N & ~tune_N
    mx, sx, my = (
        x_ND[fit_N].mean(0),
        x_ND[fit_N].std(0) + 1e-6,
        y_ND[fit_N].mean(0)
    )
    scale = lambda rows_N: ((x_ND[rows_N] - mx) / sx).astype(np.float64)
    xc = scale(fit_N)
    values, vectors = np.linalg.eigh(xc.T @ xc)
    projected = vectors.T @ (xc.T @ (y_ND[fit_N] - my).astype(np.float64))

    def r2(rows_N, penalty):
        weights = vectors @ (projected / (values + penalty * fit_N.sum())[:, None])
        return float(
            1 - ((scale(rows_N) @ weights + my - y_ND[rows_N]) ** 2).mean()
            / ((y_ND[rows_N] - my) ** 2).mean()
        )

    best = int(np.argmax([r2(tune_N, p) for p in PENALTIES]))
    return {
        'R2': r2(check_N, PENALTIES[best]),
        'penalty': float(PENALTIES[best]),
        'at the edge': best in (0, len(PENALTIES) - 1)
    }


def minus_other_tries(values_ND, problem, attempt):
    frame = pd.DataFrame(values_ND)
    all_sum, all_n = (
        frame.groupby(problem).transform('sum').to_numpy(),
        frame.groupby(problem)[0].transform('size').to_numpy()
    )
    own_sum, own_n = (
        frame.groupby(attempt).transform('sum').to_numpy(),
        frame.groupby(attempt)[0].transform('size').to_numpy()
    )
    return values_ND - (all_sum - own_sum) / np.maximum(all_n - own_n, 1)[:, None], (all_n - own_n) > 0


def main(out, chunks, shards):
    parts = []
    for shard in shards:
        rows = cs.shard_windows(shard)
        states = np.load(cs.PLAIN / f'states_{shard}.npy', mmap_mode='r')
        means = np.load(A_ROOT / f'cache_plain_mean512_l32/states_{shard}.npy', mmap_mode='r')
        with np.load(Path(chunks) / f'shard_{shard}.npz') as saved:
            assert (saved['prefix'] == rows.prefix.to_numpy()).all() and (saved['later'] == rows.later.to_numpy()).all()
            text = {key: saved[key].astype(np.float32) for key in cs.SUMMARIES}

        pre, lat = rows.prefix.to_numpy(), rows.later.to_numpy()
        arrays = {
            'now16': states[pre, 1], 'now32': states[pre, 3],
            'later16': states[lat, 1], 'later32': states[lat, 3],
            'stretch32': means[lat], **text
        }  # The later row stores the mean over (t, t + 512].
        parts.append((rows, {key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()}))

    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    data = {key: np.concatenate([p[1][key] for p in parts]) for key in parts[0][1]}
    assert all(np.isfinite(data[key]).all() for key in cs.SUMMARIES), 'a text summary is not finite'

    problem = rows.prompt_id.to_numpy()
    attempt = (rows.prompt_id.astype(str) + '/' + rows.g.astype(str)).to_numpy()
    train_N = (rows.split == 'train').to_numpy()
    problems = np.unique(problem[train_N])
    groups = np.unique(rows.group.to_numpy()[train_N])
    tune_N = train_N & np.isin(rows.group.to_numpy(), np.random.default_rng(0).permutation(groups)[: len(groups) // 5])

    plans = [
        ('single state 512 tokens later, layer 16', 'later16', 'now16', ('text', 'text_mean_l16')),
        ('single state 512 tokens later, layer 32', 'later32', 'now32', ('text_last_l32', 'text_mean_l32')),
        ('mean state over the next 512 tokens, layer 32', 'stretch32', 'now32', ('text_last_l32', 'text_mean_l32'))
    ]
    report = {'shards': shards, 'windows': len(rows), 'training problems': int(len(problems)),
              'checking problems': int(len(np.unique(problem[~train_N]))), 'targets': {}}

    for name, target, now, summaries in plans:
        keep_N = np.isfinite(data[target]).all(1)
        # Missing targets must contribute neither a state nor a count to the mean.
        centred_ND, has_N = np.full_like(data[target], np.nan), np.zeros(len(rows), bool)
        centred_ND[keep_N], has_N[keep_N] = minus_other_tries(data[target][keep_N], problem[keep_N], attempt[keep_N])
        for label, y_ND, rows_N in (
            (name, data[target], keep_N),
            (name + ', minus the other tries of the problem', centred_ND, keep_N & has_N)
        ):
            y, tr, tu, ch = y_ND[rows_N], train_N[rows_N], tune_N[rows_N], ~train_N[rows_N]
            block = {'checking rows': int(ch.sum()), 'current state alone': ridge_r2(data[now][rows_N], y, tr, tu, ch)}
            for summary in summaries:
                block[f'{summary} alone'] = ridge_r2(data[summary][rows_N], y, tr, tu, ch)
                block[f'{summary} and current state'] = ridge_r2(
                    np.concatenate([data[summary][rows_N], data[now][rows_N]], 1), y, tr, tu, ch)
            report['targets'][label] = block

    Path(out).write_text(json.dumps(report, indent=1))
    for label, block in report['targets'].items():
        print(f"{label} ({block['checking rows']:,} checking rows)")
        for kind, result in block.items():
            if kind != 'checking rows':
                print(f"  {kind}: R2 {result['R2']:+.3f} (penalty {result['penalty']:g}{', at the edge' if result['at the edge'] else ''})")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
