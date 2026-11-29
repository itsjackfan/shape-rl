"""Export learned, random and principal-component representations of development responses at scored token positions.
Join the old set (development problems) to cached ordinary states by (row, trace_id, t).
Each output NPZ stores keys (try IDs), t (prefix lengths in tokens) and states (one feature vector per point).
The learned and random encoders use checkpoint normalization. The principal components use centered raw states.

N points, B batch rows, L layers, D state width, Z features.

Usage: python -m credit_studies.next_state.encode OUTPUT
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, score_points
from credit_studies.next_state.chunk_states import LAYER_SLOT
from credit_studies.next_state.train import BATCH, Forecast

KEYS = ['row', 'trace_id', 't']


@torch.inference_mode()
def export(saved, states_NLD, points, output):
    measured_N = np.flatnonzero(saved.row.to_numpy() >= 0)
    keys = pd.MultiIndex.from_frame(saved.iloc[measured_N][KEYS])
    offsets_N = pd.Series(measured_N, index=keys).loc[pd.MultiIndex.from_frame(points[KEYS])]
    raw_ND = torch.from_numpy(states_NLD[offsets_N.to_numpy(), LAYER_SLOT]).float()

    def write(name, states_NZ):
        np.savez(output / f'{name}.npz', keys=points.trace_id.to_numpy(dtype=str),
                 t=points.t.to_numpy(), states=states_NZ.numpy())

    pca = torch.load(output / 'pca.pt', weights_only=True)
    write('pca', (raw_ND - pca['mu']) @ pca['basis'])
    net = Forecast(D=raw_ND.shape[1]).eval()
    for name in ('text', 'zero_text', 'random'):
        ck = torch.load(output / f'model_{name}.pt', weights_only=False)
        net.load_state_dict(ck['state'])
        mu_D, sd_D = torch.from_numpy(ck['mu']), torch.from_numpy(ck['sd'])
        write(name, torch.cat([net.f((x_BD - mu_D) / sd_D) for x_BD in raw_ND.split(BATCH)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    bench = A_ROOT / 'bench'
    points, _ = score_points('old')
    saved = pd.read_parquet(bench / 'bench_points.parquet', columns=KEYS)
    export(saved, np.load(bench / 'bench_states.npy', mmap_mode='r'), points, args.output)


if __name__ == '__main__':
    main()
