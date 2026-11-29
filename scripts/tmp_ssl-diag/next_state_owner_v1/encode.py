"""Export frozen prefix states in scoring order. N: points, L: layers, D: state width."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, score_points
from chunk_states import LAYER_SLOT
from train import BATCH, Encoder

KEYS = ['row', 'trace_id', 't']


@torch.inference_mode()
def export(saved, states_NLD, points, output):
    measured_N = np.flatnonzero(saved.row.to_numpy() >= 0)
    keys = pd.MultiIndex.from_frame(saved.iloc[measured_N][KEYS])
    offsets_N = pd.Series(measured_N, index=keys).loc[pd.MultiIndex.from_frame(points[KEYS])]
    raw_ND = np.asarray(states_NLD[offsets_N.to_numpy(), LAYER_SLOT], dtype=np.float32)
    np.save(output / 'raw.npy', raw_ND)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = Encoder(raw_ND.shape[1]).to(device).eval()
    for name in ('text', 'zero_text'):
        encoder.load_state_dict(torch.load(output / f'{name}_encoder.pt', map_location=device, weights_only=True))
        encoded = [encoder(x_BD.to(device)).cpu() for x_BD in torch.from_numpy(raw_ND).split(BATCH)]
        np.save(output / f'{name}.npy', torch.cat(encoded).numpy())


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
