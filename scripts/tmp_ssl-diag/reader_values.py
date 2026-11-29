"""Saved values of the 18 November readers on frozen states, in the competition points' order.

Usage: PYTHONPATH=<repo>/src python reader_values.py OUT_NPZ

Reads anscat/readout/tune/LT32_<input>_loo_w<window>_p0.values.parquet: input = cue or ordinary ("plain") state and
its layer, window = 1 point or the mean of 4 points, columns V_untrained (the untrained peer readout) and V_trained
(a ridge map first). Writes one array per reader beside keys and t, aligned to credit.data.comp_points, so that
within_try.py and credit.evaluate.pair score them with today's rules.
"""
import sys

import numpy as np
import pandas as pd

from credit.data import A_ROOT, comp_points

TUNE = A_ROOT / 'readout/tune'


def main():
    points = comp_points()
    index = pd.MultiIndex.from_arrays([points.trace_id.values, points.t.values])
    out = {'keys': points.trace_id.values.astype(object), 't': points.t.values}
    for file in sorted(TUNE.glob('LT32_*_loo_w*_p0.values.parquet')):
        reader = file.name.split('_loo_')[0].removeprefix('LT32_') + '_' + file.name.split('_loo_')[1].split('_')[0]
        frame = pd.read_parquet(file).set_index(['trace_id', 't'])
        for kind in ('untrained', 'trained'):
            out[f'{reader}_{kind}'] = frame[f'V_{kind}'].reindex(index).values
            print(reader, kind, 'missing', int(np.isnan(out[f'{reader}_{kind}']).sum()), 'of', len(points), flush=True)
    np.savez(sys.argv[1], **out)


if __name__ == '__main__':
    main()
