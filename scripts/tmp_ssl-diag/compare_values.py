"""Are two saved value files equal? (CPU)

Usage: python compare_values.py NEW_VALUES_NPZ SAVED_VALUES_NPZ

Both have the layout of score_<set>.values.npz of credit.evaluate. Prints, per value key of the saved file, whether
the same points are valued and the largest absolute difference, and exits with an error unless every key is equal
exactly. Used to check that a change of the scorer leaves the scores of earlier checkpoints unchanged.
"""
import sys

import numpy as np


def main():
    with np.load(sys.argv[1], allow_pickle=True) as new, np.load(sys.argv[2], allow_pickle=True) as saved:
        assert (new['keys'].astype(str) == saved['keys'].astype(str)).all() and (new['t'] == saved['t']).all()
        equal = True
        for key in (k for k in saved.files if k not in ('keys', 't')):
            a_N, b_N = new[key].astype(float), saved[key].astype(float)
            same_points = bool((np.isfinite(a_N) == np.isfinite(b_N)).all())
            gap = float(np.nanmax(np.abs(a_N - b_N))) if np.isfinite(a_N).any() else 0.
            equal &= same_points and gap == 0
            print(f'{key}: same valued points {same_points}; largest difference {gap:.3g}', flush=True)
    assert equal, 'the new scorer changes saved values'


if __name__ == '__main__':
    main()
