"""Check two saved value files point for point. The keys and t arrays must give the same try IDs and positions in order.
For each other key in SAVED_VALUES_NPZ, require identical finite masks and a largest absolute gap of zero.
A mismatch fails the check. Extra value keys in NEW_VALUES_NPZ do not enter the comparison.

Usage: python -m credit_studies.reader_checks.compare_values NEW_VALUES_NPZ SAVED_VALUES_NPZ

Dimensions: N points.
"""
import sys

import numpy as np


def main():
    with (
        np.load(sys.argv[1], allow_pickle=True) as new,
        np.load(sys.argv[2], allow_pickle=True) as saved
    ):
        assert (
            (new['keys'].astype(str) == saved['keys'].astype(str)).all()
            and (new['t'] == saved['t']).all()
        )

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
