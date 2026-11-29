"""How much credit rank does a read get from answer counts and position alone? (CPU)

Usage: PYTHONPATH=<repo>/src python position_baseline.py OUT_NPZ {old,comp} CHECKPOINT_PT STATES_FOLDER

Writes values for yardstick.py with the readout's two cosine coefficients set to zero, so the forecast uses only the
answer counts of the other tries and the position terms (keys: "on" with the checkpoint's readout, "off" with the
frozen readout), and with the count terms set to zero instead (keys "on_cosine_only", "off_cosine_only"). A read
that carries no state information can still rank changes inside a try if value drifts with position; this measures
that floor for the within-try rank and the problem rank.
"""
import sys

import numpy as np
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from peer_reference_read import load_states


def main():
    out, which, checkpoint, folder = sys.argv[1:5]
    states, (points, meta) = load_states(folder, which), score_points(which)
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    q_on = torch.load(checkpoint, weights_only=False, map_location='cpu')['readout'].double().numpy()
    saved = {}
    for name, keep_Q in (('', np.r_[0., 0., np.ones(len(q_on) - 2)]), ('_cosine_only', np.r_[1., 1., 0., 0., np.ones(len(q_on) - 4)])):
        readout = dict(readout0, params=np.asarray(readout0['params']) * keep_Q[:len(readout0['params'])])
        values = evaluate._values(points, meta, states, readout, {'readout': torch.tensor(q_on * keep_Q)}, which)
        saved['on' + name], saved['off' + name] = values['on'], values['off']
    np.savez(out, keys=np.asarray(points.trace_id.values, dtype=object), t=points.t.values.astype(int), **saved)


if __name__ == '__main__':
    main()
