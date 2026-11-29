"""Read M's development forecast as an expected peer grade. N endpoints, K peers, D features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from credit.data import A_ROOT, score_points
from credit.estimator import peer_cosines
from credit.evaluate import _average
from future_dev_extract import identities, standard_cues
from future_value_coverage import coverage


def peer_values(points, means, cues, grades, xmu_D, xsd_D):
    """Use the query prefix and the other eligible tries at exactly the same depth."""
    on_N = np.full(len(points), np.nan)
    for row, (p, own, t) in enumerate(zip(points.prompt_id, points.g, points.t)):
        peers = [(p, g, t) for g in range(8) if g != own and (p, g, t) in means]
        if len(peers) < 2:
            continue
        point_D = (cues[p, own, t] - xmu_D) / xsd_D
        peers_KD = (np.stack([cues[key] for key in peers]) - xmu_D) / xsd_D
        keys_KD = torch.from_numpy(np.stack([means[key] for key in peers])).float()
        query_D = torch.from_numpy(point_D - peers_KD.mean(0))
        cos_K = peer_cosines(query_D, keys_KD - keys_KD.mean(0))
        weights_K = (cos_K / 0.2).softmax(0).numpy()
        on_N[row] = weights_K @ [grades[p, g] for _, g, _ in peers]
    return on_N


def score(standard, means_folder, cues_folder, output):
    if output.resolve() == standard.resolve():
        raise ValueError('use a separate arm folder for the stretch read')
    points, meta = score_points('old')
    with np.load(means_folder / 'means.npz') as shard:
        means = dict(zip(identities(shard), shard['states'], strict=True))
    cues = standard_cues(standard, points, vectors=True)
    paths = sorted(cues_folder.glob('cues_*_of_*.npz'))
    checkpoint_paths = set()
    for path in paths:
        with np.load(path) as shard:
            if (str(shard['standard']), str(shard['means'])) != (str(standard.resolve()), str(means_folder.resolve())):
                raise ValueError(f'{path} belongs to another standard or frozen extraction')
            checkpoint_paths.add(str(shard['checkpoint']))
            cues.update(zip(identities(shard), shard['states'], strict=True))
    if len(checkpoint_paths) != 1:
        raise ValueError('expected supplementary cues from one checkpoint')
    readout = torch.load(A_ROOT / 'adapter/v2/readout0.pt', map_location='cpu', weights_only=False)
    grades = meta.set_index(['prompt_id', 'g']).y1.to_dict()
    on_N = peer_values(points, means, cues, grades, *(np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd')))

    with np.load(standard / 'score_old.values.npz', allow_pickle=True) as saved:
        arrays = dict(saved)
    if not (np.array_equal(arrays['keys'], points.trace_id) and np.array_equal(arrays['t'], points.t)):
        raise ValueError('standard values and measured endpoints have different keys')
    arrays['on'] = on_N
    reads = {'on': on_N, 'off': arrays['off']}
    _average(reads, arrays['keys'], arrays['t'])
    arrays['on_averaged_over_768_tokens'] = reads['on, averaged over 768 tokens']
    # band_table intersects finite standard off values with the window arm's on values.
    for field in ('cross_A', 'cross_B', 'comparator', 'off_averaged_over_768_tokens'):
        arrays[field] = np.full_like(on_N, np.nan)
    report = coverage(points, on_N, arrays['off'])
    report.update(checkpoint=checkpoint_paths.pop(), standard=str(standard), means=str(means_folder))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'score_old.values.npz').open('xb') as file:
        np.savez(file, **arrays)
    (output / 'coverage.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('standard', 'means_folder', 'cues_folder', 'output'):
        parser.add_argument(arg, type=Path)
    torch.set_num_threads(1)
    score(**vars(parser.parse_args()))
