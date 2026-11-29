"""Predict the chance of a correct answer by weighting grades of peers, the other responses to the same problem.
Weights compare the hidden state after a short answer prompt with peers’ mean states over later tokens.

At depth t, subtract the mean standardized peer cue from the standardized query cue. Center the peer window
means on their own bank mean. For each peer k, weight its first-answer grade by softmax(cosine_k / 0.2),
where cosine_k compares the centered query with that peer's centered window mean. Fewer than two peer windows
at exactly t gives a missing value. Equal cosines give the mean peer grade.

OUTPUT/score_old.values.npz follows STANDARD's endpoint order (keys = try IDs, t = response token counts).
"on" holds the weighted grade and "off" the standard adapter-off value. The 768-token on average uses finite reads
in (t - 768, t] when the current read is finite. coverage.json counts shared endpoints and rankable pre-answer spans.

Usage: python -m credit_studies.intermediate_target.future_dev_values STANDARD MEANS_FOLDER CUES_FOLDER OUTPUT

N endpoints, K peers, D features.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from credit.data import A_ROOT, score_points
from credit.estimator import peer_cosines
from credit.evaluate import _average
from credit_studies.intermediate_target.future_dev_extract import identities, standard_cues
from credit_studies.intermediate_target.future_value_coverage import coverage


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
    # Only the new predictions and the frozen baseline have been evaluated here.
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
