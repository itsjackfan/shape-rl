"""Test forecasts of which other responses to a problem have similar later hidden states.
Compare the actual query with substituted queries, uniform forecasts and predictions from length.

Peers are other tries at the same problem and token depth. A cue state follows a short answer prompt. Each
forecast weights peers by softmax of centered cosines divided by 0.2. Its target uses the try's own future
ordinary state mean as query, with peer means as keys. Each mean samples 16 positions through depth + 512.

The later control moves the target query to the window ending at depth + 1,024 and keeps the forecast fixed.
The foreign control substitutes a cue from a different problem at the same depth and keeps the target fixed.
Both keep the original peer keys. Their centred variants center the substitute on its own available peers.
The length control fits peer probabilities on training problems using depth and remaining tokens in the completed try.

The JSON gives mean cross-entropy in nats per eligible row. Gain is log(K) minus that loss for K peers. Intervals
resample whole problems, retaining row weights. Each true_on field uses the corresponding control's finite rows.
The companion NPZ gives row IDs, depths, losses, donor IDs (-1 if absent), cue states indexed by cue_row and
forecast_log_weights in peer order with NaN padding.

Usage: python -m credit_studies.intermediate_target.future_forecast_controls --checkpoint FILE --out JSON [OPTIONS]

N rows, K other responses, D features, F length features.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from credit.data import _future_shard, load_tries, pool
from credit.estimator import Pass, PassResult, _soft_cross_entropy, future_log_weights
from credit.train import _Order


def true_forecast(cues_ND, ordinary_ND, mean_D, spread_D):
    logp_NK = future_log_weights((cues_ND - mean_D) / spread_D, ordinary_ND)
    label_NK = future_log_weights(ordinary_ND, ordinary_ND).exp()
    return logp_NK, label_NK, _soft_cross_entropy(label_NK, logp_NK)


def substituted_weights(query_ND, original_ND, keys_ND):
    """Replace each query separately while keeping the comparison states of the other responses fixed."""
    origin_ND = (original_ND.sum(0) - original_ND) / (len(original_ND) - 1)
    return weights_from_direction(query_ND - origin_ND, keys_ND)


def weights_from_direction(direction_ND, keys_ND):
    n = len(keys_ND)
    others_NN = ~torch.eye(n, dtype=torch.bool)
    peers_NKD = keys_ND.expand(n, -1, -1)[others_NN].reshape(n, n - 1, -1)
    cosine_NK = torch.einsum('nd,nkd->nk', F.normalize(direction_ND, dim=-1),
                             F.normalize(peers_NKD - peers_NKD.mean(1, keepdim=True), dim=-1))
    return (cosine_NK / .2).log_softmax(-1)


def groups(data, problems):
    for problem in problems:
        for depth, group in sorted(data.problems[problem].groups.items()):
            rows_N = group.rows_N[group.loss_N]
            bank = data.future.bank(rows_N)
            if bank is not None:
                selected_N, ordinary_ND = bank
                yield problem, depth, rows_N[selected_N], torch.as_tensor(ordinary_ND).float()


@torch.no_grad()
def extract_cues(data, problems, checkpoint, stats, wanted):
    from credit import kernels
    from credit.encoder import Encoder

    args = checkpoint['args']
    encoder = Encoder(r=args['rank'], alpha=args['rank'])
    encoder.load_state_dict(checkpoint)
    if checkpoint['kernels'] != kernels.fingerprint():
        raise ValueError('checkpoint and control extraction have different kernels')
    prompts = data.meta.prompt_id[np.isin(data.pcode_J, problems)].unique().tolist()
    tries = load_tries(prompts, set(data.meta.source))
    reader = Pass(data, encoder, tries, 'adapted', *stats, chunked=args['stream'],
                  stream_prompt=bool(args['stream_prompt']), stream_cue=bool(args['stream_cue']))
    wanted = set(wanted)
    cues, forecasts = {}, {}
    device_stats = [value.to(encoder.dev) for value in stats[:2]]
    for problem in problems:
        record = data.problems[problem]
        handles, _ = reader._read(record.try_rows_J, record.groups, False, True, False, PassResult())
        for depth, group in sorted(record.groups.items()):
            bank = data.future.bank(group.rows_N[group.loss_N])
            selected_N = np.array([int(row) in wanted for row in group.rows_N])
            if not selected_N.any():
                continue
            queries = [(handles[int(data.tri_N[row])], depth) for row in group.rows_N]
            states_ND = encoder.cue(queries)
            cues.update(zip(group.rows_N[selected_N].tolist(), states_ND[selected_N].cpu()))
            if bank is None:
                continue
            selected_ND = states_ND[group.loss_N][bank[0]]
            ordinary_ND = torch.as_tensor(bank[1], device=encoder.dev).float()
            logp_NK, label_NK, loss_N = true_forecast(selected_ND, ordinary_ND, *device_stats)
            forecasts[problem, depth] = (logp_NK.cpu(), label_NK.cpu(), loss_N.cpu(), float(loss_N.sum()))
        del handles
        print(f'checking cues problem {problem}, rows {len(cues)}', flush=True)
    kernels.verify()
    return cues, forecasts


def later_windows(cache, data, wanted):
    selected = set(wanted)
    later, offset = {}, 0
    files = sorted(cache.glob('meta_*.parquet'), key=lambda path: int(path.stem.split('_')[1]))
    for file in files:
        shard = file.stem.split('_')[1]
        if not (cache / f'done_{shard}').exists():
            continue
        meta = pd.read_parquet(file)
        index = pd.read_parquet(cache / f'index_{shard}.parquet')
        local = np.array([i for i in range(len(index)) if offset + i in selected], dtype=int)
        if len(local):
            valid_N, states_ND = _future_shard(cache.with_name('cache_plain'), shard,
                                              meta, index.iloc[local], 1024, 'mean512')
            rows_N = local + offset
            cutoffs_N = np.minimum(data.first_J, data.meta.T1.values)[data.tri_N[rows_N]]
            keep_N = valid_N & (data.tt_N[rows_N] + 1024 < cutoffs_N)
            for row, state in zip(rows_N[keep_N], states_ND[keep_N]):
                if not np.isfinite(state).all():
                    raise ValueError('eligible later window is missing its mean')
                later[int(row)] = torch.as_tensor(state).float()
        offset += len(index)
    return later


def foreign_rows(data, rows_N, seed, fallback_N=()):
    rng = np.random.default_rng(seed)
    problems_N = data.pcode_J[data.tri_N[rows_N]]
    depths_N = data.tt_N[rows_N]
    fallback_N = np.asarray(fallback_N, dtype=int)
    donors = {}
    for depth in np.unique(depths_N):
        local_N = np.flatnonzero(depths_N == depth)
        for row in local_N:
            candidates_N = local_N[problems_N[local_N] != problems_N[row]]
            candidates_N = rows_N[candidates_N]
            if not len(candidates_N):
                matched_N = data.tt_N[fallback_N] == depth
                foreign_N = data.pcode_J[data.tri_N[fallback_N]] != problems_N[row]
                candidates_N = fallback_N[matched_N & foreign_N]
            if len(candidates_N):
                donors[int(rows_N[row])] = int(rng.choice(candidates_N))
    return donors


def length_features(depth, remaining_N):
    remaining_N = torch.as_tensor(remaining_N, dtype=torch.float32)
    n = len(remaining_N)
    own_NK = torch.log1p(remaining_N)[:, None].expand(n, n - 1)
    others_NN = ~torch.eye(n, dtype=torch.bool)
    peer_NK = torch.log1p(remaining_N).expand(n, -1)[others_NN].reshape(n, n - 1)
    gap_NK = (own_NK - peer_NK).abs()
    depth = math.log1p(depth)
    return torch.stack([peer_NK, peer_NK.square(), own_NK * peer_NK,
                        depth * peer_NK, gap_NK, gap_NK.square(), depth * gap_NK], -1)


def length_rows(data, problems):
    features, labels = [], []
    for _, depth, rows_N, ordinary_ND in groups(data, problems):
        remaining_N = data.meta.n_resp.values[data.tri_N[rows_N]] - depth
        features.append(length_features(depth, remaining_N))
        labels.append(future_log_weights(ordinary_ND, ordinary_ND).exp())
    width = max(label.shape[1] for label in labels)
    masks = [torch.arange(width)[None] < label.shape[1] for label in labels]
    features_NKF = torch.cat([F.pad(value, (0, 0, 0, width - value.shape[1])) for value in features])
    labels_NK = torch.cat([F.pad(value, (0, width - value.shape[1])) for value in labels])
    mask_NK = torch.cat([mask.expand(len(label), -1) for mask, label in zip(masks, labels)])
    return features_NKF, labels_NK, mask_NK


def fit_lengths(data, problems):
    features_NKF, labels_NK, mask_NK = length_rows(data, problems)
    scale_F = features_NKF[mask_NK].std(0).clamp_min(1e-6)
    features_NKF /= scale_F
    coefficients_F = torch.zeros(features_NKF.shape[-1], requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients_F], max_iter=80, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        logits_NK = (features_NKF @ coefficients_F).masked_fill(~mask_NK, -torch.inf)
        loss = _soft_cross_entropy(labels_NK, logits_NK.log_softmax(-1)).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return coefficients_F.detach() / scale_F, len(labels_NK)


def summarize(prob_N, losses_N, uniform_N, seed, draws):
    valid_N = np.isfinite(losses_N)
    problems_P, inverse_N = np.unique(prob_N[valid_N], return_inverse=True)
    if not len(problems_P):
        return dict(rows=0, problems=0, loss=None, gain=None, gain_interval=None)
    count_P = np.bincount(inverse_N)
    gains_N = uniform_N[valid_N] - losses_N[valid_N]
    sums_P = np.bincount(inverse_N, weights=gains_N)
    samples_RP = np.random.default_rng(seed).integers(len(problems_P), size=(draws, len(problems_P)))
    boot_R = sums_P[samples_RP].sum(1) / count_P[samples_RP].sum(1)
    return dict(rows=int(valid_N.sum()), problems=len(problems_P), loss=float(losses_N[valid_N].mean()),
                uniform=float(uniform_N[valid_N].mean()), gain=float(gains_N.mean()),
                gain_interval=np.quantile(boot_R, [.025, .975]).tolist())


def later_labels(rows_N, ordinary_ND, later):
    present_N = torch.tensor([row in later for row in rows_N])
    later_ND = torch.stack([later.get(row, ordinary_ND[i]) for i, row in enumerate(rows_N)])
    displaced_NK = substituted_weights(later_ND, ordinary_ND, ordinary_ND)
    directions_ND = torch.full_like(later_ND, torch.nan)
    if present_N.sum() >= 2:
        windows = later_ND[present_N]
        directions_ND[present_N] = windows - (windows.sum(0) - windows) / (len(windows) - 1)
    centred_NK = weights_from_direction(directions_ND, ordinary_ND)
    return displaced_NK.masked_fill(~present_N[:, None], torch.nan).exp(), centred_NK.exp()


def donor_peers(data, donors):
    peers = {}
    for donor in set(donors.values()):
        problem = data.pcode_J[data.tri_N[donor]]
        group = data.problems[problem].groups[data.tt_N[donor]]
        eligible = group.rows_N[group.loss_N & data.future.valid_N[group.rows_N]]
        peers[donor] = eligible[eligible != donor]
    return peers


def foreign_forecasts(rows_N, ordinary_ND, cues, donors, directions, stats):
    missing_D = torch.full_like(cues[rows_N[0]], torch.nan)
    donor_ids = [donors.get(row) for row in rows_N]
    donor_ND = torch.stack([cues.get(donor, missing_D) for donor in donor_ids])
    cues_ND = torch.stack([cues[row] for row in rows_N])
    swapped_NK = substituted_weights((donor_ND - stats[0]) / stats[1],
                                     (cues_ND - stats[0]) / stats[1], ordinary_ND)
    centred_ND = torch.stack([directions.get(donor, missing_D) for donor in donor_ids])
    return swapped_NK, weights_from_direction(centred_ND, ordinary_ND)


def evaluate_controls(data, problems, cues, later, coefficients_F, stats, donors, forecasts):
    peers = donor_peers(data, donors)
    directions = {}
    for donor, other in peers.items():
        if len(other):
            peer_cues = (torch.stack([cues[row] for row in other]) - stats[0]) / stats[1]
            directions[donor] = (cues[donor] - stats[0]) / stats[1] - peer_cues.mean(0)

    records, weights = [], []
    for problem, depth, rows_N, ordinary_ND in groups(data, problems):
        logp_NK, label_NK, true_N, _ = forecasts[problem, depth]
        labels = later_labels(rows_N, ordinary_ND, later)
        later_N, later_centred_N = [_soft_cross_entropy(label, logp_NK) for label in labels]
        swaps = foreign_forecasts(rows_N, ordinary_ND, cues, donors, directions, stats)
        foreign_N, foreign_centred_N = [_soft_cross_entropy(label_NK, swap) for swap in swaps]

        remaining_N = data.meta.n_resp.values[data.tri_N[rows_N]] - depth
        length_NK = (length_features(depth, remaining_N) @ coefficients_F).log_softmax(-1)
        length_N = _soft_cross_entropy(label_NK, length_NK)
        for i, row in enumerate(rows_N):
            records.append((problem, row, depth, math.log(len(rows_N) - 1), float(true_N[i]),
                            float(later_N[i]), float(later_centred_N[i]),
                            float(foreign_N[i]),
                            float(foreign_centred_N[i]), float(length_N[i]), donors.get(int(row), -1)))
        weights.extend(logp_NK.unbind())
    fields = ('problem', 'row', 'depth', 'uniform', 'true', 'later', 'later_centred',
              'foreign', 'foreign_centred', 'length', 'donor')
    arrays = dict(zip(fields, map(np.asarray, zip(*records))))
    # Each forecast lists the other rows of its (problem, depth) in archive order.
    arrays['forecast_log_weights'] = torch.nn.utils.rnn.pad_sequence(
        weights, batch_first=True, padding_value=torch.nan).numpy()
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--readout0', type=Path)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    archive = args.out.with_suffix('.npz')
    for dest in (args.out, archive):
        if dest.exists():
            raise FileExistsError(dest)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    settings = checkpoint['args']

    assert (settings['future_horizon'], settings['future_label'], settings['future_keys']) == (512, 'mean512', 'ordinary')
    assert not settings['stream'] and not settings['plant']
    cache = args.cache or Path(settings['cache'])
    data = pool(cache, 512, 'mean512')
    order = _Order(data, SimpleNamespace(**settings), 1)
    checking = dict(order.samples())['checking']

    readout = torch.load(args.readout0 or settings['readout0'], map_location='cpu', weights_only=False)
    stats = [torch.as_tensor(readout[key]).float() for key in ('xmu', 'xsd', 'amu', 'asd')]
    coefficients_F, fit_rows = fit_lengths(data, order.train)
    rows_N = np.concatenate([rows for _, _, rows, _ in groups(data, checking)])
    fallback_N = np.concatenate([group.rows_N for problem in checking
                                 for group in data.problems[problem].groups.values()])
    donors = foreign_rows(data, rows_N, args.seed, fallback_N)
    wanted_N = set(rows_N) | set(donors.values())
    for peers in donor_peers(data, donors).values():
        wanted_N.update(peers)
    cues, forecasts = extract_cues(data, checking, checkpoint, stats, wanted_N)
    later = later_windows(cache, data, rows_N)
    records = evaluate_controls(data, checking, cues, later, coefficients_F, stats, donors, forecasts)
    controls = ('later', 'later_centred', 'foreign', 'foreign_centred')
    for name in controls:
        records['true_on_' + name] = np.where(np.isfinite(records[name]), records['true'], np.nan)
    result = {name: summarize(records['problem'], records[name], records['uniform'], args.seed, args.bootstrap)
              for name in ('true', 'length', *controls, *('true_on_' + name for name in controls))}
    for name in ('later', 'later_centred'):
        paired = summarize(records['problem'], records['true'] - records[name],
                           np.zeros(len(records['row'])), args.seed, args.bootstrap)
        result[f'true_minus_{name}_gain'] = {k: paired[k] for k in ('rows', 'problems', 'gain', 'gain_interval')}
    result['later_centred_no_peer_rows'] = result['later']['rows'] - result['later_centred']['rows']
    result['foreign_centred_no_peer_rows'] = result['foreign']['rows'] - result['foreign_centred']['rows']
    result['length_fit'] = dict(rows=fit_rows, problems=len(order.train), coefficients=coefficients_F.tolist(),
                               remaining='n_resp minus depth (remaining tokens in the stored response)', features='log1p lengths, pairwise quadratic and absolute gaps')
    result.update(checkpoint=str(args.checkpoint), update=checkpoint['state']['update'], seed=args.seed,
                  bootstrap=args.bootstrap, checking_problems=len(checking),
                  forecast_rows=len(records['row']), forecast_problems=len(np.unique(records['problem'])),
                  foreign_missing_rows=len(rows_N) - len(donors),
                  foreign_extra_cues=len(set(donors.values()) - set(rows_N)))
    logged = [event['checking']['future'] for event in checkpoint['state']['log']['evals']
              if event['update'] == checkpoint['state']['update']][-1]
    reproduced = sum(value[3] for value in forecasts.values()) / len(records['row'])
    delta = reproduced - logged['on']
    rows_match = len(records['row']) == logged['rows']
    # Half a unit at the reported four-decimal precision, independent of rounding boundaries.
    tolerance = 0.00005
    result['reproduction'] = dict(trainer_reduction_loss=reproduced, logged_loss=logged['on'], delta=delta,
                                  logged_rows=logged['rows'], rows_match_log=rows_match,
                                  absolute_tolerance=tolerance, within_tolerance=abs(delta) <= tolerance)
    cue_rows = sorted(cues)
    with archive.open('xb') as file:
        np.savez(file, **records, cue_row=cue_rows, cues=torch.stack([cues[r] for r in cue_rows]).numpy())
    with args.out.open('x') as file:
        file.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if not (rows_match and result['forecast_problems'] == logged['problems']
            and result['reproduction']['within_tolerance']):
        raise SystemExit('checking forecast differs from the checkpoint log; see the reproduction delta')


if __name__ == '__main__':
    main()
