"""Direct chunk read of credit on frozen states, scored against measured value changes (CPU; competition set).

Usage: PYTHONPATH=<repo>/src python chunk_credit.py OUT_JSON FROZEN_FOLDER CHUNK_NPZ SCREEN_256_JSON SCREEN_1024_JSON
           [NAME=VALUES_NPZ[:KEY] ...]

The form was fixed before this ran (Codex, 2026-11-26; reviews/review_arms_2026-11-26/codex_chunk_alone.md). For a
try's stretch a -> b that ends strictly before the position where its answer is first visible (so neither the
stretch nor a peer's stretch used for centring can show an answer), and each peer answer reference:
    s_a      cosine of the frozen cue state at a with the peer's centred reference (credit.evaluate._value);
    c_ab     the same cosine for the cue state of the frozen model reading response[a:b] ALONE (chunk_alone_extract.py),
             centred on the other tries' read-alone states of the same stretch;
    s_hat_b  = s_a + alpha + beta s_a + gamma c_ab, coefficients fitted on training problems at the same stretch
             length (chunk_screen.py). The later prefix is never read.
With G the frozen readout's value (category probabilities times peer grades, 0.037 for an unseen answer):
    adapter off                    G_b(s_b) - G_a(s_a)            the difference of two frozen reads
    chunk credit                   G_b(s_hat_b) - G_a(s_a)
    earlier-score adjustment       the same with gamma = 0 (the earlier-only model of the screen): the control
    adapter off + chunk credit     the sum of the two reads; it adds information if it beats
    adapter off + earlier adjustment
Further entries are other runs' saved values (their value differences across the same stretches). Ranks, intervals
and paired differences come from yardstick.py (all entries on the same eligible tries), for stretches of 256 and 1,024
tokens, by distance of the stretch's end to the first answer and pooled. Reading rule, stated before the result
(Codex): the chunk adds credit information if adapter off + chunk credit beats BOTH adapter off and adapter off +
earlier adjustment with intervals above zero; chunk credit beating the earlier-score adjustment supports attribution;
a within-try gain supports telling which stretch earns credit; a pooled gain alone says nothing about far stretches. FROZEN_FOLDER is any extraction folder (its adapter-off states are used).

Dimensions: A peer answer references, D features, S stretches.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from credit.estimator import Readout
from yardstick import cell_report, saved_values, table

EPS = 1e-9  # evaluation's norm-product epsilon (credit.evaluate._value)
BASELINES = ['adapter off', 'adapter off + earlier adjustment', 'earlier-score adjustment']


def cosines(centred_AD, x_D):
    return (centred_AD @ x_D) / (np.linalg.norm(centred_AD, axis=1) * np.linalg.norm(x_D) + EPS)


def answer_value(cosine_A, categories_A, grades_A, t, q_Q, unseen_grade):
    """The frozen readout's value from per-reference cosines (the second half of credit.evaluate._value)."""
    candidates = sorted(set(categories_A))
    scores_C = np.array([cosine_A[categories_A == c].mean() for c in candidates])
    count_C = np.array([(categories_A == c).sum() for c in candidates], float)
    grade_C = np.array([grades_A[categories_A == c].mean() for c in candidates])
    logits_C = Readout.numpy_logits(q_Q, scores_C, count_C, np.log1p(t / 256))
    probability_C = np.exp(logits_C - logits_C.max())
    probability_C /= probability_C.sum()
    return float(probability_C[:-1] @ grade_C + probability_C[-1] * unseen_grade)


def frozen_geometry(points, meta, states, readout):
    """Per scored point, as credit.evaluate._values reads it with the adapter off: its peers' rows, the centred
    references of the other answered tries with their categories and grades, and its cosines with them."""
    xmu_D, xsd_D, amu_D, asd_D = (np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd', 'amu', 'asd'))
    point_ND = (states['off'].astype(np.float32) - xmu_D) / xsd_D
    anchor_ND = (states['aoff'].astype(np.float32) - amu_D) / asd_D
    state_row = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states['keys'], states['ts']))}
    anchor_row = {(p, int(g)): row for row, (p, g) in enumerate(zip(states['akeys_p'], states['akeys_g']))}
    category = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    grade = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    rows_N = np.array([state_row.get((str(k), int(t)), -1) for k, t in zip(points.trace_id, points.t)])
    try_N, t_N = points.g.values.astype(int), points.t.values.astype(int)
    out = {}
    for problem, index in pd.Series(np.arange(len(points))).groupby(points.prompt_id.values):
        index = index.values
        answered = [g for g in sorted(g for (p, g) in anchor_row if p == problem) if category.get((problem, g), -1) >= 0]
        if len(answered) < 2:
            continue
        for row in index[rows_N[index] >= 0]:
            peers = [peer for peer in index if try_N[peer] != try_N[row] and t_N[peer] == t_N[row]
                     and rows_N[peer] >= 0 and category.get((problem, int(try_N[peer])), -1) >= 0]
            others = [g for g in answered if g != try_N[row]]
            if not peers or not others:
                continue
            anchors_AD = np.stack([anchor_ND[anchor_row[problem, g]] for g in others])
            centred_AD = anchors_AD - anchors_AD.mean(0)
            x_D = point_ND[rows_N[row]] - np.mean([point_ND[rows_N[peer]] for peer in peers], 0)
            out[int(row)] = dict(peers=peers, centred_AD=centred_AD, cosine_A=cosines(centred_AD, x_D),
                                 categories_A=np.array([category[problem, g] for g in others]),
                                 grades_A=np.array([grade[problem, g] for g in others]))
    return out


def stretch_reads(points, geometry, value_N, chunk, coefficients, readout, a_S, b_S):
    """Predicted value changes of each read over the stretches that have a chunk state and a peer's chunk state."""
    xmu_D, xsd_D = (np.asarray(readout[k], np.float32) for k in ('xmu', 'xsd'))
    q_Q, unseen_grade = np.asarray(readout['params']), float(readout['unm_grade'])
    trace_N, t_N, first_N = points.trace_id.values.astype(str), points.t.values.astype(int), points['first'].values
    (a0, a1), (c0, c1, c2) = coefficients
    kept, reads = [], {name: [] for name in ('adapter off', 'chunk credit', 'earlier-score adjustment')}
    for n, (a, b) in enumerate(zip(a_S, b_S)):
        here, own = geometry.get(int(a)), chunk.get((trace_N[a], t_N[a], t_N[b]))
        if here is None or own is None or not np.isfinite(value_N[[a, b]]).all() or not t_N[b] < first_N[a]:
            continue
        peer_chunks = [chunk.get((trace_N[peer], t_N[a], t_N[b])) for peer in here['peers'] if t_N[b] < first_N[peer]]
        peer_chunks = [(x - xmu_D) / xsd_D for x in peer_chunks if x is not None]
        if not peer_chunks:
            continue
        chunk_A = cosines(here['centred_AD'], (own - xmu_D) / xsd_D - np.mean(peer_chunks, 0))
        value = lambda cosine_A: answer_value(cosine_A, here['categories_A'], here['grades_A'], t_N[b], q_Q, unseen_grade)
        s_A = here['cosine_A']
        kept.append(n)
        reads['adapter off'].append(value_N[b] - value_N[a])
        reads['chunk credit'].append(value(s_A + c0 + c1 * s_A + c2 * chunk_A) - value_N[a])
        reads['earlier-score adjustment'].append(value(s_A + a0 + a1 * s_A) - value_N[a])
    reads = {name: np.array(values) for name, values in reads.items()}
    reads['adapter off + chunk credit'] = reads['adapter off'] + reads['chunk credit']
    reads['adapter off + earlier adjustment'] = reads['adapter off'] + reads['earlier-score adjustment']
    return np.array(kept, int), reads


def frozen_states(folder):
    """The adapter-off point and reference states of an extraction folder."""
    shards = [np.load(path, allow_pickle=True) for _, path in evaluate._shards(folder, 'comp')]
    return {k: np.concatenate([z[k] for z in shards]) for k in ('keys', 'ts', 'off', 'akeys_p', 'akeys_g', 'aoff')}


def chunk_states(path):
    """(trace, start, end) -> read-alone cue state."""
    with np.load(path, allow_pickle=True) as z:
        rows = zip(z['keys'], z['start'], z['end'], z['states'])
        return {(str(k), int(a), int(b)): x.astype(np.float32) for k, a, b, x in rows}


def main():
    out_json, folder, chunk_npz, *screens = (Path(arg) for arg in sys.argv[1:6])
    points, meta = score_points('comp')
    readout = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    geometry = frozen_geometry(points, meta, frozen_states(folder), readout)
    q_Q, unseen_grade = np.asarray(readout['params']), float(readout['unm_grade'])
    t_N, keys_N = points.t.values.astype(int), points.trace_id.values.astype(str)
    value_N = np.full(len(points), np.nan)
    for row, here in geometry.items():
        value_N[row] = answer_value(here['cosine_A'], here['categories_A'], here['grades_A'], t_N[row], q_Q, unseen_grade)
    saved_N = saved_values(f'{folder}/score_comp.values.npz:off', keys_N, t_N)
    assert np.array_equal(np.isfinite(value_N), np.isfinite(saved_N)), 'the frozen read covers other points'
    assert np.nanmax(np.abs(value_N - saved_N)) < 1e-9, 'the frozen read differs from the saved adapter-off values'
    print('frozen read reproduces the saved adapter-off values; bit-identical:',
          np.array_equal(value_N, saved_N, equal_nan=True), flush=True)

    chunk = chunk_states(chunk_npz)
    others = {name: saved_values(spec, keys_N, t_N) for name, spec in (arg.split('=', 1) for arg in sys.argv[6:])}
    y_N, prob_N = points.v.values, points.prompt_id.values
    grades_NC = np.stack(points.v_out.values) == 1
    half_a_N, half_b_N = grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1)
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    out = {'baselines': BASELINES}
    for (step, length), screen in zip(((1, 256), (4, 1024)), screens):
        fitted = json.loads(screen.read_text())
        assert fitted['span (tokens)'] == length, screen
        coefficients = (fitted['coefficients, earlier (intercept, y_a)'],
                        fitted['coefficients, chunk (intercept, y_a, chunk cosine)'])
        a_S, b_S = evaluate.spans(points, step)
        kept_S, reads = stretch_reads(points, geometry, value_N, chunk, coefficients, readout, a_S, b_S)
        a_S, b_S = a_S[kept_S], b_S[kept_S]
        scored = [np.isfinite(v_N[a_S]) & np.isfinite(v_N[b_S]) for v_N in others.values()]
        finite_S = np.all(scored + [np.isfinite(read_S) for read_S in reads.values()], 0)
        kind_S = evaluate.kind_of(t_N[a_S], t_N[b_S], points['first'].values[a_S])
        before = evaluate.BINS[:3]
        cells = [(name, kind_S == name) for name in before] + [('before the answer, all distances', np.isin(kind_S, before))]
        for cell, mask_S in cells:
            mask_S = mask_S & finite_S
            if mask_S.sum() < 10:
                continue
            sa_S, sb_S = a_S[mask_S], b_S[mask_S]
            dy_S = y_N[sb_S] - y_N[sa_S]
            entries = {name: (read_S[mask_S], dy_S) for name, read_S in reads.items()}
            entries.update({name: (v_N[sb_S] - v_N[sa_S], dy_S) for name, v_N in others.items()})
            entries['reference: continuation halves'] = (half_a_N[sb_S] - half_a_N[sa_S], half_b_N[sb_S] - half_b_N[sa_S])
            out[f'{length}-token stretches | {cell}'] = {
                'spans': int(mask_S.sum()), 'coefficients (earlier; chunk)': coefficients,
                **cell_report(entries, BASELINES, prob_N[sa_S], keys_N[sa_S], probs_P, draws_RP)}
    out_json.write_text(json.dumps(out, indent=1))
    print(table(out, [cell for cell in out if cell != 'baselines']))


if __name__ == '__main__':
    main()
