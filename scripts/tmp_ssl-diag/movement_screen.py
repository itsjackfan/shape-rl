"""Fitted movement screen for conditional two-prefix assignment, on frozen cue states (CPU, no training).

Usage: PYTHONPATH=<repo>/src python movement_screen.py OUT_JSON SPAN [SPANS_DIR]

Question (approved 2026-11-26): across a far span of SPAN tokens (1,024 first; 2,048 and 4,096 as a check of that
fixed choice), does the change of the two-prefix assignment margin predict which try wrote which answer, beyond an
equally flexible model of the earlier margin, on held-out problems?

Input: the two-prefix screen's pair-position margins (diag/two_prefix_2026-11-25/{training,checking}.positions.parquet).
For tries i, j of one problem with different answers, D(t) is the assignment margin at position t, oriented so that
D > 0 favours the right assignment. A span t -> t + SPAN with the same pair at both ends gives (D_a, D_b). With
SPANS_DIR, the spans come from SPANS_DIR/{training,checking}.spans.parquet instead (fixed_peer_margins.py: both margins
centred on the same peers).
Models of the right assignment's log odds f; the order of the two answers is arbitrary, so every f is odd in D and has
no intercept; the loss is log(1 + exp(-f)):
    early             b1 D_a
    early flexible    b1 D_a + b2 u_a D_a,  u_a = log(1 + t / 256)   (two coefficients, as movement has)
    later             b1 D_b
    movement          b1 D_a + k (D_b - D_a)
Coefficients are fitted per cell (bank subset x span end bin). Held-out losses: five problem folds over the training
problems (fit on four folds, score the fifth), and a fit on all training problems scored on the checking problems.
Main contrast: movement minus early flexible, per span, with problem-resampled intervals (two_prefix_screen._ci).
Grade relation (same or different grade of the two tries) splits each cell after fitting, on training folds and on
checking problems; grades never enter a fit.
Controls: spans ending <= 256 tokens before the nearer answer (strong natural movement), and a plant that adds a known
uniform shift toward the right assignment to D_b on far spans, refitted the same way. The shift is the fitting folds'
mean change of D (all training problems' for the checking set), so a scored fold never sets its own plant.

Dimensions: S spans, F features, P problems, R resamples.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from credit.data import A_ROOT
from two_prefix_screen import _ci

SCREEN = A_ROOT / 'adapter/diag/two_prefix_2026-11-25'
CACHE = A_ROOT / 'cache_cue'
MODELS = ['early', 'early flexible', 'later', 'movement']
FOLDS = 5


def try_meta():
    """Per-try grade and answer category in credit.data._training_rows order (finished shards, by shard number)."""
    files = sorted(CACHE.glob('meta_*.parquet'), key=lambda f: int(f.stem.split('_')[1]))
    done = [f for f in files if (CACHE / f"done_{f.stem.split('_')[1]}").exists()]
    return pd.concat([pd.read_parquet(f, columns=['y1', 'cat']) for f in done], ignore_index=True)


def joined(positions, span):
    """One row per pair and span start with the pair present at both ends; end bin from the nearer first answer."""
    start = positions.set_index(['problem', 't', 'i', 'j'])
    end = positions.assign(t=positions.t - span).set_index(['problem', 't', 'i', 'j'])
    both = start.join(end[['D', 'bin']].add_suffix('_b'), how='inner').reset_index()
    return both.rename(columns={'D': 'D_a', 'bin_b': 'end_bin'})


def annotated(frame, meta):
    """Add the start position's log factor and the grade relation of the two tries."""
    assert (meta.cat.values[frame.i] != meta.cat.values[frame.j]).all()  # the try index matches the screen's
    return frame.assign(u_a=np.log1p(frame.t / 256),
                        grades=np.where(meta.y1.values[frame.i] == meta.y1.values[frame.j], 'same grade',
                                        'different grades'))


def features(frame, model):
    d_a, d_b, u_a = frame.D_a.values, frame.D_b.values, frame.u_a.values
    return {'early': [d_a], 'early flexible': [d_a, u_a * d_a], 'later': [d_b],
            'movement': [d_a, d_b - d_a]}[model]


def fit(frame, model):
    x_SF = np.stack(features(frame, model), 1)
    loss = lambda w: np.logaddexp(0.0, -x_SF @ w).mean()
    grad = lambda w: -(x_SF * (1 / (1 + np.exp(x_SF @ w)))[:, None]).mean(0)
    return minimize(loss, np.zeros(x_SF.shape[1]), jac=grad, method='BFGS').x


def losses(train, test, model):
    return np.logaddexp(0.0, -np.stack(features(test, model), 1) @ fit(train, model))


def mean_change(frame):
    return float((frame.D_b - frame.D_a).mean())


def shifted(frame, shift):
    return frame.assign(D_b=frame.D_b + shift)


def heldout(frame, plant):
    """Per-span held-out loss of each model from problem folds; a plant shifts D_b by the fitting folds' mean change."""
    problems_P = np.unique(frame.problem.values)
    fold_P = np.random.default_rng(0).permutation(len(problems_P)) % FOLDS
    fold_S = fold_P[np.searchsorted(problems_P, frame.problem.values)]
    out = {m: np.zeros(len(frame)) for m in MODELS}
    for k in range(FOLDS):
        test_S = fold_S == k
        fitting, scored = frame[~test_S], frame[test_S]
        shift = mean_change(fitting) if plant else 0.0
        for m in MODELS:
            out[m][test_S] = losses(shifted(fitting, shift), shifted(scored, shift), m)
    return out


def report(frame, loss, probs_P, draws_RP):
    index_S = np.searchsorted(probs_P, frame.problem.values)
    ci = lambda x_S: _ci(x_S, index_S, draws_RP, len(probs_P))
    contrast_S = loss['movement'] - loss['early flexible']
    return {'spans': int(len(frame)), 'problems': int(frame.problem.nunique()),
            'held-out loss reduction against log 2 (nats)': {m: round(float(np.log(2) - loss[m].mean()), 5)
                                                              for m in MODELS},
            'movement minus early flexible (nats)': round(float(contrast_S.mean()), 5),
            'movement minus early flexible ci95': ci(contrast_S),
            'movement minus later (nats)': round(float((loss['movement'] - loss['later']).mean()), 5),
            'movement minus later ci95': ci(loss['movement'] - loss['later'])}


def graded(block, label, frame, loss, probs_P, draws_RP):
    """Report all spans of a cell, then the spans whose two tries have different or the same grade."""
    block[label] = report(frame, loss, probs_P, draws_RP)
    for grades in ('different grades', 'same grade'):
        keep_S = frame.grades.values == grades
        block[f'{label}, {grades}'] = report(frame[keep_S], {m: v[keep_S] for m, v in loss.items()}, probs_P, draws_RP)


def cell_block(train, check, draws, plant=False):
    """Fold-held-out results on training problems, and the checking problems scored by a fit on all of them."""
    shift = mean_change(train) if plant else 0.0
    block = {'added shift of D_b, all training problems': round(shift, 5),
             'coefficients, all training problems': {m: np.round(fit(shifted(train, shift), m), 4).tolist()
                                                     for m in MODELS}}
    graded(block, 'training problems, five folds', train, heldout(train, plant), *draws['training'])
    if len(check):
        loss = {m: losses(shifted(train, shift), shifted(check, shift), m) for m in MODELS}
        graded(block, 'checking problems, fit on all training problems', check, loss, *draws['checking'])
    return block


def main():
    out_json, span, spans_dir = sys.argv[1], int(sys.argv[2]), (sys.argv[3:] or [None])[0]
    meta = try_meta()
    frames, draws = {}, {}
    for s in ('training', 'checking'):
        positions = pd.read_parquet(SCREEN / f'{s}.positions.parquet')
        spans = pd.read_parquet(f'{spans_dir}/{s}.spans.parquet') if spans_dir else joined(positions, span)
        frames[s] = annotated(spans, meta)
        probs_P = np.unique(positions.problem.values)
        draws[s] = probs_P, np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))
    out = {'span (tokens)': span, 'spans from': spans_dir or 'two-prefix screen positions', 'folds': FOLDS,
           'cells': {}, 'planted far movement (control)': {}}
    for (subset, end_bin), train in frames['training'].groupby(['subset', 'end_bin']):
        check = frames['checking'][(frames['checking'].subset == subset) & (frames['checking'].end_bin == end_bin)]
        name = f'{subset} | span ends {end_bin} tokens before'
        out['cells'][name] = cell_block(train, check, draws)
        if end_bin == '>1024':
            out['planted far movement (control)'][name] = cell_block(train, check, draws, plant=True)
        print(name, json.dumps(out['cells'][name]['training problems, five folds']), flush=True)
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
