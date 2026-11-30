"""Prompt-separated splits and the original SPR delta baselines."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def split_indices(chunks, prompt_fraction=1., seed=0):
    groups = chunks.prompt_id.values
    target = chunks.A_cur.values
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(target, target, groups))
    fit, val = next(GroupShuffleSplit(1, test_size=0.15, random_state=1).split(train, target[train], groups[train]))
    splits = tuple(indices[np.isfinite(target[indices])] for indices in (train[fit], train[val], test))
    if prompt_fraction < 1:
        prompts = chunks.prompt_id.unique()
        kept = np.random.default_rng(seed).choice(prompts, int(len(prompts) * prompt_fraction), replace=False)
        splits = tuple(indices[np.isin(groups[indices], kept)] for indices in splits)
    return splits


def metrics(chunks, predictions, indices):
    target = chunks.A_cur.values[indices]
    big = np.abs(target) >= 0.05
    within = [spearmanr(predictions[group], target[group]).statistic
              for group in pd.Series(np.arange(len(indices))).groupby(chunks.trace_id.values[indices]).indices.values()
              if len(group) >= 4 and np.std(target[group]) > 0 and np.std(predictions[group]) > 0]
    return {'mse': float(mean_squared_error(target, predictions)),
            'spearman': float(spearmanr(predictions, target).statistic),
            'pearson': float(pearsonr(predictions, target).statistic),
            'r2': float(r2_score(target, predictions)),
            'sign_auroc': float(roc_auc_score(target[big] > 0, predictions[big])) if len(set(target[big] > 0)) == 2 else float('nan'),
            'within_trace_spearman': float(np.median(within)) if within else float('nan')}


def baseline_scores(data, fit, test):
    chunks = data['chunks']
    target = chunks.A_cur.values
    states = data['states'].reshape(len(chunks), -1)
    positions = np.nan_to_num(chunks[['rel0', 'rel1', 'logw', 'logT', 'p_before']].values.astype(float), nan=0.)
    raw = make_pipeline(StandardScaler(), PCA(64, random_state=0), Ridge(alpha=10.))
    position = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    return {name: metrics(chunks, model.fit(features[fit], target[fit]).predict(features[test]), test)
            for name, model, features in [('baseline_raw_states', raw, states),
                                          ('baseline_position_P_before', position, positions)]}
