from pathlib import Path
import runpy

import pytest

check_future_control = runpy.run_path(str(Path(__file__).parents[2] / 'scripts/reader_results.py'))['check_future_control']


@pytest.mark.parametrize('changed', ['future_weight', 'epoch', 'training_paths'])
def test_future_effect_requires_the_same_paths_and_epoch(changed):
    joint = dict(adapted=True, epoch=4, future_weight=1)
    outcome = dict(joint, future_weight=0)
    fit = dict(batch_size=8, parameters=4, edge_support={}, live_endpoints_only=False,
               epoch_substitutions={'sha256': 'training-set'})
    check_future_control(joint, outcome, fit, fit)
    other_fit = fit.copy()
    if changed == 'training_paths':
        other_fit['epoch_substitutions'] = {'sha256': 'different-training-set'}
    else:
        outcome[changed] += 1
    with pytest.raises(ValueError):
        check_future_control(joint, outcome, fit, other_fit)
