"""Extract reported reader and policy comparisons from archived evaluation outputs."""
import argparse
import hashlib
import json
from pathlib import Path


def check_future_control(joint, outcome, joint_fit, outcome_fit):
    if not (joint['adapted'] and outcome['adapted'] and joint['epoch'] == outcome['epoch']
            and joint['future_weight'] > 0 and outcome['future_weight'] == 0):
        raise ValueError("Future-state comparison needs matched adapted checkpoints with the auxiliary target on and off")
    for field in ('batch_size', 'live_endpoints_only', 'parameters', 'edge_support'):
        if joint_fit[field] != outcome_fit[field]:
            raise ValueError(f"Reader controls differ in {field}")
    if joint_fit['epoch_substitutions']['sha256'] != outcome_fit['epoch_substitutions']['sha256']:
        raise ValueError("Reader controls saw different training paths")


def collect(archive, outputs):
    sources = {}

    def load(root, name):
        raw = (root / name).read_bytes()
        sources[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    path = 'native-paragraph-path-coverage-20261204/'
    origin = load(archive, 'paragraph-origin-2026-12-03/refined-eval/results.json')
    scores = load(archive, path + 'split-head/evaluation/scores/results.json')['evaluations']
    shared_report = load(archive, path + 'evaluation/scores/results.json')
    arms = ('adapted_joint', 'adapted_outcome')
    checkpoints = [shared_report['checkpoints'][f'epoch4/{arm}']['checkpoint'] for arm in arms]
    fits = [load(archive, path + f'reader/fit/{arm}/report.json') for arm in arms]
    check_future_control(*checkpoints, *fits)
    shared = shared_report['evaluations']
    study = 'sign/policy/'
    four = load(outputs, study + 'bellman-divergence/replication/assessment/results.json')
    dense = load(outputs, study + 'dense-divergence/assessment/study-results.json')
    costs = load(outputs, study + 'dense-divergence/assessment/cost-results.json')['arms']
    fit = load(outputs, study + 'dense256-control/witness-future/shared-fit-cost.json')
    calibration = load(outputs, study + 'dense256-control/witness-future/calibration-cost.json')
    common_originals = calibration['generated_token_components']['original_eight_per_used_question']
    token_counts = {arm: sum(costs[f'{arm}-16-s{s}']['total_generated_tokens'] for s in (0, 1))
                    for arm in ('dense-divergence', 'bellman-witness')}
    methods = ('adapted_joint', 'adapted_outcome', 'frozen_joint', 'adapted_split_joint',
               'dense', 'adapted_joint minus narrow_joint', 'adapted_joint minus adapted_outcome',
               'adapted_split_joint minus frozen_joint')
    panels = {}
    for panel, result in scores.items():
        metric = result['metrics']['pairs/choice_pp']
        values = shared[panel]['metrics']['pairs/choice_pp']['scores'] | metric['scores']
        panels[panel] = {'families': metric['families'],
                         'choice_pp': {arm: values[arm] for arm in methods}}
    sparse_tokens = token_counts['bellman-witness']
    dense_tokens = token_counts['dense-divergence']
    return {
        'contrastive_development': origin['origin_development']['origin_strong'],
        'contrastive_actor_choice': origin['panels']['actors']['arms']['origin']['choice_gain'],
        'native_reader': panels,
        'policy': {
            'questions': len(four['ordered_ids']),
            'four_seed_sparse_vs_grpo': four['descriptive_fixed_four']['witness-minus-ordinary/16/pooled'],
            'two_seed_dense_vs_grpo': dense['contrasts']['dense-divergence-minus-ordinary-16-pooled'],
            'two_seed_online_generated_tokens': token_counts,
            'dense_to_sparse_online_ratio': dense_tokens / sparse_tokens,
            'dense_to_sparse_ratio_with_retained_fit': (
                (dense_tokens + fit['shared_physical_generated'] + common_originals) /
                (sparse_tokens + fit['total_retained_fit_and_source_generated'])
            ),
        },
        'source_sha256': sources,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--outputs', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.archive, args.outputs), indent=2))
