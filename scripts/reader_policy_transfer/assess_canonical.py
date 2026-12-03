"""Canonical 16-update comparisons against each archived same-seed policy."""
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
policy = here.parent
outputs = policy.parents[2]
original = policy / 'bellman-divergence/replication'
sys.path.insert(0, str(original))

from replication import inspect_records
from sign_dense256_compare import allocation, timing
from sign_policy_compare import ci


seeds = [int(seed) for seed in sys.argv[1:]]
assert seeds
old = json.loads((original / 'assessment/results.json').read_text())
controls = ('bellman-status', 'ordinary', 'bellman-witness')
train_jobs = (here / 'canonical/train-jobs.tsv').read_text().splitlines()
jobs = dict(line.split() for line in train_jobs)
records = {}
for seed in seeds:
    for name in controls:
        archived = old['arms'][f'{seed}/{name}/16']
        records[seed, name, '16'] = {key: value for key, value in archived.items()
                                     if key != 'measured_cost'}
    run = outputs / 'local-credit' / f'bellman-conditional-s{seed}'
    dest = here / 'canonical' / f'seed-{seed}/step-16'
    records[seed, 'conditional', '16'] = dict(
        run=str(run), step=16, training_seed=seed, timing=timing(run, 16),
        training_allocation=allocation(jobs[str(seed)]),
        official=str(dest / 'official/outcomes.jsonl'), new=str(dest / 'new/outcomes.jsonl'),
    )
values, arms, ids = inspect_records(records, outputs)
assert ids == old['ordered_ids']
boot = np.random.default_rng(861781).integers(len(ids), size=(10000, len(ids)))
contrasts = {}
for name in controls:
    contrasts[name] = {}
    for block in ('official', 'new', 'pooled'):
        differences = np.stack([
            100 * (values[seed, 'conditional', '16'][block] - values[seed, name, '16'][block])
            for seed in seeds
        ])
        contrasts[name][block] = dict(
            mean=ci(differences.mean(0), boot),
            separate={seed: ci(row, boot) for seed, row in zip(seeds, differences, strict=True)},
        )
path = here / 'canonical' / ('results-' + '-'.join(map(str, seeds)) + '.json')
with path.open('x') as stream:
    json.dump(dict(seeds=seeds, ordered_ids=ids, arms=arms, candidate_minus=contrasts), stream, indent=2)
print(json.dumps(contrasts, indent=2))
