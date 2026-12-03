"""Decompose the solve-rate difference at the existing backup horizon."""
import json
from pathlib import Path

import numpy as np

from sign_policy_compare import ci, read

here = Path(__file__).resolve().parent
canonical = here/'canonical'
run = json.loads((canonical/'results-2-3.json').read_text())
indices = np.random.default_rng(861781).integers(262, size=(10000,262))
cuts = ('by_2304', 'after_2304', 'all')
arrays = {}
for arm_id, arm in run['arms'].items():
    matrices = []
    for name, count, seed in [('official',4,0),('new',12,0x5B4F9A00)]:
        ids, grade, length = read(Path(arm[name]), count, seed)
        assert ids == run['ordered_ids']
        matrices.append(np.stack((grade*(length<=2304),grade*(length>2304),grade,length)))
    arrays[arm_id] = np.concatenate(matrices, axis=2).mean(2)

summary = {}
for comparator in ('ordinary','bellman-status','bellman-witness'):
    diff = np.stack([
        arrays[f'{seed}/conditional/16']-arrays[f'{seed}/{comparator}/16']
        for seed in (2,3)
    ])
    np.testing.assert_allclose(diff[:,0]+diff[:,1],diff[:,2],atol=1e-12,rtol=0)
    intervals = lambda delta: {name:ci(100*delta[i],indices) for i,name in enumerate(cuts)}
    record = dict(pooled=intervals(diff.mean(0)),
                  by_seed={str(s):intervals(diff[i]) for i,s in enumerate((2,3))},
                  box_or_stop_tokens=ci(diff[:,3].mean(0),indices))
    summary[comparator] = record
(canonical/'timing-decomposition.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
