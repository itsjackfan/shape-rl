"""Write the prompt IDs a delta reader was fitted or selected on, after reproducing its saved split.
Usage: PYTHONPATH=src python scripts/tmp_ssl-diag/delta_prompts.py RUN_DIR"""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf

from credit.delta_data import split_indices
from credit.delta_source import load_spr

run = Path(sys.argv[1])
cfg = OmegaConf.load(run / 'config.yaml')
chunks = load_spr(cfg.spr_root, read_states=False)['chunks']
splits = dict(zip(('fit', 'val', 'test'), split_indices(chunks, cfg.get('prompt_fraction', 1.), cfg.seed)))
saved = np.load(run / 'splits.npz')
for name, indices in splits.items():
    assert np.array_equal(indices, saved[name]), f'{name} split differs from the saved one'
used = np.concatenate([splits['fit'], splits['val']])
prompts = sorted(set(chunks.prompt_id.values[used]))
with (run / 'reader_prompts.json').open('x') as file:
    json.dump(prompts, file)
print(f'{len(prompts)} reader prompts of {chunks.prompt_id.nunique()} written to {run / "reader_prompts.json"}')
