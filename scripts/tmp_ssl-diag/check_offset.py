"""rollout.offset: offset 0 with 320 prompts reproduces the hard-set pilot's prompt ids; offset 320 shares none of them.
Usage: python check_offset.py OUT_ROOT"""
import glob
import sys

import pandas as pd
from hydra import compose, initialize_config_dir

from shape_rl.rollout import load_prompts

root = sys.argv[1]
pilot = set(pd.concat([pd.read_parquet(f, columns=["prompt_id"]) for f in glob.glob(f"{root}/ssl-diag/hard-pilot-dapo/rollout/s*.prompts.parquet")]).prompt_id)
with initialize_config_dir(config_dir=f"{sys.path[0]}/../../configs", version_base=None):
    for off, n in ((0, 320), (320, 3000)):
        cfg = compose("rollout", overrides=["data/train=[dapo17k]", f"rollout.num_prompts={n}", f"rollout.offset={off}", "exp=ssl-diag"])
        ids = set(load_prompts(cfg).prompt_id)
        print(f"[offset] offset {off}, {n} prompts: {len(ids)} ids; shared with the pilot {len(ids & pilot)} of its {len(pilot)}", flush=True)
