"""Load the two competition-math train sets through shape_rl.data with their exclusion lists (branch ssl-diag; a check before
the pilot): distinct problems kept, one example each, and that no excluded text survives.
Usage: python check_loaders.py OUT_ROOT"""
import json
import sys

from shape_rl.data import dapo17k, deepscaler, norm_problem

root = sys.argv[1]
for name, fn in (("deepscaler", deepscaler), ("dapo17k", dapo17k)):
    ex = f"{root}/ssl-diag/dataset_check/exclude_{name}.json"
    ds, full = fn(ex), fn(None)
    drop = set(json.load(open(ex)))
    left = sum(norm_problem(x["prompt"][0]["content"].rsplit("\nPlease reason", 1)[0]) in drop for x in ds)
    print(f"[loaders] {name}: {len(full)} distinct, {len(ds)} after exclusion ({len(full) - len(ds)} dropped), excluded texts left {left}")
    print(f"[loaders] {name} example: {ds[0]['prompt'][0]['content'][:200]!r} -> {ds[0]['answer']!r}")
