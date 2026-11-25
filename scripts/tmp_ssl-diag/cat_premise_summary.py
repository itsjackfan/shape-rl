"""Table of the premise check (cat_premise.py outputs in one folder): per configuration and distance range, the loss change
against counts (negative = better) of the trained map, the map per distance range, the untrained readout, the shuffled
targets and the true target, and trained minus untrained with its 95% interval; both readout versions.
Usage: python cat_premise_summary.py FOLDER [all answers|answers of 3+ characters]   (writes FOLDER/summary_<set>.csv)
"""
import json
import sys
from pathlib import Path

import pandas as pd

D = Path(sys.argv[1])
SET = sys.argv[2] if len(sys.argv) > 2 else "answers of 3+ characters"
ROWS = ["trained map", "map per distance range", "constant per distance range", "untrained readout", "shuffled targets (3 averaged)", "true target"]
out = []
for f in sorted(D.glob("LT*.json")):
    r = json.loads(f.read_text())
    for key, cell in r["rows"].items():
        ln, rg = key.split(" | ")
        if ln != SET:
            continue
        for ver in ("cosine, numbers per range", "length-aware, one pair"):
            v = cell[ver]
            out.append({"target": r["target_layer"], "input": r["input"], "centre": r["centre"], "range": rg, "version": ver,
                        "points": cell["points"], **{n: v[n]["loss_change_vs_counts"] for n in ROWS if n in v},
                        "trained - untrained": v["trained minus untrained"]["mean"],
                        "ci95": v["trained minus untrained"]["ci95"], "accuracy trained": v["trained map"]["accuracy"],
                        "accuracy majority": v["majority accuracy"], "ridge": r["ridge"]["strength"]})
T = pd.DataFrame(out)
T.to_csv(D / f"summary_{SET.replace(' ', '_')}.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
for ver in ("cosine, numbers per range", "length-aware, one pair"):
    for rg in ("written", "<=256", "257-1024", ">1024"):
        t = T[(T.version == ver) & (T.range == rg)].drop(columns=["version", "range"]).sort_values("trained map")
        print(f"\n== {SET} | {ver} | {rg}")
        print(t.to_string(index=False))
