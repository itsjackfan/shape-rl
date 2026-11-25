"""Summary of the forecast sweep (cat_train2.py; Kaden approved the sweep on 2026-11-17). For every configuration folder
SWEEP/{arm}_{target}_L{layers}: per model (s0 without counts, c0 with counts, r0 untrained with counts) and stage, the
gain over the count-only guess on the checking problems (two-fold refit, scored rows: answer reached by another try and
2+ real candidates), with its 95% interval; negative = better than the count-only guess. Also the chosen step and the
learned layer mix. Writes SWEEP/summary.json.
Usage: python cat_sweep_summary.py SWEEP
"""
import glob
import json
import sys
from pathlib import Path

SWEEP = Path(sys.argv[1])
STAGES = ["0-25%", "25-50%", "50-75%", "75-100%", "T1", "all"]
out = {}
for d in sorted(glob.glob(str(SWEEP / "*_L*"))):
    name = Path(d).name
    arm, target, layers = name.split("_")
    for f in sorted(glob.glob(f"{d}/train_*.json")):
        tag = Path(f).stem.split("_")[1]
        if tag == "k0":
            continue
        r = json.loads(Path(f).read_text())
        out.setdefault(f"{target} {layers}", {}).setdefault(tag, {})[arm] = {
            "best_step": r["best_step"], "layer_mix": r["layer_mix"],
            **{s: r["stages"][s]["scored rows"] for s in STAGES}}
(SWEEP / "summary.json").write_text(json.dumps(out, indent=1))
for cfg, models in sorted(out.items()):
    for tag in ("c0", "s0", "r0"):
        if tag not in models:
            continue
        m = models[tag]
        cells = []
        for s in STAGES:
            x = [m[a][s] for a in ("cue", "plain") if a in m]
            cells.append(f"{s} " + " / ".join(f"{v['gain_vs_count_only']:+.3f}" for v in x))
        steps = ", ".join(f"{a} step {m[a]['best_step']}" for a in ("cue", "plain") if a in m)
        print(f"{cfg:<14} {tag}  (cue / ordinary)  " + "   ".join(cells) + f"   [{steps}]")
