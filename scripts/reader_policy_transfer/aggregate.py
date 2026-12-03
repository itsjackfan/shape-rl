"""Compare actual one-update checkpoints using the same twelve request draws."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(screen, arm, seed):
    label = f"{arm}-s{seed}-step1"
    parts = []
    for namespace, draws in [("unseen", range(4)), ("repeat58", range(4, 12))]:
        path = screen / "coupled-solve" / namespace / label / "outcomes.parquet"
        rows = pd.read_parquet(path, columns=["prompt_id", "draw", "request_seed", "success"])
        assert set(rows.draw.unique()) == set(draws)
        parts.append(rows)
    frame = pd.concat(parts).set_index(["prompt_id", "draw"]).sort_index()
    assert frame.index.is_unique and len(frame) == 58 * 12
    assert (frame.index.get_level_values("prompt_id").value_counts() == 12).all()
    return frame


def analyze(screen, output):
    results = {}
    for comparator in ["status", "witness"]:
        per_seed = {}
        for seed in (0, 1):
            candidate = load(screen, "conditional-reader", seed)
            control = load(screen, comparator, seed)
            assert candidate.index.equals(control.index)
            assert candidate.request_seed.equals(control.request_seed)
            per_seed[seed] = (candidate.success.astype(float) - control.success.astype(float)).unstack("draw")
        assert per_seed[0].index.equals(per_seed[1].index)
        resampling = np.random.default_rng(55013).integers(58, size=(20000, 58))
        stats = {}
        for name, draw in [("all_twelve", slice(0, 12)), ("original_four", slice(0, 4)),
                           ("new_eight", slice(4, 12))]:
            q = np.stack([frame.to_numpy()[:, draw].mean(1) for frame in per_seed.values()])
            vector = q.mean(0)
            lo, hi = np.quantile(vector[resampling].mean(1), [.025, .975])
            stats[name] = dict(delta_pp=[100 * float(x) for x in [vector.mean(), lo, hi]],
                per_seed_pp={str(seed): 100 * float(value.mean()) for seed, value in enumerate(q)})
        results[comparator] = stats
    report = dict(questions=58, draws_per_question=12, seeds=[0, 1], contrasts=results)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.screen, args.output)
