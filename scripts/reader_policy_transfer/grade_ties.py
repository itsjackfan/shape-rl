"""Evaluate the frozen hidden score where the factual and paid fork grades tie."""
import argparse
import json
from pathlib import Path

import numpy as np

from assess import read_inputs, summarize
from route_draws import paid_draws


def assess(rows, wins):
    factual = rows.factual_reward.to_numpy()
    p_fork = wins[:, 1] / 8.0
    hidden = np.sign(rows.hybrid_gap - rows.status_gap)
    status = np.sign(rows.status_gap)
    witnessed = np.sign(rows.hybrid_gap)
    slots = {
        "reward_choice_pp": np.zeros(len(rows)),
        "add_hidden_at_ties_pp": np.zeros(len(rows)),
        "add_status_at_ties_pp": np.zeros(len(rows)),
        "add_combined_at_ties_pp": np.zeros(len(rows)),
        "matched_final_grade": np.zeros(len(rows)),
        "dense4_gain_pp": rows.dense4_choice_pp.to_numpy(),
    }
    for fork in (0, 1):
        probability = p_fork if fork else (1 - p_fork)
        # Holding back the paid fork draw leaves seven independent test grades.
        # All eight native restarts of the factual child remain independent of its
        # original terminal reward.
        reference = wins[:, 0] / 8.0 - (wins[:, 1] - fork) / 7.0
        tied = factual == fork
        slots["reward_choice_pp"] += 50 * probability * np.sign(factual - fork) * reference
        slots["matched_final_grade"] += probability * tied
        for direction, method in [(hidden, "hidden"), (status, "status"), (witnessed, "combined")]:
            slots[f"add_{method}_at_ties_pp"] += 50 * probability * tied * direction * reference
    for name, values in slots.items():
        rows[name] = values
    rows["combined_minus_status_pp"] = rows.add_combined_at_ties_pp - rows.add_status_at_ties_pp
    return [*slots, "combined_minus_status_pp"]


def main(source, root, output):
    rows = read_inputs(source)
    wins, tokens = paid_draws(rows, root)
    columns = assess(rows, wins)
    rng = np.random.default_rng(8482)
    masks = {
        "all": rows.step.gt(0),
        "outside_prior_development": ~rows.prior_development,
        "initial_update": rows.step.eq(1),
        "later_updates": rows.step.gt(1),
    }
    report = dict(
        scope="Actual factual terminal grade and one independent draw from the already observed fork at token 768. The original seven factual peers enter the frozen reader as in production. Test grades exclude the paid draw.",
        generated_tokens_for_one_restart_each_side=float(tokens.mean()),
        panels={name: summarize(rows[mask], columns, rng) for name, mask in masks.items()},
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, panel in report["panels"].items():
        print(name, panel["pairs"], panel["questions"])
        for key, result in panel["metrics"].items():
            print(key, [round(value, 4) for value in result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.root, args.output)
