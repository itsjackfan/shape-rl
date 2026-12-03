"""Freeze a reader innovation for the unchanged one-update GRPO replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assess import matrices, read_inputs


def read_json(path):
    return json.loads(path.read_text())


def fit_calibration(rows):
    base, hidden, target = matrices(rows)
    weight = (1.0 / rows.groupby("prompt_id").key.transform("size").to_numpy()) ** 0.5
    design = base * weight[:, None]
    rhs = np.column_stack((target, hidden)) * weight[:, None]
    coefficients = np.linalg.lstsq(design, rhs, rcond=None)[0]
    target_residual, hidden_residual = (rhs - design @ coefficients).T
    slope = float(target_residual @ hidden_residual / (hidden_residual @ hidden_residual))
    return coefficients[:, 1], max(0.0, slope), slope


def prepare_batch(root, seed):
    result = []
    alpha = None
    for rank in range(2):
        path = root / f"bellman-witness-s{seed}/credit_replay/step-1-rank-{rank}.pt"
        record = torch.load(path, map_location="cpu", weights_only=False)
        pairs = record["paired"]
        backup = pairs["bellman"]
        assert alpha is None or alpha == backup["alpha"]
        alpha = backup["alpha"]
        local = np.array(pairs["divergent"]["rows"])
        size = len(record["prompt"])
        offsets = np.asarray(pairs["offset"])
        physical = {row["row"]: row for row in pairs["rows"]}
        rewards = (record["plain"].numpy()[local] / pairs["delta"].numpy()[local] - offsets[local])
        np.testing.assert_allclose(rewards, rewards.round(), atol=2e-6, rtol=0.0)
        rewards = rewards.round()
        peer_advantage = record["plain"].reshape(-1, 8)
        peer_count = (peer_advantage > 0).sum(1)[local // 8].numpy() - rewards
        # Homogeneous groups have zero GRPO coefficients. Recover their common grade
        # from the two possible standardized advantages of the focal response.
        homogeneous = ~(peer_advantage != 0).any(1)[local // 8].numpy()
        peer_count[homogeneous] = 7 * rewards[homogeneous]
        assert np.all((peer_count >= 0) & (peer_count <= 7))
        status = alpha * (backup["targets"][:, 0] - backup["targets"][:, 1]).numpy()
        hidden = (1 - alpha) * (backup["initial_values"][:, 0] - backup["initial_values"][:, 1]).numpy()
        mask = np.array([[side["absorbed"] for side in physical[i + rank * size]["outcomes"]]
                         for i in local])
        result.append(pd.DataFrame(dict(row=local + rank * size,
            prompt_id=[record["prompt"][i] for i in local], factual_reward=rewards,
            peer_successes=peer_count, status_gap=status, hybrid_gap=status + hidden,
            factual_absorbed=mask[:, 0], fork_absorbed=mask[:, 1], dense_gap8=0.0)))
    return pd.concat(result, ignore_index=True), alpha


def main(source, root, output):
    policy = root / "sign/policy"
    screen = policy / "fast-reader-update"
    keys = [read_json(screen / f"readers/keys-s{seed}.json") for seed in range(4)]
    analysis = policy / "bellman-divergence/replication/assessment/results.json"
    canonical = set(read_json(analysis)["ordered_ids"])
    dev = set(read_json(screen / "coupled-solve/unseen-panel.json")["selected_prompt_ids"])
    confirm = set(read_json(screen / "coupled-solve/confirmation/panel.json")["selected_prompt_ids"])
    replay = {row["prompt_id"] for key in keys for row in key}
    total = read_inputs(source)
    training = total[~total.prompt_id.isin(canonical | dev | confirm | replay)]
    assert training.prompt_id.nunique() > 50
    projection, slope, raw_slope = fit_calibration(training)
    report = dict(
        training_pairs=len(training), training_questions=int(training.prompt_id.nunique()),
        training_keys=training.key.tolist(),
        exclusions=dict(canonical=len(canonical), development=len(dev),
                        confirmation=len(confirm), all_step_one_batches=len(replay)),
        projection=projection.tolist(), slope=slope, unconstrained_slope=raw_slope, seeds={}
    )
    for seed in (0, 1):
        batch, alpha = prepare_batch(root, seed)
        assert batch.row.is_unique
        assert all(keys[seed][int(row)].get("prompt_id") == prompt
                   for row, prompt in zip(batch.row, batch.prompt_id))
        x, hidden, _ = matrices(batch)
        residual = slope * (hidden - x @ projection)
        values = np.full((128, 2), 0.5)
        values[batch.row, 0] += residual / (2 * (1 - alpha))
        values[batch.row, 1] -= residual / (2 * (1 - alpha))
        np.testing.assert_allclose((1 - alpha) * np.diff(values[batch.row], axis=1)[:, 0],
                                   -residual, atol=1e-12, rtol=0)
        assert np.isfinite(values).all()
        encoded = json.dumps(dict(schema_version=1, seed=seed,
            definition="unblended_initial_values", values_NC=values.tolist(),
            endpoint_keys=keys[seed]), allow_nan=False) + "\n"
        (output / f"values-s{seed}.json").write_text(encoded)
        report["seeds"][str(seed)] = dict(eligible_rows=len(batch),
            raw_hidden_rms=float(np.mean(hidden ** 2) ** .5),
            applied_hidden_rms=float(np.mean(residual ** 2) ** .5),
            values_sha256=hashlib.sha256(encoded.encode()).hexdigest())
    (output / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    report.pop("training_keys")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.root, args.output)
