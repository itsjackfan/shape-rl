"""Tests whether the frozen score adds independent branch information beyond GRPO inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_inputs(source):
    rows = pd.read_parquet(source / "paired-results.parquet")
    columns = ["key", "factual_reward", "peer_successes", "factual_absorbed",
               "fork_absorbed", "offset"]
    info = pd.read_parquet(source / "inventory.parquet", columns=columns)
    rows = rows.merge(info, on="key", how="left", validate="one_to_one")
    assert len(rows) == 790 and not rows[columns].isna().any().any()
    np.testing.assert_allclose(rows.ordinary_implied, rows.factual_reward + rows.offset)
    np.testing.assert_allclose(rows.dense_gap8, (rows.dense_gap_half_a + rows.dense_gap_half_b) / 2)
    return rows


def matrices(rows):
    """Only signals available on the paired actor rollout."""
    base = np.column_stack((
        np.ones(len(rows)),
        rows.factual_reward,
        rows.peer_successes / 7,
        rows.status_gap,
        rows.factual_absorbed,
        rows.fork_absorbed,
    )).astype(float)
    hidden = (rows.hybrid_gap - rows.status_gap).to_numpy()
    truth = rows.dense_gap8.to_numpy()
    return base, hidden, truth


def crossfit(rows, fold_ids):
    """Residualize the score against the baseline in separate question folds."""
    base, hidden, truth = matrices(rows)
    baseline = np.empty(len(rows))
    predicted = np.empty(len(rows))
    innovation = np.empty(len(rows))
    projections = []
    for fold in sorted(np.unique(fold_ids)):
        test = fold_ids == fold
        train = ~test
        assert set(rows.prompt_id[train]).isdisjoint(rows.prompt_id[test])
        per_question = rows.loc[train].groupby("prompt_id").key.transform("size")
        weight = np.sqrt(1.0 / per_question.to_numpy())
        design = base[train] * weight[:, None]
        fit = np.linalg.lstsq(design, truth[train] * weight, rcond=None)[0]
        projection = np.linalg.lstsq(design, hidden[train] * weight, rcond=None)[0]
        residual = hidden[train] - base[train] @ projection
        energy = np.dot(weight * residual, weight * residual)
        assert energy > 0
        slope = np.dot(weight * residual, weight * (truth[train] - base[train] @ fit)) / energy
        baseline[test] = np.clip(base[test] @ fit, -1.0, 1.0)
        innovation[test] = max(0.0, slope) * (hidden[test] - base[test] @ projection)
        predicted[test] = np.clip(base[test] @ fit + innovation[test], -1.0, 1.0)
        projections.append(dict(fold=int(fold), train_questions=int(rows.prompt_id[train].nunique()),
                                test_questions=int(rows.prompt_id[test].nunique()),
                                unconstrained_slope=float(slope)))
    return baseline, predicted, innovation, projections


def summarize(rows, columns, rng):
    """Question bootstrap shared by the two fixed trajectory seeds."""
    if rows.empty:
        return dict(pairs=0, questions=0)
    table = rows.groupby(["prompt_id", "seed"])[columns].mean().unstack("seed")
    by_seed = [table.loc[:, (slice(None), seed)].to_numpy()
               for seed in sorted(rows.seed.unique())]
    values = np.stack(by_seed, axis=1)
    mean = np.nanmean(np.nanmean(values, axis=0), axis=0)
    draws = []
    while sum(len(x) for x in draws) < 10000:
        index = rng.integers(len(values), size=(500, len(values)))
        sample = values[index]
        present = np.isfinite(sample)
        denom = present.sum(axis=1)
        totals = np.divide(np.nansum(sample, axis=1), denom,
                           where=denom > 0, out=np.full(denom.shape, np.nan))
        draws.append(np.nanmean(totals, axis=1))
    low, high = np.nanquantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    metric = {name: list(map(float, bounds)) for name, bounds in zip(columns, zip(mean, low, high))}
    return dict(pairs=len(rows), questions=len(table), metrics=metric)


def main(source, output):
    rows = read_inputs(source)
    questions = np.sort(rows.prompt_id.unique())
    fold_map = {prompt: i % 5 for i, prompt in enumerate(np.random.default_rng(54831).permutation(questions))}
    rows["fold"] = rows.prompt_id.map(fold_map)
    baseline, reader, innovation, folds = crossfit(rows, rows.fold.to_numpy())
    y = rows.dense_gap8.to_numpy()
    score = lambda value: 50 * np.sign(value) * y
    rows["ordinary_pp"] = score(rows.ordinary_implied)
    rows["status_pp"] = score(rows.status_gap)
    rows["frozen_combo_pp"] = score(rows.hybrid_gap)
    rows["calibrated_base_pp"] = score(baseline)
    rows["calibrated_reader_pp"] = score(reader)
    rows["frozen_vs_ordinary_pp"] = rows.frozen_combo_pp - rows.ordinary_pp
    rows["frozen_vs_status_pp"] = rows.frozen_combo_pp - rows.status_pp
    rows["reader_delta_pp"] = rows.calibrated_reader_pp - rows.calibrated_base_pp
    rows["reader_mse_reduction"] = (baseline - y) ** 2 - (reader - y) ** 2
    rows["reader_switch"] = (np.sign(reader) != np.sign(baseline)).astype(float)
    deployed = rows.status_gap.to_numpy() + innovation
    rows["deployed_vs_status_pp"] = score(deployed) - rows.status_pp
    rows["deployed_vs_raw_pp"] = score(deployed) - rows.frozen_combo_pp
    rows["remaining_gap_energy"] = (rows.dense_gap_half_a - baseline) * (rows.dense_gap_half_b - baseline)
    rows["remaining_gap_gain"] = 2 * innovation * (y - baseline) - innovation ** 2

    columns = ["ordinary_pp", "status_pp", "frozen_combo_pp", "calibrated_base_pp",
               "calibrated_reader_pp", "frozen_vs_ordinary_pp", "frozen_vs_status_pp",
               "reader_delta_pp", "reader_mse_reduction", "reader_switch",
               "deployed_vs_status_pp", "deployed_vs_raw_pp", "remaining_gap_energy",
               "remaining_gap_gain"]
    rng = np.random.default_rng(256761)
    results = {name: summarize(rows[mask], columns, rng) for name, mask in {
        "all": rows.step.ge(1),
        "outside_prior_development": ~rows.prior_development,
        "both_live_at_2304": rows.both_live,
        "initial_update": rows.step.eq(1),
        "later_updates": rows.step.gt(1),
        "factual_success": rows.factual_reward.eq(1),
        "factual_failure": rows.factual_reward.eq(0),
    }.items()}
    hashlib_digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(scope="Family-cross-fitted calibration on exact-recoverable dense-actor fork pairs.",
                  unit="Gain over fair sibling choice in percentage points. Intervals resample questions.",
                  target="Eight independent native continuations per child at token 768.",
                  folds=folds, panels=results,
                  inputs={name: hashlib_digest(source / name) for name in
                          ("paired-results.parquet", "inventory.parquet")})
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, panel in results.items():
        metrics = panel["metrics"]
        print(name, panel["pairs"], panel["questions"],
              {k: [round(v, 4) for v in metrics[k]] for k in
               ("ordinary_pp", "frozen_vs_ordinary_pp", "frozen_vs_status_pp",
                "reader_delta_pp", "reader_mse_reduction", "reader_switch")})
    print(folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
