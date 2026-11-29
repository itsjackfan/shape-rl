"""Check paired policy comparisons using synthetic answer draws and checkpoints with known changes in their weights.

P problems, D ordered draws per problem, R bootstrap resamples of problems."""

import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from credit_studies.policy_replay.pilot_policy_eval import BUDGET, CAP, DRAWS, PROBLEMS, RESAMPLES, SEED, Evaluation, outcomes
from credit_studies.policy_replay.pilot_policy_eval import tensor_sums, weight_metrics, weights


def rows(gain=False):
    result = []
    for p in range(PROBLEMS):
        draws = []
        for d in range(DRAWS):
            correct = d == 0 or (gain and p % 2 == 0)
            draws.append(dict(success=float(correct), answer=str(int(correct)), box_start=4, length=10))
        result.append(dict(prompt_id=f"p{p}", group=2000 + p, seed=4000 + p, draws=draws))
    return result


def validation_digest(records):
    ids = [r["prompt_id"] for r in records]
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def evaluation(records):
    return Evaluation(records, validation_digest(records), CAP)


@pytest.fixture(scope="module")
def resample_RP():
    return np.random.default_rng(SEED).integers(PROBLEMS, size=(RESAMPLES, PROBLEMS))


def test_planted_problem_gain(resample_RP):
    plain, step = evaluation(rows()), evaluation(rows(gain=True))
    contrast = step.minus(plain, resample_RP)
    assert step.summary()["success_by_draw"] == [1, .5, .5, .5]
    assert contrast["difference_by_problem"] == [.75, 0] * 131
    assert contrast["mean_difference"] == .375
    low, high = contrast["ci95"]
    assert 0 < low < .375 < high
    # Half the problems improve on three of four draws, so the mean gain is (1/2)(3/4) = 0.375.
    gain_R = .75 * (resample_RP % 2 == 0).mean(axis=1)
    np.testing.assert_allclose([low, high], np.percentile(gain_R, [2.5, 97.5]))
    assert contrast["wrong_to_right"] == 393
    assert contrast["right_to_wrong"] == 0
    assert contrast["unchanged"] == contrast["same_answer_and_length"] == 655


@pytest.mark.parametrize("key", ["prompt_id", "seed", "group"])
def test_order_mismatch(key, resample_RP):
    records = rows()
    base = evaluation(records)
    records[0][key], records[1][key] = records[1][key], records[0][key]
    with pytest.raises(ValueError, match=key):
        evaluation(records).minus(base, resample_RP)


def test_validation_digest_and_draw_count():
    records = rows()
    with pytest.raises(ValueError, match="val_ids_sha256"):
        Evaluation(records, "wrong", CAP)
    records[0]["draws"].pop()
    with pytest.raises(ValueError, match="four draws"):
        evaluation(records)


def test_identical_inputs(resample_RP):
    policy = evaluation(rows())
    contrast = policy.minus(policy, resample_RP)
    assert contrast["difference_by_problem"] == [0] * PROBLEMS
    assert contrast["mean_difference"] == 0
    assert contrast["ci95"] == [0, 0]
    assert contrast["wrong_to_right"] == contrast["right_to_wrong"] == 0
    assert contrast["unchanged"] == contrast["same_answer_and_length"] == PROBLEMS * DRAWS


def test_missing_box_cap_and_changed_length(resample_RP):
    records = rows()
    records[0]["draws"][1].update(answer=None, length=CAP, box_start=CAP)
    base = evaluation(records)
    summary = base.summary()
    assert summary["mean_first_box_start"] == 4
    assert summary["draws_with_box"] == PROBLEMS * DRAWS - 1
    assert summary["cap_hits"] == 1
    records = rows()
    records[0]["draws"][1].update(answer=None, length=CAP, box_start=CAP)
    records[0]["draws"][0].update(success=0.0, answer="0")
    records[0]["draws"][2]["length"] += 1
    contrast = evaluation(records).minus(base, resample_RP)
    assert contrast["right_to_wrong"] == 1
    assert contrast["same_answer_and_length"] == PROBLEMS * DRAWS - 3


def wandb_config(folder):
    arm = folder.parents[1]
    return dict(output_root={"value": str(arm.parent.parent)}, exp={"value": arm.parent.name},
                ablation={"value": arm.name}, ckpt={"value": None if folder.name == "base" else folder.name},
                eval={"value": {"first_box_draws": 4, "temperature": 1}}, seed={"value": 0},
                model={"value": {"max_new_tokens": 16384}})


def save_evaluation(folder, records, reader_update):
    folder.mkdir(parents=True)
    reader = dict(checkpoint=f"update_{reader_update}.pt", val_ids_sha256=validation_digest(records))
    (folder / "reader_identity.json").write_text(json.dumps(reader))
    (folder / "outcomes.jsonl").write_text("\n".join(map(json.dumps, records)))
    run = folder.parents[1] / "wandb" / f"run-{folder.name}"
    config = run / "files" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(wandb_config(folder)))
    return config


def test_two_checkpoint_report(tmp_path):
    root = tmp_path / "ssl-diag"
    base = root / "smoke" / "eval" / "base"
    base_config = save_evaluation(base, rows(), 500)
    checkpoints = []
    logs = []
    for arm, update, gain in (("plain", 10, True), ("step", 10, False), ("plain", 17, False), ("step", 15, True)):
        checkpoint = root / arm / f"checkpoint-{update}"
        folder = root / arm / "eval" / checkpoint.name
        config = save_evaluation(folder, rows(gain), 1000)
        log = root / f"{arm}-eval-{update}.out"
        log.write_text(f"wandb: Run data is saved locally in {config.parents[1]}\n")
        checkpoint.mkdir()
        (checkpoint / "flops.json").write_text(json.dumps(dict(step=update, flops=update * 2.6e16)))
        checkpoints.append(folder)
        logs.append(log)

    report = outcomes(SimpleNamespace(base=base, base_config=base_config, base_smoke=False,
                                      checkpoints=checkpoints, checkpoint_sources=logs))
    early, end = (report["stages"][key] for key in ("update_10", "endpoint"))
    for stage, gains in ((early, (.375, 0., -.375)), (end, (0., .375, .375))):
        contrasts = {name: row["mean_difference"] for name, row in stage["contrasts"].items()}
        assert contrasts == dict(zip(("plain - base", "step - base", "step - plain"), gains))
    assert end["policies"]["plain"]["step"] == 17
    assert end["policies"]["step"]["overshoot_flops"] == 15 * 2.6e16 - BUDGET


@pytest.mark.parametrize("group, field, wrong", [("eval", "temperature", 0.7), ("model", "max_new_tokens", 8192),
                                                 ("eval", "first_box_draws", 2), ("seed", None, 1)])
def test_reject_nonpilot_settings(tmp_path, group, field, wrong):
    folder = tmp_path / "ssl-diag/plain/eval/checkpoint-10"
    cfg = wandb_config(folder)
    if field is None:
        cfg[group]["value"] = wrong
    else:
        cfg[group]["value"][field] = wrong
    source = tmp_path / "config.yaml"
    source.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=f"expected .*{field or group}="):
        Evaluation.read(folder, source)


def test_reject_unrelated_or_missing_evaluation_config(tmp_path):
    folder = tmp_path / "ssl-diag/plain/eval/checkpoint-10"
    source = tmp_path / "config.yaml"
    source.write_text(json.dumps(wandb_config(folder.with_name("checkpoint-17"))))
    with pytest.raises(ValueError, match="describes .*checkpoint-17, expected .*checkpoint-10"):
        Evaluation.read(folder, source)
    log = tmp_path / "plain-eval-123.out"
    log.write_text("wandb: setting up run\n")
    with pytest.raises(ValueError, match="expected one W&B run directory"):
        Evaluation.read(folder, log)
    log.write_text(f"wandb: Run data is saved locally in {tmp_path}/missing\n")
    with pytest.raises(ValueError, match="cannot verify .*missing/files/config.yaml"):
        Evaluation.read(folder, log)


def test_weight_change_from_rounded_base():
    import torch

    base = torch.tensor([256.4, 0.501])
    plain = base.bfloat16()
    step = torch.tensor([0.25, 0.5], dtype=torch.bfloat16)
    metrics = weight_metrics(tensor_sums(base, plain, step))
    assert metrics["plain"]["relative_change"] == metrics["plain"]["changed_bf16_share"] == 0
    assert metrics["step"]["relative_change"] == pytest.approx(255.75 / math.hypot(256., .5), rel=1e-12)
    assert metrics["step"]["changed_bf16_share"] == .5
    assert metrics["change_cosine"] is None
    with pytest.raises(ValueError, match="arm dtypes differ"):
        tensor_sums(base, plain.float(), step)


def test_unequal_weight_updates_require_endpoints(tmp_path):
    args = SimpleNamespace(base=tmp_path / "base", plain=tmp_path / "plain/checkpoint-17",
                           step=tmp_path / "step/checkpoint-15", endpoints=False)
    for path in (args.base, args.plain, args.step):
        path.mkdir(parents=True)
        (path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    for checkpoint, update in ((args.plain, 17), (args.step, 15)):
        (checkpoint / "flops.json").write_text(json.dumps(dict(step=update, flops=update * 2.6e16)))
    with pytest.raises(ValueError, match="expected update 17, got 15"):
        weights(args)
    args.endpoints = True
    costs = weights(args)["checkpoints"]
    assert [(costs[arm]["step"], costs[arm]["flops"]) for arm in ("plain", "step")] == [
        (17, 17 * 2.6e16), (15, 15 * 2.6e16)]
