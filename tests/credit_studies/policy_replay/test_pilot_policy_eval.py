"""Check paired policy comparisons using synthetic answer draws and checkpoints with known changes in their weights.

P problems, D ordered draws per problem, R bootstrap resamples of problems."""

import hashlib
import json
from types import SimpleNamespace

from credit_studies.policy_replay.pilot_policy_eval import BUDGET, DRAWS, PROBLEMS, outcomes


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
