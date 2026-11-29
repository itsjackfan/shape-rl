"""Test policy training with prefix values estimated by sampling continuations from a response cut at a token position.
N counts all tries (sampled responses), n local tries, T completion tokens, and C draws per prefix."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate

from shape_rl.advantage import SampledStep, group_relative
from shape_rl.branches import point_seed
from shape_rl.rewards import FirstBoxCorrectness
from shape_rl.train import grpo_kwargs
from shape_rl.trainer import ShapeTrainer


def test_sampled_comparison_uses_fixed_updates_and_pilot_split(cfg_factory):
    settings = ["objective.estimator.rule=td", "objective.estimator.n=4", "objective.estimator.grid=512",
                "objective.estimator.branch_seed=4321", "objective.estimator.weight=1"]
    cfg = cfg_factory(overrides=["+pilot=sampled", "train.max_steps=16", "objective.estimator.diagnostic_updates=[1,16]", *settings])
    evaluate = cfg_factory("eval", overrides=["+pilot=sampled_eval", *settings])
    args = grpo_kwargs(cfg)
    assert isinstance(instantiate(cfg.objective.estimator), SampledStep)
    assert (args["max_steps"], args["save_steps"], args["save_only_model"]) == (16, 16, True)
    assert args["per_device_train_batch_size"] * args["gradient_accumulation_steps"] * 2 == 16 * 8
    assert all(v is None for v in cfg.budget.values())
    assert cfg.data.train.answer_diverse.reader_checkpoint == evaluate.data.train.answer_diverse.reader_checkpoint
    assert cfg.train_ids_sha256 == evaluate.train_ids_sha256 and cfg.val_ids_sha256 == evaluate.val_ids_sha256
    assert evaluate.eval.first_box_draws == 4 and not evaluate.eval.delete_evaluated
    assert not cfg.objective.estimator.sample_flat_groups
    assert cfg.objective.estimator.boundary_rule == evaluate.objective.estimator.boundary_rule == "paragraph"
    assert (cfg.objective.estimator.target, cfg.objective.estimator.window) == (1024, 256)
    assert cfg_factory(overrides=["objective=sampled_credit"]).objective.estimator.boundary_rule == "fixed"


def engine(requests, suffix, finish=lambda j: "stop"):
    """Record requests and reverse each prompt's draws so the caller must restore their order."""
    def generate(prompts, sampling_params, use_tqdm):
        outputs = []
        for prompt, params in zip(prompts, sampling_params, strict=True):
            requests.append((prompt["prompt_token_ids"], params))
            draws = [SimpleNamespace(index=j, token_ids=suffix(j), finish_reason=finish(j)) for j in range(params.n)]
            outputs.append(SimpleNamespace(outputs=list(reversed(draws))))
        return outputs

    return SimpleNamespace(mode="colocate", tensor_parallel_size=1, enable_sleep_mode=False, temperature=.9,
                           repetition_penalty=1., top_k=-1, top_p=1., min_p=0., generation_kwargs={"top_p": .8},
                           max_completion_length=7, llm=SimpleNamespace(generate=generate))


@pytest.mark.parametrize("schedule", [3, [1, 1], [0], [5], [True], [1.5], ["2"]])
def test_invalid_diagnostic_schedule_fails_at_construction(schedule):
    with pytest.raises(ValueError, match=r"diagnostic_updates.*distinct integers.*max_steps=4"):
        SampledStep("td", 1., 2, 512, 71, False, diagnostic_updates=schedule, max_steps=4)


@pytest.mark.parametrize("rule", ["td", "conserved"])
def test_sampled_plain_bypasses_generation(rule):
    rewards_N = torch.tensor([1., 0., 1., 1.])
    plain_n = group_relative(rewards_N, 4)[1:3]
    mask_nT = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    obs = dict(plain=plain_n, completion_mask=mask_nT, boxes=[(2, 3, "2"), (2, 2, None)], try_weights=torch.ones(2))
    adv = SampledStep(rule, 0, 4, 2, 19, False)(rewards_N, 4, slice(1, 3), obs)
    expected = plain_n[:, None] * mask_nT
    assert torch.equal(adv.view(torch.int32), expected.view(torch.int32))


def test_branch_generation_routes_policy_ids_and_grades_joined_completion(monkeypatch, tmp_path):
    from shape_rl import rewards

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    requests = []
    # Token ID 2 opens a box. The continuation supplies its answer and closing brace.
    pieces = {1: "a", 2: "\\boxed{", 3: "7}", 4: "9}", 5: "\\boxed{9}", 6: "bad "}
    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.stops = set()
    grader.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[i] for i in ids))
    monkeypatch.setattr(rewards, "answer_matches", lambda gold, argument: gold == argument)
    # Without a continuation, the first complete box starts at token offset 4.
    ids = torch.tensor([[1, 2, 6, 6, 5, 1, 1]])
    boxes = grader.boundaries(ids.tolist())
    assert boxes == [(4, 5, "9")]
    rewards_N = torch.tensor([0., 1.])
    sample = SampledStep("td", 1., 4, 2, 71, False)
    out = dict(prompt_ids=torch.tensor([[0, 31]]), prompt_mask=torch.tensor([[0, 1]]), completion_ids=ids,
               completion_mask=torch.ones_like(ids), tool_mask=torch.tensor([[1, 1, 1, 1, 1, 0, 0]]),
               advantages=group_relative(rewards_N, 2)[:1], importance_sampling_ratio=torch.ones(1, 1))
    trainer = SimpleNamespace(
        estimator=sample, first_box=grader,
        num_generations=2, sampled_credit=True, _capture=None, diag={},
        vllm_generation=engine(requests, lambda j: [3 if j < 3 else 4, 5]), args=SimpleNamespace(seed=5, output_dir=tmp_path),
        state=SimpleNamespace(global_step=3), _logs={"advantages": []}, _metrics={"train": defaultdict(list)},
        accelerator=SimpleNamespace(process_index=0, num_processes=2, device="cpu", gather=lambda x: x),
        flop_model=SimpleNamespace(forward=lambda lengths: float(lengths.sum())),
        _gen_lengths_n=torch.tensor([ids.shape[1]]),
    )
    inputs = [{"answer": "7", "prompt_id": "p", "first_box": boxes[0]}]
    adv_nT = ShapeTrainer._estimate(trainer, "train", out, rewards_N, inputs)
    [(prompt, params)] = requests
    assert prompt == [31, 1, 2]
    assert (params.max_tokens, params.temperature, params.top_p, params.n, params.detokenize) == (5, .9, .8, 4, False)
    assert params.seed == point_seed(71, 5, 3, 0, 2)
    seeds = {point_seed(*key) for key in [(71, 5, 3, 0, 2), (71, 6, 3, 0, 2), (71, 5, 4, 0, 2), (71, 5, 3, 1, 2),
                                          (72, 5, 3, 0, 2)]}
    assert len(seeds) == 5
    # Three of four continuations succeed. The value rises from the group mean .5 to .75, then falls to reward zero.
    expected = torch.tensor([[.25, .25, -.75, -.75, -.75, 0., 0.]]) / (rewards_N.std() + 1e-4)
    torch.testing.assert_close(adv_nT, expected)
    assert (sample.metrics["sampled_points"], sample.metrics["branch_draws"], sample.metrics["branch_tokens"]) == (1, 4, 8)


def test_flat_groups_draw_only_when_switched_on_and_keep_credit_and_metric_names(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    rewards_N = torch.tensor([0., 1., 1., 1.])  # Both tries in the second group earn the same reward.
    ids = torch.ones(4, 5, dtype=torch.long)
    obs = dict(prompt_ids=torch.arange(10, 14)[:, None], prompt_mask=torch.ones(4, 1), completion_ids=ids,
               completion_mask=torch.ones_like(ids), boxes=[(5, 5, None)] * 4, plain=group_relative(rewards_N, 2),
               try_weights=torch.ones(4), answers=["7"] * 4, step=0, training_seed=0,
               completion_lengths=torch.full((4,), 5), first_box_grader=SimpleNamespace(stops=set(), grade_ids=lambda ids, answer: [1.] * len(ids)),
               output_dir=tmp_path, rank=0, flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    runs = {}
    for weight, switch in ((1., False), (1., True), (0., False)):
        requests = []
        estimator = SampledStep("td", weight, 2, 2, 3, switch)
        adv_nT = estimator(rewards_N, 2, slice(0, 4), dict(obs, generation=engine(requests, lambda j: [9])))
        runs[weight, switch] = adv_nT, estimator.metrics, {prompt[0] for prompt, _ in requests}
    (skip, skip_metrics, skip_rows), (every, every_metrics, every_rows), (plain, plain_metrics, _) = runs.values()
    assert (skip_rows, every_rows) == ({10, 11}, {10, 11, 12, 13})
    assert torch.equal(skip, every)
    assert torch.equal(plain, obs["plain"][:, None] * obs["completion_mask"])
    assert (skip_metrics["grid_points"], skip_metrics["sampled_points"], skip_metrics["branch_draws"]) == (8, 4, 8)
    assert skip_metrics["sampled_grid_points"] == skip_metrics["nonflat_grid_points"] == 4
    assert skip_metrics["rank_0/branch_draws"] == 8
    assert every_metrics["sampled_points"] == 8
    assert not any(key.startswith("own_residual/") for key in plain_metrics)
    assert "split_half/nonflat_groups/early_pearson" in skip_metrics
    assert "split_half/all_groups/early_pearson" in every_metrics
    assert "own_residual/fixed_512/mean" in skip_metrics


@pytest.mark.parametrize("pieces", [
    ["text ", r"\bo", "xed{", "3}", " tail ", r"\boxed{4}"],
    ["text ", r"\boxed{3"],
    [r"\boxed{}", " text"],
    [r"\boxed{}", " then ", r"\boxed{", "3}", " tail"],
    [r"\boxed{ }", r" \boxed 3.", " tail"],
    [r"\boxed{\frac{1}", "{2}}", r" \boxed{3}"],
    ["no box at all"],
])
def test_one_decode_grade_equals_first_box_reward(monkeypatch, pieces):
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "".join(pieces[i] for i in ids)

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: Tokenizer())
    monkeypatch.setattr("shape_rl.rewards.stop_ids", lambda *args: {len(pieces) - 1})
    reward = FirstBoxCorrectness("test")
    ids = [list(range(len(pieces))), list(range(len(pieces) - 1))]
    for gold in ("3", "4", r"\frac{1}{2}"):
        assert reward.grade_ids(ids, [gold] * 2) == reward(ids, [gold] * 2)


def test_one_decode_grade_equals_first_box_reward_on_qwen_tokens():
    from huggingface_hub import try_to_load_from_cache

    tokenizer_file = try_to_load_from_cache("Qwen/Qwen3.5-4B", "tokenizer.json")
    if not isinstance(tokenizer_file, str):
        pytest.skip("Qwen3.5-4B tokenizer is not cached")
    reward = FirstBoxCorrectness(str(Path(tokenizer_file).parent))
    tok = reward.tokenizer
    texts = [r"so \boxed{3}.", r"\boxed{} then \boxed{3} and \boxed{4}", r"open \boxed{3", r"Answer: \boxed 𝜋 tail",
             "no box", r"\boxed{\frac{1}{2}} then \boxed{3}", r"\boxed{ } \boxed 3.", r"\boxed{𝜋}"]
    ids = [tok.encode(text, add_special_tokens=False) for text in texts]
    ids += [row + [stop] for row in ids for stop in reward.stops] + [row[:-1] for row in ids]
    for gold in ("3", "𝜋", r"\frac{1}{2}"):
        assert reward.grade_ids(ids, [gold] * len(ids)) == reward(ids, [gold] * len(ids))


def weight_check_trainer():
    from contextlib import nullcontext

    trainer_weight = torch.nn.Parameter(torch.full((2, 4096), .1234))
    engine_weight = torch.nn.Parameter(trainer_weight.detach().to(torch.bfloat16).clone())
    suffix = "layers.0.mlp.down_proj.weight"
    engine_model = SimpleNamespace(named_parameters=lambda: [(f"model.{suffix}", engine_weight)])
    runner = SimpleNamespace(model=engine_model)
    executor = SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner))
    generation = SimpleNamespace(
        mode="colocate", tensor_parallel_size=1, enable_sleep_mode=False,
        model=SimpleNamespace(named_parameters=lambda: [(f"model.language_model.{suffix}", trainer_weight)]),
        llm=SimpleNamespace(llm_engine=SimpleNamespace(model_executor=executor)),
        _dist=SimpleNamespace(gather_params=lambda params: nullcontext()),
    )
    logs = []
    trainer = ShapeTrainer.__new__(ShapeTrainer)
    trainer.__dict__.update(
        vllm_generation=generation, model=SimpleNamespace(training=True),
        accelerator=SimpleNamespace(device="cpu", gather=lambda x: x, is_main_process=False),
        _metrics={"train": defaultdict(list)}, diag={}, log_completions=False,
        state=SimpleNamespace(epoch=None, global_step=0, log_history=logs),
        args=SimpleNamespace(include_num_input_tokens_seen="no"), control=None,
        callback_handler=SimpleNamespace(on_log=lambda *args: None),
    )
    return trainer, trainer_weight, engine_weight, logs


def test_engine_weight_check_compares_engine_dtype_and_first_load():
    trainer, source, loaded, logs = weight_check_trainer()
    ShapeTrainer._check_sampled_engine_weights(trainer)
    trainer.log({})
    with torch.no_grad():
        source[0] += .01
        loaded.copy_(source)
    ShapeTrainer._check_sampled_engine_weights(trainer)
    trainer.log({})
    assert [row["engine_weights/rank_0/matches_trainer"] for row in logs] == [1., 1.]
    assert [row["engine_weights/rank_0/changed_from_first"] for row in logs] == [0., 1.]
    assert [row["engine_weights/rank_0/max_abs_error"] for row in logs] == [0., 0.]


@pytest.mark.parametrize("failure", ["stale", "changed_but_wrong", "unchanged", "remote_stale"])
def test_engine_weight_check_fails_with_rank_evidence(failure):
    trainer, source, loaded, logs = weight_check_trainer()
    ShapeTrainer._check_sampled_engine_weights(trainer)
    with torch.no_grad():
        if failure != "unchanged":
            source[0] += .01
        if failure == "changed_but_wrong":
            loaded[0] -= .01
        if failure == "remote_stale":
            loaded.copy_(source)
            trainer.accelerator.gather = lambda row: torch.cat((row, row.new_tensor([[0., 0., .01, 2.]])))
    with pytest.raises(RuntimeError, match="stale or mismatched engine weights after load 2"):
        ShapeTrainer._check_sampled_engine_weights(trainer)
    rank = 1 if failure == "remote_stale" else 0
    assert logs[-1][f"engine_weights/rank_{rank}/changed_from_first"] == (failure == "changed_but_wrong")
    assert logs[-1][f"engine_weights/rank_{rank}/matches_trainer"] == (failure == "unchanged")
    assert logs[-1][f"engine_weights/rank_{rank}/load"] == 2.


def test_generation_checks_first_two_engine_loads(monkeypatch):
    from trl import GRPOTrainer

    trainer, source, loaded, _ = weight_check_trainer()
    trainer.sampled_credit, trainer.use_vllm, trainer.first_box = True, True, None
    trainer._last_loaded_step = -1

    def generate(self, prompts):
        self._last_loaded_step = self.state.global_step
        return prompts

    monkeypatch.setattr(GRPOTrainer, "_generate", generate)
    # ShapeTrainer's zero-argument super requires an actual instance.
    instance = ShapeTrainer.__new__(ShapeTrainer)
    instance.__dict__.update(trainer.__dict__)
    assert instance._generate(["prompt"]) == ["prompt"]
    with torch.no_grad():
        source[0] += .01
    assert instance._generate(["prompt"]) == ["prompt"]
    instance.state.global_step = 1
    with pytest.raises(RuntimeError, match="stale or mismatched engine weights after load 2"):
        instance._generate(["prompt"])
    with torch.no_grad():
        loaded.copy_(source)
    # A new training step triggers the next weight load.
    instance.state.global_step = 2
    assert instance._generate(["prompt"]) == ["prompt"]
    with torch.no_grad():
        source[0] += .01
    instance.state.global_step = 3
    assert instance._generate(["prompt"]) == ["prompt"]


def test_diagnostic_eligibility_uses_only_fixed_prefix():
    from shape_rl.branches import diagnostic_eligible

    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.stops = {0}
    pieces = {1: "a", 2: r"\boxed{", 3: "7}", 4: r"\boxed{7}"}
    grader.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[i] for i in ids))
    prefix = [1] * 512
    assert diagnostic_eligible(prefix + [4], grader, 1024)
    assert diagnostic_eligible(prefix + [1] * 100 + [4], grader, 1024)
    assert diagnostic_eligible([1] * 511 + [2, 3], grader, 1024)
    assert not diagnostic_eligible([1] * 511, grader, 1024)
    assert not diagnostic_eligible([1] * 511 + [0], grader, 1024)
    assert not diagnostic_eligible([1] * 511 + [4], grader, 1024)
    assert not diagnostic_eligible(prefix, grader, 512)


@pytest.mark.parametrize("positions, points, counts_expected", [
    ([512, 1024], [(10, 512), (10, 1024), (11, 512), (12, 512)], (2, 3, 2, 4, 16)),
    ([600, 1000], [(10, 512), (10, 600), (10, 1000), (11, 512), (12, 512)], (2, 3, 3, 5, 20)),
])
def test_diagnostic_reuses_credit_draws_and_keeps_extra_points_out_of_credit(
    monkeypatch, positions, points, counts_expected,
):
    from shape_rl.branches import sample_values

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    requests = []
    generation = engine(requests, lambda j: [j % 2])
    generation.max_completion_length = 2048
    grader = SimpleNamespace(stops={1}, boundaries=lambda rows: [(len(row), len(row), None) for row in rows],
                             grade_ids=lambda rows, answers: [float(row[-1]) for row in rows],
                             tokenizer=SimpleNamespace(decode=lambda ids, **kw: "x" * len(ids)))
    obs = dict(prompt_ids=torch.tensor([[10], [11], [12]]), prompt_mask=torch.ones(3, 1),
               completion_ids=torch.full((3, 1200), 2), completion_lengths=torch.full((3,), 1200),
               boxes=[(1200, 1200, None), (512, 513, "1"), (1200, 1200, None)], first_box_grader=grader,
               answers=["1"] * 3, training_seed=0, step=0, flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    obs["completion_ids"][:, -1] = 1
    obs.update(generation=generation, prompt_keys=["p", "p", "q"], rank=0)
    halves, records, counts, _ = sample_values(obs, 0, [True, True, False], [positions, [], positions], 4, 71,
                                               True, [1., 1., 1.])
    assert counts[:5] == counts_expected
    assert [(row[0], len(row) - 1) for row, _ in requests] == points
    assert halves == ([dict.fromkeys(positions, .5), {}, {}], [dict.fromkeys(positions, .5), {}, {}])
    assert [row["global_row"] for row in records] == [0, 1, 2]


@pytest.mark.parametrize("boundary_rule", ["paragraph", "line"])
def test_text_credit_skips_open_displays_fragments_and_box_boundary(monkeypatch, boundary_rule, byte_tokens):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    # Each character is one token. A newline inside displayed math cannot end a span.
    text = "aa\n\n\\[\nbb\n\n\\]\n\ncc\n\ntail"
    texts = [text[:19] + r"\boxed{1}" + "tail", "aaa", text[:19], text]
    pieces = list(dict.fromkeys("".join(texts)))
    tokenizer, tokens = byte_tokens(pieces)
    vocab = dict(zip(pieces, tokens))
    rows = [[vocab[c] for c in row] for row in texts]
    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.stops = set()
    grader.tokenizer = tokenizer
    boxes = grader.boundaries(rows)
    assert boxes == [(19, 28, "1"), (3, 3, None), (19, 19, None), (23, 23, None)]
    lengths = [len(row) for row in rows]
    ids = torch.tensor([row + [0] * (max(lengths) - len(row)) for row in rows])
    mask = torch.arange(ids.shape[1])[None] < torch.tensor([box[1] for box in boxes])[:, None]
    rewards = torch.tensor([1., 0., 0., 0.])
    requests = []
    generation = engine(requests, lambda j: [1])
    generation.max_completion_length = 64
    obs = dict(prompt_ids=torch.arange(10, 14)[:, None], prompt_mask=torch.ones(4, 1),
               completion_ids=ids, completion_mask=mask, completion_lengths=torch.tensor(lengths),
               boxes=boxes,
               plain=group_relative(rewards, 4), try_weights=torch.ones(4), answers=["1"] * 4,
               training_seed=5, step=3, first_box_grader=grader, generation=generation,
               flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    sample = SampledStep("td", 1., 4, 512, 71, False, boundary_rule=boundary_rule, target=4, window=2,
                         diagnostic_updates=[])
    sample(rewards, 4, slice(0, 4), obs)
    expected = [4, 14, 19] if boundary_rule == "paragraph" else [4, 14, 18]
    wanted = [(10, t) for t in expected if t < 19]
    wanted += [(12, t) for t in expected if t < 19] + [(13, t) for t in expected]
    assert [(row[0], len(row) - 1) for row, _ in requests] == wanted
    assert [params.max_tokens for _, params in requests] == [64 - t for _, t in wanted]
    points = 7 if boundary_rule == "paragraph" else 9
    assert sample.metrics["grid_points"] == sample.metrics["nonflat_grid_points"] == points
    assert sample.metrics["sampled_grid_points"] == sample.metrics["sampled_points"] == points
    assert sample.metrics["branch_draws"] == 4 * points


def test_schedule_pairs_original_ids_with_ordered_restarts_and_reports_each_mismatch(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr("shape_rl.rewards.answer_matches", lambda gold, argument: gold == argument)
    pieces = {0: "<stop>", 1: "a", 2: r"\boxed{7}", 3: r"\boxed{9}"}
    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.stops = {0}
    grader.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[i] for i in ids))
    prefix = [1] * 512
    rows = [prefix + [2, 0], prefix + [1, 1], prefix + [1]]
    requests = []
    generation = engine(requests, lambda j: [2, 0] if j == 0 else [3, 1],
                        finish=lambda j: "stop" if j == 0 else "abort")
    generation.max_completion_length = 514
    # Rank 1 starts midway through a prompt group. Its last two tries share a prompt and reward.
    rewards = torch.tensor([1., 0., 1., 0., 1., 1.])
    local = slice(3, 6)
    obs = dict(rank=1, output_dir=tmp_path, generation=generation, first_box_grader=grader, answers=["7"] * 3,
               prompt_ids=torch.tensor([[5], [6], [6]]), prompt_mask=torch.ones(3, 1), prompt_keys=["A", "B", "B"],
               completion_ids=torch.tensor([*rows[:2], rows[2] + [2]]), completion_lengths=torch.tensor([514, 514, 513]),
               completion_mask=torch.ones(3, 514), boxes=grader.boundaries(rows), plain=group_relative(rewards, 2)[local],
               try_weights=torch.ones(3), flop_model=SimpleNamespace(forward=lambda lengths: 0.), training_seed=0)
    sample = SampledStep("td", 1., 2, 1024, 71, False, diagnostic_updates=[3], max_steps=4)
    sample(rewards, 2, local, dict(obs, step=2))
    path = tmp_path / "calibration/update_00003_rank_1.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["attempt_id"] for r in records} == {"slurm/101/2"}
    assert [(r["update"], r["rank"], r["global_row"], r["prompt_id"], r["trainer_reward"]) for r in records] == [
        (3, 1, 3, "A", 0.), (3, 1, 4, "B", 1.), (3, 1, 5, "B", 1.)]
    def outcome(score, length, box, reason):
        return dict(score=score, total_length=length, has_box=box, finish_reason=reason)
    assert [r["original"] for r in records] == [
        outcome(1., 514, True, "stop"), outcome(0., 514, False, "length"), outcome(0., 513, False, "unknown")]
    assert all(r["draws"] == [outcome(1., 514, True, "stop"), outcome(0., 514, True, "unknown")] for r in records)
    assert "GRADER MISMATCH on global rows [3, 4, 5]" in capsys.readouterr().err
    metric = "own_residual/fixed_512/"
    for name, expected in dict(trainer_minus_original=1/3, trainer_minus_original_standard_error=8/9,
                               original_minus_restarts=-1/6, original_minus_restarts_standard_error=4/9,
                               grader_mismatches=3, unknown_finish_reasons=4, groups=2, prefixes=3).items():
        assert sample.metrics[metric + name] == pytest.approx(expected)
    assert len(requests) == 3
    requests.clear()
    sample(rewards, 2, local, dict(obs, step=3))
    assert not requests and list(path.parent.iterdir()) == [path]
    assert sample.metrics["diagnostic_points"] == 0 and not any(k.startswith(metric) for k in sample.metrics)


def test_diagnostic_on_and_off_preserve_credit_requests_seeds_and_coefficients(monkeypatch, tmp_path):
    import psutil

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    requests = []
    generation = engine(requests, lambda j: [0])
    generation.max_completion_length = 701
    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.stops = {0}
    grader.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "x" * len(ids))
    # The grader accepts continuations from positions 300 and 512 and rejects those from 600.
    grader.grade_ids = lambda rows, answers: [float(len(row) < 600) for row in rows]
    ids = torch.ones(1, 701, dtype=torch.long)
    rewards = torch.tensor([0., 1.])
    obs = dict(rank=0, output_dir=tmp_path, generation=generation, first_box_grader=grader, answers=["1"],
               prompt_ids=torch.tensor([[12]]), prompt_mask=torch.ones(1, 1), prompt_keys=["A"],
               completion_ids=ids, completion_lengths=torch.tensor([701]), completion_mask=torch.ones_like(ids),
               boxes=grader.boundaries(ids.tolist()), plain=group_relative(rewards, 2)[:1], try_weights=torch.ones(1),
               flop_model=SimpleNamespace(forward=lambda lengths: 0.), training_seed=0, step=0)

    def run(schedule):
        requests.clear()
        estimator = SampledStep("td", 1., 2, 300, 71, False, diagnostic_updates=schedule, max_steps=1)
        coefficients = estimator(rewards, 2, slice(0, 1), obs)
        return coefficients, list(requests)

    off, credit = run([])
    on, combined = run([1])
    assert [len(ids) - 1 for ids, _ in combined] == [300, 512, 600]
    assert credit == [combined[0], combined[2]]
    assert [p.seed for _, p in credit] == [point_seed(71, 0, 0, 0, t) for t in (300, 600)]
    assert torch.equal(on.view(torch.int32), off.view(torch.int32))
    row = json.loads((tmp_path / "calibration/update_00001_rank_0.jsonl").read_text())
    assert row["attempt_id"] == f"process/{psutil.Process().create_time()}"


def test_conserved_text_credit_on_stopped_boxless_tries_counts_open_displays_in_flat_groups(monkeypatch, byte_tokens):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    tokenizer, (line, display, stop) = byte_tokens(["x\n", "$$\n", "<stop>"])
    closed = [line] * 6 + [stop]
    unclosed = [display] + [line] * 5 + [stop]
    rows = [closed, closed, unclosed, closed]
    ids = torch.tensor(rows)
    grader = FirstBoxCorrectness.__new__(FirstBoxCorrectness)
    grader.tokenizer, grader.stops = tokenizer, {stop}
    # Only the middle boundary produces a successful continuation.
    grader.grade_ids = lambda joined, answers: [float(len(row) == 5) for row in joined]
    rewards = torch.tensor([1., 0., 0., 0.])
    plain = group_relative(rewards, 2)
    requests = []
    obs = dict(prompt_ids=torch.tensor([[10], [10], [11], [11]]), prompt_mask=torch.ones(4, 1),
               completion_ids=ids, completion_mask=torch.ones_like(ids), completion_lengths=torch.full((4,), 7),
               first_box_grader=grader, answers=["7"] * 4, boxes=grader.boundaries(rows), plain=plain,
               try_weights=torch.ones(4), generation=engine(requests, lambda j: [stop]), step=0, training_seed=0,
               flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    sample = SampledStep("conserved", 1., 2, 512, 71, False, "line", 2, 0, diagnostic_updates=[])
    adv = sample(rewards, 2, slice(0, 4), obs)
    assert [(req[0], len(req) - 1) for req, _ in requests] == [(10, 2), (10, 4), (10, 6)] * 2
    assert sample.metrics["open_display_tries"] == sample.metrics["rank_0/open_display_tries"] == 1
    assert sample.metrics["grid_points"] == 9 and sample.metrics["sampled_grid_points"] == 6
    assert not adv[2:].any()
    assert adv[0, 2] > adv[0, 0] > adv[0, 4]
    torch.testing.assert_close(adv.mean(1), plain)
