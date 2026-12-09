"""Train with group-relative policy optimization, optional token advantages and a budget in model FLOPs.
Each try is one sampled response to a prompt. Consecutive groups of G tries share a prompt across the global batch.
Process p owns rows [p*n, (p+1)*n), so a group can straddle two processes.

N global tries, n local tries, G tries per prompt, F reward functions, P prompt width, T completion width,
R generation rounds."""
import json
import os
import time
from collections import deque
from itertools import pairwise
from pathlib import Path

import torch
from accelerate.utils import gather_object
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import GRPOTrainer

from shape_rl.diagnostics import LayerStats, OptimStats, adv_profile
from shape_rl.flops import FlopModel
from shape_rl.paths import STATE_FILE
from shape_rl.rewards import FirstBoxCorrectness

PROMPT_KEYS = ("prompt_ids", "prompt_mask")
TOKEN_KEYS = ("prompt_ids", "completion_ids")
COMPLETION_KEYS = ("completion_ids", "completion_mask", "tool_mask", "old_per_token_logps",
                   "ref_per_token_logps", "sampling_per_token_logps")


def select_groups(keep_RG) -> list[tuple[int, int]]:
    """Return (round, group) pairs for one round's worth of groups. Prefer groups with varying correctness scores
    in generation order. Fill remaining slots with groups whose correctness scores are constant."""
    kept = [(r, g) for r, k in enumerate(keep_RG) for g in range(len(k)) if k[g]]
    rest = [(r, g) for r, k in enumerate(keep_RG) for g in range(len(k)) if not k[g]]
    return (kept + rest)[:len(keep_RG[0])]


def sequence_weight_rows(out):
    """Return each local try's importance weight and number of loss tokens, or None without a sequence-level weight."""
    weights = out.get("importance_sampling_ratio")
    mask_nT = out["completion_mask"]
    if weights is None or weights.numel() != len(mask_nT):
        return None
    if "tool_mask" in out:
        mask_nT = mask_nT * out["tool_mask"]
    return torch.stack((weights.reshape(-1).double(), mask_nT.sum(1)), dim=1)


def sequence_weight_metrics(rows_N2):
    """Summarize sequence importance weights w for all N tries in one update. ess_share = (sum w)^2 / (N * sum w^2),
    or zero for an all-zero update. Report quantiles among nonzero weights only. zero_len and kept_len are mean
    loss-token counts for tries with zero and nonzero weights respectively."""
    weights_N, lengths_N = rows_N2.unbind(1)
    zero_N = weights_N == 0
    kept = weights_N[~zero_N]
    if kept.numel():
        p10, p50, p90 = torch.quantile(kept, kept.new_tensor([0.1, 0.5, 0.9])).tolist()
        sum_squares = weights_N.square().sum().item()
        ess_share = weights_N.sum().item() ** 2 / (len(weights_N) * sum_squares)
    else:
        p10 = p50 = p90 = float("nan")
        ess_share = 0.0
    return {
        "zero_share": zero_N.double().mean().item(),
        "ess_share": ess_share,
        "zero_len": lengths_N[zero_N].mean().item(),
        "kept_len": lengths_N[~zero_N].mean().item(),
        "p10": p10, "p50": p50, "p90": p90,
    }


class FlopBudget(TrainerCallback):
    """Request a save when the FLOP count crosses a checkpoint interval. Request both save and stop at the budget."""

    def __init__(self, trainer, max_flops=None, save_every_flops=None):
        self.t, self.max, self.every = trainer, max_flops, save_every_flops
        self.saved_mark = 0

    def on_step_end(self, args, state, control, **kwargs):
        done = self.t.flops_total
        if self.every and done // self.every > self.saved_mark:
            self.saved_mark = done // self.every
            control.should_save = True
        if self.max and done >= self.max:
            control.should_training_stop = control.should_save = True
        return control


class OptimDiag(TrainerCallback):
    """Measure gradients and weight changes around selected optimizer steps.
    DeepSpeed steps inside backward at an accumulation boundary, so its engine supplies the measurement boundary."""

    def __init__(self, trainer, every):
        self.t, self.every, self.stats = trainer, every, None

    def _due(self):
        return self.t.state.global_step % self.every == 0

    def _after(self):
        t = self.t
        metrics = self.stats.after(t._reduce_sum, t.accelerator.device)
        if t.sampled_credit:
            changes = [v for k, v in metrics.items() if k.startswith("update_rel/")]
            t._metrics["train"]["max_relative_layer_update"].append(max(changes))
        for k, v in metrics.items():
            t._metrics["train"][f"optim/{k}"].append(v)

    def on_train_begin(self, args, state, control, **kwargs):
        accelerator = self.t.accelerator
        self.stats = OptimStats(accelerator.unwrap_model(self.t.model), accelerator.num_processes)
        if self.t.is_deepspeed_enabled:
            eng, orig = self.t.model_wrapped, self.t.model_wrapped.step

            def step(*a, **k):
                due = self._due() and eng.is_gradient_accumulation_boundary()
                if due:
                    self.stats.before()
                res = orig(*a, **k)
                if due:
                    self._after()
                return res

            eng.step = step

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if not self.t.is_deepspeed_enabled and self._due():
            self.stats.before()

    def on_optimizer_step(self, args, state, control, **kwargs):
        if not self.t.is_deepspeed_enabled and self._due():
            self._after()


class ShapeTrainer(GRPOTrainer):
    """Collect rewards during scoring, then compute advantages for the local rows.
    Each generation round collects global rewards and local generated lengths. The first eligible policy scoring
    call collects layer diagnostics.
    Charge generation and scoring for all refill rounds, including discarded groups. Charge training only for
    the selected batch. Evaluation draws do not advance the training FLOP count.
    At a checkpoint, flops.json gives the token count, optimizer step and cumulative FLOPs for evaluation.
    shape_state.pt restores total FLOPs and the last crossed save interval after a restart."""

    def __init__(self, *args, estimator=None, dynamic_sampling=None, budget=None, diag=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimator, self.dynamic_sampling = estimator, dynamic_sampling
        assert not (estimator is not None and dynamic_sampling), "dynamic sampling is a DAPO (group-relative) option"
        if estimator is not None:
            estimator.gather = self.accelerator.gather
        self.first_box = next((r for r in self.reward_funcs if isinstance(r, FirstBoxCorrectness)), None)
        self.flop_model = FlopModel(self.accelerator.unwrap_model(self.model).config._name_or_path)
        self.flops_total, self._flops_local = 0.0, 0.0
        self._update_weight_rows = []
        self._scoring, self._n_scoring = False, 0

        budget = budget or {}
        self.sampled_credit = getattr(estimator, "samples_policy", False)
        if self.sampled_credit:
            if (self.args.max_steps <= 0 or any(budget.values()) or self.num_iterations != 1
                    or self.args.steps_per_generation != self.args.gradient_accumulation_steps):
                raise ValueError("sampled comparison requires one generation batch per update and a fixed update count")
            self._backward_seconds = 0.

        self.flop_budget = FlopBudget(self, budget.get("max_flops"), budget.get("save_every_flops"))
        self.add_callback(self.flop_budget)
        self.diag = dict(diag or {})
        if self.diag.get("reader_smoke"):
            self.diag["optim_every"] = 1
        self._layer_stats, self._repr_pending, self._repr_collect = None, False, False
        if self.diag.get("repr_every"):
            m = self.accelerator.unwrap_model(self.model)
            self._layer_stats = LayerStats(
                m.get_decoder().layers, getattr(m.config, "text_config", m.config).hidden_size,
                seed=self.args.seed
            )
        if self.diag.get("optim_every"):
            self.add_callback(OptimDiag(self, self.diag["optim_every"]))

    def _reduce_sum(self, t):
        return self.accelerator.reduce(t, reduction="sum")


    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep,
        batch_size=None, **kw
    ):
        handles = []
        if self._scoring:
            self._n_scoring += 1
            if model is self.model and self._repr_pending:
                handles = self._layer_stats.attach(attention_mask, input_ids.shape[1] - logits_to_keep)
                self._repr_pending, self._repr_collect = False, True
        try:
            result = super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, batch_size, **kw
            )
            if getattr(self, "_capture_paired_logps", False):
                self._paired_logps = result[0]
            return result
        finally:
            for h in handles:
                h.remove()

    def _compute_loss(self, model, inputs):
        if "paired_coefficient" not in inputs:
            return super()._compute_loss(model, inputs)
        from shape_rl.paired_credit import prefix_loss

        accumulation = self.current_gradient_accumulation_steps if self.model.training else 1
        fork_loss = self._paired_suffix_loss(model, inputs, accumulation)
        self._capture_paired_logps = True
        self._paired_logps = None
        try:
            loss = super()._compute_loss(model, inputs)
            mask = inputs["completion_mask"] * inputs.get("tool_mask", 1)
            loss = loss + prefix_loss(self._paired_logps, inputs["paired_coefficient"], mask, accumulation)
            if "paired_suffix_ids" in inputs:
                from shape_rl.paired_suffix import suffix_loss
                loss = loss + suffix_loss(self._paired_logps, inputs["paired_suffix_lengths"][:, 0],
                                          inputs["paired_suffix_coefficients"][:, 0], accumulation)
            return loss + fork_loss
        finally:
            self._capture_paired_logps = False
            self._paired_logps = None

    def _paired_suffix_loss(self, model, inputs, accumulation):
        if "paired_suffix_ids" not in inputs:
            return 0.
        from shape_rl.paired_suffix import suffix_loss

        width = int(inputs["paired_suffix_mask"].sum(1).max())
        ids = torch.cat((inputs["prompt_ids"], inputs["paired_suffix_ids"][:, :width]), dim=1)
        mask = torch.cat((inputs["prompt_mask"], inputs["paired_suffix_mask"][:, :width]), dim=1)
        logps, _, _ = self._get_per_token_logps_and_entropies(model, ids, mask, width)
        return suffix_loss(logps, inputs["paired_suffix_lengths"][:, 1],
                           inputs["paired_suffix_coefficients"][:, 1], accumulation)

    def _generate(self, prompts):
        start = time.perf_counter()
        check_weights = (self.sampled_credit and self.use_vllm and self.state.global_step != self._last_loaded_step
                         and getattr(self, "_engine_weight_loads", 0) < 2)
        generated = super()._generate(prompts)
        if check_weights:
            self._check_sampled_engine_weights()
        if self.first_box is None:
            return generated
        prompt_ids, ids, tool_mask, completions, logps, sampling, extra, images, tool_images = generated
        if self.sampled_credit:
            counts = torch.tensor([[time.perf_counter()-start, sum(map(len, ids)), sum(map(len, prompt_ids))]],
                                  dtype=torch.float64, device=self.accelerator.device)
            costs = self.accelerator.gather(counts)
            metrics = self._metrics["train" if self.model.training else "eval"]
            metrics["rollout_seconds"].append(float(costs[:, 0].max()))
            metrics["rollout_tokens"].append(float(costs[:, 1].sum()))
            metrics["forward_backward_tokens"].append(float(costs[:, 1:].sum()))
        assert tool_mask is None, "the first-box pilot uses text-only rollouts without tools"
        boxes = self.first_box.boundaries(ids)
        return (prompt_ids, ids, self.first_box.loss_mask(ids, boxes), completions, logps, sampling,
                {**extra, "first_box": boxes}, images, tool_images)

    def _check_sampled_engine_weights(self):
        """Require trainer–engine agreement on the first two loads and report movement from the first slice."""
        generation = self.vllm_generation
        if generation.mode != "colocate" or generation.tensor_parallel_size != 1 or generation.enable_sleep_mode:
            raise ValueError("sampled weight check requires one awake colocated engine per rank")
        engine = generation.llm.llm_engine.model_executor.driver_worker.model_runner.model
        suffix = "layers.0.mlp.down_proj.weight"
        trainer_matches = [(name, p) for name, p in generation.model.named_parameters() if name.endswith(suffix)]
        engine_matches = [(name, p) for name, p in engine.named_parameters() if name.endswith(suffix)]
        if len(trainer_matches) != 1 or len(engine_matches) != 1:
            raise RuntimeError(f"engine weight check needs one {suffix} in trainer and engine; found "
                               f"trainer={[name for name, _ in trainer_matches]}, "
                               f"engine={[name for name, _ in engine_matches]}")

        trainer_param, engine_param = trainer_matches[0][1], engine_matches[0][1]
        actual = engine_param.detach().flatten()[:4096].cpu().clone()
        with generation._dist.gather_params([trainer_param]):
            expected = trainer_param.detach().flatten()[:4096].to(dtype=actual.dtype, device="cpu")
            matches = torch.equal(actual, expected)
            error = (actual.float() - expected.float()).abs().max().item()

        first = getattr(self, "_first_engine_weight_slice", None)
        changed = first is not None and not torch.equal(actual, first)
        load = getattr(self, "_engine_weight_loads", 0) + 1
        status = torch.tensor([[matches, changed, error, load]], dtype=torch.float64,
                              device=self.accelerator.device)
        statuses = self.accelerator.gather(status).cpu()

        keys = ("matches_trainer", "changed_from_first", "max_abs_error", "load")
        metrics = {
            f"engine_weights/rank_{rank}/{key}": value
            for rank, row in enumerate(statuses.tolist())
            for key, value in zip(keys, row)
        }

        if not statuses[:, 0].bool().all():
            # Buffered values override log arguments. Replace them so the failure reports this load.
            mode = "train" if self.model.training else "eval"
            for key, value in metrics.items():
                self._metrics[mode][key] = [value]
            self.log(metrics)
            raise RuntimeError(f"mismatched engine weights after load {load}: {metrics}")
        for key, value in metrics.items():
            self._metrics["train" if self.model.training else "eval"][key].append(value)
        if first is None:
            self._first_engine_weight_slice = actual
        self._engine_weight_loads = load

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        self._rewards_NF = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._gen_lengths_n = torch.tensor([len(c) for c in completion_ids_list], device=self.accelerator.device)
        return self._rewards_NF

    def _score_round(self, inputs):
        """Return the local generation batch, global weighted rewards and global correctness scores for one sampling
        round."""
        self._scoring, self._n_scoring = True, 0
        every = self.diag.get("repr_every")
        self._repr_pending = (
            bool(every) and self.model.training
            and not self._repr_collect
            and self.state.global_step % every == 0
        )
        try:
            out = super()._generate_and_score_completions(inputs)
        finally:
            self._scoring = False
        if self.estimator is None:
            self._log_stretches(out, out["advantages"])
        # Generated tokens still cost compute when excluded from the loss.
        out["seq_len"] = out["prompt_mask"].sum(1) + self._gen_lengths_n
        self._flops_local += (1 + self._n_scoring) * self.flop_model.forward(out["seq_len"])
        rewards_NF = self._rewards_NF
        rewards_N = (rewards_NF * self.reward_weights.to(rewards_NF.device)).nansum(dim=1)
        rewards_N[torch.isnan(rewards_NF).all(dim=1)] = torch.nan  # Keep a missing reward distinct from a genuine zero.
        correct_N = rewards_NF[:, self.reward_func_names.index("correctness")]
        return out, rewards_N, correct_N

    def _count_batch(self, out):
        """Count one forward and two forward-equivalents for backward per pass over real tokens, then sum across
        processes."""
        self._flops_local += 3 * self.num_iterations * self.flop_model.forward(out["seq_len"])
        if self.estimator is not None:
            self._flops_local += self.estimator.flops
            self.estimator.flops = 0.0
        step = torch.tensor(self._flops_local, dtype=torch.float64, device=self.accelerator.device)
        self.flops_total += float(self.accelerator.reduce(step, reduction="sum"))
        self._flops_local = 0.0


    def _generate_and_score_completions(self, inputs):
        mode = "train" if self.model.training else "eval"
        out, rewards_N, correct_N = self._score_round(inputs)
        if self.first_box is not None:
            boxed_n = rewards_N.new_tensor([row["first_box"][2] is not None for row in inputs])
            self._metrics[mode]["first_box_rate"].append(float(self.accelerator.gather(boxed_n).mean()))
        self._log_scores(mode, inputs, correct_N)  # Measure the original draw before filtering.
        if self.dynamic_sampling and mode == "train":
            out, correct_N = self._dynamic_sample(inputs, out, rewards_N, correct_N)
        if self._repr_collect:  # All processes must enter these reductions together.
            self._repr_pending = self._repr_collect = False
            for k, v in self._layer_stats.finalize(self._reduce_sum, self.accelerator.device).items():
                self._metrics[mode][f"repr/{k}"].append(v)
        if self.estimator is not None:
            out["advantages"] = self._estimate(mode, out, rewards_N, inputs)
        every = self.diag.get("adv_every")
        if mode == "train" and every and self.state.global_step % every == 0:
            self._log_adv_profile(out, correct_N)
        if mode == "train":
            self._count_batch(out)
            self._metrics[mode]["flops"] = [self.flops_total]
        else:
            self._flops_local = 0.0
            if self.estimator is not None:
                self.estimator.flops = 0.0
        return out

    def _prepare_inputs(self, generation_batch):
        """Collect sequence weights from every microbatch used in this update, including buffered generations."""
        out = super()._prepare_inputs(generation_batch)
        self._log_sequence_weights(out)
        if self.sampled_credit:
            self._backward_start = time.perf_counter()
        return out

    def training_step(self, model, inputs, num_items_in_batch):
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.sampled_credit:
            self._backward_seconds += time.perf_counter() - self._backward_start
            if self.accelerator.sync_gradients:
                seconds = loss.new_tensor([self._backward_seconds], dtype=torch.float64)
                self._metrics["train"]["forward_backward_seconds"].append(float(self.accelerator.gather(seconds).max()))
                self._backward_seconds = 0.
        return loss

    def _log_sequence_weights(self, out):
        if not self.model.training or not self.vllm_importance_sampling_mode.startswith("sequence_"):
            return
        rows = sequence_weight_rows(out)
        if rows is None:
            return
        self._update_weight_rows.append(rows)
        if self.accelerator.sync_gradients:
            rows_N2 = self.accelerator.gather(torch.cat(self._update_weight_rows)).cpu()
            self._update_weight_rows.clear()
            for key, value in sequence_weight_metrics(rows_N2).items():
                self._metrics["train"][f"sampling/importance_sampling_ratio/{key}"].append(value)

    def log(self, logs, start_time=None):
        """Optionally write the latest batch's prompts, completions, rewards and advantages, one JSON object per
        response."""
        every = self.diag.get("samples_every")
        if every and self.model.training and self.state.global_step % every == 0 and self.accelerator.is_main_process \
                and len(self._logs["prompt"]):
            d = Path(self.args.output_dir) / "samples"
            d.mkdir(exist_ok=True)
            L = self._logs
            rows = [{"step": self.state.global_step, "prompt": p, "completion": c, "advantage": a,
                     **L["stretches"][i],
                     **{k: v[i] for k, v in L["rewards"].items()}}
                    for i, (p, c, a) in enumerate(zip(L["prompt"], L["completion"], L["advantages"]))]
            with open(d / f"step_{self.state.global_step:05d}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        super().log(logs, start_time)

    def _log_stretches(self, out, advantages, positions=None):
        """Record exclusive token bounds and advantage weights on loss tokens, retaining scored prefix boundaries."""
        if not self.diag.get("samples_every"):
            return
        mask = (out["completion_mask"] * out.get("tool_mask", 1)).bool().cpu()
        weights = advantages.detach().cpu()
        if weights.dim() == 1:
            weights = weights[:, None].expand_as(mask)
        rows = []
        for i, (row, active) in enumerate(zip(weights, mask, strict=True)):
            changes = ((row[1:] != row[:-1]) | (active[1:] != active[:-1])).nonzero().flatten() + 1
            cuts = {0, len(row), *changes.tolist(), *(positions[i] if positions else ())}
            bounds = [(begin, end) for begin, end in pairwise(sorted(t for t in cuts if 0 <= t <= len(row)))
                      if active[begin]]
            rows.append(dict(stretch_bounds=bounds, stretch_weights=[float(row[begin]) for begin, _ in bounds]))
        log = self._logs.setdefault("stretches", deque(maxlen=self._logs["advantages"].maxlen))
        log.extend(gather_object(rows))

    ADV_KEYS = ("pos0", "pos1", "pos2", "pos3", "pos4", "len_corr/solved", "len_corr/failed", "logp_cov")

    def _log_adv_profile(self, out, correct_N):
        """Average each advantage statistic across processes with defined values. All processes gather keys in the
        same order."""
        n, p = len(out["advantages"]), self.accelerator.process_index
        prof = adv_profile(out["advantages"], out["completion_mask"], correct_N[p * n:(p + 1) * n],
                           out.get("old_per_token_logps"))
        v = torch.tensor([prof.get(k, float("nan")) for k in self.ADV_KEYS], device=self.accelerator.device)
        g = self.accelerator.gather(v[None]).view(-1, len(self.ADV_KEYS))
        for k, x in zip(self.ADV_KEYS, g.nanmean(0).tolist()):
            self._metrics["train"][f"adv/{k}"].append(x)

    def _log_scores(self, mode, inputs, correct_N):
        suites = gather_object([x["suite"] for x in inputs])
        self._metrics[mode]["mean_score"].append(correct_N.nanmean().item())
        for s in set(suites):
            self._metrics[mode][f"{s}/mean_score"].append(
                correct_N[[x == s for x in suites]].nanmean().item()
            )

    def _estimate(self, mode, out, rewards_N, inputs):
        """Return one advantage per local try or token and record the token mean for each try in the completion log."""
        G = self.num_generations if mode == "train" else self.num_generations_eval
        n, p = len(out["advantages"]), self.accelerator.process_index
        obs = {}
        if getattr(self.estimator, "needs_rollouts", False):
            obs = {k: out[k] for k in ("prompt_ids", "prompt_mask", "completion_ids")}
            obs.update(completion_mask=out["completion_mask"] * out["tool_mask"], plain=out["advantages"],
                       boxes=[row["first_box"] for row in inputs],
                       rank=p, world=self.accelerator.num_processes, flop_model=self.flop_model,
                       smoke=self.diag.get("reader_smoke", False),
                       first_box_grader=self.first_box, completion_lengths=self._gen_lengths_n)
        if self.sampled_credit:
            obs.update(generation=self.vllm_generation, step=self.state.global_step, training_seed=self.args.seed,
                       first_box_grader=self.first_box, completion_lengths=self._gen_lengths_n,
                       output_dir=self.args.output_dir, prompt_keys=[row.get("prompt_id") for row in inputs],
                       answers=[row["answer"] for row in inputs],
                       try_weights=out["importance_sampling_ratio"].reshape(n))
        if self.diag.get("samples_every"):
            obs["sample_positions"] = []
        self.estimator.train(mode == "train")
        adv = self.estimator(rewards_N, G, slice(p * n, (p + 1) * n), obs)
        if "paired_coefficient" in obs:
            out["paired_coefficient"] = obs["paired_coefficient"]
        out.update({key: value for key, value in obs.items() if key.startswith("paired_suffix_")})
        assert adv.shape[0] == n and (adv.dim() == 1 or adv.shape[1] == out["completion_ids"].shape[1]), adv.shape
        if mode == "train" and self.diag.get("credit_replay"):
            self._record_credit_update(obs, adv)
        self._log_stretches(out, adv, obs.get("sample_positions"))
        # The completion log has one advantage per try, including when the loss uses one per token.
        m = out["completion_mask"].float() * out.get("tool_mask", 1)
        row = adv if adv.dim() == 1 else (adv * m).sum(1) / m.sum(1).clamp(min=1)
        log = self._logs["advantages"]
        for _ in range(min(len(rewards_N), len(log))):
            log.pop()
        log.extend(self.accelerator.gather(row).tolist())
        for k, v in self.estimator.metrics.items():
            self._metrics[mode][f"estimator/{k}"].append(
                self.accelerator.gather(torch.tensor([float(v)], device=self.accelerator.device)).mean().item())
        return adv

    def _record_credit_update(self, obs, advantage):
        """Save coefficients on each batch and the first update's tokens for replay on the base actor."""
        step = self.state.global_step + 1
        folder = Path(self.args.output_dir) / "credit_replay"
        folder.mkdir(exist_ok=True)
        mask = obs["completion_mask"]
        length = mask.sum(1).clamp(min=1)
        plain = obs["plain"].float().reshape(-1, 1)
        local = advantage.float().view(len(length), -1)
        weight = (obs["try_weights"].float() / length)[:, None] * mask
        a, b = local * weight, plain * weight
        if "paired_coefficient" in obs:
            prefix = mask.clone()
            prefix[:, 256:] = 0
            correction = obs["paired_coefficient"] / prefix.sum(1).clamp_min(1)
            a = a + correction[:, None] * prefix
        stats = torch.stack((a.square().sum(1), b.square().sum(1), (a*b).sum(1),
                             a.abs().sum(1), b.abs().sum(1), (a.abs()*(a*b < 0)).sum(1)), dim=1)
        stem = folder / f"step-{step}-rank-{obs['rank']}"
        record = dict(prompt=obs["prompt_keys"], moments=stats.detach().cpu(),
                      length=length.detach().cpu(), importance=obs["try_weights"].detach().cpu())
        if step == 1:
            for name in ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "plain"):
                record[name] = obs[name].detach().cpu()
            record["advantage"] = advantage.detach().cpu()
        if "paired_replay" in obs:
            record["paired"] = obs["paired_replay"]
        torch.save(record, stem.with_suffix(".pt"))


    def _fresh_inputs(self, inputs, round_):
        """Draw the same global prompts on every process, repeat each prompt G times and return the local rows."""
        G, n, p = self.num_generations, len(inputs), self.accelerator.process_index
        n_prompts = n * self.accelerator.num_processes // G
        gen = torch.Generator().manual_seed(self.args.seed * 1_000_003 + self._step * 1009 + round_)
        idx = torch.randint(len(self.train_dataset), (n_prompts,), generator=gen).repeat_interleave(G)
        return [self.train_dataset[int(i)] for i in idx[p * n:(p + 1) * n]]

    def _dynamic_sample(self, inputs, out, rewards_N, correct_N):
        """Resample until enough groups have varying correctness scores or the round limit is reached. Prefer these
        groups in generation order. Fill remaining slots with groups whose correctness scores are constant."""
        G = self.num_generations
        n_groups = len(rewards_N) // G
        kept = lambda c: (~torch.isclose(
            c.view(-1, G).max(1).values,
            c.view(-1, G).min(1).values
        )).tolist()
        rounds, keep_RG = [(out, correct_N)], [kept(correct_N)]
        while sum(map(sum, keep_RG)) < n_groups and len(rounds) < self.dynamic_sampling["max_rounds"]:
            o, _, c = self._score_round(self._fresh_inputs(inputs, len(rounds)))
            rounds.append((o, c))
            keep_RG.append(kept(c))
        pick = select_groups(keep_RG)
        rows = [(r, g * G + j) for r, g in pick for j in range(G)]
        full = self._gather_rounds([o for o, _ in rounds])
        n, p = len(out["advantages"]), self.accelerator.process_index
        mine = rows[p * n:(p + 1) * n]
        new = {k: torch.stack([full[r][k][i] for r, i in mine]) for k in full[0]}
        new["num_items_in_batch"] = self.accelerator.gather(new["completion_mask"].sum()).sum()
        self._metrics["train"]["dynamic_sampling/rounds"].append(float(len(rounds)))
        self._metrics["train"]["dynamic_sampling/kept_frac"].append(sum(keep_RG[r][g] for r, g in pick) / n_groups)
        correct = torch.stack([rounds[r][1][i] for r, i in rows])
        return new, correct

    def _gather_rounds(self, outs):
        """Gather each round's per-row tensors across processes. Left-pad prompts and right-pad completions to common
        widths."""
        assert "sampling_mask" not in outs[0], "dynamic sampling does not support top_p / top_k / min_p sampling masks"
        pad_id = self._tokenizer.pad_token_id
        P = max(int(o["prompt_ids"].shape[1]) for o in outs)
        T = max(int(o["completion_ids"].shape[1]) for o in outs)
        P = int(self.accelerator.gather(torch.tensor([P], device=self.accelerator.device)).max())
        T = int(self.accelerator.gather(torch.tensor([T], device=self.accelerator.device)).max())
        token_keys = COMPLETION_KEYS
        if self.vllm_importance_sampling_mode.startswith("token_"):
            token_keys += ("importance_sampling_ratio",)
        res = []
        for o in outs:
            g = {}
            for k, v in o.items():
                if not torch.is_tensor(v) or v.dim() == 0:
                    continue
                fill = pad_id if k in TOKEN_KEYS else 0
                if k in PROMPT_KEYS:
                    v = torch.nn.functional.pad(v, (P - v.shape[1], 0), value=fill)
                elif k in token_keys:
                    v = torch.nn.functional.pad(v, (0, T - v.shape[1]), value=fill)
                g[k] = self.accelerator.gather(v.contiguous())
            res.append(g)
        return res


    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        if self.args.should_save:
            d = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}")
            state = {"flops_total": self.flops_total, "flops_saved_mark": self.flop_budget.saved_mark,
                     "estimator": None if self.estimator is None else {}}
            with open(os.path.join(d, "flops.json"), "w") as f:
                json.dump({"flops": self.flops_total, "num_tokens": self.state.num_input_tokens_seen,
                           "step": self.state.global_step}, f)
            torch.save(state, os.path.join(d, f"{STATE_FILE}.tmp"))
            os.replace(os.path.join(d, f"{STATE_FILE}.tmp"), os.path.join(d, STATE_FILE))

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is not None:
            state = torch.load(os.path.join(checkpoint, STATE_FILE), map_location="cpu", weights_only=False)
            self.flops_total, self.flop_budget.saved_mark = state["flops_total"], state["flops_saved_mark"]
