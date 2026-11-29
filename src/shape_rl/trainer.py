"""ShapeTrainer = TRL GRPOTrainer + swappable advantage estimator (with hidden-state capture), DAPO dynamic sampling,
FLOP accounting with a FLOP budget, and per-suite mean_score.

Shapes: N = completions in the global batch (prompt-major, process p holds rows p*n .. p*n+n-1), n = this process's rows,
G = generations per prompt, F = reward functions, P = padded prompt width, T = completion width, D = hidden size.
"""
import json
import os
import time
from pathlib import Path

import torch
from accelerate.utils import gather_object
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import GRPOTrainer
from trl.models.utils import disable_gradient_checkpointing

from shape_rl.diagnostics import LayerStats, OptimStats, adv_profile
from shape_rl.flops import FlopModel
from shape_rl.hidden import final_norm
from shape_rl.rewards import FirstBoxCorrectness

STATE_FILE = "shape_state.pt"  # FLOP count + estimator state; written after the rest of a checkpoint
PROMPT_KEYS = ("prompt_ids", "prompt_mask")  # left-padded per generation round; other per-token keys are right-padded
TOKEN_KEYS = ("prompt_ids", "completion_ids")  # padded with the pad token id


def select_groups(keep_RG) -> list[tuple[int, int]]:
    """DAPO batch of G-row groups from R generation rounds (keep_RG[r][g]: group g of round r has unequal correctness):
    the kept groups in round order, then the degenerate groups in round order, cut to the groups of one round.
    -> [(round, group)]."""
    kept = [(r, g) for r, k in enumerate(keep_RG) for g in range(len(k)) if k[g]]
    rest = [(r, g) for r, k in enumerate(keep_RG) for g in range(len(k)) if not k[g]]
    return (kept + rest)[:len(keep_RG[0])]


def sequence_weight_rows(out):
    """One (importance weight, loss-token count) pair per local try for sequence ratios."""
    weights = out.get("importance_sampling_ratio")
    mask_nT = out["completion_mask"]
    if weights is None or weights.numel() != len(mask_nT):
        return None
    if "tool_mask" in out:
        mask_nT = mask_nT * out["tool_mask"]
    return torch.stack((weights.reshape(-1).double(), mask_nT.sum(1)), dim=1)


def sequence_weight_metrics(rows_N2):
    """Summarize the gathered tries for one optimizer update. An all-zero update has zero effective samples."""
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


def last_complete_checkpoint(out) -> str | None:
    """The newest checkpoint-<step> dir that has STATE_FILE, or None. A job preempted while it saved leaves a checkpoint
    without it; a requeue resumes from the one before."""
    done = [d for d in Path(out).glob(f"{PREFIX_CHECKPOINT_DIR}-*") if (d / STATE_FILE).exists()]
    return str(max(done, key=lambda d: int(d.name.split("-")[-1]))) if done else None


class FlopBudget(TrainerCallback):
    """Stop at budget.max_flops; save a checkpoint each time the count crosses a multiple of budget.save_every_flops."""

    def __init__(self, trainer, max_flops=None, save_every_flops=None):
        self.t, self.max, self.every = trainer, max_flops, save_every_flops

    def on_step_end(self, args, state, control, **kwargs):
        done = self.t.flops_total
        if self.every and done // self.every > self.t.flops_saved_mark:
            self.t.flops_saved_mark = done // self.every
            control.should_save = True
        if self.max and done >= self.max:
            control.should_training_stop = control.should_save = True
        return control


class OptimDiag(TrainerCallback):
    """diag.optim_every: OptimStats around every n-th optimizer step. With DeepSpeed, accelerate runs the engine's step
    inside backward at the accumulation boundary, so the engine's step is wrapped; otherwise the step callbacks are used."""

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
        self.stats = OptimStats(self.t.accelerator.unwrap_model(self.t.model))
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
    """State passed between TRL's methods within one generation round (TRL calls them in this order):
    _scoring (True during _score_round: scoring forwards are counted, not training forwards), _n_scoring (their number),
    _capture (estimator.observe results of each sub-batch, or None), _rewards_NF and _gen_lengths_n (from _calculate_rewards),
    _repr_pending (diag.repr_every: hook LayerStats into the round's first scoring call), _repr_collect (finalize them).
    Totals that a checkpoint keeps: flops_total, flops_saved_mark."""

    def __init__(self, *args, estimator=None, dynamic_sampling=None, budget=None, diag=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimator, self.dynamic_sampling = estimator, dynamic_sampling
        assert not (estimator is not None and dynamic_sampling), "dynamic sampling is a DAPO (group-relative) option"
        if estimator is not None:
            estimator.gather = self.accelerator.gather
        self.first_box = next((r for r in self.reward_funcs if isinstance(r, FirstBoxCorrectness)), None)
        self.flop_model = FlopModel(self.accelerator.unwrap_model(self.model).config._name_or_path)
        self.flops_total, self.flops_saved_mark, self._flops_local = 0.0, 0, 0.0
        self._update_weight_rows = []
        self._capture, self._scoring, self._n_scoring = None, False, 0
        budget = budget or {}
        self.sampled_credit = getattr(estimator, "samples_policy", False)
        if self.sampled_credit:
            if (self.args.max_steps <= 0 or any(budget.values()) or self.num_iterations != 1
                    or self.args.steps_per_generation != self.args.gradient_accumulation_steps):
                raise ValueError("sampled comparison requires one generation batch per update and a fixed update count")
            self._backward_seconds = 0.
        self.add_callback(FlopBudget(self, budget.get("max_flops"), budget.get("save_every_flops")))
        self.diag = dict(diag or {})
        if self.diag.get("reader_smoke"):
            self.diag["optim_every"] = 1
        self._layer_stats, self._repr_pending, self._repr_collect = None, False, False
        if self.diag.get("repr_every"):
            m = self.accelerator.unwrap_model(self.model)
            self._layer_stats = LayerStats(m.get_decoder().layers, getattr(m.config, "text_config", m.config).hidden_size,
                                           seed=self.args.seed)
        if self.diag.get("optim_every"):
            self.add_callback(OptimDiag(self, self.diag["optim_every"]))

    def _reduce_sum(self, t):
        return self.accelerator.reduce(t, reduction="sum")

    # ---- FLOPs: scoring forwards (old logps, reference) are counted where they run; generation and training per batch

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, **kw):
        if self._scoring:  # training forwards are counted in _count_batch
            self._n_scoring += 1
        own = self._scoring and model is self.model
        capture, layer_stats = own and self._capture is not None, own and self._repr_pending
        if not (capture or layer_stats):
            return super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep, batch_size, **kw)
        # hidden-state capture: each sub-batch forward hits the hook once, rows in order
        P, rows, handles = input_ids.shape[1] - logits_to_keep, [0], []

        def hook(module, args, out):
            b = out.shape[0]
            r = slice(rows[0], rows[0] + b)
            self._capture.append(self.estimator.observe(out[:, P - 1:P - 1 + logits_to_keep].detach(),
                                                        attention_mask[r, P:], input_ids[r, P:]))
            rows[0] += b

        if capture:
            handles.append(final_norm(self.accelerator.unwrap_model(self.model)).register_forward_hook(hook))
        if layer_stats:
            handles += self._layer_stats.attach(attention_mask, P)
            self._repr_pending, self._repr_collect = False, True
        try:
            res = super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep, batch_size, **kw)
        finally:
            for h in handles:
                h.remove()
        assert not capture or rows[0] == len(input_ids), (rows[0], len(input_ids))
        return res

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
        """Check a fixed slice of the unpacked first MLP down projection on both native loads."""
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
        metrics = {f"engine_weights/rank_{rank}/{key}": value
                   for rank, row in enumerate(statuses.tolist()) for key, value in zip(keys, row)}
        if not statuses[:, 0].bool().all() or (load >= 2 and not statuses[:, 1].bool().all()):
            # GRPO.log merges buffered metrics over its argument. Keep this failing load's evidence intact.
            mode = "train" if self.model.training else "eval"
            for key, value in metrics.items():
                self._metrics[mode][key] = [value]
            self.log(metrics)
            raise RuntimeError(f"stale or mismatched engine weights after load {load}: {metrics}")
        for key, value in metrics.items():
            self._metrics["train" if self.model.training else "eval"][key].append(value)
        if first is None:
            self._first_engine_weight_slice = actual
        self._engine_weight_loads = load

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        self._rewards_NF = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)  # gathered
        self._gen_lengths_n = torch.tensor([len(c) for c in completion_ids_list], device=self.accelerator.device)
        return self._rewards_NF

    def _score_round(self, inputs):
        """One TRL generation + scoring round, with state capture and FLOP counts. -> (output, rewards_N, correct_N)."""
        needs = self.estimator is not None and self.estimator.needs_states
        self._capture, self._scoring, self._n_scoring = ([] if needs else None), True, 0
        every = self.diag.get("repr_every")
        self._repr_pending = bool(every) and self.model.training and not self._repr_collect and self.state.global_step % every == 0
        try:
            out = super()._generate_and_score_completions(inputs)
            if needs and not self._capture:  # no scoring forward ran (no vLLM IS correction): run one for the states
                ids = torch.cat([out["prompt_ids"], out["completion_ids"]], 1)
                mask = torch.cat([out["prompt_mask"], out["completion_mask"]], 1)
                with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
                    self._get_per_token_logps_and_entropies(self.model, ids, mask, out["completion_ids"].shape[1],
                                                            batch_size=self.args.per_device_train_batch_size)
        finally:
            self._scoring = False
        out["seq_len"] = out["prompt_mask"].sum(1) + self._gen_lengths_n  # prompt + generated tokens (masking aside)
        self._flops_local += (1 + self._n_scoring) * self.flop_model.forward(out["seq_len"])  # generation + scoring forwards
        rewards_NF = self._rewards_NF
        rewards_N = (rewards_NF * self.reward_weights.to(rewards_NF.device)).nansum(dim=1)
        rewards_N[torch.isnan(rewards_NF).all(dim=1)] = torch.nan  # TRL's unscorable rule
        correct_N = rewards_NF[:, self.reward_func_names.index("correctness")]
        return out, rewards_N, correct_N

    def _count_batch(self, out):
        """Training FLOPs of the final batch: forward + backward per pass over its real tokens; reduce the step's count."""
        self._flops_local += 3 * self.num_iterations * self.flop_model.forward(out["seq_len"])
        if self.estimator is not None:
            self._flops_local += self.estimator.flops
            self.estimator.flops = 0.0
        step = torch.tensor(self._flops_local, dtype=torch.float64, device=self.accelerator.device)
        self.flops_total += float(self.accelerator.reduce(step, reduction="sum"))
        self._flops_local = 0.0

    # ---- one generation batch

    def _generate_and_score_completions(self, inputs):
        mode = "train" if self.model.training else "eval"
        out, rewards_N, correct_N = self._score_round(inputs)
        if self.first_box is not None:
            boxed_n = rewards_N.new_tensor([row["first_box"][2] is not None for row in inputs])
            self._metrics[mode]["first_box_rate"].append(float(self.accelerator.gather(boxed_n).mean()))
        self._log_scores(mode, inputs, correct_N)  # the sampled prompts, before any filter
        if self.dynamic_sampling and mode == "train":
            out, correct_N = self._dynamic_sample(inputs, out, rewards_N, correct_N)
        if self._repr_collect:  # same on every process: the step decides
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
        else:  # eval generations are not part of the training process
            self._flops_local = 0.0
            if self.estimator is not None:
                self.estimator.flops = 0.0
        return out

    def _prepare_inputs(self, generation_batch):
        """Count the microbatches used in this update, including buffered generations."""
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
        """diag.samples_every: also write the last generation batch (prompts, completions, rewards, the advantages used)
        to <run dir>/samples/step_<global step>.jsonl."""
        every = self.diag.get("samples_every")
        if every and self.model.training and self.state.global_step % every == 0 and self.accelerator.is_main_process \
                and len(self._logs["prompt"]):
            d = Path(self.args.output_dir) / "samples"
            d.mkdir(exist_ok=True)
            L = self._logs
            rows = [{"step": self.state.global_step, "prompt": p, "completion": c, "advantage": a,
                     **{k: v[i] for k, v in L["rewards"].items()}}
                    for i, (p, c, a) in enumerate(zip(L["prompt"], L["completion"], L["advantages"]))]
            with open(d / f"step_{self.state.global_step:05d}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        super().log(logs, start_time)

    ADV_KEYS = ("pos0", "pos1", "pos2", "pos3", "pos4", "len_corr/solved", "len_corr/failed", "logp_cov")

    def _log_adv_profile(self, out, correct_N):
        """diag.adv_every: diagnostics.adv_profile of the advantages used, averaged over processes (NaN-aware; the same
        keys on every process, so the gather lines up)."""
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
            self._metrics[mode][f"{s}/mean_score"].append(correct_N[[x == s for x in suites]].nanmean().item())

    def _estimate(self, mode, out, rewards_N, inputs):
        """The estimator's advantages for this process's rows (n,) or (n, T); also logs them and its metrics."""
        G = self.num_generations if mode == "train" else self.num_generations_eval
        n, p = len(out["advantages"]), self.accelerator.process_index
        obs = {k: torch.cat([c[k] for c in self._capture]) for k in self._capture[0]} if self._capture else {}
        self._capture = None
        if getattr(self.estimator, "needs_rollouts", False):
            obs = {k: out[k] for k in ("prompt_ids", "prompt_mask", "completion_ids")}
            obs.update(completion_mask=out["completion_mask"] * out["tool_mask"], plain=out["advantages"],
                       boxes=[row["first_box"] for row in inputs],
                       rank=p, world=self.accelerator.num_processes, flop_model=self.flop_model,
                       smoke=self.diag.get("reader_smoke", False))
        if self.sampled_credit:
            obs.update(generation=self.vllm_generation, step=self.state.global_step, training_seed=self.args.seed,
                       first_box_grader=self.first_box, completion_lengths=self._gen_lengths_n,
                       output_dir=self.args.output_dir, prompt_keys=[row["prompt_id"] for row in inputs],
                       answers=[row["answer"] for row in inputs],
                       try_weights=out["importance_sampling_ratio"].reshape(n))
        self.estimator.train(mode == "train")  # the online head fits on training batches only
        adv = self.estimator(rewards_N, G, slice(p * n, (p + 1) * n), obs)
        assert adv.shape[0] == n and (adv.dim() == 1 or adv.shape[1] == out["completion_ids"].shape[1]), adv.shape
        # completions table: replace TRL's logged advantages (a deque, maxlen = generation batch) by the used ones,
        # one value per row (the mean over its real tokens)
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

    # ---- DAPO dynamic sampling

    def _fresh_inputs(self, inputs, round_):
        """New prompts for a refill round: the same global draw on every process (seeded by seed, step and round), laid out
        as TRL's RepeatSampler does (each prompt G times in a row, process p takes rows p*n .. p*n+n-1)."""
        G, n, p = self.num_generations, len(inputs), self.accelerator.process_index
        n_prompts = n * self.accelerator.num_processes // G
        gen = torch.Generator().manual_seed(self.args.seed * 1_000_003 + self._step * 1009 + round_)  # TRL's micro-step count
        idx = torch.randint(len(self.train_dataset), (n_prompts,), generator=gen).repeat_interleave(G)
        return [self.train_dataset[int(i)] for i in idx[p * n:(p + 1) * n]]

    def _dynamic_sample(self, inputs, out, rewards_N, correct_N):
        """Keep groups whose correctness is not all equal (0 < accuracy < 1); refill from fresh prompts for up to
        max_rounds generation rounds; the batch = the first N/G kept groups in round order, then the first degenerate
        groups if too few were kept. Rows move between processes through a gather of every round."""
        G = self.num_generations
        n_groups = len(rewards_N) // G
        kept = lambda c: (~torch.isclose(c.view(-1, G).max(1).values, c.view(-1, G).min(1).values)).tolist()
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
        """Every round's per-row tensors from all processes, padded to common widths (prompt keys on the left,
        completion keys on the right): [{key: (N, ...)}] per round."""
        assert "sampling_mask" not in outs[0], "dynamic sampling does not support top_p / top_k / min_p sampling masks"
        pad_id = self._tokenizer.pad_token_id
        P = max(int(o["prompt_ids"].shape[1]) for o in outs)
        T = max(int(o["completion_ids"].shape[1]) for o in outs)
        P = int(self.accelerator.gather(torch.tensor([P], device=self.accelerator.device)).max())
        T = int(self.accelerator.gather(torch.tensor([T], device=self.accelerator.device)).max())
        res = []
        for o in outs:
            g = {}
            for k, v in o.items():
                if not torch.is_tensor(v) or v.dim() == 0:
                    continue
                fill = pad_id if k in TOKEN_KEYS else 0  # masks and multimodal token_type_ids: 0
                if k in PROMPT_KEYS:
                    v = torch.nn.functional.pad(v, (P - v.shape[1], 0), value=fill)
                elif k != "advantages" and v.dim() >= 2 and v.shape[1] == o["completion_ids"].shape[1] and v.shape[1] > 1:
                    v = torch.nn.functional.pad(v, (0, 0) * (v.dim() - 2) + (0, T - v.shape[1]), value=fill)
                g[k] = self.accelerator.gather(v.contiguous())
            res.append(g)
        return res

    # ---- requeue: FLOP count and estimator state travel with each checkpoint

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        if self.args.should_save:
            d = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}")
            state = {"flops_total": self.flops_total, "flops_saved_mark": self.flops_saved_mark,
                     "estimator": None if self.estimator is None else self.estimator.extra_state()}
            with open(os.path.join(d, "flops.json"), "w") as f:
                json.dump({"flops": self.flops_total, "num_tokens": self.state.num_input_tokens_seen,
                           "step": self.state.global_step}, f)
            torch.save(state, os.path.join(d, f"{STATE_FILE}.tmp"))
            os.replace(os.path.join(d, f"{STATE_FILE}.tmp"), os.path.join(d, STATE_FILE))  # last and atomic: marks it complete

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is not None:  # train.run resumes only from a complete checkpoint (last_complete_checkpoint)
            state = torch.load(os.path.join(checkpoint, STATE_FILE), map_location="cpu", weights_only=False)
            self.flops_total, self.flops_saved_mark = state["flops_total"], state["flops_saved_mark"]
            if self.estimator is not None and state["estimator"] is not None:
                self.estimator.load_extra_state(state["estimator"])
