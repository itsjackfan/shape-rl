# Task 4 main comparison request

The paragraph smoke completed two updates. Its pooled token-512 residual was +0.04282 with prompt-clustered standard error 0.01590 and failed the existing screen. The proposed main pair carries paired calibration records on four prespecified updates. Its first update replaces a third smoke. Kaden still selects the main settings and allocation before the reviewed snapshot is frozen. [Smoke assessment](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/reviews/audit_2026-11-26/codex_task4_smoke_result.md)

## Four-draw CPU replay

The recorded replay used the following command. The script preserves the existing result by opening its output in exclusive mode.

```bash
cd /n/home03/kzheng/shape-rl-ssl-diag
OUT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/task4_sampled_credit
mkdir -p "$OUT"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD/src" /n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est/bin/python \
  scripts/tmp_ssl-diag/replay_sampled_credit.py "$OUT/replay_sampled_credit_n4_corrected.json" --bootstraps 1000
```

Read the signed slope, efficiency and variance relative to plain credit for each rule under `rows.<rule>.{historical,loss_weighted}`. Each convention has `first_four`, `second_four` and `mean_of_n4_realizations`. Each half uses its own noisy gradient variance and the opposite half’s slope target. The historical numerator multiplies each try’s loss-weighted contribution by its loss length before aggregation. Read `paired_rule_differences` for signed differences on identical prompt resamples. The coverage summary includes each rule’s supported loss-token share. TD support counts tokens between adjacent actual sampled credit endpoints. Exclude anchor-only spans and the independent token-512 diagnostic from supported credit.

The replay checks coverage of 925 tries. The archived continuations use last-box grades and irregular positions. The literal conserved rows use adjacent stored multiples of 256. The historical-grid conserved rows divide by the distance between stored positions. The intended live policy uses first-box grades and paragraph boundaries. Conserved credit divides increments by actual span width, retaining historical behavior at equal widths. [Replay implementation](/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag/replay_sampled_credit.py)

## Completed two-update smoke request

The completed smoke requested Qwen3.5-4B, 16 prompts × 8 tries per update, a 16,384-token cap, full-strength TD, four draws, paragraph boundaries with target 1,024 and window 256, training seed 0 and branch seed 71. Skip flat groups for credit and retain their eligible diagnostic prefixes. Use offline tracking and save no checkpoint. **Request three hours, at most six GPU-hours.**

**Cost projections.** Startup took about four minutes in the pilot. Its plain update averaged 406.4 seconds. The paragraph mean width is 1,167.121 tokens. Scaling the pilot's 5.545 fixed-512 points per try by 512/1167.121 gives about 2.433 points per try. With 128 tries and flat share 0.457, four draws project 3.52 million credit tokens per update at 5,209 tokens per draw. This combines different populations and does not measure strict pre-box counts.

Every eligible token-512 diagnostic is additional at target 1,024, including non-flat tries. At most 128 such points add 2.67 million tokens under the same suffix assumption. The resulting 6.19 million tokens per update project about 28 minutes for two updates on balanced ranks at 9,779 tokens/s per GPU, or 2.01 hours at 1,000 tokens/s. The three-hour request remains unchanged. Eight draws double these tokens to 12.38 million and project 3.73 hours at the slower rate, beyond this request. Actual suffix lengths, diagnostic eligibility, prefix work, grading and rank imbalance can change both estimates. [Cost assumptions and historical alternatives](/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag/sampled_credit_design.md)

The following command records the completed smoke allocation from its frozen snapshot. The pinned DeepSpeed reads its process-group timeout in minutes at initialization. The launcher passes the exported 180-minute timeout through `--export=ALL,SHAPE_RL_PILOT=1` before Accelerate starts either rank. [Launcher](/n/home03/kzheng/shape-rl-ssl-diag/cluster/launch.py:127)

```bash
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est
export SHAPE_RL_OUTPUT_ROOT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs
export HF_HOME=/n/netscratch/kempner_krajan_lab/Lab/kzheng/.cache/huggingface
export DEEPSPEED_TIMEOUT=180
export UV_NO_ENV_FILE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash cluster/run.sbatch --launch train +pilot=sampled ablation=task4-sampled-paragraph-smoke \
  train.max_steps=2 train.save_strategy=no wandb.mode=offline seed=0 \
  objective.estimator.rule=td objective.estimator.weight=1 objective.estimator.n=4 \
  objective.estimator.boundary_rule=paragraph objective.estimator.target=1024 objective.estimator.window=256 \
  objective.estimator.branch_seed=71 objective.estimator.sample_flat_groups=false \
  --gpus=2 --time=03:00:00 --queues=kempner_h200:kempner_krajan_lab:nvidia_h200 \
  --sbatch='--no-requeue --cpus-per-gpu=8'
```

For the fixed-grid alternative, use `objective.estimator.boundary_rule=fixed objective.estimator.grid=512` and a separate ablation name. Use the selected training boundary settings for checkpoint evaluation.

### Acceptance checks

Read both training updates and the engine check in the Slurm output and offline W&B run. Estimator metric names below carry the prefix `policy/estimator/`.

1. **Snapshot, split and optimizer updates.** Verify both package import paths and the kernel path against the frozen snapshot. Require 663 training and 262 validation prompts on each rank, two completed optimizer updates, a positive first optimizer update in `policy/max_relative_layer_update`, and no checkpoint directory. The engine probe saves the first 4,096 entries of the unpacked `layers.0.mlp.down_proj.weight` at load one. At load two it compares that fixed slice to the trainer in engine dtype. For each rank, require `policy/engine_weights/rank_<r>/load == 2`, `matches_trainer == 1`, and `changed_from_first == 1` at the second load. A stale or mismatched slice fails the run.
2. **Fixed-prefix residual.** Read `mean`, `standard_error`, `prefixes`, `tries` and `groups` under `own_residual/fixed_512/`. Include one observation per try that reaches token 512 with room under the cap and has no stop ID or complete nonempty box in those 512 tokens. Include flat groups and allow an unfinished box. Require a finite prompt-clustered error per update. For the two disjoint prompt batches, combine the means as (k₁m₁ + k₂m₂)/(k₁ + k₂) and the errors as √[(k₁s₁)² + (k₂s₂)²]/(k₁ + k₂), with k the eligible count. Apply the existing |m| ≤ 2s screen once to the combined result. Investigate a failed screen as a calibration discrepancy. The former 5.3% alarm rate was a simulation projection for a different estimator.
3. **Exact draw accounting.** Count actual positive boundary endpoints strictly before the first box start, or response end when boxless. Exclude terminal fragments. Require `sampled_grid_points == nonflat_grid_points`, where the retained names count real boundaries. Require `diagnostic_points == own_residual/fixed_512/tries == own_residual/fixed_512/prefixes`. At target 1,024 require `diagnostic_extra_points == diagnostic_points`, since no credit endpoint is token 512. Require `sampled_points == nonflat_grid_points + diagnostic_extra_points`, four actual returned draws per request, and `branch_draws == 4 * sampled_points`. Reconcile rank counts to global sums. For the fixed alternative, reuse eligible token-512 credit requests and count only missing diagnostics as extra requests.
4. **Cost.** Record each rank’s requested points, returned draws, generated tokens, prefill tokens, decode seconds and total branch seconds under `rank_<r>/`. Record `policy/rollout_seconds`, `policy/forward_backward_seconds`, `step_time` and aggregate `branch_tokens_per_gpu_second`. Price larger runs from the observed workload and slower rank.
5. **Applied credit.** Require finite `train/loss`, `optim/grad_norm` and both coefficient variances, positive weight effective sample size and `credit_loss_token_share == 1`. Record `applied_supported_credit_mass` and `applied_supported_credit_share` for each update. Mass sums |advantage × importance weight| / try loss length on loss tokens between adjacent actual sampled credit endpoints. Exclude anchor-only spans and the independent token-512 diagnostic from supported credit. Share divides by the same total across all loss tokens. Require positive mass and a finite positive share to demonstrate applied interior credit. A zero denominator leaves the share undefined. Report both values alongside `second_moment_ratio` and gradient norm.
6. **Split-half agreement.** Report early and late Pearson correlation, within-try Spearman correlation, zero-increment shares, stretch counts and eligible and defined try counts under `split_half/nonflat_groups/`. Use successive actual credit endpoints in both halves, never an inferred `end - grid` position. Each measured half uses two draws. The full-four Pearson figure is a Spearman–Brown projection. A constant half makes correlation undefined. These reliability figures carry no pass threshold.

## Main comparison

Propose one fresh pair from the same newly frozen snapshot. Both arms start from Qwen3.5-4B and use 663 training prompts, 262 validation prompts, 16 prompts × 8 tries per update, a 16,384-token cap, and 16 optimizer updates. Pair seed 0, prompt order, kernels, optimizer, microbatches and hardware. The sampled arm uses full-strength temporal differences, eight draws, paragraph boundaries with target 1,024 and window 256, and branch seed 71. The plain arm uses weight 0. Save final weights for both arms. These settings are a concrete proposal for Kaden to select.

Request two H200 GPUs per training arm. Propose a three-hour allocation for plain and nine hours for sampled, at most 24 allocated GPU-hours together. The smoke-based estimate with four diagnostic updates is about 3.8 plain plus 13.1 sampled GPU-hours, or 16.9 total. Allow about 0.2 more GPU-hours for startup and shutdown, plus endpoint saving and evaluation. Eight-draw cost extrapolates the four-draw smoke. The diagnostic cost estimate allocates branch time by point counts, so the longer token-512 suffixes can change it. The allocation limits provide room above that estimate. Storage of about 18 GB per paired seed was accepted in the 16:08 message. Premium H200 time and final settings require Kaden’s approval. [Cost and authority](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/reviews/audit_2026-11-26/codex_task4_smoke_result.md)

After that choice, add the two dated run-guard entries and freeze the reviewed build once. Run both requests from that snapshot, using the environment exports in the completed smoke request above. `UV_NO_ENV_FILE=1` makes the wrapper use the exported environment. Each command submits one arm.

```bash
bash cluster/run.sbatch --launch train +pilot=sampled ablation=task4-main-plain-s0 \
  train.max_steps=16 train.save_strategy=steps train.save_steps=16 train.save_only_model=true \
  wandb.mode=offline seed=0 objective.estimator.rule=td objective.estimator.weight=0 \
  objective.estimator.n=8 objective.estimator.boundary_rule=paragraph \
  objective.estimator.grid=512 objective.estimator.target=1024 objective.estimator.window=256 \
  objective.estimator.branch_seed=71 objective.estimator.sample_flat_groups=false \
  'objective.estimator.diagnostic_updates=[]' \
  --gpus=2 --time=03:00:00 --queues=kempner_h200:kempner_krajan_lab:nvidia_h200 \
  --sbatch='--no-requeue --cpus-per-gpu=8'

bash cluster/run.sbatch --launch train +pilot=sampled ablation=task4-main-sampled-s0 \
  train.max_steps=16 train.save_strategy=steps train.save_steps=16 train.save_only_model=true \
  wandb.mode=offline seed=0 objective.estimator.rule=td objective.estimator.weight=1 \
  objective.estimator.n=8 objective.estimator.boundary_rule=paragraph \
  objective.estimator.grid=512 objective.estimator.target=1024 objective.estimator.window=256 \
  objective.estimator.branch_seed=71 objective.estimator.sample_flat_groups=false \
  'objective.estimator.diagnostic_updates=[3,7,11,15]' \
  --gpus=2 --time=09:00:00 --queues=kempner_h200:kempner_krajan_lab:nvidia_h200 \
  --sbatch='--no-requeue --cpus-per-gpu=8'
```

`diagnostic_updates` contains one-based optimizer-update numbers. `null` means every weighted training update, preserving the previous schedule. `[]` disables diagnostics. The sampled proposal uses updates 3, 7, 11 and 15. Other updates send only credit requests and omit residual metrics. Credit points still follow the selected rule, including a fixed-rule credit point at 512 where applicable.

### Read the first main update

Inspect the frozen import paths, kernel path, split identities and 663/262 prompt counts on each rank. Read finite loss and gradient norm, positive first optimizer movement, coefficient and loss-coefficient variances, importance-weight effective sample size, and loss-token share. On sampled credit, read positive applied supported mass and its share, plus `second_moment_ratio`. Plain has zero branch points and draws.

Reconcile each rank’s counts with their global sums. With the proposed `sample_flat_groups=false`, require `sampled_grid_points == nonflat_grid_points`, `sampled_points == nonflat_grid_points` and `branch_draws == 8 * sampled_points` on update 1. Diagnostic counts are zero and `own_residual/fixed_512/*` is absent. Record branch tokens, prefill tokens, decode time, total branch time, rollout time and forward/backward time. Reprice the requested budget if observed costs materially differ.

Read early and late Pearson cells and the all-increment within-try rank under `split_half/nonflat_groups/`. `all_within_try_spearman`, `all_eligible_tries` and `all_defined_tries` cover every sampled-to-sampled increment within each try. The late within-try rank cell is empty by construction when stretches are at least 1,024 tokens wide. Constant increments also make a rank undefined. Agreement has no pass threshold. Read `open_display_tries` to count scans ending inside a display, which can lose later boundaries.

At the second engine load, require the existing weight check on both ranks to report load 2, `matches_trainer == 1` and `changed_from_first == 1`. Update 1 establishes execution and applied credit. The first paired calibration evidence arrives at update 3. Keep these checks inside the main run.

### Paired calibration checks

For each scheduled sampled update, read `<run>/calibration/update_00003_rank_0.jsonl` and the corresponding file for every rank and update. Each eligible token-512 try contributes one row, including flat groups. The row records `attempt_id`, `update`, `rank`, `global_row`, `prompt_id`, `trainer_reward`, `original`, and ordered `draws`. Each original or draw record contains `score`, `total_length`, `has_box` and `finish_reason` (`stop`, `length` or `unknown`). Length counts completion tokens, including the shared prefix for a restarted draw. The original score uses the unchanged original completion IDs.

Require row counts to equal each rank’s `diagnostic_points`, with unique `(update, global_row)` keys and exactly eight restarted draw records per row. Check prompt identity and trainer reward against the original try. Retain boxless and capped draws in the denominator. A stopped completion can contain a box, and a capped completion can contain one too. Compare their joint counts using both fields. At paragraph target 1,024, require `diagnostic_extra_points == diagnostic_points`, `sampled_points == nonflat_grid_points + diagnostic_points` and `branch_draws == 8 * sampled_points`.

The pinned trainer returns the original completion IDs without the engine’s finish reason. For this pilot, a terminal stop ID takes precedence even at token 16,384. An original ending at the cap without a stop ID gets `length`. An earlier end without a stop ID or an unrecognized engine finish reason gets `unknown`. Each such original or restarted draw counts once in `own_residual/fixed_512/unknown_finish_reasons` and retains its score.

Every row must have `trainer_reward - original.score == 0` exactly. Any mismatch must produce the loud grading disagreement report and a positive `grader_mismatches` metric. Resolve such a mismatch before interpreting the policy comparison. Under `policy/estimator/own_residual/fixed_512/`, read `trainer_minus_original` and `trainer_minus_original_standard_error`, then `original_minus_restarts` and `original_minus_restarts_standard_error`. Both errors cluster by prompt. The existing `mean` and `standard_error` retain trainer reward minus restarted mean, with `prefixes`, `tries` and `groups` supplying denominators.

Check `attempt_id` before pooling. Slurm rows carry `slurm/<job_id>/<restart_count>`, with restart count zero on the initial launch. Outside Slurm, `process/<start_time>` identifies each rank’s process. Pool the four fresh updates from the same launch attempt, grouping by `prompt_id` across updates and ranks. For residual d and eligible count k per prompt, the mean is Σd/Σk. For P contributing prompts, its standard error is √[P/(P−1) × Σ(d−mean×k)²]/Σk. Report the previous smoke separately. Apply the existing absolute-mean-at-most-two-standard-errors screen to the pooled trainer residual once. Inspect the two paired differences and finish records to locate a failed screen. A common-grader restart gap with aligned rows and horizon limits the claim about calibrated credit. The main endpoint still measures the implemented sampler’s policy effect.

### Endpoint comparison and choices

Evaluate base and both final checkpoints on the same 262 validation prompts, using `+pilot=sampled_eval`, `eval.first_box_draws=4`, `eval.temperature=1.0` and the same `seed` on all three evaluations. Use each arm’s selected estimator settings and `ckpt=checkpoint-16` for its endpoint. Keep `eval.delete_evaluated=false`. Pair by prompt identity and draw seed in `outcomes.jsonl`. Report sampled minus fresh plain first-box success and a paired 95% bootstrap interval over problems. Report the base-relative differences and measured training and evaluation costs. One training seed estimates uncertainty across evaluation problems, while training-seed variation remains unmeasured.

Kaden can select each open setting through these config values before freezing the main snapshot.

| Setting | Concrete proposal |
|---|---|
| Credit rule | `objective.estimator.rule=td` |
| Sampled strength | `objective.estimator.weight=1` |
| Plain strength | `objective.estimator.weight=0` |
| Boundary rule | `objective.estimator.boundary_rule=paragraph` |
| Target width | `objective.estimator.target=1024` |
| Forward window | `objective.estimator.window=256` |
| Fixed-rule spacing | `objective.estimator.grid=512` |
| Draws per point | `objective.estimator.n=8` |
| Credit sampling of flat groups | `objective.estimator.sample_flat_groups=false` |
| Optimizer updates | `train.max_steps=16` and `train.save_steps=16` |
| Training seed | `seed=0`, with any replication chosen separately |
| Branch seed | `objective.estimator.branch_seed=71` |
| Diagnostic schedule | Sampled `objective.estimator.diagnostic_updates=[3,7,11,15]`, plain `=[]` |
| Endpoint storage | `train.save_strategy=steps`, `train.save_only_model=true` |

The two command lines request allocation through `--gpus`, `--time` and `--queues`. These are launcher arguments. Kaden selects their final values with the compute budget. The current pilot launcher requires the H200 queue shown above. The first-update checks, real two-rank record writing, live draw ordering, calibration and held-out effect require the GPU run.

### Pre-freeze CPU checks

The final one-core unit suite reported 398 passed and nine slow cases deselected. The test process was stopped after its summary. At the previous review, both main command lines composed to the requested estimator, diagnostic schedule, seed and checkpoint settings.

A differential unit check ran the reviewer's 12-try batch against the current source and `frozen_task4_smoke` in separate interpreters. The fixture supplied synthetic finish reasons, prompt identities and a temporary run folder for the new records. Both credit rules, three weights, both flat-group settings and two row slices gave 24 configurations. Coefficient bits, all 312 requests (prompt and prefix IDs, horizon, seed and draw count), FLOPs and 1,184 legacy metric cells matched. Timing and throughput were excluded. The plain arm now omits residual metrics. The earlier review also checked the original archived coefficient bits and requests against the frozen source. The diagnostic on/off unit test compares requests, seeds and coefficient bits with a stub engine. A live engine can produce different seeded draws when the request batch changes.
