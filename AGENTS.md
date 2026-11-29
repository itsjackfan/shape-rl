# shape-rl protocol

Geometry-based RL / self-supervised advantage estimation for LLM post-training (see `CS2823r_Formal_Proposal.pdf`; text copy `proposal.md` in the main checkout).
Built on TRL `GRPOTrainer` (pinned dependency, subclassed — not vendored). Runs on Harvard FASRC (SLURM).

   - Exception (Kaden, 2026-11-06): the autonomous agent running `prompts/SSL_GOAL_PROMPT.md` in its own cluster clone edits code without waiting for approval, launches its own jobs on the Kempner Krajan lab account, and writes its own run-guard lines tagged `[agent]`. The other rules above still bind it. That goal ended on 2026-11-06 (final report); the exception does not cover later goals.

## Layout
```
configs/              Hydra. train.yaml, eval.yaml share base.yaml
  model/              one yaml per model (path for from_pretrained)
  objective/          estimator (_target_ or null = TRL built-in), rewards, dynamic_sampling + trl: GRPOConfig kwargs
                      (_base.yaml shared by grpo, dr_grpo, dapo, noop, step_credit and sampled_credit)
  lm_eval/            local lm-eval tasks (math500: minerva_math500 without its antlr4 4.11 check)
  data/train/         one yaml per train set (_target_ loader); enable via data/train=[a,b]
  data/eval/          one yaml per benchmark: lm-eval task, suite, primary metric
  rollout/            counterfactual rollout dataset settings
src/shape_rl/
  paths.py            exp = git branch; run dir; never-overwrite; run guard
  tracking.py         the only WandB interface; fixed metric namespaces
  data.py             train loaders -> {prompt, answer, suite}; prompt_id and split_of (problem identity and split)
  rewards.py          grade (last \boxed of a finished response) + Correctness (RL reward = grade; truncated = 0)
  advantage.py        AdvantageEstimator base (forward -> (n,) or (n, T)); one subclass per ablation
  trainer.py          ShapeTrainer(GRPOTrainer): estimator, DAPO dynamic sampling, FLOP count/budget, per-suite metrics
  flops.py            model FLOPs of the training process (the compute-matching axis)
  train.py, evaluate.py  Hydra entrypoints (RL, lm-eval)
  rollout.py          counterfactual rollouts (vLLM): traces -> branch points -> MC labels of V(s_t), Q(s_t, a)
  hidden.py           last-layer states at selected token positions
src/credit/           step-wise credit from answer geometry (ssl-diag): data.py tries, points, references; _cache.py functional
                      cache layers; encoder.py frozen model and cue adapter; estimator.py
                      readout, losses, self-prediction target; train.py one loop for every arm; evaluate.py extract, score, pair;
                      reader.py online reader for the policy trainer; kernels.py fast-kernel settings fixed
                      by kernel_table/ (chosen by agreement with float32), verified before every save, fingerprint in outputs
src/credit_studies/   studies on saved tries, one folder per question; README.md lists every file. Run a program as
                      python -m credit_studies.<folder>.<module>. yardstick.py ranking rules; band_table.py table of readers;
                      spr/ self-predictive trainer and value test; next_state/ later-state learner; span_change/ span-change head;
                      peer_readout/, own_ending/, peer_banks/ readout studies; policy_replay/ policy pilot scoring;
                      intermediate_target/ window-mean cache; reader_checks/ checks that a change left results unchanged
cluster/              launch.py (log gate, queue choice, sbatch), run.sbatch, zero3.yaml, setup.sh, hooks/post-commit
tests/                shape + smoke tests in shape_rl/, credit/, credit_studies/<folder>/ (mocked hub/lm-eval; `-m slow` runs
                      a tiny real GRPO step); credit/test_training_exact.py fixes exact results of short training runs
scripts/tmp_<exp>/    job wrappers (py.sbatch, cpu.sbatch) and flat programs; README.md lists every file. In tmp_ssl-diag the
                      corpus and early-credit dataset programs stay flat under their names: corpus_runbook.md copies them by path
```

## Idioms
- Minimal code, Torch/HF idioms, no defensive checks, comment only non-obvious info.
- Code structure (Kaden, 2026-11-24): run [`deslop-please`](https://github.com/deterministic-machines/deslop-please)'s lints to check for sloppy code structure; for Python use its port `pyslop` (`python ~/.claude/skills/pyslop/pyslop.py <paths> --unresolved`).
  Errors it flags must be fixed from first principles, don't do mechanical moves to hide them.
    - `module-cycle` & `tangle`: what is the intended layer of abstraction? Which module should be at which layer?
    - `field-leak` & `shallow-module`: Why we have these fields/functions at all? What are the patterns of use? Can they be hidden behind a narrow interface? Don't fix each leak one at a time, fix them holistically, at root; no monkeypatching.
    - Draw a diagram to help the user understand the before and proposed after structure.
- Readability (Kaden, 2026-11-24): run `codehygiene` on touched files (`python ~/.claude/skills/codehygiene <files> --check --no-color`); fix genuine squiggles (>= 0.55) in at most two passes; skip openly where a fix would change behavior or fight the language.
- Tests (Kaden, 2026-11-24): whenever tests change, apply `prune-tests`: keep only tests anchored to intended behavior (each fails on a regression, and only on one); no two tests guard the same behavior; no production code exists only for tests.
- Tensor dims: Shazeer suffixes (`rewards_N`, `x_BLD`) with a one-docstring legend at the top of each file. Prefer einsum/einops.
- Hot-swap by config, not flags: new estimator = subclass in `advantage.py` + `configs/objective/<name>.yaml`; new train set = function in `data.py` + `configs/data/train/<name>.yaml`; new benchmark = `configs/data/eval/<name>.yaml`; new model = `configs/model/<name>.yaml`.
- All metrics go through `tracking.py`. Namespaces: `train/*`, `test/*`, `optim/*`, `progress/*`, `perf/*`, `policy/*` (ablation-specific). Don't invent new top-level namespaces.
- Tests: shape + smoke only. `uv run pytest -m "not slow"` before handing over any change; `uv run pytest` for trainer changes.

## Experiments
`<exp>` = short descriptive name of the hypothesis. One change per ablation.
1. `git worktree add ../shape-rl-<exp> -b <exp>` (exp is read from the branch name).
2. Propose changes; edit only after approval.
3. Hand the user the launch command (run from the synced worktree on a FASRC login node), e.g.
   `uv run --env-file .env python cluster/launch.py train ablation=<abl> objective=dr_grpo --gpus 4`
   `uv run --env-file .env python cluster/launch.py eval ablation=<abl> ckpt=checkpoint-500`
   One job per launch; each ablation needs its own log line, dir and run.
4. Run guard: train/eval refuse to start unless `EXPERIMENT_LOG.md` has `- YYYY-MM-DD HH:MM EST — <abl>: <what it tests>` under `## <exp>`. The user writes it.
5. Outputs: `$SHAPE_RL_OUTPUT_ROOT/<exp>/<ablation>/` (default `outputs/`), never overwritten. WandB run `<exp>/<ablation>`, group `<exp>`; evals log `test/*` into a second run `<exp>/<ablation>/eval` (same group) against `test/flops` (and `test/step`). Compute matching = equal `progress/flops` (training process only: generation, scoring and training passes, estimator; dataset building excluded); use `budget.max_flops` / `budget.save_every_flops`.
   Disk (about 60 GB per 4B checkpoint): evaluate each checkpoint. A checkpoint eval then deletes every evaluated checkpoint
   except the newest complete one, which a requeue needs (`eval.delete_evaluated`; set false to keep them).
6. Smoke/failed/test runs not needed for a writeup: once the user has processed results, remind them to delete; delete on approval.
7. Done: success -> merge to main. Failure -> keep branch, push; the user adds an entry in main's log (branch, code changes, why it failed).
8. Agents: commit only with the user's explicit approval, and push only when the user asks. Until the CI push gate exists
   (`~/docs/agent-ecosystem/ci-push-gate.md`), no session pushes on its own. Never force-push or rewrite history.

## Cluster
- Queues: always `kempner_requeue` (account `kempner_ydu_lab`) or `gpu_requeue` (account `ydu_lab`; denies kempner accounts), whichever has the earlier `sbatch --test-only` start. Other users set `SHAPE_RL_QUEUES` in `.env` (for example `kempner_requeue:kempner_krajan_lab`). Kaden (2026-11-08): use
  `kempner_requeue` freely; the paid premium partitions (`kempner_h100`, `kempner_h200`) only when he says so. `kempner_rtx` only when needed; keep it to a minimum.
- `cluster/launch.py` picks the earliest (partition, account, GPU type) by `sbatch --test-only`; GPU types are >=80GB only (H200, H100, A100-80GB, RTX PRO 6000). `--rtx` adds `kempner_rtx`.
- Requeue partitions preempt: a requeued job reuses its run dir (`paths.job_dir`) and resumes from the last checkpoint (with the FLOP count and the online estimator head: `shape_state.pt`); up to `save_steps` of work is lost. launch.py passes `exp=` and `code=<hash>`: a requeued job refuses changed code. SLURM logs append to `<output_root>/<exp>/slurm/`.
- Code lives in git locally only. Every commit rsyncs the worktree to `fasrc:/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/<branch>/` (`cluster/hooks/post-commit`, needs an open `ssh fasrc` ControlMaster; enable with `git config core.hooksPath cluster/hooks`). It writes `.gitinfo` (branch + commit), which gives `exp` on the cluster. Never edit code in these rsync mirrors. Exception: an agent running on the cluster works only in its own git clone (worktrees beside it, hook off) and pushes only when asked.
- Once per synced worktree, and after dependency changes: `bash cluster/setup.sh` (uv sync with the `cluster` extra = vLLM + DeepSpeed; downloads `configs/model/*` weights). Jobs use `uv run --no-sync`.
  The venv goes on scratch, never under `$HOME`: `UV_PROJECT_ENVIRONMENT=$SCRATCHDIR/venvs/shape-rl-<branch>`
  (`~/CLUSTER_GUIDE.md` section 6). A venv shared by several worktrees has the package of one of them installed: on the
  login node run the launcher with `PYTHONPATH=$PWD/src` (run.sbatch puts the worktree's `src` first in jobs). Copy results that must survive the 90-day purge to `$PERSISTDIR` (holylabs).
- `.env` (cluster only, never committed; see `.env.example`): WandB/HF tokens, `SHAPE_RL_OUTPUT_ROOT` on netscratch (purged: copy keepers to holylabs), `HF_HOME` = the shared lab cache `/n/netscratch/ydu_lab/Lab/jfan425/hf_cache` (same as dec-mas).
- Jobs set `train.use_vllm=true` / `eval.backend=vllm`. Full-param RL on 27B/35B needs several GPUs (~430GB with ZeRO-3); eval fits on 1.
