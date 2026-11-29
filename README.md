# shape-rl: chunk credit and policy training

Status checked against FASRC SLURM on 2026-11-29, 16:31 EST; no jobs are running or queued for jfan425.
Active implementation: `.codex/worktrees/spr` (branch `spr`), not the legacy training code on `main`.
This document records implementation and job status; experiment conclusions remain human-authored in `EXPERIMENT_LOG.md`.

## Measuring which reasoning steps help
- The current method compares the model's answers immediately before and after each paragraph. At each stopping point, keep the question and all reasoning so far, then ask the model to give its final answer.
    - SAMPLING: Generate several answers from that same stopping point and count the fraction that are correct.
- A paragraph's credit, called its delta, is the correct-answer fraction after that paragraph minus the fraction before it.
- We increase from 8 to 64 answers per stopping point to reduce random variation; another comparison uses changes in the known answer's log probability.
- Solutions come from 2,476 problems in GSM8K and MATH, two collections of math questions with known answers.

## Self-supervised and self-predictive encoders
- Frozen last-layer states before and after each paragraph feed the credit predictors; evaluations split by prompt.
- Contrastive learning classifies the current paragraph using boundary states and their difference, followed by a fitted readout.
- Labels are negative for delta ≤ −0.25, neutral for |delta| ≤ 0.05, and positive for delta ≥ 0.25.
- Intermediate deltas are excluded from classification, but retained for regression.
- Self-predictive representation (SPR) training predicts the next latent state with a BYOL-style objective, with or without a next-paragraph class head.
- Delta SPR instead regresses the current paragraph's delta using a Huber-loss head; the head-free variant uses a ridge readout.
- Ablations include sampled-probability versus gold-log-probability targets, raw-state readouts, and position/prior-probability baselines.
- Jobs `64457130–64457133` and `64457137` complete the 64-sample regression/classification variants.
- Encoder export `64622085` completes; GRPO uses the contrastive classifier, not the SPR delta regressor.

## Current three-arm GRPO comparison
- Arms: unchanged Qwen3.5-4B, plain group-relative policy optimization (GRPO), and paragraph-weighted GRPO.
- Training uses 274 mixed-outcome prompts from `s0-data`; this is not Kaden's inaccessible 663-prompt training split.
- Both trained arms use 16 updates, 16 prompts per update, 8 completions per prompt, seed 0, and two GPUs.
- Settings: full bf16 fine-tuning, ZeRO-3, constant learning rate 1e-6, temperature 1, 16,384-token cap, thinking disabled, no KL penalty.
- Reward grades the first nonempty boxed answer; loss excludes tokens after that answer.
- The frozen classifier assigns paragraph weights to token advantages without additional answer sampling.
- With k = 2, sign-aware weighting applies 2 when predicted credit agrees with the advantage sign, otherwise 1/2.
- Neutral paragraphs and the first paragraph retain weight 1; this differs from unconditional positive/negative reward scaling.
- Training jobs `64622119` (plain) and `64622135` (weighted) complete; earlier attempts include failures and cancellations.
- First-answer evaluation jobs `64732638`, `64732640`, and `64732643` complete for the three arms.
- Evaluation targets MATH-500 and 500 GSM8K test questions, with four matched seeded draws per problem; auxiliary evaluations target GPQA/MMLU.

## Next steps
- Inspect completed evaluation artifacts before interpreting SLURM completion as experimental success; check failed auxiliary evaluation attempts separately.
- Compare all three `outcomes.jsonl` files using `scripts/tmp_spr/pair_compare.py`; report paired differences with problem-level bootstrap intervals.
- Have the researcher record conclusions and any new ablations in `EXPERIMENT_LOG.md` before launching further runs.
- Preserve selected checkpoints and evaluation artifacts from netscratch to holylabs; review obsolete smoke/failed outputs before approving deletion.
- Sources: legacy experiment log, project Claude session `ac40d99e-0e07-416e-b675-4227a8a781f2`, `spr` code/configs, and live SLURM accounting.
