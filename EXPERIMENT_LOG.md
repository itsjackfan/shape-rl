# Experiment log

Written by humans only. Format (the run guard checks for the ablation line under its `## <exp>` heading):

```
## <exp> (branch: <exp>)
<2 sentences: question + hypothesis>
- YYYY-MM-DD HH:MM EST — <ablation>: <one-liner: what this ablation tests>
```

Failed experiments: add an entry here on main with branch, code changes, and why it failed.

## main (branch: main)
- 2026-11-05 19;34 - smoke: setting up all of the infrastructure and running an initial RL smoke run on Qwen 3.6 27B/35B; using TRL and DeepSpeed optimiser on the FASRC cluster
    - Changes: all of the above
    - Expected: W
    - Results: 

## cf-data (branch: cf-data)
- 2026-11-06 03:40 EST — smoke50: [agent] rollout smoke on 50 prompts (Qwen3.5-4B, thinking off, cap 4096): grader check on real outputs, truncation rate, throughput, split-half label noise
- 2026-11-06 04:20 EST — smoke50: [agent] encode smoke on the smoke50 rollouts: last-layer states at branch points, throughput
- 2026-11-06 04:20 EST — smoke50-ssl: [agent] ssl smoke: one estimator, one seed on the smoke50 dataset (pipeline check, not a result)
- 2026-11-06 04:40 EST — full: [agent] counterfactual dataset (rollout + encode): all GSM8K+MATH train prompts x 8 samples, cap 16384, branch on prompts with 0 < pass rate < 1; 32 shards on kempner_requeue
- 2026-11-06 05:09 EST — smoke-ck: [agent] smoke of the checkpointed vLLM engine loop (stage A + one branch chunk), 40 prompts, cap 2048, MIG slice

## ssl-est (branch: ssl-est)
- 2026-11-06 04:48 EST — b0: [agent] baseline B0: per-prompt pass rate over the 8 oracle samples (GRPO's baseline) as the value of every prefix; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — b1: [agent] baseline B1: logistic regression on entropy and logprob of the prefix's last token; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — b2: [agent] baseline B2: linear (logistic) probe on frozen last-layer h; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — b3: [agent] baseline B3: MLP value head on frozen h regressed on MC success rates (the learned critic); dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — c0: [agent] C0: label-free trajectory InfoNCE projection z = g(h), linear readout; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — c1: [agent] C1: supervised contrastive projection (same prompt, same success-rate bucket), linear readout; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — c2: [agent] C2: counterfactual-pair contrastive projection (|dQ| <= 0.25 positives, > 0.25 hard negatives), linear readout; dataset cf-data/full, 3 seeds
- 2026-11-06 04:48 EST — c3: [agent] C3: k-means (64 clusters) on the best contrastive z, cluster-mean value; dataset cf-data/full, 3 seeds
- 2026-11-06 06:01 EST — ssl-smoke: [agent] ssl launcher smoke on CPU (--gpus 0): b2, one seed, on the 9-chunk preliminary index of cf-data/full (pipeline check, not a result)
- 2026-11-06 06:04 EST — ssl-smoke2: [agent] ssl launcher smoke on CPU (--gpus 0), rerun after the empty-test fix: b2, one seed, preliminary index of cf-data/full (pipeline check, not a result)

## ssl-cluster (branch: ssl-cluster)
Hypothesis 2 in RL: the k-means cluster value on the contrastive projection as the per-token baseline, against a learned critic and GRPO at equal training FLOPs (7.5e17 per arm, Qwen3.5-4B, 2 GPUs, one seed).
- 2026-11-08 18:20 EST — c3-head: [agent] export the k-means estimator head (64 clusters on the counterfactual-pairs projection), seed 0
- 2026-11-08 18:20 EST — c2-head: [agent] export the linear readout head on the same projection, seed 0
- 2026-11-08 18:20 EST — b3-head: [agent] export the MLP critic head on raw states, seed 0
- 2026-11-08 18:20 EST — base: [agent] base-model eval on the 6 benchmarks (FLOPs 0)
- 2026-11-08 18:20 EST — grpo: [agent] standard GRPO, 8 rollouts per prompt, 7.5e17 training FLOPs
- 2026-11-08 18:20 EST — hkmeans: [agent] k-means cluster value as the per-token baseline (proposal hypothesis 2), 7.5e17 training FLOPs
- 2026-11-08 18:20 EST — hcritic: [agent] learned MLP critic refit online, 7.5e17 training FLOPs
- 2026-11-08 18:20 EST — hvalue: [agent] linear readout on the same projection (readout ablation), 7.5e17 training FLOPs

## ssl-hard (branch: ssl-hard)
The ssl-cluster comparison on harder training problems: only the GSM8K + MATH train prompts that the base model solves sometimes but not always (mixed_solve, 2,584 prompts, base solve rate 0.67). Same arms, heads, budget (7.5e17 training FLOPs, evals every 1.5e17), Qwen3.5-4B, 2 H200, one seed. Up to 10 passes over the data (10 seeded copies read in order, train.shuffle_dataset=false; a requeue resumes at the exact position), so that the FLOP budget ends each run; resume checkpoints every 10 steps (ssl-cluster: FLOP marks only).
- 2026-11-09 15:44 EST — grpo: [agent] standard GRPO, 8 rollouts per prompt, on mixed_solve, 7.5e17 training FLOPs
- 2026-11-09 15:44 EST — hkmeans: [agent] k-means cluster value as the per-token baseline (proposal hypothesis 2), on mixed_solve, 7.5e17 training FLOPs
- 2026-11-09 15:44 EST — hcritic: [agent] learned MLP critic refit online, on mixed_solve, 7.5e17 training FLOPs
- 2026-11-09 15:44 EST — hvalue: [agent] linear readout on the same projection (readout ablation), on mixed_solve, 7.5e17 training FLOPs
- 2026-11-09 17:31 EST — hkmeans-lam1: [agent] hkmeans with GAE factor 1 (objective.estimator.lam=1.0: A_t = r - V(s_t) at every token; one change against hkmeans; a secondary ablation, the primary test stays hkmeans against hcritic), on mixed_solve, 7.5e17 training FLOPs

## ssl-diag (branch: ssl-diag)
Exploratory diagnosis of why the value-based arms of ssl-cluster degrade, and of how to shape hidden states for within-problem credit. Training diagnostics (shape_rl.diagnostics, diag.* in train.yaml); offline probes in scripts/tmp_ssl-diag/. Not a compute-matched comparison.
- 2026-11-10 02:55 EST — diag-smoke: [agent] 2-step ZeRO-3 smoke of the training diagnostics (hkmeans on mixed_solve, every diag.* = 1): accept if optim/grad_norm/total matches the trainer's grad_norm and the repr/adv/sample outputs appear
- 2026-11-11 04:24 EST — diag-smoke2: [agent] relaunch of diag-smoke (stopped by the run guard: src/shape_rl/ssl.py changed after its launch, the approved fit_head fix); same 2-step ZeRO-3 smoke of the training diagnostics and the same acceptance check
- 2026-11-11 11:52 EST — hard-pilot-deepscaler: [agent] stage-A pilot of the harder setting (user approval 2026-11-11): 320 DeepScaleR-Preview problems (copies of evaluation problems excluded) x 8 tries, Qwen3.5-4B, thinking off, cap 32,768 tokens, no continuations; measures solve-rate mix, lengths and cut-off rates by cap to choose the set and cap
- 2026-11-11 11:52 EST — hard-pilot-dapo: [agent] the same stage-A pilot on 320 DAPO-Math-17k problems (copies of evaluation problems excluded; its answer-format instruction replaced by the project prompt)
- 2026-11-11 13:50 EST — hard-a-dapo: [agent] stage A of the harder setting: 3,000 more DAPO-Math-17k problems (offset 320 in the pilot's seeded draw, so none repeats) x 8 tries, Qwen3.5-4B, thinking off, cap 32,768 tokens, no continuations; with the pilot it feeds the Monte Carlo set and the tight supervised control
- 2026-11-11 16:26 EST — hard16-dapo: [agent] competition math as the difficulty level above MATH Level 5 (a side agent's correction, forwarded by the user 2026-11-11): 3,000 DAPO-Math-17k problems (offset 320 in the pilot's seeded draw, none repeats) x 8 tries, Qwen3.5-4B, thinking off, cap 16,384 tokens (the locked cap), stage A only; tries are cut at their first boxed answer afterwards
- 2026-11-11 16:51 EST — hard16c-dapo: [agent] as hard16-dapo (cancelled before it started), on the cleaned competition-math set: English problems only, no answer-format wording of their own, one answer key per near-duplicate group, one problem per group, none of the pilot's problems (exclusion list exclude_dapo17k_clean.json); 3,000 problems x 8 tries, cap 16,384, stage A only
