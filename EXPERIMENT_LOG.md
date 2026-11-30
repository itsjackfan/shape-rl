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
- 2026-11-27 02:16 EST — half500-smoke: [agent] engineering smoke of the step-credit pilot: one real update, 15 prompts x 8 tries with one group split across two GPUs, weight 0.1, reader half_ext_s1 at update 500 (an earlier checkpoint of the pilot reader's run) with its own exclusion record; checks routing, online against offline values, weight zero equal to plain, conservation on the first-box loss mask, correction coverage, policy movement and reader cost
- 2026-11-27 02:16 EST — half1000-smoke: [agent] the same one-update smoke with the pilot reader half_ext_s1 at update 1,000 and its exclusion record
- 2026-11-27 02:16 EST — half1000-base: [agent] common base policy (Qwen3.5-4B, thinking off) on the frozen validation groups, four seeded first-box draws at temperature one
- 2026-11-27 02:16 EST — half1000-plain: [agent] pilot arm, plain credit (weight 0): 16 prompts x 8 tries, learning rate 1e-6, 3.75e17 training FLOPs, prompts disjoint from the reader's adapter training; evaluations at update 10 and at the end (pilot approved by Kaden 2026-11-27)
- 2026-11-27 02:16 EST — half1000-step01: [agent] pilot arm, full-window unclipped step credit at weight 0.1 from the frozen reader half_ext_s1 at update 1,000; otherwise identical to half1000-plain, reader FLOPs counted; evaluations at update 10 and at the end
- 2026-11-27 03:17 EST — is-weights-smoke: [agent] diagnostic outside the pilot: the same one-update smoke (15 prompts x 8 tries, reader half_ext_s1 at update 500, weight 0.1) from the working copy with added per-update statistics of the training library's per-try importance weight (share of tries with zero weight, effective sample size, lengths)
- 2026-11-27 05:09 EST — dhalf900-smoke: [agent] one-update smoke of the pilot's step-credit path with the eligible reader data_half_s1 at update 900 (same reader recipe and training problems as half_ext_s1, better development credit), its own exclusion record; also tests saving the exported weights only
- 2026-11-27 05:09 EST — dhalf900-step01: [agent] repeat of the pilot's step arm (weight 0.1, same prompts, seed, budget and settings) with the reader data_half_s1 at update 900; matched plain arm and base: half1000-plain and the common base evaluation (identical ordered prompt lists)
- 2026-11-27 05:09 EST — mhalf750-smoke: [agent] reserved: the same smoke with the open-set reader match_half_s1 at update 750; launched only if STATE.md says so
- 2026-11-27 05:09 EST — mhalf750-step01: [agent] reserved: repeat of the pilot's step arm with the open-set reader match_half_s1 at update 750; launched only if STATE.md says so
- 2026-11-27 05:09 EST — rep3-smoke: [agent] reserved for a further eligible reader; launched only if STATE.md says so
- 2026-11-27 05:09 EST — rep3-step01: [agent] reserved for a further eligible reader; launched only if STATE.md says so
- 2026-11-27 05:09 EST — rep3-plain: [agent] reserved for a matched plain arm if a repeat needs its own; launched only if STATE.md says so
- 2026-11-27 05:17 EST — half1000-step01b: [agent] relaunch of the approved pilot step arm half1000-step01 (same reader half_ext_s1 at update 1,000, weight 0.1, prompts, seed, budget and settings) after its first launch stopped at update 2 on the reader's kernel check; the only code change is that the reader inside a policy run checks forward kernels only
- 2026-11-27 13:26 EST — corpus2-tries: [agent] Task 1 of Kaden's locked tasks of 2026-11-27 ("generate additional training problems"): eight tries at the 16,384 cap for every pool problem without stored tries, generated once into a use-neutral folder; each problem's use (reader training, early-credit evaluation, reserve) is cut later from a rank fixed per near-duplicate group before generation, by thresholds that Kaden sets
- 2026-11-27 15:10 EST — task4-sampled-smoke: [agent] Task 4 of Kaden's locked tasks of 2026-11-27 (a policy experiment with sampled credit): integration smoke of the reviewed sampled-credit trainer, two real updates on two H200, temporal-difference rule at full strength, four continuations per point on a 512-token grid, no checkpoint saved; it tests the code path (engine weights, sampling, grading, cost), not the method
- 2026-11-27 16:29 EST — task4-sampled-paragraph-smoke: [agent] Task 4 of Kaden's locked tasks of 2026-11-27: integration smoke of the sampled-credit trainer with the forward-only paragraph boundary rule (target 1,024 tokens, window 256), two real updates on two H200, temporal-difference rule at full strength, four continuations per boundary, no checkpoint saved; it tests the code path (engine weights, boundaries, sampling, grading, cost), not the method
- 2026-11-27 18:21 EST — task4-main-plain-s0: [agent] Task 4 of Kaden's locked tasks of 2026-11-27, first paired comparison, PLAIN arm: the sampled-credit pilot at weight zero (per-try credit only), same frozen snapshot, prompts, seed 0, hardware and number of equal updates as the sampled arm; it is the fresh comparator for task4-main-sampled-s0; settings are fixed by Kaden before launch
- 2026-11-27 18:21 EST — task4-main-sampled-s0: [agent] Task 4 of Kaden's locked tasks of 2026-11-27, first paired comparison, SAMPLED arm: credit inside a try from sampled continuation values at stretch boundaries (temporal-difference rule), training seed 0 and branch seed 71; it tests whether accurate credit helps policy learning per update against task4-main-plain-s0, with the sampling cost reported separately; settings are fixed by Kaden before launch
- 2026-11-27 19:05 EST — early-credit-smoke: [agent] Task 2 of Kaden's locked tasks of 2026-11-27: ENGINE SMOKE of the early-credit dataset builder on 16 problems from the reader-training rank band (no evaluation problem), one non-preemptible H200, three hours at most; provisional defaults (paragraph boundaries 512 + 128, 32 continuations per prefix, four problems in flight), tries from the clean regeneration; it tests the code path (request counts against the plan, complete records, throughput, the two restart checks), not early credit
- 2026-11-27 20:12 EST — task4-main-smoke8: [agent] Task 4 of Kaden's locked tasks of 2026-11-27: two-update integration smoke of the FINAL sampled-credit code (paired calibration records, diagnostic schedule) at eight continuations per boundary, paragraph boundaries 1,024 + 256, temporal-difference rule at full strength, the token-512 diagnostic on both updates, training seed 1 (not the pair's seed 0), two H200, no checkpoint; it tests the calibration-record path on two real ranks, the grader-against-trainer rows and the eight-draw step time, not the method
- 2026-11-28 22:34 EST — early-credit-stage1: [agent] Task 2 of Kaden's locked tasks of 2026-11-27, FIRST STAGE of the early-credit dataset, approved by Kaden on 2026-11-28 ("Go ahead with stage 1"): the first 260 early-evaluation problems whose eight saved tries disagree (uninterrupted regeneration, copy rule content_nomination, split 0.50 / 0.85 / 1.00), one try per problem by the seeded rule, 32 sampled endings at every paragraph stretch boundary near 512 tokens. It measures how many tries show a change in value, how well two halves of 16 endings agree, and whether the released model and existing readers score above zero on early rank inside a try. About 33 H200-hours.

- 2026-11-29 20:33 - ssl-diag-spr-combo: combine ssl-diag LoRA-style readout heads with spr delta objective to predict delta to weight GRPO credit --> replace ssl-diag readout head with credit delta estimation + post-Q last-layer hidden state before and after chunk, predict a regression on the delta score as the readout; use 64 rollouts of data as in chunkattr-adv-probe
- 2026-11-29 22:40 - ssl-diag-spr-combo-onceread: same as above but efficient
- 2026-11-29 23:06 - ssl-diag-spr-combo-smoke: same as above but smaller sample size
- 2026-11-29 23:28 - ssl-diag-GRPO: using the frozen, trained lora adapter as a GRPO credit weight