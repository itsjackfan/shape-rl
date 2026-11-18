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

## ssl-1
- 2026-11-17 17:07 `ssl-1`: attempt to create an encoded association between the specific token identities / model hidden states at decode-time and prospecive task success

TRAIN PIPELINE:
1. pass the model over and over across a subset of prompts with verifiable rewards, collecting model hidden states and encoding them at every point in time
    a. at each step, inject something like "the correct answer is: (ANSWER)" and measure the log-likelihood of this appearing next, as well as check what the LLM itself will generate (collect hidden state + logprobs output)
2. given this dataset, contrastively learn across hidden states a landscape / encoding that can accurately predict on a held-out test set
3. check if this offers RLVR training benefit

    - 2026-11-18 09:17 `s0-data`: train pipeline step 1
    - 2026-11-18 09:17 `s0-belief`: train pipeline step 2 based on hidden states + ablated auxiliary info/loss
