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

## spr (branch: spr)
HYPOTHESIS: it is shown that models can effectively encode the predicted next state as a latent and project on that; we posit that you can tweak this objective to match the desired answer and use a signal within that latent (either how causal it is to the answer, how much it causes the reward to change when taken out of the sequence, etc.) as the causal signal.
1. establish causal relationships between certain tokens and the answer
2. take latent signals in those tokens to learn as positive pairs
3. SPR: train an encoder to predict the advantage of future states (instead of just matching them)

- 2026-11-24 16:43 `spr-attr-qwen`: in a similar vein to CS2420, break the sequence up into chunks of tokens and, for each chunk, sample removals to determine causal attributions and how they're related to attention scores, entropy of those tokens in the forward pass, entropy of an answer appended directly after those tokens, etc.
    - ABL1 `spr-attr-entropy` `spr-rescore-entropy`: for each rollout, track baseline metrics of last-layer attention scores, entropy of the current tokens, logprobs of the gold answer appended directly after the last token, entropy of the gold answer appended directly after; no rollout chunking, etc.
    - ABL2 `spr-chunkattr-counterfactual-loo` `spr-rescore-loo`: starting from a gold rollout, move a sliding window indexed by size and start index across the sequence and see the changes in the answer-based metrics above (logprobs, entropy, and attention scores); each token has an attribution score that is the average of all of the different windows it's part of (e.g. each token with window length 3 should have 3 different scores unless they're on the end)
    - ABL3 `spr-chunkattr-counterfactual-shapley` `spr-rescore-shapley`: same as `counterfactual-loo`, except with random Shapley-style random sampling across multiple randomly-indexed windows at once
- 2026-11-25 13:56 `spr-chunkattr-loo-paragraphs` `spr-chunkattr-loo-lines` `spr-chunkattr-shapley-paragraphs` `spr-chunkattr-shapley-lines`: same attribution ablation as above, but instead of chunks split by lines and paragraphs instead
- 2026-11-26 10:05 `spr-ent-split-tests`: same three attribution ablations as above, but targeting chunks and tokens that are split by high-entropy tokens at a particular threshold instead; attribute both on samples of specific tokens, as well as samples of chunks delineated on high entropy
    - 2026-11-26 10:06 `spr-ent-poc`: first, check if the high-entropy token artifact still exists, and check the length distribution of splitting by high-entropy tokens across a trace
    - 2026-11-26 11:20 `spr-attn-poc`: check for high-attention token artifacts a la H2O
    - 2026-11-26 11:56 `spr-attn-reg-poc`: H2O accumulated attention probe across each head with prompt tokens included (faithful to the original setup), but regularised by the length of the sequence that token could see
- 2026-11-26 18:02 `spr-attn-split-tests`: same three attribution ablations as above, but targeting chunks and tokens that are split by high-attention tokens at a particular threshold instead; attribute both on samples of specific tokens, as well as samples of chunks delineated on high attention
- 2026-11-26 23:43 `spr-attn-hidden-state-probe`: now that attn is proven causal, capture last-layer hidden states and see if it's possible to predict causality in an SPR-style method
- 2026-11-27 13:19 `chunkattr-causal-advantage`: at each rollout, sample a random set of indices of chunks; for each of the chunk indices i, calculate the credit of that chunk as P(correct answer at chunk i) - P(correct answer at chunk i-1), the difference before and after having reasoned through that chunk; probes should use both direct generative probes as well as logprob-based probes (looking at the logprobs of the answer sequence to see the distribution of correct answer); chunks will continue to be decided by paragraphs/newlines
    - 2026-11-27 15:08 `chunkattr-adv-attention-chunk`: same ablation as above, but chunked by high-attention tokens
    - 2026-11-27 15:10 `chunkattr-adv-probe`: training latent probes / contrastive probes on the signal given by causal-advantage

**GOAL: establish that there are causal relationships between certain tokens and answer correctness.** If causal relationships do exist, further work determining the direction of the relationship and better credit assignment can progress.


- 2026-11-24 16:49 `spr-attr-qwen-activations`: use gradient attribution-style methods to train an encoder over weight-space activations, where the weights that are considered "positive" are picked out by gradient attribution over a certain percentage threshold
    - ABL1 `spr-attr-qwen-act-naive`: present a set of questions and conduct rollouts / get teacher-forced cross-entropy scores compared against gold reasoning traces and answers; train an encoder on which activations, then based on the token activations, see if there are any patterns
    *NOTE*: this is likely for later on, where once we have specific tokens that are important or not, we can use this as a learned latent space to classify; we first need to understand how to assign credit across tokens and estimate the value function a priori

- 2026-11-29 00:17 `spr-grpo-plain` `spr-grpo-chunkweight`: does GRPO on all this stuff work finally
