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
    - Results: W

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
    RESULTS: not quite
- 2026-11-29 20:33 `better-classifier`: based on the chunkattr results, train a better classifier on the hidden states to better determine sign and magnitude; ablation sweep on classifier architecture using MLP, 
- 2026-11-29 20:33 `ssl-diag-spr-combo`: combine ssl-diag LoRA-style readout heads with spr delta objective to predict delta to weight GRPO credit --> replace ssl-diag readout head with credit delta estimation + post-Q last-layer hidden state before and after chunk, predict a regression on the delta score as the readout; use 64 rollouts of data as in chunkattr-adv-probe

## weight (branch: weight)
QUESTION: what is the optimal formulation for the per-step weighting mechanism that we use in GRPO?
HYPOTHESIS: 
- we will want both negative and positive weights (negative to sharply force down the segments that are not aligned with the result of the reward)
- reward should also be both negative and positive to account for the sign (i.e. change from 0/1 to -1/1)
- weighting proportional to the amount of credit given

POSSIBLE INPUTS:
 - The final score from each response, usually marked correct or incorrect.
    ABLATIONS: 0/1, -1/1
 - The average score of the other responses to the same question.
    NOTES: this seems like difficulty weighting
    ABLATIONS: use or not use difficulty weighting
 - Whether each response finished, stopped early, or reached a final answer.
    NOTES: finished + no final answer = BAD, finished + final answer = good, stopped early + final answer = ok, stopped early + no final answer = ok
    ABLATIONS: downweight stopped-early responses and upweight responses with a final answer

 - The score predicted by a frozen language model for each response.
    NOTES: looks at "is this correct?" and compares the yes/no logit difference as a weight
 - The score change between an original response and a version continued from an earlier point.
    NOTES: ???

 - The importance score for each text chunk, estimated by how much the predicted chance of success changes across it.
    NOTES: readout head that takes in the last-layer hidden state and deltas them
    ABLATIONS: signage -- exponential coefficient (multiply exponential coefficient by sign of reward), direct multiplication with the sparse reward if -1/1 weighting

 - The model’s internal signals at each point in the response.
    NOTES: hidden state input very standard, maybe there's a better way to take these inputs e.g. residual conn but eh

 - The predicted success chance for each unfinished response.
    NOTES: readout head as above in importance scoring


- 2026-12-04 11:26 `neg-init`:  massive ablation sweep across 4 options --> -1/1 vs. 0/1 reward, downweight early stops/upweight responses with a detected final answer/both, importance score coefficient from continuations is exponential vs. multiply exponential by sparse reward (-1/1 ONLY) vs. direct multiplication with sparse reward (-1/1 ONLY); NO complex scaling / formulas for now, just pure rollouts / weight chunks in the rollouts based on the chunk importance score