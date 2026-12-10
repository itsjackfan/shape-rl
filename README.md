# Credit Where It's Due: Cheap Stepwise Credit Assignment for GRPO via Hidden States

GRPO gives every token of a rollout the same advantage. This code estimates the credit of each chunk (paragraph) of a
rollout, the change in the probability that the policy answers correctly, without sampling many continuations per chunk.

1. **Cue reader.** At the end of each chunk we append the answer cue `\boxed{` and read the policy's next-token
   distribution over the answer options. Rank-16 LoRA adapters on every linear projection are trained so that this
   distribution forecasts the answer the policy finally gives (`shaperl/reader.py`).
2. **Credit read.** The forecast of the answer revealed by the group's rewards is calibrated into a value read
   v_j = sigmoid(w1 logit p_j[a] + w2 log(1 + l_j) + w0), and the credit read is r_j = m (v_j - v_{j-1}).
3. **Forward-backward filter.** The values V_0..V_J form a hidden Markov chain on 51 levels. Across chunk j the value
   shifts by r_j and then moves under a mixture of a narrow and a broad Beta kernel. The group's rewards are evidence at
   the question, the rollout's reward at the end, and continuations (if any) at chunk ends. The credit is the change of
   the posterior mean (`shaperl/hmm.py`, `shaperl/credit.py`).
4. **Adaptive sampling.** Each chunk end gets a few continuations, and more only while the expected reduction of the
   posterior variance per expected token exceeds a threshold (`Estimator.allocate`).
5. **GRPO.** The credit of chunk j is added to the advantage of its tokens (`token_advantages`).

## Setup

```
pip install -e ".[sample,test]"
```

## Reproducing the results

```
# rollouts, chunking, and 64 graded continuations from every chunk end (vLLM)
python -m shaperl.prepare --model Qwen/Qwen3.5-4B --output data

# cue readers, cross-fitted over two folds of training questions; repeat with more seeds to average them
python -m shaperl.reader train --model Qwen/Qwen3.5-4B --data data --fold 0 --seed 0 --output readers/f0s0.pt
python -m shaperl.reader train --model Qwen/Qwen3.5-4B --data data --fold 1 --seed 0 --output readers/f1s0.pt
python -m shaperl.reader read --model Qwen/Qwen3.5-4B --data data --lora readers/*.pt --output data/forecasts.pt

# share of the true credit on held-out fields (Table 1)
python -m shaperl.evaluate --data data --forecasts data/forecasts.pt --continuations 8 --budget 7.7

# the estimator with adaptive sampling, fitted on the training fields, for use in GRPO
python -m shaperl.fit --data data --forecasts data/forecasts.pt --budget 7.7 --output estimator.json
```

Training and test questions come from disjoint SuperGPQA fields. The first 32 continuations of every chunk end are
available to the estimators; the last 32 only measure the true credit. The share of the true credit,
1 - E[(c_hat - c)^2] / E[c^2], is estimated from the two halves, and intervals resample whole fields.

## Using the estimator in GRPO

```python
from shaperl.credit import Estimator, token_advantages

estimator = Estimator.load('estimator.json')
credits, counts = estimator(rollouts, forecasts)
advantages = token_advantages(advantage, rollouts[0], credits[0])
```

`credits` holds one array of chunk credits per rollout, and `counts` the continuations each paragraph end used.
`forecasts` maps `f"{question}/{rollout}"` to the reader's option probabilities at every chunk end
(`python -m shaperl.reader read`). A rollout is a dict with `question`, `rollout`, `prompt_ids`, `tokens`, `ends` (token
offsets of the paragraph ends), `options`, `answer`, `letter` (its own boxed answer), `group` (the boxed answers of its
GRPO group) and `continuations` (the boxed answers of the continuations sampled at each paragraph end, or empty strings).
