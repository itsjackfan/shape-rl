# Credit Where It's Due: Cheap Stepwise Credit Assignment for GRPO via Hidden States

Code repository for CS 2823r final project. A few notes about the method in short. Our motivation is that GRPO gives every token of a rollout the same advantage. We implemented a cheap way here to estimate the credit of each chunk (which we split by paragraph) of a
rollout, i.e. the change in the probability that the policy answers correctly.

1. At the end of each chunk we append the answer cue `\boxed{` and read the policy's next-token
   distribution over the answer options. We also use SSL + CE to trainrank-16 LoRA adapters on every linear proj to forecast the answer distribution (in `shaperl/reader.py`).
2. Then we calibrate this forecast into a value signal v_j = sigmoid(w1 logit p_j[a] + w2 log(1 + l_j) + w0), and the credit is r_j = m (v_j - v_{j-1}).
3. **Forward-backward filter. (Stat 111 😎)** The values V_0..V_J can be constructed as a hidden Markov chain which we discretize the distribution of using 51 bins from 0, 0.02, ..., 1. Across chunk j the value
   shifts by r_j and then moves under a Beta kernel (for uncertainty). We start with the GRPO rewards to initialize the distribution at just the question chunk, and propagate backward the rollout's reward at the end. Then, the credit is the change of
   the posterior's mean (`shaperl/hmm.py`, `shaperl/credit.py`).
4. **Adaptive sampling.** Each chunk end gets a few continuations, and only more while the expected reduction of the
   posterior variance per expected token exceeds a threshold you/we can set (`Estimator.allocate`).
5. **GRPO.** The credit of chunk j is added to the advantage of its tokens (`token_advantages`). 

## Setup

```
pip install -e ".[sample,test]"
```

## Reproducing the results

```
# rollouts, chunking, 64 continuations from every chunk
python -m shaperl.prepare --model Qwen/Qwen3.5-4B --output data

# cue readers
python -m shaperl.reader train --model Qwen/Qwen3.5-4B --data data --fold 0 --seed 0 --output readers/f0s0.pt
python -m shaperl.reader train --model Qwen/Qwen3.5-4B --data data --fold 1 --seed 0 --output readers/f1s0.pt
python -m shaperl.reader read --model Qwen/Qwen3.5-4B --data data --lora readers/*.pt --output data/forecasts.pt

# for Table 1
python -m shaperl.evaluate --data data --forecasts data/forecasts.pt --continuations 8 --budget 7.7

# the estimator w/ adaptive sampling
python -m shaperl.fit --data data --forecasts data/forecasts.pt --budget 7.7 --output estimator.json
```

We took training and test questions from disjoint SuperGPQA sets and use Qwen/Qwen3.5-4B.
