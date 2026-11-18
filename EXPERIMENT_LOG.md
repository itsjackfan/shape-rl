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