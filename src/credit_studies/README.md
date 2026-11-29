# credit_studies

Study span credit on saved tries.

Run a program from the repository root with `PYTHONPATH=src python -m credit_studies.<folder>.<module> ARGS`.
On the cluster, `sbatch --gres=gpu:1 -o LOG scripts/tmp_ssl-diag/py.sbatch "-m credit_studies.<folder>.<module> ARGS"`
runs it on one GPU from a snapshot of `src`; `cpu.sbatch` does the same without a GPU.
Tests are in `tests/credit_studies/<folder>/`.

| File | What it does |
|---|---|
| `band_table.py` | Compare how well readers rank changes in the chance of a correct answer between scored positions. |
| `yardstick.py` | Rank predicted changes in value against changes measured from sampled continuations. |

## intermediate_target

Extract hidden states from later reasoning tokens and test forecasts of those states and of answer correctness.

| File | What it does |
|---|---|
| `future_window_means.py` | Build a cache of mean hidden states over windows of 16 positions spaced 32 tokens apart. |

## next_state

Predict the hidden state 512 tokens ahead from the current state and the intervening response tokens.

| File | What it does |
|---|---|
| `chunk_states.py` | Encode 512-token windows from sampled responses in isolation with a frozen decoder. |
| `encode.py` | Export learned, random and principal-component representations of development responses at scored token positions. |
| `train.py` | Train three forecasts of the ordinary layer-16 state 512 tokens after a prefix. |

## own_ending

Test how a response's later states and ending help locate changes in its chance of a correct answer.

| File | What it does |
|---|---|
| `outcome_aware_credit.py` | Rank credit on spans of a finished try, a sampled response with a known final grade. |
| `own_ending_floor.py` | Compare hindsight credit from a try's own ending with state-free rules on the old set (development problems). |

## peer_banks

Test answer identity and absence using a shared bank of answer states from other tries of the same problem.

| File | What it does |
|---|---|
| `bank_absence_credit.py` | Estimate whether a try's answer is absent from its bank of peer answers on the old set (development problems). |
| `fixed_bank.py` | Test whether two prefixes point to their own answers using the same bank of peer ending states. |
| `peer_absence.py` | Test whether mismatch identifies which of two tries gives an answer absent from their shared bank. |

## peer_readout

Estimate the chance of a correct answer from the answers, grades, and states of other responses to the problem.

| File | What it does |
|---|---|
| `coverage_credit.py` | Compare answer forecasts and span credit on the old set (development problems). |
| `mask_values.py` | Exclude whole problems from a yardstick comparison. |
| `peer_box_check.py` | Measure how centring on peers that have reached their answer changes a reader's value on development problems. |
| `peer_reference_read.py` | Compare answer references with prefix references using the same readout. |

## policy_replay

Estimate how token credit affects saved policy gradients and compare policy outcomes and weights.

| File | What it does |
|---|---|
| `pilot_policy_eval.py` | Compare policies by paired answer grades on the same problems or by changes in checkpoint weights. |

## reader_checks

Check how a model forecasts answer categories from hidden states and how training schedules and scores compare.

| File | What it does |
|---|---|
| `compare_values.py` | Check two saved value files point for point. |
| `order_check.py` | Compare the training order and loss divisor with a reference implementation on the full and half training pools. |
| `parity_gate.py` | Compare the first UPDATES entries of two training logs in order. |

## span_change

Predict span credit, the change in success probability between two positions in a try, from their cue states.

| File | What it does |
|---|---|
| `span_change_head.py` | Fit changes in answer logits from cue states, the hidden states after appending a short answer prompt. |

## spr

Compare learned and raw hidden states of response tokens for predicting the chance of a correct answer.

| File | What it does |
|---|---|
| `anscat_common.py` | Build problem splits and grade the first nonempty box the token scan detects in each try (one sampled response). |
| `cat_spr.py` | Self-predictive representations on ordinary states. |
| `cat_train.py` | Forecast the first nonempty boxed answer the token scan detects in a capped try (one sampled response). |
| `cat_value.py` | Score prefix value on the old set (development problems). |
| `cat_value_comp.py` | Score prefix value on comp (competition problems). |
| `cat_value_summary.py` | Summarize credit, the change in predicted or measured value over a span in one try. |
| `problem_clean.py` | Group near-duplicate math problems and write normalized problem texts to exclude from sampling. |
