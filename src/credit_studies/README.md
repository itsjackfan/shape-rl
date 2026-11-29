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
| `future_dev_extract.py` | Save mean hidden states from later tokens in other responses to the same development problem. |
| `future_dev_values.py` | Predict the chance of a correct answer by weighting grades of peers, the other responses to the same problem. |
| `future_forecast_controls.py` | Test forecasts of which other responses to a problem have similar later hidden states. |
| `future_target_check.py` | Measure the entropy of similarity weights between future states of responses to the same problem. |
| `future_value_coverage.py` | Count development spans with finite predictions at both ends and enough variation to compare ranks. |
| `future_window_means.py` | Build a cache of mean hidden states over windows of 16 positions spaced 32 tokens apart. |
| `value_head_compare.py` | Fit each representation to predict value, the fraction of sampled continuations with a correct answer. |

## next_state

Predict the hidden state 512 tokens ahead from the current state and the intervening response tokens.

| File | What it does |
|---|---|
| `chunk_embedding_check.py` | Compare random pairs of mean token embeddings from 64-token chunks and random pairs of layer-16 hidden states. |
| `chunk_states.py` | Encode 512-token windows from sampled responses in isolation with a frozen decoder. |
| `encode.py` | Export learned, random and principal-component representations of development responses at scored token positions. |
| `target_check.py` | Measure how well a ridge regression predicts the endpoint or mean hidden state over the next 512 tokens. |
| `text_check.py` | Compare ridge forecasts from the current hidden state, the following 512 tokens in isolation, and both inputs. |
| `train.py` | Train three forecasts of the ordinary layer-16 state 512 tokens after a prefix. |

## own_ending

Test how a response's later states and ending help locate changes in its chance of a correct answer.

| File | What it does |
|---|---|
| `later_state_hindsight.py` | Test whether a later pre-answer state in a finished try helps place credit on an earlier span of that try. |
| `outcome_aware_credit.py` | Rank credit on spans of a finished try, a sampled response with a known final grade. |
| `own_ending_controls.py` | Measure what adding a try's own ending to the bank of peer answer states contributes to span credit on the old set. |
| `own_ending_floor.py` | Compare hindsight credit from a try's own ending with state-free rules on the old set (development problems). |
| `own_ending_mechanism.py` | Predict the change in the fraction of correct continuations across a span on the old set (development problems). |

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
| `likelihood_readout_check.py` | Compare two signals for a try's answer on the old set (development problems), with the adapter off. |
| `mask_values.py` | Exclude whole problems from a yardstick comparison. |
| `peer_box_check.py` | Measure how centring on peers that have reached their answer changes a reader's value on development problems. |
| `peer_reference_read.py` | Compare answer references with prefix references using the same readout. |

## policy_replay

Estimate how token credit affects saved policy gradients and compare policy outcomes and weights.

| File | What it does |
|---|---|
| `credit_share_by_width.py` | Report how spacing between scored positions changes the share of token credit assigned before the answer. |
| `cutpoint_premise.py` | Test whether low-probability tokens mark changes in the chance of a correct answer on development problems. |
| `pilot_policy_eval.py` | Compare policies by paired answer grades on the same problems or by changes in checkpoint weights. |
| `replay_credit.py` | Estimate how token credit changes policy gradients using saved score-function sketches and sampled continuations. |
| `replay_own_ending.py` | Compare credit from a response’s own ending with credit from other responses to the same problem. |
| `replay_sampled_credit.py` | Estimate gradient efficiency when four sampled continuations estimate the chance of success at each scored position. |
| `residual_estimator_sim.py` | Simulate the difference between a response’s reward and mean continuation reward at a fixed token position. |

## reader_checks

Check how a model forecasts answer categories from hidden states and how training schedules and scores compare.

| File | What it does |
|---|---|
| `chunk_screen.py` | Test whether a frozen reader can predict the change in a peer score from the text of a span read alone. |
| `compare_values.py` | Check two saved value files point for point. |
| `coverage_math_check.py` | Check the logit for answers absent from the peers, the other tries of the same problem. |
| `latent_math_check.py` | Check prediction of later cue states, the hidden states after an answer prompt appended to a try's prefix. |
| `order_check.py` | Compare the training order and loss divisor with a reference implementation on the full and half training pools. |
| `parity_gate.py` | Compare the first UPDATES entries of two training logs in order. |
| `reach_check.py` | Check targets that mix a try's answer label with its later forecasts. |

## span_change

Predict span credit, the change in success probability between two positions in a try, from their cue states.

| File | What it does |
|---|---|
| `carried_geometry_split.py` | Measure how position, query state and states of other responses to the same problem affect span credit. |
| `span_change_head.py` | Fit changes in answer logits from cue states, the hidden states after appending a short answer prompt. |
| `step_correction_error.py` | Compare predicted token corrections with changes in measured success probability spread evenly across each span. |

## spr

Compare learned and raw hidden states of response tokens for predicting the chance of a correct answer.

| File | What it does |
|---|---|
| `anscat_common.py` | Build problem splits and grade the first nonempty boxed answer in each try, one sampled response to a problem. |
| `cat_spr.py` | Self-predictive representations on ordinary states. |
| `cat_train.py` | Forecast the first boxed answer of a try, one sampled response to a problem. |
| `cat_value.py` | Score prefix value on the old set (development problems). |
| `cat_value_comp.py` | Score prefix value on comp (competition problems). |
| `cat_value_summary.py` | Summarize credit, the change in predicted or measured value over a span in one try. |
| `problem_clean.py` | Group near-duplicate math problems and write normalized problem texts to exclude from sampling. |
