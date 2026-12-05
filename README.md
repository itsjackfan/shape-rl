# ShapeRL

ShapeRL trains a value function on a language model’s hidden states to estimate how much each chunk of reasoning changes its chance of solving a problem. The goal is to recover the credit measured by dense continuation sampling and improve Group Relative Policy Optimization (GRPO) with 8–10× fewer online generation tokens.

## Method

A prefix contains the question and the solution so far. A chunk is the text between two prefix boundaries. Sampling several endings from each boundary and grading their answers estimates the policy’s chance of success. A rise from 0.25 to 0.50 gives the intervening chunk an estimated credit of +0.25.

Qwen3.5-4B supplies the 2,560-dimensional hidden states entering its last full-attention block. A copy of the block with low-rank adapters mixes the preceding tokens. A 128-unit head reads the state at each boundary and predicts success. Training uses measured prefix success and differences between chunks’ measured credits within the same solution. A second head predicts a 64-dimensional summary of the next 128 reasoning tokens when the entire window precedes the answer. This self-supervision uses the model’s later reasoning during training. At inference, subtracting the two prefix values gives the chunk’s credit. [Reader](src/shape_rl/value_reader.py) · [Contrastive and future-vector objectives](src/credit_studies/paragraph_origin.py)

Ordinary GRPO gives each solution’s tokens an advantage based on its final reward relative to the other solutions to that question. Local credit can vary that advantage within a solution. The native reader supports offline fitting and scoring. The policy measurements below come from an earlier reader that also used the known answer and another correct solution. [GRPO implementation](src/shape_rl/advantage.py)

## Evidence

| Measurement | Result |
|---|---|
| Recognize which paragraph boundary produced a later snippet | **73.4%** accuracy versus **56.5%** using the mean paragraph change. The same 81 question families supplied the tuning and measurement folds. |
| Choose the more useful paragraph on 336 new solutions to 112 training-family questions | At the fourth pass the shared reader gained **+1.15 % pts.** over a coin flip (95% interval −0.61 to +2.91). Broader training-path coverage gained **+1.88** over narrow coverage (+0.16 to +3.75). The development-selected checkpoint gained **−0.12** (−1.99 to +1.77). |
| Add future-state supervision at the same fourth pass | **+0.16 % pts.** over the matched outcome-only reader (−0.97 to +1.24). A separate head for the future target gained **+0.68** over a coin flip. |
| Score paragraphs from saved GRPO batches, 13 question families | Independent continuation grades gained **+5.66 % pts.** over a coin flip (+3.54 to +7.80). The development-selected native reader gained **+0.27** (−2.01 to +2.14). |
| Train a policy with the earlier sparse reader | **+0.40 % pts.** over ordinary GRPO on 262 questions at 16 updates (−0.23 to +1.04). The four seed gains were +0.50, +2.34, +1.79 and −3.03. The interval resamples questions conditional on those policies. |
| Compare dense and sparse generation cost | Dense sampling used **9.81×** as many online tokens across the original two seeds at equal updates, or **4.91×** including retained calibration data. The dense policy gained **+0.20 % pts.** over GRPO (−0.74 to +1.18). |

For paragraph choice, the outcome is the independently measured gain from choosing the higher-ranked chunk over a fair coin. Rollouts count equally within a question family, and families count equally overall. The outstanding question is whether future-state prediction can recover more of the signed success difference on new reasoning paths and questions. [Numerical results](results/reader.json) · [Source extraction](scripts/reader_results.py) · [Scorer](src/shape_rl/paragraph_scores.py)

## Run the reader

The fit manifest contains tokenized rollouts, chunk boundaries and counts of successful endings at each boundary. A query contains the family and trajectory IDs, prompt and response tokens, and requested boundaries. Boundary zero reads the last prompt token. Offline evaluation uses two independently sampled groups of endings per boundary. [Example inputs and full fit-to-score test](tests/test_value_reader.py) · [Archived split-head fit command](results/native_split_fit.sh)

```bash
uv sync --locked
uv run python -m shape_rl.value_reader --model "$MODEL" --manifest "$FIT" \
  --output "$RUN" --arms adapted_joint adapted_outcome frozen_joint
uv run python -m shape_rl.value_reader score --model "$MODEL" \
  --checkpoint "$RUN/adapted_joint/reader.pt" --manifest "$QUERIES" --output "$SCORES"
uv run python -m shape_rl.paragraph_scores "$LABELS" "$REPORT" --split test \
  --model joint "$SCORES/predictions.jsonl"
```

The fit report identifies the epoch and development paths used for checkpoint selection. The scorer writes the family and trajectory IDs contributing to each comparison in `band_members.parquet`.
