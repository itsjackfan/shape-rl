# ShapeRL

ShapeRL trains a value function on a language model’s hidden states to estimate how much each chunk of a solution changes its chance of reaching the right answer. The goal is to recover the credit measured by repeated sampling and use it to improve Group Relative Policy Optimization (GRPO) with 8–10× fewer online generation tokens than dense sampling.

## What the reader learns

A prefix is the question and the solution written so far. A chunk is the text between two saved boundaries in that solution. Let the model finish from a prefix several times and grade the answers. The fraction correct estimates the value of the prefix under that sampling policy. If the estimated chance of success goes from 0.25 to 0.50 across a chunk, the measured credit is +0.25. Finite samples make this estimate noisy.

The reader takes the prompt and response token IDs up to a boundary. Qwen3.5-4B supplies 2,560-dimensional hidden states entering its last full-attention block. A separate copy of that block uses low-rank adapters to mix information from earlier tokens. At the boundary, a 128-unit head maps the copied block’s output to a probability. The same reader scores both ends of a chunk.

Training fits measured prefix success and the difference between two chunks’ measured credits within a solution. A second output learns from the model’s own later reasoning. It predicts a 64-dimensional projection of the mean hidden state over the next 128 reasoning tokens when that whole window precedes the answer. A sampled-successor training option also teaches a parent using how its sampled children differ. At inference the reader sees only the requested prefixes. Each chunk receives its end value minus its start value. [Reader implementation](src/shape_rl/value_reader.py)

Ordinary GRPO grades completed solutions, compares their rewards within each question, and uses the resulting advantage for each solution’s tokens. The policy experiment asks whether varying the credit within a solution improves the trained model. The native reader in this release supports offline fitting and scoring. The existing GRPO estimators use their own checkpoint formats. [GRPO estimators](src/shape_rl/advantage.py)

## Evidence

| Comparison | Result |
|---|---|
| Can hidden states distinguish the future of two paragraphs? | A contrastive reader recognized which boundary generated a snippet with **73.4%** accuracy, versus **56.5%** using the mean paragraph change. The same 81 question families supplied the folds for tuning and measurement. |
| Does the native value reader choose the more useful paragraph? | On 336 new solutions to 112 training-family questions, the fourth-pass shared reader gained **+1.15 % pts.** over a coin flip (95% interval −0.61 to +2.91). Broader training-path coverage gained **+1.88** over the narrow control (+0.16 to +3.75). The development-selected checkpoint scored **−0.12** (−1.99 to +1.77). |
| How much did predicting future states add? | At the same fourth pass on those new paths, the shared reader gained **+0.16 % pts.** over the matched reader trained without the future target (−0.97 to +1.24). The split-head reader gained **+0.68** over a coin flip. |
| How much local signal remains on policy rollouts? | On 13 question families from saved GRPO batches, independent continuation grades gained **+5.66 % pts.** (+3.54 to +7.80) over a coin flip. The development-selected native reader gained **+0.27** (−2.01 to +2.14). |
| Did sparse credit improve the trained policy? | An earlier reader that also used the known answer and another correct solution gained **+0.40 % pts.** over ordinary GRPO on 262 questions at 16 updates across four seeds (−0.23 to +1.04). The gains by seed were +0.50, +2.34, +1.79 and −3.03. The intervals resample questions conditional on those policies. |
| What did the earlier policy runs save? | In the original two seeds at equal updates, dense sampling generated **9.81×** as many online tokens as sparse credit. Including the retained calibration data once per method gives **4.91×**. The dense policy’s own gain over GRPO was +0.20 % pts. (−0.74 to +1.18), leaving the fraction of policy gain recovered unresolved. |

For offline choices, the metric is the independently measured advantage of selecting the higher-ranked chunk over a fair coin. Equal scores give zero gain. Comparisons are averaged within a rollout, then within a question family. The dense comparison uses independent grades for choosing and scoring. The outstanding question is whether future-state supervision adds accurate signed credit on new solutions and held-out question families. Keep the GRPO weight rule fixed while answering it. Select checkpoints on development families and report both the direction and size of the credit against a matched outcome-only reader. [Measured results](results/reader.json) · [Source extraction](scripts/reader_results.py) · [Offline metrics](src/shape_rl/paragraph_scores.py)

## Run the reader

Use Python 3.11 or 3.12 and a local Qwen3.5-4B checkpoint. The commands below run from the checkout. The fit manifest is JSONL. Each row contains a question-family ID, a trajectory ID, a split, prompt and response token IDs, boundary counts, and chunk start/end pairs. Each fit boundary has `end`, `correct`, and `draws`. The end counts response tokens. End zero reads the last prompt token and provides the baseline for the first chunk. A query needs only `family`, `trajectory`, `prompt_ids`, `response_ids`, and `boundaries` with their ends.

```bash
uv sync --locked
uv run python -m shape_rl.value_reader --model "$MODEL" --manifest "$FIT" \
  --output "$RUN" --arms adapted_joint adapted_outcome frozen_joint
uv run python -m shape_rl.value_reader score --model "$MODEL" \
  --checkpoint "$RUN/adapted_joint/reader.pt" --manifest "$QUERIES" --output "$SCORES"
uv run python -m shape_rl.paragraph_scores "$LABELS" "$REPORT" --split test \
  --model joint "$SCORES/predictions.jsonl"
```

Use a new output directory per run. Scoring checks the model source recorded in the checkpoint. For archived checkpoints, use the same local model snapshot path as the original fit. For evaluation, each labeled boundary needs successes and draws from two independent groups of endings (`correct_a/draws_a` and `correct_b/draws_b`). For the archived split-head fit, supply the actual transition and epoch-substitution manifests as well. [Archived run arguments](results/native_split_fit.sh)

The empirical summary can be regenerated with `python scripts/reader_results.py --archive "$ARCHIVE" --outputs "$LOCAL_CREDIT_OUTPUTS"`. The JSON records the source digests. To run the CPU checks, use `uv run pytest -m "not slow"`. The full suite also trains a tiny real model. The historical CPU reader fixture compares individual floating-point bits and was verified on Intel x86. [Contrastive and future-vector objectives](src/credit_studies/paragraph_origin.py)

For policy training, record the experiment, ablation, local timestamp and purpose in `experiments.tsv`. The launcher checks the row before submitting. Existing registry entries point to the historical record in Git.
