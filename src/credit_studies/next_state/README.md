# Predict the state 512 tokens later

The learner compresses a frozen Qwen3.5-4B prefix state to 256 numbers. It uses those numbers and the next 512 tokens to forecast the later prefix state. The held-out forecast errors show what the prefix contributes beyond the text alone. The separate value comparison tests whether the learned prefix features help predict changes in the chance of a correct answer.

```text
prefix → standardize → 256 numbers ───────────┐
                                               ├→ predictor → layer-16 endpoint
          next 512 tokens → text summary ──────┘
```

## Run from saved shards

Run these commands in Bash on the allocated compute node. Use a fresh fit directory for each run.

```bash
cd /n/home03/kzheng/shape-rl-ssl-diag
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
PY=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est/bin/python
OUT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/next_state
```

For shard 0, fit the forecasts and export the development points.

```bash
"$PY" -B -m credit_studies.next_state.train "$OUT/chunks" "$OUT/shard0_256" 0
"$PY" -B -m credit_studies.next_state.encode "$OUT/shard0_256"
```

For all 24 shards, run the same fit and export.

```bash
"$PY" -B -m credit_studies.next_state.train "$OUT/chunks" "$OUT/full_256" {0..23}
"$PY" -B -m credit_studies.next_state.encode "$OUT/full_256"
```

If a chunk file is missing, the existing extractor takes the output directory followed by the missing shard numbers. For example, use `"$PY" -B -m credit_studies.next_state.chunk_states "$OUT/chunks" 0` for shard 0. Reuse completed chunks. Shard 0 extraction took four minutes on one H200. Scaling by the recorded token counts gives about 1.6 H200-hours to extract all shards. Training and export times for the revised learner are unmeasured.

## Data and fitting choices

| Scope | Training windows | Training problems | Checking windows | Checking problems | Chunk tokens |
|---|---:|---:|---:|---:|---:|
| Shard 0 | 5,231 | 69 | 2,226 | 21 | 3,817,984 |
| All 24 shards | 152,193 | 1,783 | 30,272 | 360 | 93,422,080 |

These counts come from joining the saved metadata, state indexes, and written-answer cutoffs. The 272 development problems occupy 271 groups. Both splits exclude those groups.

- **Windows.** Use the saved training and checking memberships. Each prefix has a positive response position. Both endpoints belong to the same try, with `t+512 < min(t_written, T1)`. A missing or negative written-answer position uses `T1`. Every eligible try counts regardless of grade.
- **States.** Both endpoints use the ordinary frozen layer-16 state, slot 1 in the saved four-layer array. Field `text` contains the layer-16 last-token state for `response[t:t+512]`, read from empty context. The learner reads the saved float16 vectors and computes losses in float32.
- **Prefix encoder.** Subtract the coordinate mean over the selected training prefixes. Divide by their coordinate population standard deviation plus 0.001. Use an encoder with biased linear layers of widths 2,560 → 1,024 → 256 and GELU between them. Every prefix input to the predictor passes through this encoder.
- **Forecasts.** Leave text and target coordinates in their original units. Concatenate the 256 prefix features with the text. Predict the 2,560 target coordinates with a 1,024-unit ReLU hidden layer and a linear output. The hidden layer has 1,024 units because 256 would cap the forecast: on shard 0 the best rank-256 reconstruction of the later state keeps 56% of its variance, and a linear forecast from the text alone already explains 60%. The prefix-only copy gets zeros in the text slots during training and checking. The text-only predictor takes just the text vector and uses the same hidden width and output. Minimize mean squared error over rows and coordinates.
- **Updates.** Use PyTorch initialization with seed 0. Copy the complete joint model before training to match both encoder and predictor initialization. Use Adam with default moments and epsilon, a fixed learning rate of 0.001, and ten passes. Shuffle all training rows once per pass. All three forecasts use each batch of 256 together, including the final partial batch.
- **Logs and selection.** Each update in `losses.jsonl` gives the three optimized losses and their shared row count. Each pass gives all three checking errors, the error for copying the current state, and the error for predicting the training rows’ mean later state. All five use the same checking rows with equal weight per row. Keep each trained encoder at its lowest checking error. An exact tie keeps the earlier pass.

## Value comparison inputs

Use the fit directory as `python -m credit_studies.spr.cat_value ... --models DIR --layer 16`. The loader reads `model_text.pt`, `model_zero_text.pt`, and `model_random.pt`. The last file holds the common initial prefix encoder. The trainer uses the `Forecast` class of `credit_studies.spr.cat_train`, so all three checkpoints load strictly.

For `credit_studies.intermediate_target.value_head_compare`, the exporter writes `text.npz`, `zero_text.npz`, `random.npz`, and `pca.npz`. Each holds the trace IDs in `keys`, the response positions in `t`, and 256 float32 features per development point in `states`. Rows follow `score_points('old')`. The comparison script reads ordinary layer-16 states itself.

The principal components use the covariance of all raw training prefixes for this fit. Subtract the training mean and project onto the 256 directions of largest variance, in descending order. The fit saves that mean and basis in `pca.pt` for export. The older value script’s built-in PCA uses a different sample and scales each coordinate first.
