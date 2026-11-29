# Predict the state 512 tokens later

Fit a prefix encoder by predicting the frozen Qwen3.5-4B state 512 response tokens later. Compare its prefix states with a zero-text encoder and the ordinary layer-16 state.

```text
ordinary prefix state → residual encoder ─┬→ predictor → squared error against ordinary later state
                                          ↑
                        frozen summary of the next 512 tokens, or zeros

ordinary development prefix → saved encoder → state for the value head
```

The text summary comes from the last token of the chunk, read from empty context. The predictor alone receives the summary. Both endpoints come from the saved thinking-off trajectories. Each encoder and predictor use one 256-unit hidden layer.

## Run commands

Use Bash inside the main session's GPU allocation. Set these variables once per job.

```bash
cd /n/home03/kzheng/shape-rl-ssl-diag
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
export HF_HOME=/n/netscratch/kempner_krajan_lab/Lab/kzheng/.cache/huggingface
export HF_HUB_OFFLINE=1
PY=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est/bin/python
CODE="$PWD/scripts/tmp_ssl-diag/next_state"
OUT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/next_state
```

**Smallest first run.** Extract shard 0 once, fit both encoders, then export all development points.

```bash
"$PY" -B "$CODE/chunk_states.py" "$OUT/chunks" 0
"$PY" -B "$CODE/train.py" "$OUT/chunks" "$OUT/shard0" 0
"$PY" -B "$CODE/encode.py" "$OUT/shard0"
```

**Full run after shard 0.** Reuse its summaries. The extraction accepts one or more shard numbers per process. For separate jobs, give each job disjoint shard numbers. Start training after all 24 files are complete.

```bash
"$PY" -B "$CODE/chunk_states.py" "$OUT/chunks" {1..23}
"$PY" -B "$CODE/train.py" "$OUT/chunks" "$OUT/full" {0..23}
"$PY" -B "$CODE/encode.py" "$OUT/full"
```

For a full run from scratch, change only the extraction range to `{0..23}`. Use fresh fit directories. The fit automatically uses CUDA when available and also runs on CPU.

**Value-head handoff.** Load `raw.npy`, `text.npy`, and `zero_text.npy` from the fit directory. Each is a float32 array of shape `(14800, 2560)`. Row order matches `yardstick.score_points('old')` through its shared `credit.data.score_points` function. Lookup uses the measured point's `(row, trace_id, t)`. The main session fits the same value head to each array and compares early within-try credit ranks on the existing development folds.

## Verified row counts and estimated cost

| Scope | Training windows | Training problems | Checking windows | Checking problems | Chunk tokens | Estimated H200 GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| Shard 0 | 5,231 | 69 | 2,226 | 21 | 3,817,984 | 0.2–0.5 |
| All 24 shards | 152,193 | 1,783 | 30,272 | 360 | 93,422,080 | 2–4 |

The counts come from joining the saved metadata, indexes and written-answer cutoffs. Shard 0 starts with 88 training and 24 checking problems. The 24 state-array headers account for 426,594 indexed states. All eligible endpoints fit the recorded response lengths. The 272 development problems occupy 271 groups. The training and checking windows have zero overlap with those groups.

These are metadata counts. The login-node checks did not read every saved vector or every response token. GPU time comes from the approved design's earlier extraction estimate. It allows about 30–60 minutes elapsed for shard 0 and 2½–5 hours on one H200 for the full comparison, including CPU scoring and excluding queue time. The new GPU pass has yet to be timed.

## Fitting and implementation choices

- **Eligible prefix.** Use positive saved response positions, the convention that reproduces the design's quoted counts. Including the prompt-only state at position zero would add 12,316 training windows and 2,488 checking windows. Join both endpoints within the same shard and try. Read the exact half-open slice `response[t:t+512]` for that problem and sample number.
- **Answer boundary.** Require `t+512 < min(t_written, T1)`. Use `T1` when the written-answer position is missing or negative. Use every eligible try regardless of grade, answer category, or how many other tries reach that position.
- **Groups.** Use the saved `train` and `val` memberships. Look up development prompt IDs in `cache/pool.parquet` because the benchmark metadata uses a placeholder group. Exclude those groups from both splits.
- **Frozen pass.** Use the released Hugging Face text decoder in evaluation mode and bfloat16. Read 16 equal-length chunks per batch. Layer 16 is hidden-state index 16 in this forward and slot 1 of the four saved layers. Save the summaries in float16, the precision of the ordinary state arrays. Each uncompressed shard archive also stores the two local state-row offsets and the training mask.
- **Networks.** Use ReLU, linear layers with biases, and PyTorch's default initializations. The encoder adds its output to the raw input. The predictor concatenates the encoded prefix first and the chunk vector second. Fit both networks on unscaled states in float32, with one mean squared error over rows and coordinates.
- **Matched training.** Reset seed 0 for each copy. Use Adam's default moments and epsilon, a fixed learning rate of 0.001, and ten passes. Both copies shuffle all training rows once per pass. Keep the last partial batch at its actual size. The zero-text copy replaces every chunk summary with zeros in both fitting and checking.
- **Selection and logs.** Record each optimized loss and its row count in `losses.jsonl`. After each pass, record the row-weighted checking error beside the errors for copying the prefix and predicting the training rows' mean later state. Save each encoder at its own lowest checking error. An exact tie keeps the earlier pass.
- **What is saved.** Keep the two selected encoders, the loss log and the three development arrays. The value comparison consumes only the encoders. Predictor checkpoints, layer-32 means and extra objectives would add work without changing this test.
