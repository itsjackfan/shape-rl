# shape-rl: delta reader and delta-weighted GRPO (branch `ssl-diag`)

Status checked against FASRC SLURM on 2026-11-30, 10:40 EST; jobs `64836809` (reader) and `64963750` (GRPO) are running for jfan425.
This document records implementation and job status; experiment conclusions remain human-authored in `EXPERIMENT_LOG.md`.
Programs and launch commands: `scripts/tmp_ssl-diag/README.md`, section "Delta regression".

## Delta reader
- A delta is the correct-answer fraction after a paragraph minus the fraction before it, from 64 sampled answers per stopping point.
- The reader reuses the cue-only LoRA encoder (`credit.encoder`): cue states before and after a paragraph feed a linear head.
- Training regresses the raw delta with mean squared error (`credit.delta_train`), in place of the answer-category readout.
- Data: the spr branch's 147,886 labelled paragraphs from 2,476 GSM8K and MATH prompts, split by prompt; 18,301 correct and 839 incorrect responses.
- Labels: mean 0.092; 8% below −0.05, 66% within ±0.05, 26% above 0.05.
- Smoke reader `ssl-diag-spr-combo-smoke` (10% of prompts, job `64843181`) completes: test R² 0.201, Spearman 0.328, sign AUROC 0.707.
- Ridge baselines on the same test split: position and prior probability R² 0.147, Spearman 0.263; raw states R² 0.085, Spearman 0.248.
- Full reader `ssl-diag-spr-combo-onceread` (job `64836809`) is in epoch 6 of 15; validation Spearman stays at 0.38–0.39 since epoch 1.

## Offline check of the smoke reader
- `delta_offline.py` (job `64969351`) scores the test split through the online reader and reproduces the saved test scores.
- Predictions average 0.146 against a label mean of 0.085; 0.8% fall below −0.05, against 10.7% of labels.
- Paragraphs labelled below −0.05 (mean −0.185) receive a mean prediction of +0.116.
- Incorrect responses (141 paragraphs): label mean −0.002, prediction mean 0.135, Spearman −0.03.
- Spearman by response length: 0.39 up to 512 tokens, 0.32 up to 2,048, 0.14 beyond.

## Delta-weighted GRPO
- `objective=delta_weight` (`shape_rl.advantage.DeltaWeight`) multiplies each paragraph's advantage by `max(0, 1 + sign × delta)`; the sign is that of the response's advantage.
- The frozen smoke reader runs on its own copy of the base model; the first paragraph and tokens after the first box keep weight 1.
- It is separate from `ConservedStep` and the pilot checks; `objective=grpo_fb` is the same run without weighting.
- Training uses 401 mixed-outcome `s0-data` prompts, excluding the 199 the reader was fitted or selected on.
- Settings match `spr-grpo-plain`: 16 updates, 16 prompts per update, 8 completions per prompt, seed 0, two GPUs, 16,384-token cap; micro-batch 1 avoids running out of memory.
- Job `64963750` (`ssl-diag-GRPO`) is at update 9 of 16; attempts `64870491` (GPU fault on `holygpu7c2313`) and `64957672` (out of memory) fail.
- Over 9 updates: mean predicted delta 0.15–0.30; bad responses get a delta at least as high as good ones in 8; the reader takes 44–86 s of about 680 s per update.

## Next steps
- Evaluate the base model and `checkpoint-16` with `+firstanswer=aime` (AIME 2024 and 2025, four matched draws per problem).
- Run `delta_offline.py` on the full reader's `best_epoch1.pt`.
- Have the researcher log a plain `grpo_fb` control on the same prompts before launching it.
- Outputs live under jfan425's root, `/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/ssl-diag`.
