# scripts/tmp_ssl-diag

Job wrappers, and the programs that build the problem corpus and the early-credit dataset. The analyses live in
the package `src/credit_studies`.

The corpus and early-credit programs are flat files that import each other by bare name. Keep them in this folder
under these names: the procedure in `corpus_runbook.md` copies `corpus_split.py`, `corpus_screen.py` and
`old_set_duplicates.py` by path into a frozen folder and runs them there. Run one from the repository root with
`PYTHONPATH=src python scripts/tmp_ssl-diag/<file> ARGS`. Launch `early_credit_build.py` only through
`early_credit_open.sbatch`: the builder records that file with its other sources. Their tests are the
`test_*.py` and `*_test.py` files in this folder: `PYTHONPATH=src python -m pytest scripts/tmp_ssl-diag`.

`corpus_runbook.md` is the procedure that splits the unused problems, generates their tries and assigns their
uses. `design/` holds design notes: they record decisions and are not documentation of the code.

## Delta regression

A delta is the change in the chance of a correct answer across one paragraph of a response, estimated from 64
sampled answers before and after it. The reader is a cue-only LoRA adapter with a linear head on the cue states
before and after the paragraph, trained with mean squared error on the raw delta (`credit.delta_train`,
`configs/credit/delta.yaml`; `delta_smoke.yaml` uses a tenth of the prompts). `credit.delta_source` reads the SPR
labels, baseline states and tokenized responses directly and keeps the SPR cohort and prompt splits. The saved
`best.pt` is the epoch with the best validation Spearman; the test split is scored once at the end. Jobs do not
requeue because the trainer does not save optimizer state.

| File | What it does |
|---|---|
| `launch_delta.py` | Check the experiment log and submit `credit.delta_train` on one GPU: `--spr-root <outputs/spr> [--config CONFIG]`. |
| `delta_prompts.py` | Reproduce a reader run's saved split and write `reader_prompts.json`, the prompts it was fitted or selected on. |
| `delta_offline.py` | Score a reader's test split through the online reader. Its scores should match the saved test scores. Print predictions against labels by response correctness, length and label size, and save one row per paragraph. |
| `export_delta.py` | Unused: the earlier export of the SPR data to one file. |

Policy training with the reader: `objective=delta_weight` (`shape_rl.advantage.DeltaWeight`, reader in
`credit.delta_reader`) multiplies each paragraph's advantage by `max(0, 1 + sign * delta)`, where the sign is that of
the response's advantage. `data/train=[s0_mixed]` drops the prompts in the reader's `reader_prompts.json`.
`objective=grpo_fb` is the same run without weighting. `+firstanswer=aime` on the `eval` entry grades first answers
on AIME 2024 and 2025. Do not sync the worktree while a training job runs: the sync deletes the job's Hydra log.

## Job wrappers

| File | What it does |
|---|---|
| `py.sbatch` | Run analysis scripts of ssl-diag on one GPU: each argument is one quoted command line (python ...), run in order. |
| `cpu.sbatch` | Run CPU analysis scripts of ssl-diag: each argument is one quoted command line (python ...), run in order. |
| `pack.sbatch` | Run Python commands concurrently on one GPU when a single process leaves it idle between forward passes. |
| `cpupack.sbatch` | Run one Python command chain per argument in parallel. Separate sequential commands within an argument with " ;; ". |
| `pytest_gpu.sbatch` | Run the selected tests with the GPU environment and node-local caches. |

## Corpus: which problems may be used for what

| File | What it does |
|---|---|
| `corpus_split.py` | Rank unused problems by their archived near-duplicate group before sampling. |
| `corpus_screen.py` | Screen ranked problem texts before the owner chooses a duplicate cut or a use. |
| `old_set_duplicates.py` | Audit old or competition copies using text and metadata only. |
| `pilot_overlap.py` | Check prompts for overlap with training data for a reader, which forecasts answer categories from an appended prompt. |
| `reader_training_list.py` | Reconstruct training and validation IDs for a reader, which forecasts answer categories from an appended prompt. |

## Early-credit dataset: measured value changes at early prefixes

| File | What it does |
|---|---|
| `early_credit_build.py` | Build continuation measurements from one try (a sampled response) per problem. |
| `early_credit_measure.py` | Measure first-box success at prefixes of one try, a sampled response to a problem. |
| `early_credit_coverage.py` | Count eligible spans, the tokens between two selected positions in a sampled response, before its answer. |
| `early_credit_storage.py` | Limit the combined size of published compressed records across concurrent sampling shards. |
| `early_credit_score.py` | Score early credit within a try, one sampled response per problem. |
| `early_credit_reader.py` | Write reader values for the measured prefixes using the seven saved siblings. |
| `stretch_boundaries_report.py` | Compare paragraph, line and fixed-token boundaries for early spans in sampled responses. |
| `stretch_boundaries.py` | Export helpers for selecting boundaries in response tokens using only text available at each position. |
| `early_credit_open.sbatch` | Build continuation records for one shard. With --engine-smoke, check request counts in a fresh output directory. |
| `early_credit_smoke.sh` | Submit a one-GPU sampling check for the first N problems in the ID list and print its job ID. |
