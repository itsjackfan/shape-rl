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

`launch_delta.py --spr-root <outputs/spr>` checks the experiment log and submits `credit.delta_train` using the existing
queue selector. `credit.delta_source` reads the saved 64-rollout labels, original baseline states, and tokenized traces
directly. It retains the original SPR cohort and prompt splits, including the next-chunk availability filter.
No export step or regenerated rollouts are required. `export_delta.py` is the unused earlier export utility.
`configs/credit/delta.yaml` configures cue-only LoRA and a linear paired-state readout trained with raw probability-delta MSE.
The best checkpoint uses validation Spearman; the held-out test is evaluated once after selection.
Jobs do not requeue because this standalone trainer does not resume optimizer state.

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
