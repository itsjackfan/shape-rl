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

## own_ending

Test how a response's later states and ending help locate changes in its chance of a correct answer.

| File | What it does |
|---|---|
| `outcome_aware_credit.py` | Rank credit on spans of a finished try, a sampled response with a known final grade. |
| `own_ending_floor.py` | Compare hindsight credit from a try's own ending with state-free rules on the old set (development problems). |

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
