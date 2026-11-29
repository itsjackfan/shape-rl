# credit_studies

Study span credit on saved tries.

Run a program from the repository root with `PYTHONPATH=src python -m credit_studies.<folder>.<module> ARGS`.
On the cluster, `sbatch --gres=gpu:1 -o LOG scripts/tmp_ssl-diag/py.sbatch "-m credit_studies.<folder>.<module> ARGS"`
runs it on one GPU from a snapshot of `src`; `cpu.sbatch` does the same without a GPU.
Tests are in `tests/credit_studies/<folder>/`.

| File | What it does |
|---|---|
| `band_table.py` | Compare reader ranks with outcome-and-length credit and variation across seeds and repeats. Output names identify the update, arms and groups. |
| `yardstick.py` | Report problem and within-try ranks, with intervals from whole-problem resampling. |

## intermediate_target

Extract hidden states from later reasoning tokens and test forecasts of those states and of answer correctness.

| File | What it does |
|---|---|
| `future_window_means.py` | Save mean hidden states over 16 positions spaced 32 tokens apart, with their problem, try and endpoint identities. |

## policy_replay

Estimate how token credit affects saved policy gradients and compare policy outcomes and weights.

| File | What it does |
|---|---|
| `pilot_policy_eval.py` | Compare policies by paired answer grades on the same problems or by changes in checkpoint weights. |
