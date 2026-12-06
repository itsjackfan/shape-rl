# neg-init: eight sampled continuations

Preparation writes 24 configurations and prints commands. It never submits jobs unless `--submit` is supplied.

```bash
ssh fasrc
cd /n/holylabs/ydu_lab/Lab/jfan425/shape-rl/weight
export UV_PROJECT_ENVIRONMENT=/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/spr/.venv
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_CACHE=1 UV_NO_ENV_FILE=1
uv run --no-sync python scripts/tmp_weight/launch_neg_init.py \
  --log-path "$PWD/experiments.tsv" \
  --output-root /n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs
```

No trained reader, checkpoint, or reader exclusion file is required with the default configuration. Eight fresh continuations from the current policy estimate success at each paragraph boundary. Adjacent chunks reuse the same boundary estimate. Continuations retain the original response's remaining token budget. At the token cap, the observed reward supplies the value because no continuation is possible. Equal-reward groups have zero GRPO advantage and skip this extra sampling.

Chunk boundaries use the existing paragraph rule: target 1024 tokens, fallback window 256. `credit = success_after - success_before`. Answer tokens and terminal stop tokens retain unit chunk weight; response-level stop factors still apply.

Each token receives `GRPO_advantage * chunk_weight * stop_factor`:
- `binary/exp`: 0/1 rewards; `chunk_weight = exp(credit)`.
- `signed/exp`: -1/1 rewards; `chunk_weight = exp(credit)`.
- `signed/signed_exp`: -1/1 rewards; `chunk_weight = reward * exp(credit)`.
- `signed/direct`: -1/1 rewards; `chunk_weight = reward * credit`.

Changing reward encoding alone leaves normalized GRPO advantages almost unchanged. Multiplying a negative advantage by a negative reward reverses the update direction; the signed rules implement that requested multiplication without extra rescaling.

Stop modes: `early` applies 0.6 to an explicit stop without an answer; `answer` applies 1.2 to any detected answer, including an incorrect one; `both` enables both rules. A length-capped response without an answer gets neither factor.

Seeds 2 and 3 each use 16 updates, 16 questions per update, eight original responses per question, and a 16384-token cap. The eight extra continuations are separate from those eight original responses. Submission requests two RTX PRO 6000 Blackwell Server Edition GPUs on `kempner_rtx` under `kempner_ydu_lab`. Immediate scheduling is not guaranteed. The default three-hour limit is configurable with `--time`; it is not a completion estimate for this more expensive method.

Without `--baseline-config`, optimizer and data settings come from this checkout's `configs/train.yaml`: these are not a verified reproduction of the archived +2.77 run. An optional archived config preserves its data settings and optimizer settings, including any existing data-access or reader-exclusion requirements.

All 24 configurations share `exp=weight` and `ablation=neg-init`. The launcher checks that single parent entry in the file passed through `--log-path`; either the experiment Markdown log or the existing TSV registry is accepted. Point this argument to the updated human-written log on the cluster. No script writes experiment descriptions or bypasses that check.

Outputs are `outputs/weight/neg-init/sampled8-<reward>-<rule>-<stop>-s<seed>/`. Training names and Slurm log names also include the configuration suffix, so every run stays separate.

After preparation and review, freeze the source using `cluster/freeze_pilot.sh` into a new `/n/netscratch/...` directory. Execute the printed commands from that frozen directory with the same environment exports and `PYTHONPATH` updated to that directory's `src`. The launcher requires the frozen snapshot and checks the run registry. Never execute the printed commands from the unfrozen development checkout.

Evaluation is not submitted by this script. No runtime GPU check has been performed.
