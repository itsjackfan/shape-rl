#!/bin/bash
set -eu
: "${MODEL:?local Qwen3.5-4B snapshot}" "${LOCAL_CREDIT_OUTPUTS:?local-credit outputs}" "${RUN:?new output directory}"
old=$LOCAL_CREDIT_OUTPUTS/native-paragraph-reader-20261204
coverage=$LOCAL_CREDIT_OUTPUTS/native-paragraph-path-coverage-20261204
uv run python -m shape_rl.value_reader --model "$MODEL" \
  --manifest "$LOCAL_CREDIT_OUTPUTS/native-paragraph-production-train-dev-2026-12-04/fit.jsonl" \
  --actor-manifest "$old/actor.jsonl" --transition-manifest "$old/training-transitions/transitions.jsonl" \
  --output "$RUN" --cache-gb 310 --batch-size 8 --epochs 4 --lr 0.0001 --rank 8 --seed 17 \
  --arms adapted_split_joint --epoch-substitutions adapted_split_joint "$coverage/endpoint-grades/broad-substitutions.jsonl"
