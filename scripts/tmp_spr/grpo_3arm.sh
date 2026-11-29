#!/bin/bash
# spr-grpo-plain / spr-grpo-chunkweight: the 3-arm GRPO comparison, chained with Slurm dependencies.
#   encoder export --> weighted train --> weighted checkpoint evals
#   plain train ----> plain checkpoint evals + base-model evals (under the plain run, after it exists)
# Run from the synced worktree on a FASRC login node:  bash scripts/tmp_spr/grpo_3arm.sh
# EXPORT_JOB=<id> reuses an export job that is already queued or running instead of submitting a new one.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr
QUEUE="kempner_rtx:kempner_ydu_lab:nvidia_rtx_pro_6000_blackwell_server_edition"
EXCL="--exclude=holygpu7c2313"
T="data/train=[s0_mixed] model.max_new_tokens=16384 train.max_steps=16 train.save_steps=16 +train.save_only_model=true seed=0"

launch() {  # launch.py <entry> <after-job or ""> <overrides...> -> prints the job id
  local entry=$1 after=$2; shift 2
  local dep=${after:+--dependency=afterok:$after}
  uv run --env-file .env python cluster/launch.py "$entry" "$@" --queues="$QUEUE" --sbatch="$EXCL $dep" \
    | tee /dev/stderr | awk '/Submitted batch job/ {print $4}' | tail -1
}

mkdir -p $O/chunk-encoder $O/slurm
EXPORT=${EXPORT_JOB:-$(sbatch --parsable -p kempner_rtx -A kempner_ydu_lab --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1 $EXCL \
  --cpus-per-task=8 --mem=96G -t 2:00:00 -J spr/encoder-export -o $O/slurm/encoder-export-%j.out \
  --wrap "uv run --no-sync --env-file .env python scripts/tmp_spr/chunk_contrastive.py --input states --adv chunkattr-causal-advantage/paragraphs-2500-n64 --states chunkattr-adv-probe/all-2500 --tag n64-export --lr 1e-5 --wd 0.05 --export $O/chunk-encoder/encoder_n64.pt")}
echo "export: $EXPORT"

PLAIN=$(launch train "" ablation=spr-grpo-plain objective=grpo_fb $T --gpus 2)
WEIGHTED=$(launch train "$EXPORT" ablation=spr-grpo-chunkweight objective=chunk_weight $T --gpus 2)
echo "plain train: $PLAIN   weighted train: $WEIGHTED (after $EXPORT)"

for spec in "$PLAIN|ablation=spr-grpo-plain" "$PLAIN|ablation=spr-grpo-plain ckpt=checkpoint-16" "$WEIGHTED|ablation=spr-grpo-chunkweight ckpt=checkpoint-16"; do
  after=${spec%%|*}; args=${spec#*|}
  launch firstbox "$after" $args model.max_new_tokens=16384 >/dev/null
  launch eval "$after" $args "data/eval=[gpqa_diamond,mmlu_cot]" >/dev/null
done
echo "evals queued. When they finish:"
echo "  uv run --no-sync python scripts/tmp_spr/pair_compare.py $O/spr-grpo-plain/firstbox/base/outcomes.jsonl $O/spr-grpo-plain/firstbox/checkpoint-16/outcomes.jsonl $O/spr-grpo-chunkweight/firstbox/checkpoint-16/outcomes.jsonl"
