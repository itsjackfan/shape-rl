#!/bin/bash
# Install cluster dependencies and download the checkpoints named in the model configurations.
# Run once per synced worktree and again when its dependencies change. Jobs use the environment without syncing it.
# Usage: bash cluster/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --extra cluster
for m in configs/model/*.yaml; do uv run --no-sync --env-file .env hf download "$(sed -n 's/^path: //p' "$m")"; done
