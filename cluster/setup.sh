#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked --extra cluster
for m in configs/model/*.yaml; do uv run --no-sync --env-file .env hf download "$(sed -n 's/^path: //p' "$m")"; done
