#!/usr/bin/env bash
# lr sweep for MLP widths: val only, no --final.
# Usage: bash scripts/sweep_mlp.sh 64 1024
set -euo pipefail   # stop at the first error, even inside a pipe
for w in "$@"; do
  for lr in 0.001 0.003 0.01 0.03 0.1; do
    uv run python -u scripts/train_ladder.py --arch mlp --width "$w" --epochs 10 --lr "$lr" \
      | tee "results/sweeps/mlp${w}_lr${lr}.txt"
  done
done
grep -H "val" results/sweeps/mlp*_lr*.txt
