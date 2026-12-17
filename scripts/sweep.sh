#!/usr/bin/env bash
# lr sweep for one architecture: val only, no --final (nothing is written to results.csv).
# Usage: bash scripts/sweep.sh ARCH WIDTH [WIDTH ...]
#   bash scripts/sweep.sh conv 32
#   bash scripts/sweep.sh mlp 64 1024
set -euo pipefail   # stop at the first error, even inside a pipe

if [ "$#" -lt 2 ]; then   # $# = how many arguments were given
  echo "usage: bash scripts/sweep.sh ARCH WIDTH [WIDTH ...]" >&2
  exit 1
fi

arch="$1"   # the first argument: logreg, mlp or conv
shift       # drop it; from here on "$@" holds only the widths

for w in "$@"; do
  for lr in 0.001 0.003 0.01 0.03 0.1; do
    uv run python -u scripts/train_ladder.py --arch "$arch" --width "$w" --epochs 10 --lr "$lr" \
      | tee "results/sweeps/${arch}${w}_lr${lr}.txt"
  done
done

grep -H "val" results/sweeps/${arch}*_lr*.txt   # the val line of every log of this arch, with its file name
