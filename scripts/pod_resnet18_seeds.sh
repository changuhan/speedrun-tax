# Train ResNet-18 seeds 3-9 with the recipe of seeds 0-2, and score each one on all 95 CIFAR-10-C slices.
# On a fresh CUDA pod, from the repo root:
#   nohup bash scripts/pod_resnet18_seeds.sh > /root/pod.log 2>&1 &
# Three seeds train side by side, because one run used only 19-30% of the GPU (notes/gpu_log.md, 12/26).
set -euo pipefail
export OMP_NUM_THREADS=2   # the three runs share the pod's CPU cores
logs="${LOG_DIR:-/root}"

get_cifar10c() {
  mkdir -p data
  curl -L --fail --retry 5 -o data/CIFAR-10-C.tar https://zenodo.org/records/2535967/files/CIFAR-10-C.tar
  echo "56bf5dcef84df0e2308c6dcbcbbd8499  data/CIFAR-10-C.tar" | md5sum -c -
  tar xf data/CIFAR-10-C.tar -C data
}

run_seeds() {
  for seed in "$@"; do
    uv run python -u scripts/train_ladder.py --arch resnet18 --lr 0.1 --epochs 30 --batch-size 128 --augment \
      --seed "$seed" --device cuda --final
    uv run python scripts/evaluate.py checkpoints/resnet18aug-s"$seed"-*.pt --device cuda
  done
}

echo "$(date +%T) setup"
get_cifar10c &
uv sync
uv run python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
uv run python -c "from speedrun_tax.data.cifar10 import load_cifar10; load_cifar10()"
wait
uv run python scripts/check_cifar10c.py   # stops here if a file is missing or wrong

echo "$(date +%T) training"
run_seeds 3 4 5 > "$logs/lane1.log" 2>&1 &
run_seeds 6 7 > "$logs/lane2.log" 2>&1 &
run_seeds 8 9 > "$logs/lane3.log" 2>&1 &
wait

echo "$(date +%T) finished. Clean accuracy and number of CIFAR-10-C rows (95 = complete):"
uv run python -c "from speedrun_tax.analysis.probit import load_runs; [print(k, r['clean'], len(r['c'])) for k, r in load_runs().items() if k.startswith('resnet18')]"
