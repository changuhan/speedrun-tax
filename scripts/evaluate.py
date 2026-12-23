"""Score a saved checkpoint on the clean test set and all 19 CIFAR-10-C corruptions.

Adds only the rows results/results.csv lacks for that run; stops if a stored number differs.
Run from the repo root:
    uv run python scripts/evaluate.py checkpoints/logreg-s0-20261220-125604.pt
"""

import argparse

from speedrun_tax.data.cifar10 import load_cifar10
from speedrun_tax.eval.evaluate import evaluate_checkpoint


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("checkpoint", help="a .pt file from train_ladder.py --final")
    args = p.parse_args()

    added = evaluate_checkpoint(args.checkpoint, load_cifar10(), device=args.device)
    print(f"added {added} rows to results/results.csv")


if __name__ == "__main__":
    main()
