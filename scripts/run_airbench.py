"""Train airbench94 on a CUDA GPU, once per seed. Clean accuracy only."""

import argparse

from speedrun_tax.airbench_runs import run_seeds
from speedrun_tax.third_party.airbench94 import main as train_airbench


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = p.parse_args()
    run_seeds(args.seeds, train_airbench)


if __name__ == "__main__":
    main()
