"""Train airbench94 on a CUDA GPU, once per seed. Clean accuracy only."""

import argparse

from speedrun_tax.airbench_runs import run_seeds
from speedrun_tax.third_party.airbench94 import hyp
from speedrun_tax.third_party.airbench94 import main as train_airbench


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--no-whiten", action="store_true")
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--epochs", type=float, default=9.9)
    p.add_argument("--lr", type=float, default=11.5)
    args = p.parse_args()

    hyp["net"]["whiten"] = not args.no_whiten
    hyp["opt"]["held_out"] = args.held_out
    hyp["opt"]["train_epochs"] = args.epochs
    hyp["opt"]["lr"] = args.lr

    arch = "airbench94"
    if args.no_whiten:
        arch += "-nowhiten"
    if args.held_out:
        arch += "-45k"

    run_seeds(args.seeds, train_airbench, arch, args.epochs, args.lr)


if __name__ == "__main__":
    main()
