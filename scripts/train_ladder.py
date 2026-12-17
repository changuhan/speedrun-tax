"""Train one ladder model; with --final, append its clean test accuracy to results/results.csv."""

import argparse
import csv
import subprocess
from datetime import datetime
from pathlib import Path

import torch

from speedrun_tax.data.cifar10 import load_cifar10
from speedrun_tax.eval.corruptions import (
    CORRUPTIONS_V0,
    SEVERITIES,
    corruption_accuracy,
    load_corruption,
)
from speedrun_tax.models.logreg import SoftmaxRegression
from speedrun_tax.models.mlp import MLP
from speedrun_tax.models.conv import SimpleConv
from speedrun_tax.train import (
    evaluate_accuracy,
    sgd_train,
    split_train_val,
    train_torch,
)

RESULTS = Path("results/results.csv")
FIELDS = ["run_id", "date", "git_commit", "device", "torch_version", "arch", "width", "epochs", "lr",
          "batch_size", "seed", "eval_set", "corruption", "severity", "tta", "n", "acc"]


def append_row(row: dict) -> None:
    """PROVIDED. Append one row in the header's column order."""
    with RESULTS.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)


def git_commit() -> str:
    """PROVIDED. Short hash of the code that ran; ends in -dirty if the code had uncommitted changes.

    Only code counts (src, scripts, pyproject.toml, uv.lock), not results files, which change on every run.
    """
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "pyproject.toml", "uv.lock"],
                             capture_output=True, text=True, check=False).stdout.strip()
    return head + ("-dirty" if changed else "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["logreg", "mlp", "conv"], required=True)
    p.add_argument("--width", type=int, default=256, help="MLP: hidden units; conv: base channels")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--final", action="store_true", help="evaluate on the test set and save a row")
    args = p.parse_args()

    ### START CODE HERE ###
    # 1. data = load_cifar10(); split with n_val=5000, seed=0 (always 0: every run is graded on the same val)
    data = load_cifar10()
    x_tr, y_tr, x_val, y_val = split_train_val(data['x_train'], data['y_train'])
    # 2. torch.manual_seed(args.seed), then build the model:
    #    logreg -> SoftmaxRegression(3 * 32 * 32, 10, seed=args.seed); mlp -> MLP(hidden_dim=args.width)
    torch.manual_seed(seed=args.seed)
    if args.arch == 'logreg':
        model = SoftmaxRegression(3 * 32 * 32, 10, seed=args.seed)
        sgd_train(model, x_tr, y_tr, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed, verbose=True)
    else:
        if args.arch == 'mlp':
            model = MLP(hidden_dim=args.width)

        elif args.arch == 'conv':
            model = SimpleConv(base=args.width)

        train_torch(model, x_tr, y_tr, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed, verbose=True)

    # 3. train with the same epochs, lr, batch_size, seed: logreg -> sgd_train, mlp -> train_torch, conv -> train_torch
    # 4. print val accuracy (and train accuracy on x_tr[:5000])
    print(f"Train[:5000] {evaluate_accuracy(model, x_tr[:5000], y_tr[:5000], batch_size=1000)}")
    print(f"t_val {evaluate_accuracy(model, x_val, y_val, batch_size=1000)}")

    # 5. if args.final: test accuracy on data["x_test"], data["y_test"]; append_row({...}) with every FIELDS key
    #    (eval_set "clean", corruption "", severity "", tta "off", n 10000, width "" for logreg); print the row
    if args.final:
        acc = evaluate_accuracy(model, data["x_test"], data["y_test"]) # test accuracy: the same call as step 4, on data["x_test"], data["y_test"]
        now = datetime.now().astimezone()
        width = args.width if args.arch == "mlp" or args.arch == "conv" else ""  # logreg has no hidden layer
        row = {
            "run_id": f"{args.arch}{width}-s{args.seed}-{now:%Y%m%d-%H%M%S}",  # e.g. mlp256-s0-20261215-173012
            "date": now.isoformat(timespec="seconds"),
            "git_commit": git_commit(),        # which version of the code made this number
            "device": "cpu",
            "torch_version": torch.__version__,
            "arch": args.arch,
            "width": width,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "eval_set": "clean",
            "corruption": "",                  # filled from Wednesday, for CIFAR-10-C rows
            "severity": "",
            "tta": "off",
            "n": len(data["y_test"]),          # how many test images the accuracy is over
            "acc": round(acc, 4),
        }
        append_row(row)
        print(row)
        # CIFAR-10-C v0: the same model on fog and gaussian_noise, severity 1-5, one row each
        for name in CORRUPTIONS_V0:
            x_c, y_c = load_corruption(name, data["mean"], data["std"])
            for severity in SEVERITIES:
                ### START CODE HERE ### (≈ 3 lines)
                # 1. c_acc = accuracy of model on this corruption and severity
                c_acc = corruption_accuracy(model, x_c, y_c, severity=severity)
                append_row({
                    **row,
                    "eval_set": "cifar10c",
                    "corruption": name,
                    "severity": severity,
                    "n": len(y_c) // 5,
                    "acc": round(c_acc, 4)
                })
                print(f"{name} | severity {severity} | accuracy: {c_acc:.4f}")
                ### END CODE HERE ###


if __name__ == "__main__":
    main()
