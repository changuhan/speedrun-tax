"""Train one ladder model; with --final, add its test and CIFAR-10-C accuracies to results/results.csv."""

import argparse
from datetime import datetime
from pathlib import Path

import torch

from speedrun_tax.checkpoint import save_checkpoint
from speedrun_tax.data.augment import augment
from speedrun_tax.data.cifar10 import load_cifar10
from speedrun_tax.eval.corruptions import (
    CORRUPTIONS_V0,
    SEVERITIES,
    corruption_accuracy,
    load_corruption,
)
from speedrun_tax.models.conv import SimpleConv
from speedrun_tax.models.logreg import SoftmaxRegression
from speedrun_tax.models.mlp import MLP
from speedrun_tax.models.resnet import ResNet18
from speedrun_tax.results import append_row, git_commit
from speedrun_tax.train import (
    evaluate_accuracy,
    pick_device,
    sgd_train,
    split_train_val,
    train_torch,
)

CHECKPOINT = Path("checkpoints")
RESNET_RECIPE = {"momentum": 0.9, "nesterov": True, "weight_decay": 5e-4, "warmup": 0.2, "amp": True}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["logreg", "mlp", "conv", "resnet18"], required=True)
    p.add_argument("--width", type=int, default=256, help="MLP: hidden units; conv: base channels")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--final", action="store_true", help="evaluate on the test set and save a row")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--augment", action="store_true", help="random crop and flip on every training batch")
    args = p.parse_args()

    if args.arch == 'logreg' and args.device != "cpu":
        p.error('logreg runs only on cpu')

    if args.arch == 'logreg' and args.augment:
        p.error('--augment does nothing for logreg')

    device = pick_device(args.device)

    data = load_cifar10()
    # split seed stays 0, so every run is scored on the same val images
    x_tr, y_tr, x_val, y_val = split_train_val(data['x_train'], data['y_train'])
    torch.manual_seed(seed=args.seed)
    if args.arch == 'logreg':
        model = SoftmaxRegression(3 * 32 * 32, 10, seed=args.seed)
        sgd_train(model, x_tr, y_tr, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed, verbose=True)
    else:
        if args.arch == 'mlp':
            model = MLP(hidden_dim=args.width)
        elif args.arch == 'conv':
            model = SimpleConv(base=args.width)
        elif args.arch == 'resnet18':
            model = ResNet18()
        model.to(device)
        print(f"training on {next(model.parameters()).device}")

        # bf16 only on cuda; mps and cpu stay float32
        recipe = {**RESNET_RECIPE, "amp": device.type == "cuda"} if args.arch == 'resnet18' else {}
        print(f"recipe: {recipe}")
        train_torch(model, x_tr, y_tr, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed, augment=augment if args.augment else None, verbose=True, **recipe)

    print(f"Train[:5000] {evaluate_accuracy(model, x_tr[:5000], y_tr[:5000], batch_size=1000)}")
    print(f"t_val {evaluate_accuracy(model, x_val, y_val, batch_size=1000)}")

    if args.final:
        acc = evaluate_accuracy(model, data["x_test"], data["y_test"])
        now = datetime.now().astimezone()
        width = args.width if args.arch == "mlp" or args.arch == "conv" else ""  # logreg has no hidden layer
        row = {
            "run_id": f"{args.arch}{width}{'aug' if args.augment else ''}-s{args.seed}-{now:%Y%m%d-%H%M%S}",  # e.g. mlp256-s0-20261215-173012
            "date": now.isoformat(timespec="seconds"),
            "git_commit": git_commit(),        # which version of the code made this number
            "device": device.type,
            "torch_version": torch.__version__,
            "arch": args.arch,
            "width": width,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "eval_set": "clean",
            "corruption": "",                  # set on the CIFAR-10-C rows
            "severity": "",
            "tta": "off",
            "n": len(data["y_test"]),          # how many test images the accuracy is over
            "acc": round(acc, 4),
        }
        append_row(row)
        print(row)
        keys = ["run_id", "git_commit", "arch", "width", "epochs", "lr", "batch_size", "seed"]
        meta = {k: row[k] for k in keys}
        path = CHECKPOINT / f"{row['run_id']}.pt"
        save_checkpoint(model, path, meta)
        print(f"saved checkpoint: {path}")


        # CIFAR-10-C v0: the same model on fog and gaussian_noise, severity 1-5, one row each
        for name in CORRUPTIONS_V0:
            x_c, y_c = load_corruption(name, data["mean"], data["std"])
            for severity in SEVERITIES:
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


if __name__ == "__main__":
    main()
