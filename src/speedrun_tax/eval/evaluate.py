"""Score a saved checkpoint on the clean test set and on CIFAR-10-C, as rows of results/results.csv.

evaluate_checkpoint adds only the rows the file lacks for that run, so running it twice is safe.
If a number it computes differs from one already stored for the run, it stops before writing anything.
"""

from datetime import datetime
from pathlib import Path

import torch

from speedrun_tax.checkpoint import load_checkpoint
from speedrun_tax.eval.corruptions import C_ROOT, evaluate_all
from speedrun_tax.models.airbench import make_net
from speedrun_tax.models.conv import SimpleConv
from speedrun_tax.models.logreg import SoftmaxRegression
from speedrun_tax.models.mlp import MLP
from speedrun_tax.models.resnet import ResNet18
from speedrun_tax.results import RESULTS, append_row, git_commit, read_rows
from speedrun_tax.train import evaluate_accuracy, pick_device


def build_model(arch: str, width):
    """A fresh model with the same layers as the saved one; load_checkpoint then puts the weights in."""

    if arch == "logreg":
        return SoftmaxRegression(3 * 32 * 32, 10)
    elif arch == "mlp":
        return MLP(hidden_dim=int(width))
    elif arch == "conv":
        return SimpleConv(base=int(width))
    elif arch == 'resnet18':
        return ResNet18()
    elif arch.startswith('airbench94'):
        return make_net()
    else:
        raise ValueError(f"unknown arch: {arch!r}")


def row_key(row: dict) -> tuple[str, str, str, str]:
    """What a row measures, as the csv stores it (all text): (eval_set, corruption, severity, tta)."""
    return (row["eval_set"], row["corruption"], str(row["severity"]), row["tta"])


def evaluate_checkpoint(
    ckpt_path, data: dict, results_path: Path = RESULTS, root: Path = C_ROOT, device: str = "cpu",
) -> int:
    """Clean accuracy + 95 CIFAR-10-C accuracies of one checkpoint; append the rows results_path lacks.

    Inputs:
    - ckpt_path: a .pt file written by train_ladder.py --final
    - data: dict with x_test, y_test, mean, std (what load_cifar10() returns)
    - results_path: the csv to read and append to
    - root: folder with the CIFAR-10-C files

    Returns: how many rows were added (96 for a new run, 0 when every row is already there).
    Raises ValueError, before writing anything, if a stored accuracy of this run differs from the new one.
    """

    meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)["meta"]
    model = build_model(meta["arch"], meta["width"])
    load_checkpoint(model, ckpt_path)
    dev = pick_device(device)

    if dev.type != "cpu":
        model.to(dev)

    accs = {("clean", "", ""): evaluate_accuracy(model, data["x_test"], data["y_test"])}
    c_accs = evaluate_all(model, data["mean"], data["std"], root=root)
    for (name, severity), acc in c_accs.items():
        accs[("cifar10c", name, severity)] = acc

    base = {
        "run_id": meta["run_id"],
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "device": dev.type,
        "torch_version": torch.__version__,
        "arch": meta["arch"],
        "width": meta["width"],
        "epochs": meta["epochs"],
        "lr": meta["lr"],
        # checkpoints saved before Dec 21 have no batch_size in their meta
        "batch_size": meta.get("batch_size", ""),
        "seed": meta["seed"],
        "tta": "off",
        "n": len(data["y_test"]),
    }

    stored = {
        row_key(r): r["acc"]
        for r in read_rows(results_path)
        if r["run_id"] == meta["run_id"]
    }

    # check every number first, then write, so a mismatch leaves the file as it was
    new_rows = []
    for (eval_set, corruption, severity), acc in accs.items():
        row = {
            **base,
            "eval_set": eval_set,
            "corruption": corruption,
            "severity": severity,
            "acc": round(acc, 4),
        }
        key = row_key(row)
        if key not in stored:
            new_rows.append(row)
        elif float(stored[key]) != row["acc"]:
            raise ValueError(
                f"{meta['run_id']} {key}: stored acc {stored[key]}, new acc {row['acc']}"
            )

    for row in new_rows:
        append_row(row, results_path)
    return len(new_rows)
