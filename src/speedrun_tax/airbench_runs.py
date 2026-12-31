"""Train airbench94 once per seed: one checkpoint and one row of results each."""

from datetime import datetime
from pathlib import Path

import torch

from speedrun_tax.checkpoint import save_checkpoint
from speedrun_tax.results import append_row, git_commit
from speedrun_tax.train import split_train_val


def split_loader(train_loader, test_loader):
    """Score on 5,000 training images instead of the test set."""
    x_tr, y_tr, x_val, y_val = split_train_val(train_loader.images, train_loader.labels)
    train_loader.images = x_tr
    train_loader.labels = y_tr
    test_loader.images = x_val
    test_loader.labels = y_val

def run_seeds(seeds, train_fn, arch='airbench94', epochs=9.9, lr=11.5,
               csv_path="results/ablation_runs.csv", ckpt_dir="checkpoints"):
    """train_fn(seed) -> (model, accuracy with TTA off, accuracy with TTA on, seconds)."""
    for seed in seeds:
        torch.manual_seed(seed)
        model, acc, acc_tta, seconds = train_fn(seed)
        now = datetime.now().astimezone()
        run_id = f"{arch}-s{seed}-{now:%Y%m%d-%H%M%S}"
        row = {
            "run_id": run_id,
            "date": now.isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "device": next(model.parameters()).device.type,
            "torch_version": torch.__version__,
            "arch": arch,
            "epochs": epochs,
            "lr": lr,
            "seed": seed,
            "acc": round(acc, 4),
            "acc_tta": round(acc_tta, 4),
            "seconds": round(seconds, 2)
        }
        append_row(row, csv_path, fields=list(row))

        meta = {"run_id": run_id, "arch": arch, "width": "", "epochs": epochs,
                "lr": lr, "batch_size": 1024, "seed": seed}
        save_checkpoint(model, Path(ckpt_dir) / f"{run_id}.pt", meta)

