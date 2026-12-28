"""Train airbench94 once per seed: one checkpoint and one row of results each."""

from datetime import datetime
from pathlib import Path

import torch

from speedrun_tax.checkpoint import save_checkpoint
from speedrun_tax.results import append_row, git_commit


def run_seeds(seeds, train_fn, csv_path="results/airbench94_runs.csv", ckpt_dir="checkpoints"):
    """train_fn(seed) -> (model, accuracy with TTA off, accuracy with TTA on, seconds)."""
    for seed in seeds:
        torch.manual_seed(seed)
        model, acc, acc_tta, seconds = train_fn(seed)
        now = datetime.now().astimezone()
        run_id = f"airbench94-s{seed}-{now:%Y%m%d-%H%M%S}"
        row = {
            "run_id": run_id,
            "date": now.isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "device": next(model.parameters()).device.type,
            "torch_version": torch.__version__,
            "seed": seed,
            "acc": round(acc, 4),
            "acc_tta": round(acc_tta, 4),
            "seconds": round(seconds, 2)
        }
        append_row(row, csv_path, fields=list(row))

        meta = {"run_id": run_id, "arch": "airbench94", "width": "", "epochs": 9.9,
                "lr": 11.5, "batch_size": 1024, "seed": seed}
        save_checkpoint(model, Path(ckpt_dir) / f"{run_id}.pt", meta)

