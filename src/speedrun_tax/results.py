"""results/results.csv: one row per accuracy number, shared by every script that writes results."""

import csv
import subprocess
from pathlib import Path

RESULTS = Path("results/results.csv")
FIELDS = [
    "run_id",
    "date",
    "git_commit",
    "device",
    "torch_version",
    "arch",
    "width",
    "epochs",
    "lr",
    "batch_size",
    "seed",
    "eval_set",
    "corruption",
    "severity",
    "tta",
    "n",
    "acc",
]


def git_commit() -> str:
    """Short hash of the code that ran; ends in -dirty if the code had uncommitted changes.

    Only code counts (src, scripts, pyproject.toml, uv.lock), not results files, which change on every run.
    """
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", "src", "scripts", "pyproject.toml", "uv.lock"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return head + ("-dirty" if changed else "")


def read_rows(path: Path = RESULTS) -> list[dict]:
    """Every row of the file as a dict of strings (the csv stores text). [] if the file does not exist yet."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def append_row(row: dict, path: Path = RESULTS, fields: list[str] = FIELDS) -> None:
    """Append one row in the order of `fields`; a new file gets the header first."""
    path = Path(path)
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
