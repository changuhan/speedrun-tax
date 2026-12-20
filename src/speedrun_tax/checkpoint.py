"""Save a model's weights with its run's meta, and load them back."""

from pathlib import Path

import torch
from torch import nn


def save_checkpoint(model, path, meta: dict) -> None:
    """Write the model's weights and the run's meta to one file.

    Inputs:
    - model: an nn.Module, or a SoftmaxRegression (its weights are in model.params)
    - path: str or Path, for example "checkpoints/<run_id>.pt".
      The folder is created if it does not exist.
    - meta: dict of plain values (str, int, float, None) that links the file
      to its rows in results.csv
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_module = isinstance(model, nn.Module)

    if is_module:
        state = model.state_dict()
    else:
        state = model.params

    torch.save({"state": state, "meta": meta}, p)


def load_checkpoint(model, path) -> dict:
    """Put the weights from the file into `model` and return the meta dict.

    Inputs:
    - model: a model built with the same architecture as the saved one
    - path: str or Path

    Returns: the meta dict, exactly as it was saved
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["state"]

    if isinstance(model, nn.Module):
        model.load_state_dict(state)

    else:
        model.params["W"] = state["W"]
        model.params["b"] = state["b"]

    return ckpt["meta"]
