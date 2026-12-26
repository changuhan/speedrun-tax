"""Training loops and accuracy evaluation.

sgd_train works with any model that has three things:
    model.params        dict[str, Tensor]   the numbers that SGD changes
    model.loss(X, y)    -> (loss, grads)    forward + backward in one call
    model(X)            -> logits (N, K)    used only for evaluation

SoftmaxRegression has all three. nn.Module models (MLP, SimpleConv) use train_torch.

Sanity checks on real data (from the repo root):
    uv run python -m speedrun_tax.train
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def pick_device(name: str) -> torch.device:
    """Turn "cpu", "cuda" or "mps" into a torch.device; stop if this machine does not have it."""
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("mps is not available")
    return torch.device(name)


def split_train_val(
    x: torch.Tensor, y: torch.Tensor, n_val: int = 5000, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the training set into a train part and a validation part.

    Inputs:
    - x: (N, 3, 32, 32) float32, normalized images
    - y: (N,) int64 labels
    - n_val: how many images go to validation
    - seed: the same seed must give the same split in every run

    Returns: x_tr (N - n_val, 3, 32, 32), y_tr (N - n_val,), x_val (n_val, 3, 32, 32), y_val (n_val,)
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(x.shape[0], generator=g)
    x_tr, y_tr = x[perm[n_val:]], y[perm[n_val:]]
    x_val, y_val = x[perm[:n_val]], y[perm[:n_val]]
    return x_tr, y_tr, x_val, y_val

def lr_at(step: int, total: int, warmup: int, max_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / (warmup)

    progress = (step - warmup) / (total - warmup)

    return max_lr *  (0.5 * (1 + math.cos(math.pi * progress)))

def train_torch(model, x, y, *, epochs, lr, batch_size, seed=0, momentum=0.0, nesterov=False,
                weight_decay=0.0, warmup=None, amp=False, augment=None, verbose=True):
    """Same loop as sgd_train; autograd computes the gradients, torch.optim updates."""
    g = torch.Generator().manual_seed(seed)
    aug_g = torch.Generator().manual_seed(seed + 1)
    n = x.shape[0]
    if warmup is not None:
        step_per_epoch = math.ceil(n / batch_size)
        total_step = epochs * step_per_epoch
        warmup_step = int(warmup * total_step)
        step = 0
    opt = torch.optim.SGD(model.parameters(),
                           lr=lr,
                           momentum=momentum,
                           weight_decay=weight_decay,
                           nesterov=nesterov)
    device = next(model.parameters()).device
    history = []
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=g)
        total = 0.0 
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            if augment is not None:
                xb = augment(xb, aug_g)
            xb, yb = xb.to(device), yb.to(device)
            # amp: conv and linear layers compute in bfloat16; the weights stay float32
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            if warmup is not None:
                for group in opt.param_groups:
                    group["lr"] = lr_at(step, total_step, warmup_step, lr)
                step += 1
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
        if verbose:
            print(f"epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}")
    return history


@torch.no_grad()
def evaluate_accuracy(
    model, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000
) -> float:
    """Fraction of images whose highest logit is the true class.

    Inputs:
    - model: anything with model(xb) -> logits of shape (B, K)
    - x: (N, 3, 32, 32), y: (N,)
    - batch_size: images per forward pass. A CIFAR-10-C file holds 50,000 images,
      so we never push everything through at once.

    Returns: accuracy as a Python float between 0 and 1
    """
    is_module = isinstance(model, nn.Module)
    device = next(model.parameters()).device if is_module else x.device
    if is_module:
        was_training = model.training
        model.eval()

    try:
        counter = 0
        n = x.shape[0]
        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size].to(device)
            yb = y[i : i + batch_size].to(device)
            logits = model(xb)
            pred = logits.argmax(dim=1)
            counter += (pred == yb).sum().item()
        return counter / n

    finally:
        if is_module:
            model.train(was_training)

def sgd_train(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int = 0,
    verbose: bool = True,
) -> list[float]:
    """Plain mini-batch SGD. Changes model.params in place.

    Inputs:
    - model: anything with model.params (dict) and model.loss(X, y) -> (loss, grads)
    - x: (N, 3, 32, 32), y: (N,)
    - epochs, lr, batch_size: keyword-only
    - seed: controls the shuffling order
    - verbose: print the loss after every epoch

    Returns: a list with one number per epoch, the mean training loss of that epoch,
             weighted by batch size (the last batch can be smaller).

    One epoch = every training image once, in a new random order.
    One step  = (loss, grads) from the model, then for every key k:
                params[k] <- params[k] - lr * grads[k]
    """
    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    history = []

    for epoch in range(epochs):
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            loss, grads = model.loss(x[idx], y[idx])
            for k in model.params:
                model.params[k] -= lr * grads[k]
            total += loss.item() * len(idx)

        history.append(total / n)

        if verbose:
            print(f"epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}")
    return history


class _Recorder:
    """A fake model for checking the loop itself.

    Its "images" are just their index numbers. It remembers every batch it sees,
    and its loss is simply the batch size, so we can test how the loop averages.
    """

    def __init__(self):
        self.params = {}
        self.seen = []

    def loss(self, xb, yb):
        self.seen.append(xb.clone())
        return torch.tensor(float(len(xb))), {}


def _smoke_check() -> None:
    """Sanity checks on real CIFAR-10. Run from the repo root: uv run python -m speedrun_tax.train"""
    from speedrun_tax.data.cifar10 import load_cifar10
    from speedrun_tax.models.logreg import SoftmaxRegression

    data = load_cifar10()
    x, y = data["x_train"], data["y_train"]

    # a) split_train_val
    x_tr, y_tr, x_val, y_val = split_train_val(x, y, n_val=5000, seed=0)
    idx = torch.arange(len(x))
    tr_i, _, val_i, _ = split_train_val(idx, idx, n_val=5000, seed=0)
    tr_j, _, val_j, _ = split_train_val(idx, idx, n_val=5000, seed=0)
    counts = torch.bincount(y_tr, minlength=10) + torch.bincount(y_val, minlength=10)
    print(f"a) sizes: {len(x_tr)} train / {len(x_val)} val   (expected 45000 / 5000)")
    print(
        f"   val images per class: {torch.bincount(y_val, minlength=10).tolist()}   (expected about 500 each)"
    )
    print(
        f"   no image in both parts: {len(set(tr_i.tolist()) & set(val_i.tolist())) == 0}   (expected True)"
    )
    print(
        f"   label counts add up: {torch.equal(counts, torch.bincount(y, minlength=10))}   (expected True)"
    )
    print(
        f"   same seed, same split: {torch.equal(tr_i, tr_j) and torch.equal(val_i, val_j)}   (expected True)"
    )

    # b) evaluate_accuracy, on a model that has not learned anything yet
    model = SoftmaxRegression(input_dim=3 * 32 * 32, num_classes=10, seed=0)
    acc = evaluate_accuracy(model, x_val, y_val)
    print(
        f"b) untrained val accuracy: {acc:.3f}   (expected about 0.10: one guess out of 10 classes)"
    )

    # c) sgd_train on 2,000 real images
    first_loss, _ = model.loss(x_tr[:256], y_tr[:256])
    print(
        f"c) loss before training: {first_loss.item():.3f}   (expected about 2.30 = ln 10)"
    )
    history = sgd_train(
        model, x_tr[:2000], y_tr[:2000], epochs=3, lr=1e-2, batch_size=256, seed=0
    )
    print(
        f"   epoch losses: {[round(v, 3) for v in history]}   (expected 3 numbers, going down)"
    )

    # d) the loop itself, with the fake model
    rec = _Recorder()
    ids = torch.arange(1000)
    hist = sgd_train(
        rec, ids, ids, epochs=2, lr=0.1, batch_size=256, seed=0, verbose=False
    )
    half = len(rec.seen) // 2
    e1, e2 = torch.cat(rec.seen[:half]), torch.cat(rec.seen[half:])
    print(
        f"d) every image once per epoch: {sorted(e1.tolist()) == list(range(1000)) == sorted(e2.tolist())}   (expected True)"
    )
    print(f"   new order every epoch: {not torch.equal(e1, e2)}   (expected True)")
    print(
        f"   epoch loss weighted by batch size: {abs(hist[0] - 250.432) < 1e-6}   (expected True)"
    )

    print("Done.")


if __name__ == "__main__":
    _smoke_check()
