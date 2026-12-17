"""Tests for models/logreg.py.    Run:  uv run pytest -q tests/test_logreg.py

Everything runs in float64 on a tiny random problem (N=4, D=5, K=3).
"""

import math

import pytest
import torch
import torch.nn.functional as F

from speedrun_tax.models.logreg import (
    SoftmaxRegression,
    affine_backward,
    affine_forward,
    softmax_loss,
)

N, D, K = 4, 5, 3
SEED = 0


@pytest.fixture
def tiny():
    """A tiny float64 problem: X (N, D), y (N,), and a model whose W and b are
    replaced with random normal values (not the tiny ones from __init__)."""
    g = torch.Generator().manual_seed(SEED)
    X = torch.randn(N, D, generator=g, dtype=torch.float64)
    y = torch.randint(0, K, (N,), generator=g)
    model = SoftmaxRegression(D, K, dtype=torch.float64)
    model.params["W"] = torch.randn(D, K, generator=g, dtype=torch.float64)
    model.params["b"] = torch.randn(K, generator=g, dtype=torch.float64)
    return X, y, model


# ------------------------------------------------------------------ helpers


def rel_error(a, n):
    """
    Largest relative error between two tensors of the same shape:
        max over all entries of  |a - n| / max(|a|, |n|, 1e-12)

    Returns a Python float.
    """
    return (
        ((a - n).abs() / torch.maximum(a.abs(), n.abs()).clamp_min(1e-12)).max().item()
    )


def numerical_gradient(f, x, h=1e-5):
    """
    Centered-difference gradient of f with respect to every entry of x.

    Inputs:
    - f: a function with no inputs that returns the loss as a Python float.
         It must read x, so that changing x in place changes f().
    - x: the tensor to nudge. Change one entry, call f, put the entry back.
    - h: the step size

    Returns:
    - grad: tensor with the same shape as x
    """
    grad = torch.zeros_like(x)
    flat, grad_flat = x.view(-1), grad.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h
        loss_plus = f()
        flat[i] = old - h
        loss_minus = f()
        flat[i] = old
        grad_flat[i] = (loss_plus - loss_minus) / (2 * h)
    return grad


# ------------------------------------------------------------------ tests


def test_init():
    """Shapes, dtype, zero bias, tiny normal weights, same seed -> same W."""
    m1 = SoftmaxRegression(3072, 10, weight_scale=1e-3, seed=0)
    m2 = SoftmaxRegression(3072, 10, weight_scale=1e-3, seed=0)
    W, b = m1.params["W"], m1.params["b"]
    assert W.shape == (3072, 10) and b.shape == (10,)
    assert W.dtype == torch.float32 and b.dtype == torch.float32
    assert torch.equal(W, m2.params["W"])
    assert torch.all(b == 0)
    assert abs(W.mean().item()) < 1e-4
    assert 0.9e-3 < W.std().item() < 1.1e-3


def test_call_returns_logits_and_flattens_images():
    """model(X) must give (N, K) logits equal to X_flat @ W + b,
    for images (N, 3, H, W) and for 2-D input alike."""
    g = torch.Generator().manual_seed(SEED)
    model = SoftmaxRegression(3 * 2 * 2, K, dtype=torch.float64)
    model.params["W"] = torch.randn(3 * 2 * 2, K, generator=g, dtype=torch.float64)
    model.params["b"] = torch.randn(K, generator=g, dtype=torch.float64)
    images = torch.randn(N, 3, 2, 2, generator=g, dtype=torch.float64)
    flat = images.reshape(N, -1)
    expected = flat @ model.params["W"] + model.params["b"]
    assert model(images).shape == (N, K)
    assert torch.allclose(model(images), expected)
    assert torch.allclose(model(flat), expected)


def test_softmax_loss_is_stable():
    """Scores in the thousands must give a finite loss and finite dscores.
    Expected loss: 3500.0 (row 1 costs 2000, row 2 costs 5000)."""
    scores = torch.tensor(
        [[1000.0, 0.0, -1000.0], [-2000.0, 3000.0, 0.0]],
        dtype=torch.float64,
    )
    y = torch.tensor([2, 0])
    loss, dscores = softmax_loss(scores, y)
    assert torch.isfinite(loss) and torch.isfinite(dscores).all()
    assert abs(loss.item() - 3500.0) < 1e-9


def test_softmax_loss_equal_scores_is_log_K():
    """All scores equal (zeros, say) -> the loss must equal ln K.
    Expected: ln 3 = 1.0986122886681098"""
    scores = torch.zeros(N, K, dtype=torch.float64)
    y = torch.randint(0, K, (N,), generator=torch.Generator().manual_seed(SEED))
    loss, _ = softmax_loss(scores, y)
    assert abs(loss.item() - math.log(K)) < 1e-12


def test_loss_matches_torch(tiny):
    """The model's loss must equal F.cross_entropy on the same scores (to 1e-12)."""
    X, y, model = tiny
    loss, _ = model.loss(X, y)
    expected = F.cross_entropy(X @ model.params["W"] + model.params["b"], y)
    assert abs(loss.item() - expected.item()) < 1e-12


def test_gradient_check(tiny):
    """grads["W"] and grads["b"] from model.loss must match numerical_gradient (h = 1e-5).
    Typical relative error is 1e-10 to 1e-9; the test asserts below 1e-6."""
    X, y, model = tiny
    _, grads = model.loss(X, y)

    def f():
        return model.loss(X, y)[0].item()

    for name in ("W", "b"):
        num = numerical_gradient(f, model.params[name])
        assert rel_error(grads[name], num) < 1e-6, name


def test_grads_match_autograd(tiny):
    """A second, independent reference: autograd on F.cross_entropy.
    dx, dw, db from affine_forward -> softmax_loss -> affine_backward must match
    the .grad of X, W and b (relative error below 1e-10)."""
    X, y, model = tiny
    X_ref = X.clone().requires_grad_(True)
    W_ref = model.params["W"].clone().requires_grad_(True)
    b_ref = model.params["b"].clone().requires_grad_(True)
    F.cross_entropy(X_ref @ W_ref + b_ref, y).backward()

    scores, cache = affine_forward(X, model.params["W"], model.params["b"])
    _, dscores = softmax_loss(scores, y)
    dx, dw, db = affine_backward(dscores, cache)

    assert rel_error(dx, X_ref.grad) < 1e-10
    assert rel_error(dw, W_ref.grad) < 1e-10
    assert rel_error(db, b_ref.grad) < 1e-10
