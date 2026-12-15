"""Tests for models/logreg.py.    Run:  uv run pytest -q tests/test_logreg.py

Everything runs in float64 on a tiny random problem (N=4, D=5, K=3).
Three tests are PROVIDED (finished). The rest are yours:
write your code between START CODE HERE and END CODE HERE, delete the
`raise NotImplementedError` line there, and fill in every "Why" line.
Until you do, those tests fail on purpose, so none of them can pass silently.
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
    # Why random normal W and b here, not the tiny ones from __init__? ____
    return X, y, model


# ------------------------------------------------------------------ helpers (yours)


def rel_error(a, n):
    """
    Largest relative error between two tensors of the same shape:
        max over all entries of  |a - n| / max(|a|, |n|, 1e-12)

    Returns a Python float.  Hint: torch.maximum, .clamp_min, .max().item()
    """
    ### START CODE HERE ### (≈ 1 line)
    return (
        ((a - n).abs() / torch.maximum(a.abs(), n.abs()).clamp_min(1e-12)).max().item()
    )
    ### END CODE HERE ###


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

    Hint: x.view(-1) is a flat view of x. Changing it changes x.
    """
    grad = torch.zeros_like(x)
    ### START CODE HERE ### (≈ 8 lines)
    flat, grad_flat = x.view(-1), grad.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h
        loss_plus = f()
        flat[i] = old - h
        loss_minus = f()
        flat[i] = old
        grad_flat[i] = (loss_plus - loss_minus) / (2 * h)
    ### END CODE HERE ###
    # Why two-sided, (f(x + h) - f(x - h)) / 2h? ____
    # Why save the old value with .item()? ____
    # Why does this check need float64? ____
    return grad


# ------------------------------------------------------------------ provided tests


def test_init():
    """PROVIDED. Shapes, dtype, zero bias, tiny normal weights, same seed -> same W."""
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
    """PROVIDED. model(X) must give (N, K) logits equal to X_flat @ W + b,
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
    """PROVIDED. Scores in the thousands must give a finite loss and finite dscores.
    Expected loss: 3500.0 (row 1 costs 2000, row 2 costs 5000)."""
    scores = torch.tensor(
        [[1000.0, 0.0, -1000.0], [-2000.0, 3000.0, 0.0]],
        dtype=torch.float64,
    )
    y = torch.tensor([2, 0])
    loss, dscores = softmax_loss(scores, y)
    assert torch.isfinite(loss) and torch.isfinite(dscores).all()
    assert abs(loss.item() - 3500.0) < 1e-9


# ------------------------------------------------------------------ your tests


def test_softmax_loss_equal_scores_is_log_K():
    """All scores equal (zeros, say) -> the loss must equal ln K.
    Expected: ln 3 = 1.0986122886681098"""
    ### START CODE HERE ### (≈ 4 lines)
    scores = torch.zeros(N, K, dtype=torch.float64)
    y = torch.randint(0, K, (N,), generator=torch.Generator().manual_seed(SEED))
    loss, _ = softmax_loss(scores, y)
    assert abs(loss.item() - math.log(K)) < 1e-12
    ### END CODE HERE ###
    # Why ln K? ____


def test_loss_matches_torch(tiny):
    """Your model's loss must equal F.cross_entropy on the same scores (to 1e-12).
    F is allowed here, in the test, as a reference. Never inside logreg.py."""
    X, y, model = tiny
    ### START CODE HERE ### (≈ 3 lines)
    loss, _ = model.loss(X, y)
    expected = F.cross_entropy(X @ model.params["W"] + model.params["b"], y)
    assert abs(loss.item() - expected.item()) < 1e-12
    ### END CODE HERE ###
    # Why test the loss when the gradient check exists? ____


def test_gradient_check(tiny):
    """REQUIRED (the plan's "done" bar). grads["W"] and grads["b"] from model.loss
    must match numerical_gradient with h = 1e-5.
    Expected: about 1e-10 to 1e-9. Assert below 1e-6."""
    X, y, model = tiny
    ### START CODE HERE ### (≈ 5 lines)
    _, grads = model.loss(X, y)

    def f():
        return model.loss(X, y)[0].item()

    for name in ("W", "b"):
        num = numerical_gradient(f, model.params[name])
        assert rel_error(grads[name], num) < 1e-6, name
    ### END CODE HERE ###


def test_grads_match_autograd(tiny):
    """BONUS. A second, independent reference: autograd on F.cross_entropy.
    Compare your dx, dw, db (affine_forward -> softmax_loss -> affine_backward)
    with the .grad of X, W and b. Autograd is allowed here, never in logreg.py.
    Expected: 0, or close to 1e-16. Assert below 1e-10.
    Hint: .clone().requires_grad_(True) on X, W and b, then .backward()."""
    X, y, model = tiny
    ### START CODE HERE ### (≈ 9 lines)
    X_ref = X.clone().requires_grad_(True)
    W_ref = model.params["W"].clone().requires_grad_(True)
    b_ref = model.params["b"].clone().requires_grad_(True)
    F.cross_entropy(X_ref @ W_ref + b_ref, y).backward()

    scores, cache = affine_forward(X, model.params["W"], model.params["b"])
    _, dscores = softmax_loss(scores, y)
    dx, dw, db = affine_backward(dscores, cache)

    assert rel_error(dx, X_ref.grad) < 1e-10
    assert rel_error(dw, W_ref.grad) < 1e-10
    assert rel_error(db, b_ref.grad) < 1e-10  ### END CODE HERE ###
