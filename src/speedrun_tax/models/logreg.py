"""Softmax regression (multi-class logistic regression), written by hand.

No autograd: forward and backward passes use only basic tensor ops
(no torch.softmax, torch.logsumexp or torch.nn.functional).

Shapes used everywhere (N examples, D features, K classes):
    X: (N, D)    y: (N,) int64    W: (D, K)    b: (K,)    scores: (N, K)
"""

import torch


def affine_forward(x, w, b):
    """
    Forward pass of an affine (fully connected) layer.

    Inputs:
    - x: tensor of shape (N, D)
    - w: tensor of shape (D, K)
    - b: tensor of shape (K,)

    Returns a tuple of:
    - out: scores, tensor of shape (N, K)
    - cache: (x, w), used by affine_backward
    """
    out = x @ w + b
    cache = (x, w)
    return out, cache


def affine_backward(dout, cache):
    """
    Backward pass of an affine layer.

    Inputs:
    - dout: upstream gradient dL/dout, of shape (N, K)
    - cache: the cache returned by affine_forward

    Returns a tuple of:
    - dx: gradient with respect to x, of shape (N, D)
          (softmax regression does not use it)
    - dw: gradient with respect to w, of shape (D, K)
    - db: gradient with respect to b, of shape (K,)
    """
    x, w = cache
    dx = dout @ w.T
    dw = x.T @ dout
    db = torch.sum(dout, dim=0)
    return dx, dw, db


def softmax_loss(scores, y):
    """
    Softmax + mean cross-entropy loss, and its gradient with respect to the scores.

    Inputs:
    - scores: tensor of shape (N, K); scores[i, k] is the score of class k for example i
    - y: tensor of shape (N,), int64; y[i] is the true class of example i, 0 <= y[i] < K

    Returns a tuple of:
    - loss: 0-dim tensor, the mean over the N examples
    - dscores: gradient of the loss with respect to scores, tensor of shape (N, K)

    Stays finite even when the scores are in the thousands: the scores are shifted
    by their row max, and log-probabilities come straight from them (log-sum-exp).
    """
    N = scores.shape[0]
    shifted_scores = scores - torch.max(scores, dim=1, keepdim=True).values
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_scores), dim=1, keepdim=True))
    log_probs = shifted_scores - log_sum_exp

    loss = -torch.mean(log_probs[torch.arange(N), y])

    dscores = torch.exp(log_probs)
    dscores[torch.arange(N), y] -= 1.0
    dscores /= N
    return loss, dscores


class SoftmaxRegression:
    """
    scores = X @ W + b, then softmax + cross-entropy.

    Parameters live in the dict self.params:
    - self.params["W"]: tensor of shape (D, K)
    - self.params["b"]: tensor of shape (K,)

    model(X) returns the scores (logits), like a torch nn.Module, so the same
    evaluation code can run this model, the MLPs and the CNNs.
    Images (N, 3, 32, 32) are flattened inside, so callers never reshape.
    """

    def __init__(self, input_dim, num_classes, weight_scale=1e-3, seed=0, dtype=torch.float32):
        """
        - W: normal with mean 0 and standard deviation weight_scale, drawn from a
          generator seeded with `seed` (same seed, same W)
        - b: zeros
        Both tensors use `dtype`.
        """
        self.params = {}
        g = torch.Generator().manual_seed(seed)
        self.params['W'] = torch.randn((input_dim, num_classes), generator=g, dtype=dtype) * weight_scale
        self.params['b'] = torch.zeros(num_classes, dtype=dtype)

    def loss(self, X, y):
        """
        Inputs:
        - X: tensor of shape (N, D), or images (N, 3, 32, 32)
        - y: tensor of shape (N,), int64, values 0 .. K-1

        Returns a tuple of:
        - loss: 0-dim tensor, the mean cross-entropy
        - grads: dict with the same keys as self.params;
          grads[k] has the same shape as self.params[k]
        """
        X = X.reshape(len(X), -1)  # images (N, 3, 32, 32) -> (N, 3072); 2-D X stays the same
        grads = {}
        w, b = self.params['W'], self.params['b']
        out, cache = affine_forward(X, w, b)
        loss, dscores = softmax_loss(out, y)
        _, grads['W'], grads['b'] = affine_backward(dscores, cache)
        return loss, grads

    def __call__(self, X):
        """
        model(X): the forward pass only, with no loss and no gradients.

        Inputs:
        - X: tensor of shape (N, D), or images (N, 3, 32, 32)

        Returns:
        - scores: tensor of shape (N, K), the logits.
          The predicted classes are scores.argmax(dim=1).
        """
        X = X.reshape(len(X), -1)  # images (N, 3, 32, 32) -> (N, 3072); 2-D X stays the same
        scores, _ = affine_forward(X, self.params['W'], self.params['b'])
        return scores
