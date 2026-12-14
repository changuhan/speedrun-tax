"""Softmax regression (multi-class logistic regression), written by hand.

Every gradient in this file is derived on paper and typed out by hand.
    Allowed:     @, .T, .exp(), .log(), .amax(), .sum(), .mean(), .argmax(), indexing
    Not allowed: .backward(), requires_grad, torch.softmax, torch.log_softmax,
                 torch.logsumexp, anything from torch.nn.functional

Shapes used everywhere (N examples, D features, K classes):
    X: (N, D)    y: (N,) int64    W: (D, K)    b: (K,)    scores: (N, K)

How to work through this file:
    - Write your code between START CODE HERE and END CODE HERE,
      and delete the `raise NotImplementedError` line there.
    - Fill in every "Why" line in your own words.
    - Write the shape as a comment after every line you add, e.g.  # (N, K)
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
    - cache: a tuple of whatever affine_backward will need (you decide what)
    """
    out, cache = None, None
    ### START CODE HERE ### (≈ 2 lines)
    out = x @ w + b
    cache = (x, w)
    ### END CODE HERE ###
    # Why does the cache hold what it holds? ____
    return out, cache


def affine_backward(dout, cache):
    """
    Backward pass of an affine layer.

    Inputs:
    - dout: upstream gradient dL/dout, of shape (N, K)
    - cache: the cache returned by affine_forward

    Returns a tuple of:
    - dx: gradient with respect to x, of shape (N, D)
          (softmax regression does not use it; the MLP will)
    - dw: gradient with respect to w, of shape (D, K)
    - db: gradient with respect to b, of shape (K,)
    """
    dx, dw, db = None, None, None
    ### START CODE HERE ### (≈ 4 lines)
    x, w = cache
    dx = dout @ w.T
    dw = x.T @ dout
    db = torch.sum(dout, dim=0)
    ### END CODE HERE ###
    # Why (dx): ____
    # Why (dw): ____
    # Why (db): ____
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

    Must stay finite even when the scores are in the thousands.
    Hint: never take the log of a probability that may have underflowed to 0.
    """
    loss, dscores = None, None
    ### START CODE HERE ### (≈ 8 lines)
    N = scores.shape[0]
    shifted_scores = scores - torch.max(scores, dim=1, keepdim=True).values
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_scores), dim=1, keepdim=True))
    log_probs = shifted_scores - log_sum_exp

    loss = -torch.mean(log_probs[torch.arange(N), y])

    dscores = torch.exp(log_probs)
    dscores[torch.arange(N), y] -= 1.0
    dscores /= N
    ### END CODE HERE ###
    # Why (stability): ____
    # Why (the gradient): ____
    return loss, dscores


class SoftmaxRegression:
    """
    scores = X @ W + b, then softmax + cross-entropy.

    Parameters live in the dict self.params, as in CS231n:
    - self.params["W"]: tensor of shape (D, K)
    - self.params["b"]: tensor of shape (K,)

    model(X) returns the scores (logits), like a torch nn.Module, so the same
    evaluation code can run this model, the MLPs and the CNNs.
    Images (N, 3, 32, 32) are flattened inside, so callers never reshape.
    """

    def __init__(self, input_dim, num_classes, weight_scale=1e-3, seed=0, dtype=torch.float32):
        """
        - W: normal distribution with mean 0 and standard deviation weight_scale
        - b: zeros
        Make a torch.Generator seeded with `seed` and pass it to the random call,
        so that the same seed always gives the same W. Use `dtype` for both tensors.
        """
        self.params = {}
        ### START CODE HERE ### (≈ 3 lines)
        g = torch.Generator().manual_seed(seed)
        self.params['W'] = torch.randn((input_dim, num_classes), generator=g, dtype=dtype) * weight_scale
        self.params['b'] = torch.zeros(num_classes, dtype=dtype)
        ### END CODE HERE ###
        # Why tiny weights at the start? ____

    def loss(self, X, y):
        """
        Inputs:
        - X: tensor of shape (N, D), or images (N, 3, 32, 32)
        - y: tensor of shape (N,), int64, values 0 .. K-1

        Returns a tuple of:
        - loss: 0-dim tensor, the mean cross-entropy
        - grads: dict with the same keys as self.params;
          grads[k] has the same shape as self.params[k]

        Use affine_forward, softmax_loss and affine_backward. No new math here.
        """
        X = X.reshape(len(X), -1)  # images (N, 3, 32, 32) -> (N, 3072); 2-D X stays the same
        loss, grads = None, {}
        ### START CODE HERE ### (≈ 5 lines)
        w, b = self.params['W'], self.params['b']
        out, cache = affine_forward(X, w, b)
        loss, dscores = softmax_loss(out, y)
        _, grads['W'], grads['b'] = affine_backward(dscores, cache)

        ### END CODE HERE ###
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
        scores = None
        ### START CODE HERE ### (≈ 1 line)
        scores, _ = affine_forward(X, self.params['W'], self.params['b'])
        ### END CODE HERE ###
        # Why return scores (logits) and not class labels? ____
        # Why is softmax not needed to pick the predicted class? ____
        return scores
