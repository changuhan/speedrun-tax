import torch
from torch import nn


class MLP(nn.Module):
    """(N, 3, 32, 32) -> logits (N, 10): flatten -> Linear -> ReLU -> Linear."""

    def __init__(self, input_dim: int = 3 * 32 * 32, hidden_dim: int = 256, num_classes: int = 10):
        super().__init__()
        ### START CODE HERE ### (≈ 6 lines)
        # self.net = nn.Sequential(...): Flatten, Linear(input_dim -> hidden_dim), ReLU, Linear(hidden_dim -> num_classes)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
        ### END CODE HERE ###

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
