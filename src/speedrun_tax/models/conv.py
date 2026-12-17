import torch
from torch import nn


class SimpleConv(nn.Module):
    """(N, 3, 32, 32) -> logits (N, 10): [conv 3x3 -> ReLU -> maxpool 2x2] twice -> flatten -> Linear.

    base = output channels of the first conv; the second conv has 2 * base.
    """

    def __init__(self, base: int = 32, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(base, 2 * base, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear((2 * base) * 8 * 8, num_classes)
        )

        # input: (N,3,32,32) -> conv1 (N, base, 32, 32) -> pool (N, base, 16, 16) -> conv2 (N, 2 * base,16,16) -> pool (N,64,8,8) -> flatten (N,64 * 8 * 8)
        # Padding=1 with a 3x3 kernel: maintain the width and padding no downscale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
