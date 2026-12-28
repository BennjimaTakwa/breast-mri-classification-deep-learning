"""Small CNN trained from scratch."""

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Look for local patterns, then halve the image size."""
    return nn.Sequential(
        # No bias: the batch normalization already adds one
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(  # 1 x 224 x 224
            conv_block(1, 16),  # 16 x 112 x 112
            conv_block(16, 32),  # 32 x 56 x 56
            conv_block(32, 64),  # 64 x 28 x 28
            conv_block(64, 128),  # 128 x 14 x 14
            conv_block(128, 128),  # 128 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # average of each of the 128 feature maps
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one score per category. The softmax is applied in the loss."""
        return self.classifier(self.features(images))
