"""A small convolutional network that classifies an eye crop as closed or open.

Shapes for the default settings and a 64 x 64 input (N = batch size)::

    input                      (N,   1, 64, 64)   one grayscale channel
    block 1  conv-bn-relu-pool (N,  16, 32, 32)
    block 2                    (N,  32, 16, 16)
    block 3                    (N,  64,  8,  8)
    block 4                    (N, 128,  4,  4)
    global average pooling     (N, 128)           one number per feature map
    dropout + linear           (N,   2)           one score ("logit") per class

About 98,000 trainable parameters, which is small enough to run in real time
on a CPU.
"""

from collections.abc import Sequence

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Convolution -> batch normalisation -> ReLU -> 2x2 max pooling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            # 3x3 filters slide over the image; padding=1 keeps the size unchanged.
            # No bias: batch normalisation adds its own shift right after.
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # Rescales each feature map to a stable range, which speeds up training.
            nn.BatchNorm2d(out_channels),
            # Keeps positive responses and zeroes negative ones (the non-linearity).
            nn.ReLU(inplace=True),
            # Keeps the strongest response in every 2x2 window, halving the size.
            nn.MaxPool2d(kernel_size=2),
        )


class EyeStateCNN(nn.Module):
    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128),
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        widths = [1, *channels]
        self.features = nn.Sequential(
            *(ConvBlock(widths[index], widths[index + 1]) for index in range(len(channels)))
        )
        # Averaging each feature map makes the classifier independent of the
        # input size and needs far fewer weights than flattening.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Map ``(N, 1, H, W)`` normalised images to ``(N, num_classes)`` logits."""
        return self.classifier(self.pool(self.features(images)))
