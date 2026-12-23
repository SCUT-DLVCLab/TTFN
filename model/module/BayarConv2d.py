"""
Created by Kostas Triaridis (@kostino)
in August 2023 @ ITI-CERTH
"""

import torch
from torch import nn
from torch.nn import functional as F


class BayarConv2d(nn.Module):
    """Constrained convolution for the noise view (Sec. IV-C)."""

    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Keep the original parameter layout for existing TTFN checkpoints.
        self.kernel = nn.Parameter(torch.rand(in_channels, out_channels, kernel_size**2 - 1))

    def forward(self, x):
        # Project the trainable coefficients before convolution. The center stays at -1.
        with torch.no_grad():
            self.kernel.div_(self.kernel.sum(-1, keepdim=True))
        mid = self.kernel_size**2 // 2
        center = self.kernel.new_full((self.in_channels, self.out_channels, 1), -1)
        kernel = torch.cat((self.kernel[..., :mid], center, self.kernel[..., mid:]), dim=2)
        kernel = kernel.reshape(
            self.out_channels, self.in_channels, self.kernel_size, self.kernel_size
        )
        return F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
