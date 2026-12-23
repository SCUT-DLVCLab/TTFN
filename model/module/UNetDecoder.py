"""U-Net-like decoder for the four MFEB feature maps (Eq. 9)."""

import torch
from torch import nn
from torch.nn import functional as F


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.conv2 = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv2(torch.cat((self.conv1(x), skip), dim=1))


class SegmentationHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        hidden = in_channels // 2
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.conv(x)


class UNetDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up1 = UpsampleBlock(dim[3], dim[2])
        self.up2 = UpsampleBlock(dim[2], dim[1])
        self.up3 = UpsampleBlock(dim[1], dim[0])
        self.seg = SegmentationHead(dim[0])

    def forward(self, features):
        f1, fused, f2, f3 = features
        x = self.up1(f3, f2)
        x = self.up2(x, fused)
        return self.seg(self.up3(x, f1))
