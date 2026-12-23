"""Auxiliary View Encoder (Sec. IV-C)."""

import torch
from torch import nn

from .BayarConv2d import BayarConv2d
from .ConvNeXt import convnext_base


def _shallow_layers(channels, pretrained):
    """One independent two-stage ConvNeXt per view, in legacy state_dict order."""
    backbone = convnext_base(pretrained=pretrained, in_22k=True, in_chans=channels, num_stages=2)
    for layers in zip(backbone.downsample_layers, backbone.stages, backbone.norm):
        yield from layers


class AVE(nn.Module):
    """Encode the auxiliary views in their MICSF fusion order."""

    def __init__(self, domain, pretrained=True):
        super().__init__()
        self.domain = tuple(domain)
        if "dct" in domain:
            self.dct_embedding = nn.Embedding.from_pretrained(torch.eye(21))
            self.dct_conv = nn.Sequential(
                nn.Conv2d(21, 64, kernel_size=3, dilation=8, padding=8),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 4, kernel_size=1, bias=False),
                nn.BatchNorm2d(4),
                nn.GELU(),
            )
            self.dct_encoder = nn.Sequential(*_shallow_layers(8, pretrained))
        if "pca" in domain:
            self.pca_encoder = nn.Sequential(*_shallow_layers(3, pretrained))
        if "bayar" in domain:
            self.bayar_encoder = nn.Sequential(
                BayarConv2d(3, 3, padding=2), *_shallow_layers(3, pretrained)
            )

    def forward(self, x, pca, dct, qt):
        features = []
        for view in self.domain:
            if view == "dct":
                h, w = dct.shape[-2:]
                table = qt.repeat(1, 1, h // 8, w // 8)
                encoded = self.dct_conv(self.dct_embedding(dct.long()).permute(0, 3, 1, 2))
                features.append(self.dct_encoder(torch.cat((encoded, encoded * table), dim=1)))
            elif view == "pca":
                features.append(self.pca_encoder(pca.expand(-1, 3, -1, -1)))
            elif view == "bayar":
                features.append(self.bayar_encoder(x))
            else:
                raise ValueError(f"Unknown auxiliary view: {view}")
        return features
