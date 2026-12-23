"""Tampered-Text Focusing Network (TIFS 2026, Fig. 5)."""

from torch import nn
from torch.nn import functional as F

from .module.AVE import AVE
from .module.ConvNeXt import convnext_base
from .module.MICSF import MICSF
from .module.TFD import TFD
from .module.UNetDecoder import UNetDecoder


class TTFN(nn.Module):
    """Return full-resolution tampering logits from RGB, PCA, JPEG and OCR inputs."""

    def __init__(self, *, pretrained=False):
        super().__init__()
        backbone = convnext_base(pretrained=pretrained, in_22k=True)
        self.dim = [128, 256, 512, 1024]
        self.stages = nn.ModuleList(
            nn.Sequential(down, stage, norm)
            for down, stage, norm in zip(backbone.downsample_layers, backbone.stages, backbone.norm)
        )
        self.ocr_fuse_module = nn.ModuleList(TFD() for _ in self.dim)
        self.domain = ("dct", "pca", "bayar")
        self.domain_encoder = AVE(self.domain, pretrained=pretrained)
        self.modal_fusion = MICSF()
        self.decoder = UNetDecoder(self.dim)

    def forward(self, x, pca, dct, qt, char_mask, line_mask):
        size = x.shape[-2:]
        views = self.domain_encoder(x, pca, dct, qt)
        features = []
        for i, (stage, focus) in enumerate(zip(self.stages, self.ocr_fuse_module)):
            x = focus(stage(x), char_mask, line_mask)
            if i == 1:
                # F_fuse feeds both the deep backbone and the decoder (Eqs. 8–9).
                x = self.modal_fusion(x, views)
            features.append(x)
        return F.interpolate(
            self.decoder(features), size=size, mode="bilinear", align_corners=False
        )
