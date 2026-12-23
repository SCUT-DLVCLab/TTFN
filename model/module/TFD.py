import torch
from torch import nn
from torch.nn import functional as F


class TFD(nn.Module):
    """Text Focusing and Discrimination (Eqs. 2–3)."""

    def forward(self, features, char_mask, line_mask):
        weight = F.interpolate(
            1.0 + char_mask + line_mask,
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        text, context = features.chunk(2, dim=1)
        return torch.cat((text * weight, context), dim=1)
