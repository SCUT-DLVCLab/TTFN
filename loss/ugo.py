"""Uncertainty-Guided Optimization (Sec. IV-E, Eqs. 10–15)."""

from torch import nn
from torch.nn import functional as F

from .dice import BinaryDiceLoss


class UGOLoss(nn.Module):
    def __init__(self, dice_weight=0.5, uncertainty=True):
        super().__init__()
        self.dice = BinaryDiceLoss()
        self.dice_weight = dice_weight
        self.uncertainty = uncertainty

    def forward(self, logits, target):
        # Accumulate in float32 even under AMP. Keep U in the gradient graph.
        logits, target = logits.float(), target.float()
        prob = logits.sigmoid()
        weight = prob * (1 - target) + (1 - prob) * target if self.uncertainty else None
        ce = F.binary_cross_entropy_with_logits(logits, target)
        return ce + self.dice_weight * self.dice(prob, target, weight)
