from torch import nn


class BinaryDiceLoss(nn.Module):
    """Average Dice loss over samples, optionally weighting each pixel."""

    def forward(self, input, targets, weight=None):
        intersection = input * targets
        union = input + targets
        if weight is not None:
            intersection = intersection * weight
            union = union * weight
        score = (2 * intersection.flatten(1).sum(1) + 1) / (union.flatten(1).sum(1) + 1)
        return 1 - score.mean()
