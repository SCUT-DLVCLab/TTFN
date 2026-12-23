"""Multi-view Inverse Cosine Similarity-weighted Fusion (Sec. IV-D)."""

from torch import nn
from torch.nn import functional as F


class MICSF(nn.Module):
    """Cascade the basic fusion units in input order (Eqs. 5–7)."""

    def __init__(self, scale=10.0):
        super().__init__()
        self.scale = scale

    def forward(self, visual, views):
        for view in views:
            similarity = F.cosine_similarity(visual.flatten(1), view.flatten(1), dim=1)
            weight = self.scale * (1 - similarity)
            visual = visual + weight[:, None, None, None] * view
        return visual
