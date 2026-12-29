"""Per-source embeddings and indexed expert banks. All indices are zero-based."""

import torch
from torch import nn

from .hierarchy import spatial_groups


class TIEEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mapping = nn.Linear(3, width)

    def forward(self, scores):
        return self.mapping(torch.as_tensor(scores).to(self.mapping.weight))


class ExpertBank(nn.Module):
    """Only the selected feed-forward expert processes each sensor."""

    def __init__(self, width, indices):
        super().__init__()
        ids = torch.as_tensor(indices)
        if (
            ids.ndim != 1
            or not ids.numel()
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one integer index per sensor")
        count = len(ids.unique())
        if ids.min() != 0 or ids.max() != count - 1:
            raise ValueError("Use consecutive indices starting at zero")
        self.register_buffer("indices", ids.long().clone())
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(count)
        )

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != len(self.indices):
            raise ValueError("Expected [B,N,D] hidden states")
        out = torch.empty_like(x)
        for i, expert in enumerate(self.experts):
            selected = self.indices == i
            out[:, selected] = expert(x[:, selected])
        return out


class ExpertFusion(nn.Module):
    """Fuse two aligned state tensors into a [B,N,D] representation."""

    def __init__(self, width, temporal_indices, tree):
        super().__init__()
        if len(temporal_indices) != tree.n:
            raise ValueError("Temporal assignments must follow the tree's sensor order")
        self.temporal = ExpertBank(width, temporal_indices)
        self.spatial = ExpertBank(width, spatial_groups(tree))

    def forward(self, temporal, spatial, logits):
        if temporal.shape != spatial.shape or logits.shape != (*temporal.shape[:2], 2):
            raise ValueError("Expected aligned states and [B,N,2] routing logits")
        wt, ws = logits.softmax(-1).split(1, dim=-1)
        return wt * self.temporal(temporal) + ws * self.spatial(spatial)
