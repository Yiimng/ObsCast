"""Mask-conditioned fusion and optional fixed-target structural guidance."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def mask_features(mask, neighbors):
    """[B,L,N] to [B,N,1+2L]. Neighborhood rows specify reporting peers."""
    if mask.ndim != 3 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected binary mask [B,L,N]")
    m = mask.float()
    b, _, n = m.shape
    a = torch.as_tensor(neighbors, device=m.device)
    if a.shape != (n, n) or not a.any(-1).all() or not ((a == 0) | (a == 1)).all():
        raise ValueError("Expected nonempty binary neighborhood rows")
    a = a.float()
    local = 1 - m.mean(1).unsqueeze(-1)
    network = m.mean(2).unsqueeze(1).expand(b, n, -1)
    nearby = (a / a.sum(1, keepdim=True)) @ m.transpose(1, 2)
    return torch.cat((local, network, nearby), dim=-1)


class MaskRouter(nn.Module):
    """Returns post-ReLU logits in temporal, spatial order."""

    def __init__(self, features):
        super().__init__()
        self.project = nn.Linear(features, 2)

    def forward(self, x):
        return self.project(x).relu()


@torch.no_grad()
def guidance_target(logits, gap, strength):
    """Keep u fixed and subtract lambda*tanh(gap) from v, clipped at zero."""
    if logits.ndim != 3 or logits.size(-1) != 2 or gap.shape != (len(logits),):
        raise ValueError("Expected logits [B,N,2] and absolute gaps [B]")
    if (
        not math.isfinite(strength)
        or strength < 0
        or (gap < 0).any()
        or not gap.isfinite().all()
    ):
        raise ValueError("Expected finite nonnegative strength and gaps")
    if (logits < 0).any() or not logits.isfinite().all():
        raise ValueError("Pass finite post-ReLU logits")
    u, v = logits.unbind(-1)
    delta = strength * gap.to(logits).tanh()[:, None]
    return torch.stack((u, (v - delta).relu()), dim=-1).softmax(-1)


def guidance_loss(logits, gap, strength):
    """KL(q || p), summed over sensors and averaged over windows."""
    q = guidance_target(logits, gap, strength)
    return F.kl_div(logits.log_softmax(-1), q, reduction="batchmean")
