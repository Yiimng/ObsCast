"""Window discrepancy in bits on a fixed encoding tree."""

import torch
from torch import nn
from torch.nn import functional as F


class WindowGap(nn.Module):
    """Unscaled histories and binary observation masks have shape [B,L,N]."""

    def __init__(self, adjacency, tree):
        super().__init__()
        a = torch.as_tensor(adjacency, dtype=torch.float32)
        if (
            a.shape != (tree.n, tree.n)
            or not torch.equal(a, a.T)
            or a.diagonal().any()
            or not ((a == 0) | (a == 1)).all()
            or not a.any(1).all()
        ):
            raise ValueError("Expected the undirected binary reference graph")
        self.register_buffer("reference", a.bool())
        # Columns are the root and internal blocks. Leaf costs are handled by H.
        nodes = [tree.root] + [
            i for i, c in enumerate(tree.children) if c and i != tree.root
        ]
        ids = {node: j for j, node in enumerate(nodes)}
        m = a.new_zeros((tree.n, len(ids)))
        for i, leaf in enumerate(tree.leaf_of):
            p = tree.parent[leaf]
            while p != -1:
                m[i, ids[p]] = 1
                p = tree.parent[p]
        self.register_buffer("membership", m)
        self.register_buffer(
            "parents",
            torch.tensor(
                [ids[tree.parent[t]] for t in nodes[1:]],
                device=a.device,
                dtype=torch.long,
            ),
        )
        self.register_buffer("base", self.cost(a))

    def cost(self, a):
        """Degree entropy minus internal coding savings, loops counted once."""
        degree = a.sum(-1)
        total = degree.sum(-1, keepdim=True)
        m = self.membership.to(a)
        vol = degree @ m
        inner = ((a @ m) * m).sum(-2)[..., 1:]
        tiny = torch.finfo(a.dtype).tiny
        logvol = vol.clamp_min(tiny).log2()
        steps = logvol.index_select(-1, self.parents) - logvol[..., 1:]
        h = torch.special.entr(degree / total).sum(-1) / 0.6931471805599453
        return h - (inner / total * steps).sum(-1)

    def observed_graph(self, values, mask):
        if (
            values.ndim != 3
            or values.shape != mask.shape
            or values.shape[-1] != len(self.reference)
        ):
            raise ValueError("Expected matching histories and masks [B,L,N]")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected a binary observation mask")
        x = values.masked_fill(~mask.bool(), 0).to(self.membership)
        if not x.isfinite().all():
            raise ValueError("Nonfinite observed reading")
        b = F.normalize(x.transpose(1, 2).relu(), dim=-1, eps=torch.finfo(x.dtype).tiny)
        s = b @ b.transpose(-1, -2)
        # Rank before discarding self-links. Equal scores favor the lower index.
        idx = s.argsort(dim=-1, descending=True, stable=True)[..., :2]
        keep = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)
        a = s * (self.reference | keep | keep.transpose(-1, -2))
        a.diagonal(dim1=-2, dim2=-1).zero_()
        return a + torch.diag_embed((a.sum(-1) == 0).to(a))

    @torch.no_grad()
    def forward(self, values, mask):
        return (self.cost(self.observed_graph(values, mask)) - self.base).abs()
