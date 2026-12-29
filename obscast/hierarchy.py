"""Reference graph and deterministic encoding trees for heights two and three."""

from heapq import heappop, heappush
from math import log2

import numpy as np

from ._sparse import SparseGraph, TreeLayout, all_scores, base_tree_cost, prepare


def reference_graph(distances, k=None):
    """Union of k nearest neighbors. Input is an all-pairs shortest-path matrix."""
    d = np.array(distances, dtype=float, copy=True)
    n = len(d)
    k = int(log2(n)) if k is None and n else k
    if d.shape != (n, n) or n < 2 or np.isnan(d).any() or (d < 0).any():
        raise ValueError("Expected nonnegative square distances for at least two nodes")
    if not isinstance(k, (int, np.integer)) or not 0 < k < n:
        raise ValueError("k must be in [1, N-1]")
    np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, kind="stable")[:, :k]
    if not np.isfinite(np.take_along_axis(d, idx, axis=1)).all():
        raise ValueError("Too few reachable neighbors")
    a = np.zeros_like(d, dtype=bool)
    np.put_along_axis(a, idx, True, axis=1)
    return (a | a.T).astype(float)


def _partition(w, volumes):
    """Greedy adjacent merges followed by minimum-loss height contraction."""
    total = sum(volumes)
    v = dict(enumerate(volumes))
    mass = dict(enumerate(w.diagonal()))
    edges = {i: {j: w[i, j] for j in np.flatnonzero(w[i]) if j != i} for i in v}
    children, parent, queue = {}, {}, []

    def push(i, j):
        i, j = sorted((i, j))
        z = v[i] + v[j]
        score = sum(mass[t] * log2(z / v[t]) for t in (i, j))
        score -= 2 * edges[i][j] * log2(total / z)
        heappush(queue, (score / total, i, j))

    for i, row in edges.items():
        for j in row:
            if i < j:
                push(i, j)
    while queue:
        _, i, j = heappop(queue)
        if i not in edges or j not in edges:
            continue
        t = len(v)
        v[t] = v[i] + v[j]
        mass[t] = mass[i] + mass[j] + 2 * edges[i][j]
        children[t] = {i, j}
        parent[i] = parent[j] = t
        edges[t] = {}
        for r in (edges[i].keys() | edges[j].keys()) - {i, j}:
            edges[t][r] = edges[r][t] = edges[r].pop(i, 0) + edges[r].pop(j, 0)
            push(t, r)
        del edges[i], edges[j]

    # Disconnected components share a virtual root, without invented edges.
    if len(edges) > 1:
        root = len(v)
        v[root] = total
        children[root] = set(edges)
        parent.update(dict.fromkeys(edges, root))
    else:
        root = next(iter(edges))

    def loss(t):
        cross = mass[t] - sum(mass[c] for c in children[t])
        return cross * log2(v[parent[t]] / v[t])

    while True:
        deep = [
            t
            for t in children
            if t != root
            and (parent[t] != root or any(c in children for c in children[t]))
        ]
        if not deep:
            break
        t = min(deep, key=lambda i: (loss(i), i))
        p = parent[t]
        children[p].remove(t)
        children[p].update(children[t])
        parent.update(dict.fromkeys(children.pop(t), p))
    return [sorted(children.get(t, [t])) for t in sorted(children[root])]


def build_tree(adjacency, height=2):
    """Build once, or supply a saved TreeLayout to preserve a particular partition."""
    a = np.asarray(adjacency, dtype=float)
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or len(a) < 2
        or not np.array_equal(a, a.T)
        or not np.isin(a, [0, 1]).all()
        or a.diagonal().any()
        or not a.any(axis=1).all()
    ):
        raise ValueError(
            "Expected binary undirected loop-free G without isolated nodes"
        )
    n = len(a)
    degree = a.sum(1)
    groups = _partition(a, degree)
    blocks = [[[i] for i in group] for group in groups]
    if height == 2:
        return TreeLayout.from_groups(blocks, n)
    if height != 3:
        raise ValueError("Automatic construction supports heights 2 and 3")
    below = []
    membership = np.zeros((n, len(groups)))
    for j, g in enumerate(groups):
        membership[g, j] = 1
        local = a[np.ix_(g, g)]
        parts = (
            _partition(local, local.sum(1))
            if len(g) > 2 and local.any()
            else [list(range(len(g)))]
        )
        below.append([[[g[i]] for i in part] for part in parts])
    merged = _partition(membership.T @ a @ membership, degree @ membership)
    above = [[blocks[j] for j in part] for part in merged]
    graph = SparseGraph.from_dense(a)
    candidates = [TreeLayout.from_groups(g, n) for g in (below, above)]
    # Compare savings per source at the leaves and per root child above.
    base = base_tree_cost(prepare(graph, TreeLayout.from_groups(blocks, n)))
    down, up = [base - base_tree_cost(prepare(graph, t)) for t in candidates]
    if len(groups) >= 3 and up / len(groups) > down / n + 1e-14:
        return candidates[1]
    return candidates[0]


def spatial_groups(tree):
    """Zero-based index of the root child containing each sensor."""
    mapping = {node: i for i, node in enumerate(tree.children[tree.root])}
    result = []
    for leaf in tree.leaf_of:
        node = leaf
        while tree.parent[node] != tree.root:
            node = tree.parent[node]
        result.append(mapping[node])
    return np.asarray(result)


def tie_scores(adjacency, tree, *, standardize=True):
    """Return [N, 3] scores ordered Tree, Leaf, Path."""
    a = np.asarray(adjacency, dtype=float)
    if (
        a.shape != (tree.n, tree.n)
        or not np.array_equal(a, a.T)
        or a.diagonal().any()
        or not a.any(1).all()
    ):
        raise ValueError("Invalid reference adjacency for this tree")
    _, raw = all_scores(SparseGraph.from_dense(a), tree)
    if not standardize:
        return raw

    def normalize(x):
        sd = x.std(axis=0)
        return (x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)

    scores = normalize(raw)
    groups = spatial_groups(tree)
    for g in np.unique(groups):
        rows = groups == g
        if rows.sum() > 1:
            scores[rows, ::2] = normalize(raw[rows, ::2])
    return scores
