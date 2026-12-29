"""Sparse Tree, Leaf and Path on a fixed hierarchy. Loops count once."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class SparseGraph:
    n: int
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    degree: np.ndarray

    @classmethod
    def from_dense(cls, a: np.ndarray) -> SparseGraph:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("adjacency must be square")
        if not np.isfinite(a).all() or np.min(a, initial=0.0) < 0:
            raise ValueError("adjacency weights must be finite and nonnegative")
        rows, cols = np.nonzero(a)
        order = np.lexsort((cols, rows))
        rows, cols = rows[order], cols[order]
        vals = a[rows, cols].astype(np.float64, copy=True)
        indptr = np.zeros(a.shape[0] + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        np.cumsum(indptr, out=indptr)
        return cls(
            a.shape[0],
            indptr,
            cols.astype(np.int64),
            vals,
            a.sum(axis=1, dtype=np.float64),
        )

    def row(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.indptr[i], self.indptr[i + 1]
        return self.indices[lo:hi], self.weights[lo:hi]

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    @property
    def volume(self) -> float:
        return float(self.degree.sum())


@dataclass
class TreeLayout:
    """Tree topology, with one leaf per graph vertex.

    ``parent[a]`` is -1 at the root.  ``leaf_of[i]`` gives i's leaf-node id.
    ``children`` preserves the order supplied by the caller.
    """

    parent: np.ndarray
    children: list[list[int]]
    leaf_of: np.ndarray
    root: int

    @property
    def p(self) -> int:
        return int(self.parent.size)

    @property
    def n(self) -> int:
        return int(self.leaf_of.size)

    @classmethod
    def from_groups(
        cls, groups: Sequence[Sequence[Sequence[int]]], n: int
    ) -> TreeLayout:
        """Create a tree from nested groups.

        ``groups`` lists root children; each entry is either a list of vertex
        ids (a leaf block) or a list of further groups.  For reproducible
        experiments, callers should provide a balanced nesting ending in
        singleton vertices.  The helper validates exact coverage.
        """
        parent: list[int] = [-1]
        children: list[list[int]] = [[]]
        leaf_of = np.full(n, -1, dtype=np.int64)

        def add_group(node: int, item) -> None:
            if len(item) == 0:
                raise ValueError("empty tree group")
            # A list/tuple of ints is a leaf block. This helper intentionally
            # requires singleton leaves, as does the paper's encoding tree.
            if isinstance(item[0], (int, np.integer)):
                if len(item) != 1:
                    raise ValueError("tree leaves must be singleton vertices")
                v = int(item[0])
                child = len(parent)
                parent.append(node)
                children.append([])
                children[node].append(child)
                if v < 0 or v >= n or leaf_of[v] >= 0:
                    raise ValueError("invalid or repeated leaf vertex")
                leaf_of[v] = child
                return
            child = len(parent)
            parent.append(node)
            children.append([])
            children[node].append(child)
            for sub in item:
                add_group(child, sub)

        for item in groups:
            add_group(0, item)
        if np.any(leaf_of < 0):
            raise ValueError("tree does not contain every vertex exactly once")
        if not children[0]:
            raise ValueError("root has no children")
        return cls(np.asarray(parent, dtype=np.int64), children, leaf_of, 0)


@dataclass
class TIECache:
    graph: SparseGraph
    tree: TreeLayout
    paths: list[list[int]]  # leaf to root for every graph vertex
    is_leaf: np.ndarray
    vol: np.ndarray
    inner: np.ndarray  # directed within-block sum
    g: np.ndarray  # coding cut; leaves use degree
    s0: np.ndarray  # sum child g, grouped by parent
    s1: np.ndarray  # sum child g log2(child volume)
    tree_f: float  # sum_p [s1_p - s0_p log2(vol_p)]
    leaf_s: np.ndarray  # sum d_j by leaf-parent block
    leaf_q: np.ndarray  # sum d_j log2(d_j) by leaf-parent block
    leaf_base: float  # sum ell_j over all leaves
    leaf_parent: np.ndarray  # leaf-parent id for each graph vertex
    path_cross: dict[tuple[int, int], float]  # source and ancestor -> weight


def _safe_xlog2x(x: float) -> float:
    return x * math.log2(x) if x > 0 else 0.0


def _term(s0: float, s1: float, vp: float) -> float:
    return s1 - s0 * math.log2(vp) if vp > 0 else 0.0


def prepare(graph: SparseGraph, tree: TreeLayout) -> TIECache:
    """Precompute exact fixed-tree sufficient statistics in O((P+E)h)."""
    if graph.n != tree.n:
        raise ValueError("graph/tree node counts differ")
    n, p = graph.n, tree.p
    is_leaf = np.fromiter((not c for c in tree.children), dtype=bool, count=p)
    paths: list[list[int]] = []
    for v in range(n):
        cur = int(tree.leaf_of[v])
        path = []
        while cur >= 0:
            path.append(cur)
            cur = int(tree.parent[cur])
        paths.append(path)

    vol = np.zeros(p, dtype=np.float64)
    for v in range(n):
        for a in paths[v]:
            vol[a] += graph.degree[v]

    inner = np.zeros(p, dtype=np.float64)
    # One pass over undirected non-loop edges; each block containing both
    # endpoints receives the two directed adjacency entries.
    for u in range(n):
        js, ws = graph.row(u)
        path_u = set(paths[u])
        for vv, w in zip(js, ws):
            v = int(vv)
            if v == u:
                for a in paths[u]:
                    inner[a] += float(w)
            elif u < v:
                for a in paths[v]:
                    if a in path_u:
                        inner[a] += 2.0 * float(w)
    g = vol - inner
    # The leaf coding mass equals its
    # full row-sum degree, including the artificial loop after isolation.
    g[is_leaf] = vol[is_leaf]

    s0 = np.zeros(p, dtype=np.float64)
    s1 = np.zeros(p, dtype=np.float64)
    for a in range(p):
        par = int(tree.parent[a])
        if par >= 0:
            s0[par] += g[a]
            s1[par] += g[a] * math.log2(vol[a]) if vol[a] > 0 else 0.0
    tree_f = sum(
        _term(float(s0[a]), float(s1[a]), float(vol[a]))
        for a in range(p)
        if tree.children[a]
    )

    leaf_parent = np.array(
        [tree.parent[int(tree.leaf_of[v])] for v in range(n)], dtype=np.int64
    )
    leaf_s = np.zeros(p, dtype=np.float64)
    leaf_q = np.zeros(p, dtype=np.float64)
    for v in range(n):
        par = int(leaf_parent[v])
        d = float(graph.degree[v])
        leaf_s[par] += d
        leaf_q[par] += _safe_xlog2x(d)
    leaf_base = sum(
        float(leaf_s[a]) * math.log2(float(vol[a])) - float(leaf_q[a])
        for a in range(p)
        if tree.children[a] and vol[a] > 0
    )

    # Reused only for Path; O(Eh) entries, matching the established cache.
    path_cross: dict[tuple[int, int], float] = {}
    for u in range(n):
        js, ws = graph.row(u)
        for vv, w in zip(js, ws):
            v = int(vv)
            for a in paths[v]:
                key = (u, a)
                path_cross[key] = path_cross.get(key, 0.0) + float(w)

    return TIECache(
        graph,
        tree,
        paths,
        is_leaf,
        vol,
        inner,
        g,
        s0,
        s1,
        float(tree_f),
        leaf_s,
        leaf_q,
        float(leaf_base),
        leaf_parent,
        path_cross,
    )


def _isolate_volume(
    cache: TIECache, i: int, c: dict[int, float], di: float, aii: float
) -> dict[int, float]:
    """Changed block volumes after zero-row/column + unit self-loop."""
    out: dict[int, float] = {}
    path_i = cache.paths[i]
    has_i = set(path_i)
    for a in set(c).union(path_i):
        change = -c.get(a, 0.0)
        if a in has_i:
            # c includes the old self-loop if present. Correct the overlap,
            # then replace the source degree by one.
            change += aii + 1.0 - di
        out[a] = float(cache.vol[a] + change)
    return out


def tree_scores(cache: TIECache) -> np.ndarray:
    """All raw Tree scores in O((N+E)h) total after ``prepare``."""
    graph, tree = cache.graph, cache.tree
    n = graph.n
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        js, ws = graph.row(i)
        c: dict[int, float] = {}
        for vv, w in zip(js, ws):
            for a in cache.paths[int(vv)]:
                c[a] = c.get(a, 0.0) + float(w)
        di = float(graph.degree[i])
        aii = 0.0
        for vv, w in zip(js, ws):
            if int(vv) == i:
                aii = float(w)
                break
        new_vol = _isolate_volume(cache, i, c, di, aii)
        changed = set(new_vol)
        new_g: dict[int, float] = {}
        path_i = set(cache.paths[i])
        for a in changed:
            va = new_vol[a]
            if cache.is_leaf[a]:
                new_g[a] = va
            else:
                ia = float(cache.inner[a])
                if a in path_i:
                    ia += -2.0 * c.get(a, 0.0) + aii + 1.0
                new_g[a] = va - ia

        changed_groups: set[int] = set()
        delta_s0: dict[int, float] = {}
        delta_s1: dict[int, float] = {}
        for a in changed:
            par = int(tree.parent[a])
            if par < 0:
                continue
            changed_groups.add(par)
            oldlog = math.log2(float(cache.vol[a])) if cache.vol[a] > 0 else 0.0
            nva = new_vol[a]
            newlog = math.log2(nva) if nva > 0 else 0.0
            delta_s0[par] = delta_s0.get(par, 0.0) + new_g[a] - cache.g[a]
            delta_s1[par] = (
                delta_s1.get(par, 0.0) + new_g[a] * newlog - cache.g[a] * oldlog
            )
        # An affected parent volume changes the denominator for all its
        # children, even when a particular child statistic stayed constant.
        changed_groups.update(a for a in changed if tree.children[a])
        fnew = cache.tree_f
        for par in changed_groups:
            old = _term(
                float(cache.s0[par]), float(cache.s1[par]), float(cache.vol[par])
            )
            ns0 = float(cache.s0[par]) + delta_s0.get(par, 0.0)
            ns1 = float(cache.s1[par]) + delta_s1.get(par, 0.0)
            vp = new_vol.get(par, float(cache.vol[par]))
            fnew += _term(ns0, ns1, vp) - old
        vr = new_vol.get(tree.root, float(cache.vol[tree.root]))
        if vr <= 0:
            raise ValueError("unit-loop isolation must leave positive root volume")
        out[i] = -fnew / vr - base_tree_cost(cache)
    return out


def base_tree_cost(cache: TIECache) -> float:
    """Base entropy; kept as a function to make the raw-score convention clear."""
    vr = float(cache.vol[cache.tree.root])
    if vr <= 0:
        raise ValueError("base graph must have positive volume")
    return -cache.tree_f / vr


def leaf_scores(cache: TIECache) -> np.ndarray:
    """All raw Leaf scores in O(N+E) total after ``prepare``.

    For parent block p, sum_j ell_j = S_p log2(v_p) - Q_p, with
    S_p=sum_j d_j and Q_p=sum_j d_j log2 d_j.  Isolation changes only the
    source, its graph neighbours, and their leaf-parent groups.
    """
    graph = cache.graph
    n = graph.n
    V = graph.volume
    if V <= 0:
        raise ValueError("base graph must have positive volume")
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        js, ws = graph.row(i)
        c: dict[int, float] = {}
        dsum: dict[int, float] = {}
        dq: dict[int, float] = {}
        pi = int(cache.leaf_parent[i])
        di = float(graph.degree[i])
        aii = 0.0
        for vv, wv in zip(js, ws):
            j, w = int(vv), float(wv)
            par = int(cache.leaf_parent[j])
            c[par] = c.get(par, 0.0) + w
            if j == i:
                aii = w
                continue
            dj = float(graph.degree[j])
            djnew = dj - w
            dsum[par] = dsum.get(par, 0.0) - w
            dq[par] = dq.get(par, 0.0) + _safe_xlog2x(djnew) - _safe_xlog2x(dj)
        # Omit i from the perturbed sum; its artificial degree-one loop is not
        # included.  Its original term remains in the base sum.
        dsum[pi] = dsum.get(pi, 0.0) - di
        dq[pi] = dq.get(pi, 0.0) - _safe_xlog2x(di)
        new_vol = _isolate_volume(cache, i, c, di, aii)
        fnew = cache.leaf_base
        for par in set(c).union(dsum).union((pi,)):
            vold = float(cache.vol[par])
            vnew = new_vol.get(par, vold)
            sold = float(cache.leaf_s[par])
            qold = float(cache.leaf_q[par])
            snew = sold + dsum.get(par, 0.0)
            qnew = qold + dq.get(par, 0.0)
            oldterm = sold * math.log2(vold) - qold if vold > 0 else 0.0
            newterm = snew * math.log2(vnew) - qnew if vnew > 0 else 0.0
            fnew += newterm - oldterm
        out[i] = (fnew - cache.leaf_base) / V
    return out


def path_scores(cache: TIECache) -> np.ndarray:
    """All raw Path scores, in O((N+E)h) total.

    The manuscript's Path definition assumes a loop-free graph. Zero-degree
    sources and singleton parent blocks are assigned zero, as the reference
    implementation does for independent sources. If a non-singleton parent
    has zero residual volume, 0 log 0 is evaluated by its continuous limit.
    """
    graph, tree = cache.graph, cache.tree
    n = graph.n
    V = graph.volume
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        di = float(graph.degree[i])
        leaf = int(tree.leaf_of[i])
        p = int(tree.parent[leaf])
        if di <= 0 or p < 0 or len(tree.children[p]) <= 1:
            continue
        vp = float(cache.vol[p])
        residual_p = vp - di
        if vp <= 0 or residual_p < -1e-10:
            raise ValueError("invalid parent volume for Path")
        residual_p = max(0.0, residual_p)
        first = (di / V) * math.log2(V / vp)
        second = (vp / V) * (math.log2(residual_p / vp) if residual_p > 0 else 0.0)
        ancestors = []
        cur = p
        while cur != tree.root and cur >= 0:
            ancestors.append(cur)
            cur = int(tree.parent[cur])
        m = len(ancestors)
        path_delta = 0.0
        for r, a in enumerate(ancestors, start=1):
            va = float(cache.vol[a])
            vnew = va - di
            if vnew < -1e-10:
                raise ValueError("invalid ancestor volume for Path")
            vnew = max(0.0, vnew)
            par = int(tree.parent[a])
            vpnew = V if par == tree.root else float(cache.vol[par]) - di
            vpnew = max(0.0, vpnew)
            cross = cache.path_cross.get((i, a), 0.0)
            # Input is loop-free for Path. This is g_a - d_i + 2 w_{ia}.
            gnew = float(cache.g[a]) - di + 2.0 * cross
            if abs(gnew) < 1e-12:
                gnew = 0.0
            if vnew <= 0:
                new_term = 0.0
            else:
                if vpnew <= 0:
                    raise ValueError("positive child volume has zero parent volume")
                new_term = (gnew / V) * math.log2(vpnew / vnew)
            old_term = (float(cache.g[a]) / V) * math.log2(float(cache.vol[par]) / va)
            delta = new_term - old_term
            path_delta += (m - r + 1) * delta
        out[i] = first + second + path_delta
    return out


def all_scores(graph: SparseGraph, tree: TreeLayout) -> tuple[TIECache, np.ndarray]:
    cache = prepare(graph, tree)
    scores = np.column_stack(
        (tree_scores(cache), leaf_scores(cache), path_scores(cache))
    )
    return cache, scores
