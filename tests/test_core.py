"""Independent dense checks of the coding equations and routing invariants."""

import unittest

import numpy as np
import torch

import obscast as o


def direct(a, t, removed=None):
    # Recompute all block cuts explicitly. A separated leaf belongs to the root only.
    members = [set() for _ in t.parent]
    for i, node in enumerate(t.leaf_of):
        members[node].add(i)
        k = t.root if i == removed else t.parent[node]
        while k != -1:
            members[k].add(i)
            k = t.parent[k]
    vol = np.array([a[list(g)].sum() for g in members])
    value = np.zeros(t.p)
    for k, g in enumerate(members):
        if k == t.root or vol[k] == 0:
            continue
        cut = vol[k]
        if t.children[k]:
            cut -= a[np.ix_(list(g), list(g))].sum()
        parent = (
            t.root if removed is not None and k == t.leaf_of[removed] else t.parent[k]
        )
        value[k] = cut * np.log2(vol[parent] / vol[k])
    return value


class CoreTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(13)
        self.a = o.reference_graph(abs(x - x[:, None]), 3)
        self.t = o.build_tree(self.a)

    def test_scores(self):
        for h in (2, 3):
            a = self.a
            t = o.build_tree(a, h)
            base = direct(a, t)
            raw = o.tie_scores(a, t, standardize=False)
            for i, k in enumerate(t.leaf_of):
                iso = a.copy()
                iso[i, :] = iso[:, i] = 0
                iso[i, i] = 1
                new = direct(iso, t)
                tree = new.sum() / iso.sum() - base.sum() / a.sum()
                leaf = ((new - base)[t.leaf_of].sum() - new[k]) / a.sum()
                path = 0.0
                p = t.parent[k]
                if len(t.children[p]) > 1:
                    d = a[i].sum()
                    vp = sum(
                        a[j].sum() for j, l in enumerate(t.leaf_of) if t.parent[l] == p
                    )
                    path = d * np.log2(a.sum() / vp) + vp * np.log2(1 - d / vp)
                    delta = direct(a, t, i) - base
                    chain = []
                    while p != t.root:
                        chain.append(p)
                        p = t.parent[p]
                    for w, node in enumerate(reversed(chain), 1):
                        path += w * delta[node]
                np.testing.assert_allclose(
                    raw[i], [tree, leaf, path / a.sum()], atol=1e-11
                )
            self.assertTrue(np.isfinite(o.tie_scores(a, t)).all())

    def test_window(self):
        w = o.WindowGap(self.a, self.t)
        x = torch.randn(4, 8, 13, generator=torch.Generator().manual_seed(6))
        mask = x > 0
        mask[0] = False
        x[~mask] = torch.nan
        obs = w.observed_graph(x, mask)
        torch.testing.assert_close(obs[0], torch.eye(13))
        torch.testing.assert_close(obs, obs.transpose(1, 2))
        expected = [
            abs(
                direct(a, self.t).sum() / a.sum()
                - direct(self.a, self.t).sum() / self.a.sum()
            )
            for a in obs.double().numpy()
        ]
        np.testing.assert_allclose(w(x, mask).numpy(), expected, atol=1e-6)

    def test_selection(self):
        a = o.reference_graph(abs(np.arange(4) - np.arange(4)[:, None]), 1)
        w = o.WindowGap(a, o.build_tree(a))
        x = torch.tensor([[[1.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.1, 1.0]]])
        g = w.observed_graph(x, torch.ones_like(x))
        self.assertAlmostEqual(g[0, 0, 2].item(), 1 / np.sqrt(1.01), places=6)
        self.assertEqual(g[0, 0, 1], 0)
        self.assertEqual(g[0, 1, 3], 1)

    def test_direction_and_gradient(self):
        logits = torch.tensor(
            [[[0.0, 1.0], [2.0, 0.0]], [[1.0, 2.0], [0.0, 0.1]]], requires_grad=True
        )
        gap = torch.tensor([0.0, 3.0], requires_grad=True)
        p = logits.softmax(-1)
        q = o.guidance_target(logits, gap, 3.0)
        self.assertFalse(q.requires_grad)
        torch.testing.assert_close(p[0], q[0])
        self.assertTrue((q[1, :, 0] > p[1, :, 0]).all())
        torch.testing.assert_close(q[1, :, 0], logits[1, :, 0].sigmoid())
        o.guidance_loss(logits, gap, 3.0).backward()
        torch.testing.assert_close(logits.grad, (p - q) / 2)
        self.assertIsNone(gap.grad)

    def test_modules(self):
        mask = torch.ones(2, 4, 13)
        mask[0, :, 0] = 0
        f = o.mask_features(mask, self.a)
        self.assertEqual(f[0, 0, 0], 1)
        self.assertEqual(f[0, 0, -1], 1)
        router = o.MaskRouter(f.size(-1))
        logits = router(f)
        self.assertTrue((logits >= 0).all())
        k = len(self.t.children[self.t.root]) + 1
        module = o.ExpertFusion(6, np.arange(13) % k, self.t)
        self.assertNotEqual(len(module.temporal.experts), len(module.spatial.experts))
        z = o.TIEEmbedding(6)(o.tie_scores(self.a, self.t))
        x = z.expand(2, -1, -1)
        y = module(x, x + 1, logits)
        for j, g in enumerate(o.spatial_groups(self.t)):
            expected = (
                module.temporal.experts[j % k](x[:, j]) * logits.softmax(-1)[:, j, :1]
                + module.spatial.experts[g](x[:, j] + 1) * logits.softmax(-1)[:, j, 1:]
            )
            torch.testing.assert_close(y[:, j], expected)
        y.sum().backward()
        self.assertTrue(all(p.grad is not None for p in module.parameters()))

    def test_disconnected(self):
        a = np.kron(np.eye(3), np.ones((2, 2)) - np.eye(2))
        t = o.build_tree(a)
        self.assertEqual(len(t.children[t.root]), 3)
        self.assertTrue(np.isfinite(o.tie_scores(a, t)).all())

    def test_masked_values_and_zero_gap(self):
        w = o.WindowGap(self.a, self.t)
        m = torch.zeros(2, 3, 13)
        torch.testing.assert_close(w(torch.full_like(m, torch.nan), m), w(m, m))
        x = torch.tensor([[[2.0, 3.0], [0.0, 0.0]]])
        torch.testing.assert_close(
            o.guidance_target(x, torch.zeros(1), 5.0), x.softmax(-1)
        )
        torch.testing.assert_close(
            o.guidance_target(x, torch.ones(1), 0.0), x.softmax(-1)
        )

    def test_invalid_graph(self):
        with self.assertRaises(ValueError):
            o.build_tree(np.eye(3))
        with self.assertRaises(ValueError):
            o.reference_graph(np.array([[0, np.inf], [np.inf, 0]]))
        with self.assertRaises(ValueError):
            o.TreeLayout.from_groups([[[0], [0]]], 2)
