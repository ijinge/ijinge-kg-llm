import math
import unittest
from types import SimpleNamespace

import torch

from kgqa.graph import Graph, local_labels, select_paths, targets, structural
from kgqa.model import Reasoner, loss_term
from kgqa.progress import bar


class Adaptive(unittest.TestCase):
    def test_binding_statistics(self):
        g = Graph([("x", "r", "s"), ("x", "r", "z"), ("y", "t", "x")], {})
        rows = {("s", "x"), ("z", "x"), ("s", "y")}
        rs = g.relations(rows)
        local, summary = g.neighborhood(rows, rs)
        values = dict(zip(rs, local))
        self.assertEqual(values["+r"], (2 / 3, 0.5, math.log1p(2)))
        self.assertEqual(values["+t"], (1 / 3, 1.0, math.log1p(1)))
        self.assertEqual(summary, [math.log1p(2), 5 / 7])
        self.assertEqual(g.neighborhood({("a",)}, []), ([], [math.log1p(1), 0]))

    def test_branch_mass(self):
        paths = [("a", "b", "d"), ("a", "b", "e"), ("a", "c")]
        tags = list(local_labels(paths))
        self.assertIn(((), 0, "a", 1), tags)
        self.assertIn((("a",), 0, None, 1), tags)
        self.assertIn((("a", "b"), 0, None, 2 / 3), tags)
        self.assertIn((("a", "c"), 1, None, 1 / 3), tags)
        for depth in range(4):
            self.assertLessEqual(sum(w for u, _, _, w in tags if len(u) == depth), 1)
        self.assertEqual(
            list(local_labels(paths, False)), [t for t in tags if t[1] or t[2]]
        )
        mixed = list(local_labels([("r",), ("r", "q")]))
        self.assertFalse(any(t[0] == ("r",) for t in mixed))

    def test_recovery_and_controls(self):
        candidates = [(("a", "b"), 0.8, 0.1), (("c",), 0.1, 0.9), (("d",), 0.1, 0.1)]
        group = [("s", "answer", "ok", candidates)]

        def extract(arm):
            return list(targets(group, arm, 0.5, 0.5, "v2"))

        self.assertFalse(extract("R"))
        self.assertFalse(extract("T"))
        self.assertEqual(extract("D"), extract("P"))
        self.assertEqual(extract("D"), extract("S"))
        self.assertIn(("s", (), 0, None, 0.25), extract("D"))
        self.assertIn(("s", ("a",), 0, "b", 0.125), extract("D"))
        self.assertEqual(extract("U"), [t for t in extract("D") if t[2] or t[3]])
        self.assertFalse(
            list(targets([("s", "a", "truncated", candidates)], "D", 0.5, 0.5, "v2"))
        )
        self.assertFalse(select_paths(candidates[-1:], "D", 0.5, 0.5, "v2")[0])
        self.assertFalse(select_paths(candidates[-1:], "D", -1, 0.5, "v2")[0])
        candidates.append((("x",), 0.9, 0.9))
        self.assertEqual(select_paths(candidates, "D", 0.5, 0.5, "v2"), ([("x",)], 1.0))
        self.assertEqual(extract("D"), extract("R"))
        self.assertFalse(structural(SimpleNamespace(arm="D")))
        self.assertFalse(structural(SimpleNamespace(arm="P", method="v2")))
        self.assertTrue(structural(SimpleNamespace(arm="R", method="v2")))

    def test_feedback_gradients_and_no_view(self):
        torch.manual_seed(9)
        net = Reasoner(3, 4, structure=True)
        q = torch.ones(3)
        rels = torch.eye(3)[:2]
        args = (
            q,
            net.start(q, q),
            rels,
            rels,
            torch.ones(2),
            torch.ones(1, 2, dtype=torch.bool),
            torch.zeros(3),
        )
        features = ([[1, 0, 1], [1, 1, 1]], [1, 0.5])
        end, pi, _ = net(*args, neighborhood=features)
        self.assertAlmostEqual(pi.sum().item(), 1, 5)
        loss_term(end, pi, 0, 1).backward()
        for parameter in (net.view_scale, net.stop_bias, net.edge_bias):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        empty = (
            q,
            args[1],
            rels,
            rels[:0],
            torch.zeros(0),
            torch.ones(1, 0, dtype=torch.bool),
            torch.zeros(3),
        )
        self.assertGreater(net(*empty, neighborhood=features)[1][1], net(*empty)[1][1])
        self.assertEqual(net(*empty, neighborhood=features)[2].item(), 0)
        result = net(*args[:2], rels[:0], *args[3:], neighborhood=([], [1, 0]))
        self.assertTrue(torch.isfinite(result[0]))
        self.assertEqual(len(result[1]), 0)

    def test_bar(self):
        self.assertEqual(bar(1, 2, 6), "[###---]")
        self.assertEqual(bar(0, 0, 4), "[----]")
        self.assertEqual(bar(3, 3, 4), "[####]")
