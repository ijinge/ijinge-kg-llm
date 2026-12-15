import unittest
from unittest.mock import Mock

import numpy as np

from evaluation.transfer import compare
from kgqa.cases import decide, execute, patterns, retrieve, vote
from kgqa.graph import Graph


class CaseTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph(
            [
                ("a", "likes", "b"),
                ("a", "sees", "b"),
                ("b", "friend", "c"),
                ("a", "sees", "x"),
            ],
            {},
        )

    def test_training_quality_comes_from_full_execution(self):
        q = {
            "seeds": ["a"],
            "answers": ["b"],
            "graph": [("a", "likes", "b"), ("a", "sees", "b"), ("a", "sees", "x")],
        }
        self.assertEqual(patterns(q, {}, 4), [(("+likes",), 1.0), (("+sees",), 2 / 3)])
        q["answers"] = ["missing"]
        self.assertEqual(patterns(q, {}, 4), [])

    def test_transfer_uses_current_graph(self):
        proposal = vote(
            self.graph, ["c"], [(0.95, "train", [(["-friend", "-likes"], 0.9)])]
        )
        self.assertEqual(proposal["answers"], ["a"])
        self.assertEqual(execute(self.graph.adj, "c", proposal["path"]), {"a"})
        self.assertIsNone(vote(self.graph, ["b"], [(1, "t", [(["+likes"], 1)])]))
        self.assertIsNone(
            vote(self.graph, ["a"], [(1, "t", [(["+likes", "-likes"], 1)])])
        )

    def test_duplicate_paths_cannot_multiply_support(self):
        source = [(["+likes"], 0.6), (["+sees", "-sees", "+likes"], 0.9)] * 5
        proposal = vote(
            self.graph, ["a"], [(0.9, "one", source), (0.9, "two", [(["+missing"], 1)])]
        )
        self.assertAlmostEqual(proposal["support"], 0.45)
        self.assertEqual(proposal["source_ids"], ["one"])

    def test_exclusions_and_stable_ties(self):
        keys = [("p", str(i)) for i in range(12)] + [
            ("x", "equal"),
            ("u", "unique"),
            ("y", "y"),
        ]
        sims = np.ones(len(keys))
        self.assertEqual(retrieve(sims, keys, ("p", "equal"), 1), [(13, 1.0)])
        self.assertEqual(retrieve([], [], ("p", "q")), [])

    def test_lazy_decision(self):
        fallback = Mock(return_value="qwen")
        p = {"support": 0.21}
        self.assertIs(decide(p, fallback), p)
        fallback.assert_not_called()
        self.assertEqual(decide({"support": 0.2}, fallback), "qwen")
        self.assertEqual(decide(None, fallback), "qwen")

    def test_empty_and_misaligned_selection(self):
        row = {"qid": "a", "ranked": [], "metrics": {"f1": 0.0}}
        chosen = {"qid": "a", "selected": None, "metrics": {"f1": 0.0}}
        proposal = vote(self.graph, ["a"], [(0.9, "a", [(["+likes"], 1)])])
        scores, flags = compare(row, chosen, proposal, {"b"})
        self.assertTrue(flags["outside"])
        self.assertEqual(scores["transfer"], 1.0)
        self.assertEqual(scores["closed"], 0.0)
        with self.assertRaises(ValueError):
            compare(row, dict(chosen, qid="different"), proposal, {"b"})

    def test_gold_only_affects_scoring(self):
        item = {"answers": ["a"], "start": "s", "path": ["+r"]}
        saved = {"qid": "a", "ranked": [item], "metrics": {"f1": 0.0}}
        chosen = {"qid": "a", "selected": 0, "metrics": {"f1": 0.0}}
        p = vote(self.graph, ["a"], [(0.9, "t", [(["+likes"], 1)])])
        s1, d1 = compare(saved, chosen, p, {"b"})
        s2, d2 = compare(saved, chosen, p, {"c"})
        self.assertEqual(d1, d2)
        self.assertNotEqual(s1["transfer"], s2["transfer"])
