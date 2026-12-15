import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from evaluation.outcomes import summarize
from evaluation.replay import outcome
from evaluation.score import metric
from kgqa.choose import pick, request
from kgqa.denotation import SetRanker, candidates, pool_scores, targets
from kgqa.graph import Graph, structural
from kgqa.graph import targets as old_targets
from kgqa.outcomes import batch_loss, rank, scored, training_cases


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.groups = [
            {
                "answers": ["a"],
                "routes": [
                    {"x": [1.0], "start": "s", "path": ["+a"]},
                    {"x": [1.0], "start": "s", "path": ["+b"]},
                ],
            },
            {
                "answers": ["a", "b", "c"],
                "routes": [{"x": [2.0], "start": "s", "path": ["+c"]}],
            },
            {"answers": ["x"], "routes": [{"x": [0.0], "start": "s", "path": ["+d"]}]},
        ]

    def test_grouped_weak_labels(self):
        np.testing.assert_allclose(targets(self.groups, {"a"}), [2 / 3, 1 / 3, 0])
        np.testing.assert_allclose(targets(self.groups, {"a"}, "binary"), [0.5, 0.5, 0])
        np.testing.assert_allclose(
            targets(self.groups, {"a"}, "path"), [0.4, 0.4, 0.2, 0]
        )
        self.assertIsNone(targets(self.groups, {"none"}))
        self.assertIsNone(targets([], {"a"}))
        self.assertAlmostEqual(targets([self.groups[1]], {"a"}).sum(), 0.5)

    def test_invariant_and_stable(self):
        scores = torch.tensor([1001.0, 1001.0, -999.0], requires_grad=True)
        out = pool_scores(scores, torch.tensor([0, 0, 1]), torch.tensor([2, 1]))
        torch.testing.assert_close(out, torch.tensor([1001.0, -999.0]))
        out.sum().backward()
        torch.testing.assert_close(scores.grad, torch.tensor([0.5, 0.5, 1.0]))

    def test_loss_gradient_is_question_local(self):
        cases = training_cases(
            [{"groups": self.groups, "gold": [g]} for g in ["a", "b", "none"]]
        )
        self.assertEqual(len(cases), 2)
        for mode in ("binary", "set", "path"):
            net = SetRanker(1)
            val = batch_loss(net, cases, mode)
            torch.testing.assert_close(
                val, sum(batch_loss(net, [c], mode) for c in cases) / 2
            )
            val.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertEqual(len(rank(self.groups, net, mode)), 3)

    def test_exec_equivalence_and_replay(self):
        triples = [("s", "a", "x"), ("s", "b", "x"), ("x", "c", "y"), ("x", "c", "z")]
        rels = ("+a", "+b", "+c", "-a", "-b", "-c")
        with patch(
            "kgqa.denotation.relation_features",
            return_value={r: (1.0, 1.0, 0.0, 1.0) for r in rels},
        ):
            groups = candidates("q", ["s"], triples, {}, None, depth=2)
            self.assertEqual(len(groups), 2)
            self.assertEqual(len(groups[0]["routes"]), 2)
            g = Graph(triples, {})
            for group in groups:
                for r in group["routes"]:
                    self.assertEqual(
                        {b[-1] for b in g.replay(r["start"], r["path"])},
                        set(group["answers"]),
                    )
            self.assertEqual(candidates("q", [], triples, {}, None), [])

    def test_prompt_and_selection(self):
        ranked = [
            {"path": ["-child"], "start": "s", "answers": ["a", "b"], "gold": "hidden"},
            {"path": ["+parent"], "start": "s", "answers": ["c"], "gold": "hidden"},
        ]
        payload = request("question", ranked)
        self.assertNotIn("hidden", json.dumps(payload))
        self.assertIn("<- child", payload["messages"][1]["content"])
        self.assertNotIn("child", json.dumps(request("question", ranked, "answers")))
        s = Mock()
        for choice in ("B", "C"):
            s.post.return_value.json.return_value = {
                "choices": [{"message": {"content": choice}}]
            }
            if choice == "B":
                self.assertEqual(pick(s, "loopback", payload), 1)
            else:
                with self.assertRaises(ValueError):
                    pick(s, "loopback", payload)
        row = {"qid": "id", "cluster": "id", "gold": ["c"]}
        self.assertEqual(scored(row, ranked, 1)["metrics"]["f1"], 1)
        self.assertEqual(scored(row, [], 0)["metrics"]["f1"], 0)

    def test_no_id_ranking(self):
        a = metric({"x"}, [["a", "x"]], 1)
        b = metric({"a"}, [["a", "x"]], 1)
        self.assertEqual(a, b)
        self.assertEqual(a[1], 0.5)
        first = outcome([["x"], ["a", "b"]], {"x"}, 2)
        self.assertEqual(first[0], 1.0)
        self.assertEqual(first[4], 0.5)

    def test_matching_controls(self):
        groups = [("s", "a", "ok", [(("a",), 0.6, 0.2), (("b",), 0.1, 0.2)])]
        for arm in "EF":
            self.assertEqual(
                list(old_targets(groups, arm, 0.5, 0.5, "v2")),
                list(old_targets(groups, "V", 0.5, 0.5, "v2")),
            )
            self.assertFalse(structural(Mock(arm=arm, method="v2")))

    def test_paired_summary_checks_questions(self):
        rows = [
            scored({"qid": i, "cluster": i, "gold": ["a"]}, self.groups)
            for i in ("x", "y")
        ]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("graph", "set"):
                (folder / f"{name}-13.jsonl").write_text(
                    "\n".join(map(json.dumps, rows)), "utf8"
                )
            summarize(folder, [13], ["graph", "set"], reps=100)
            self.assertIn(
                "graph-set,paired,2,0.0", (folder / "scores.csv").read_text("utf8")
            )
            (folder / "graph-13.jsonl").write_text(json.dumps(rows[0]), "utf8")
            with self.assertRaises(ValueError):
                summarize(folder, [13], ["graph", "set"], reps=100)

    def test_chain_alignment_is_conservative(self):
        from evaluation.chains import chain

        head = "PREFIX ns: <http://rdf.freebase.com/ns/>\nSELECT DISTINCT ?x WHERE { "
        base = "?a ns:place ns:m.123 . ?a ns:leader ?x ."
        clean = (
            head
            + "FILTER (?x != ?a)\nFILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))\n"
            + base
            + " }"
        )
        self.assertEqual(chain(clean, {"-place": "+area"}), ("+area", "+leader"))
        for suffix in [
            " ?a ns:date ?other .",
            " FILTER(?a > 2000)",
            " OPTIONAL { ?a ns:other ?b . }",
            " ?x ns:country ns:m.99 .",
        ]:
            self.assertIsNone(chain(head + base + suffix + " }", {}))
        self.assertIsNone(chain(clean + " LIMIT 1", {}))

    def test_related_questions_are_resampled_together(self):
        from evaluation.outcomes import cluster_key

        q = "WebQTrn-12_" + "a" * 32
        self.assertEqual(cluster_key(q, q), "WebQTrn-12")
        self.assertEqual(cluster_key(q, "domain1"), "domain1")

    def test_replay_requires_exact_equality(self):
        from evaluation.verify_outcomes import replay

        graph = Graph([("s", "r", "a"), ("s", "r", "b")], {})
        record = {"start": "s", "path": ["+r"], "answers": ["a", "b"]}
        replay(graph, ["s"], record)
        with self.assertRaises(ValueError):
            replay(graph, ["s"], {**record, "answers": ["a"]})
        with self.assertRaises(ValueError):
            replay(graph, ["x"], record)

    def test_reversal_can_reach_another_entity(self):
        from kgqa.denotation import proposals

        graph = Graph([("s", "r", "x"), ("t", "r", "x")], {})
        evidence = {r: (1.0, 1.0, 0.0, 1.0) for r in ("+r", "-r")}
        fixed = list(proposals(graph, ["s"], evidence, 2, 12))
        controlled = list(proposals(graph, ["s"], evidence, 2, 12, allow_reverse=True))
        self.assertEqual(len(fixed), 1)
        self.assertEqual(controlled[-1][1:3], (("+r", "-r"), {"s", "t"}))

    def test_path_can_be_lost_inside_an_outcome(self):
        from evaluation.trace import trace_chain

        graph = Graph([("s", "r", "x"), ("s", "other", "x")], {})
        ref = ("s", {("+r",)}, "cluster")
        true_route = {"start": "s", "path": ["+r"]}
        other = {"start": "s", "path": ["+other"], "answers": ["x"]}
        groups = [{"answers": ["x"], "routes": [true_route, other]}]
        self.assertEqual(
            trace_chain(graph, ref, groups, [other], 0),
            [True, True, True, False, False],
        )
        self.assertEqual(
            trace_chain(graph, ref, groups, [], None), [True, True, False, False, False]
        )
        self.assertEqual(
            trace_chain(graph, ref, [], [], None), [True, False, False, False, False]
        )
