import unittest
from kgqa.graph import Graph, labels, targets
from kgqa.views import parse
from kgqa.data import schema


class Logic(unittest.TestCase):
    def test_fork(self):
        self.assertEqual(
            list(labels([("r", "a"), ("r", "b")])), [((), 0, "r"), (("r",), 0, None)]
        )
        self.assertEqual(list(labels([("r",), ("r", "b")])), [((), 0, "r")])
        self.assertEqual(list(labels([("r",)])), [((), 0, "r"), (("r",), 1, None)])
        self.assertEqual(list(labels([])), [])

    def test_isolation(self):
        groups = [
            ("s", "a", "ok", [(["a", "x"], 1, 0.6), (["a", "y"], 0.7, 0.3)]),
            ("s", "t", "ok", [(["p"], 0.1, 0.1)]),
        ]
        d = list(targets(groups, "D", 0.5, 0.2))
        self.assertEqual(d, list(targets(groups, "S", 0.5, 0.2)))
        self.assertEqual(
            [t for t in d if t[2] or t[3]], list(targets(groups, "U", 0.5, 0.2))
        )
        self.assertEqual(len(d), 2)
        self.assertEqual(list(targets(groups, "B", 1, 0.9)), [])

    def test_execution(self):
        g = Graph(
            [
                ("s", "r", "u"),
                ("s", "r", "v"),
                ("v", "p", "other"),
                ("u", "p", "a"),
                ("s", "q", "a"),
            ],
            {},
        )
        _, _, status, out = next(g.groups(["s"], {"a"}, 3, 1, 100))
        self.assertEqual(status, "ok")
        self.assertEqual(out, {("+q",): 1.0, ("+r", "+p"): 0.5})
        self.assertEqual(next(g.groups(["s"], {"a"}, 3, 1, 1))[2:], ("truncated", {}))
        self.assertEqual(next(g.groups(["s"], {"n"}, 3, 1, 9))[2], "unreachable")

    def test_scope(self):
        g = Graph(
            [("u", "x", "1"), ("v", "x", "0"), ("v", "y", "1"), ("u", "y", "0")], {}
        )
        items = [
            dict(
                kind="required",
                predicate=dict(attr="+" + n, op="eq", value="1", once=True),
            )
            for n in "xy"
        ]
        active, rho = g.features({("u",), ("v",)}, items)
        self.assertEqual(rho, [0, 1, 0])
        self.assertEqual(active, [[False, True], [True, False]])
        self.assertEqual(g.features({("u", "w")}, items), ([[True, True]], [0, 0, 1]))
        items[0]["kind"] = "exclude"
        self.assertEqual(g.features({("u",)}, items)[0], [[True, True]])

    def test_grounding(self):
        z = dict(
            topic=[],
            target=[],
            middle=[],
            exclude=[],
            required=["born in London", "fiction"],
        )
        vs = parse(z, "Who was born in London?", schema("webqsp"))
        self.assertEqual(len(vs), 1)
        self.assertEqual(vs[0]["predicate"]["value"], "London")

    def test_direction(self):
        g = Graph(
            [("s", "contains", "v"), ("v", "part", "s")],
            {"aliases": {"-part": "+contains", "+part": "-contains"}},
        )
        self.assertEqual(g.relations({("s",)}), ["+contains"])
