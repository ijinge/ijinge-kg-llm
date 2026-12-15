from pathlib import Path
from tempfile import TemporaryDirectory
import json, csv
import score, process_eval


def dump(f, items):
    f.write_text("".join(json.dumps(x) + "\n" for x in items), "utf-8")


def rows(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def test():
    assert score.metric({"a"}, [], 5) == [0, 0, 0]
    assert score.metric({"b"}, [["b", "a"], ["c"]], 1) == [2 / 3, 0.5, 1]
    assert score.metric({"b"}, [["b"], ["b"]], 2) == [1, 1, 1]
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        a = p / "r"
        b = p / "p"
        arms = list("ABCDSUVPRT")
        seeds = [13, 37, 73]
        g = [
            dict(dataset="test", qid=str(i), cluster=str(i // 2), gold=["x"])
            for i in range(3)
        ]
        z = [
            dict(
                dataset="test",
                qid=r["qid"],
                arm=u,
                seed=s,
                paths=[["x"]] if u == "D" else [],
            )
            for r in g
            for u in arms
            for s in seeds
        ]
        dump(a, g)
        dump(b, z)
        score.run(a, b, p, 5, seeds, arms, 100)
        assert (
            float(
                next(
                    r
                    for r in rows(p / "scores.csv")
                    if r["arm_or_difference"] == "D-C-B+A" and r["metric"] == "F1"
                )["low95"]
            )
            == 1
        )
        assert {r["arm_or_difference"] for r in rows(p / "scores.csv")} >= {
            "D-P",
            "D-T",
            "T-R",
            "D-R",
        }
        dump(b, z[:-1])
        try:
            score.run(a, b, p, 5, seeds, arms, 100)
        except ValueError as e:
            assert "missing rows" in str(e)
        else:
            raise AssertionError("missing rows")
        G = [
            dict(
                dataset="test",
                qid=str(i),
                pid="u",
                stratum="cross",
                depth=1,
                action=t,
                forced="none",
                relations=["r"] if t == "go" else [],
            )
            for i, t in enumerate(["go", "end", "mixed"])
        ]
        P = [
            dict(
                dataset="test",
                qid=r["qid"],
                pid="u",
                arm=u,
                seed=s,
                delta=0.1 if u == "D" else 0.8,
                top_relation="r",
            )
            for r in G
            for u in arms
            for s in seeds
        ]
        dump(a, G)
        dump(b, P)
        process_eval.run(a, b, p, arms, seeds, 100)
        v = {
            r["metric"]: float(r["mean"])
            for r in rows(p / "prefix_scores.csv")
            if r["group"] == "later" and r["arm"] == "D-U"
        }
        assert v == {"early": -1, "late": 1, "relation_hit": 0}
    print("Synthetic tests passed")


if __name__ == "__main__":
    test()
