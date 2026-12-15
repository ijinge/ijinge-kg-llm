"""Re-execute saved candidates and recompute answer metrics from the original validation split."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path

from kgqa.data import read as questions
from kgqa.data import schema
from kgqa.graph import Graph
from kgqa.outcomes import PROMPTS, RANKERS, scored

from .score import read


def replay(g, starts, candidate):
    start = candidate["start"]
    if start not in starts:
        raise ValueError("Unlinked topic")
    current = {start}
    for relation in candidate["path"]:
        current = {t for e in current for t in g.adj.get(e, {}).get(relation, ())}
    if not current or sorted(current) != candidate["answers"]:
        raise ValueError("Execution result differs from saved answers")


def verify(folder):
    cfg = json.loads((folder / "outcomes.json").read_text("utf8"))
    out = folder / "validation"
    aliases = schema(cfg["name"])
    qs = islice(
        questions(cfg["name"], "validation", cfg["eval_limit"]), cfg["offset"], None
    )
    modes = [*RANKERS, *cfg["prompts"]]
    runs = {(s, m): read(out / f"{m}-{s}.jsonl") for s in cfg["seeds"] for m in modes}
    all_routes = 0
    n = 0
    with (out / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "qid",
                "seed",
                "method",
                "route_start",
                "relations",
                "predicted_count",
                "gold_count",
                "answer_f1",
                "pool_recall",
            ]
        )
        for q, *answers in zip(qs, *runs.values(), strict=True):
            n += 1
            g = Graph(q["graph"], aliases)
            outputs = dict(zip(runs, answers))
            seen = set()
            for (s, m), row in outputs.items():
                source = PROMPTS[m][0] if m in PROMPTS else m
                base = outputs[s, source]
                if (
                    row["qid"] != q["id"]
                    or base["question"] != q["question"]
                    or base["gold"] != q["answers"]
                ):
                    raise ValueError(f"Misaligned data in {q['id']}")
                ranked = base["ranked"]
                if len(ranked) != len({tuple(r["answers"]) for r in ranked}):
                    raise ValueError("Duplicate result set")
                for r in ranked:
                    key = r["start"], tuple(r["path"]), tuple(r["answers"])
                    if key not in seen:
                        replay(g, q["seeds"], r)
                        seen.add(key)
                j = row["selected"]
                if (not ranked and j is not None) or (
                    ranked and (not isinstance(j, int) or not 0 <= j < len(ranked))
                ):
                    raise ValueError("Bad index")
                if m in RANKERS and ranked and j != 0:
                    raise ValueError("The ranker must choose the first candidate")
                check = scored(base, ranked, j or 0)
                if check["metrics"] != row["metrics"]:
                    raise ValueError("Score mismatch")
                selected = (
                    ranked[j] if ranked else {"start": "", "path": [], "answers": []}
                )
                w.writerow(
                    [
                        q["id"],
                        s,
                        m,
                        selected["start"],
                        " | ".join(selected["path"]),
                        len(selected["answers"]),
                        len(q["answers"]),
                        row["metrics"]["f1"],
                        row["metrics"]["pool_recall"],
                    ]
                )
            all_routes += len(seen)
    print(
        "verified",
        n,
        "questions,",
        all_routes,
        "distinct executions,",
        len(runs) * n,
        "scores",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
