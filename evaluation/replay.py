"""Re-read an existing pilot without changing it. Report one-set and union metrics separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .outcomes import cluster_key
from .score import check, paired, read


def outcome(paths, gold, k):
    if not gold or k < 1:
        raise ValueError("Expected nonempty gold and positive k")
    first = check(paths[0]) if paths else set()
    union = set().union(*(check(g) for g in paths[:k]))

    def stats(s):
        hits = len(gold & s)
        return [
            2 * hits / (len(gold) + len(s)),
            hits / max(1, len(s)),
            hits / len(gold),
            len(s),
        ]

    return stats(first) + stats(union)


def replay(folder):
    plan = json.loads((folder / "matrix.json").read_text("utf8"))
    arms, seeds = plan["arms"], plan["seeds"]
    rows, reference = [], None
    means = {}
    for a in arms:
        runs = []
        for seed in seeds:
            job = folder / f"{a}-{seed}"
            k = json.loads((job / "config.json").read_text("utf8"))["k"]
            truth = list(read(job / "validation_gold.jsonl"))
            if reference is None:
                reference = (k, truth)
            elif reference != (k, truth):
                raise ValueError("Gold or retrieval depth mismatch")
            keys = [t["qid"] for t in truth]
            if not keys or len(keys) != len(set(keys)):
                raise ValueError("Empty or duplicate questions")
            scores = []
            for q, p in zip(
                truth, read(job / "validation_predictions.jsonl"), strict=True
            ):
                if (q["dataset"], q["qid"], a, seed) != (
                    p["dataset"],
                    p["qid"],
                    p["arm"],
                    p["seed"],
                ):
                    raise ValueError("Misaligned prediction")
                scores.append(outcome(p["paths"], check(q["gold"]), k))
            runs.append(scores)
        means[a] = np.mean(runs, axis=0)
        rows.append([a, len(truth), k, *means[a].mean(0), "", ""])
        print(
            f"{a}: first F1={means[a][:, 0].mean():.4f}, union F1={means[a][:, 4].mean():.4f}"
        )
    for pair in ["V-A", "V-D", "E-A", "F-E", "V-F", "V-E", "V-C", "D-S"]:
        a, b = pair.split("-")
        if a in means and b in means:
            delta = means[a] - means[b]
            ci = paired(
                delta[:, :1],
                [cluster_key(q["qid"], q.get("cluster", q["qid"])) for q in truth],
                10000,
            )
            rows.append([pair, len(truth), k, *delta.mean(0), *ci[:, 0]])
    target = folder / "validation" / "replay.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "n",
                "K",
                "first_f1",
                "first_precision",
                "first_recall",
                "first_size",
                "union_f1",
                "union_precision",
                "union_recall",
                "union_size",
                "first_f1_low95",
                "first_f1_high95",
            ]
        )
        w.writerows(rows)
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    replay(p.parse_args().folder)
