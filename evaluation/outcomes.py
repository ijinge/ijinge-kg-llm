"""Question-paired estimation after averaging over seeds. Set F1, never ID-sorted Hits@1."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .score import paired, read

METRICS = ("f1", "precision", "recall", "size", "pool_recall", "best_available")
CONTRASTS = [
    ("graph", "set"),
    ("graph", "names"),
    ("graph", "semantic_graph"),
    ("graph", "path_graph"),
    ("graph", "binary_graph"),
    ("graph", "semantic"),
    ("set", "semantic"),
    ("set", "path"),
    ("set", "binary"),
]


def cluster_key(qid, cluster):
    # CWQ often supplies several derived questions for a single WebQSP parent.
    if (
        qid == cluster
        and isinstance(qid, str)
        and re.fullmatch(r"WebQ(?:Trn|Test)-\d+_[a-fA-F0-9]{32}", qid)
    ):
        return qid.split("_", 1)[0]
    return cluster


def summarize(out, seeds, modes, start=0, stop=None, reps=10000):
    reference, data, table = None, {}, []
    for mode in modes:
        runs = []
        for seed in seeds:
            rows = list(read(out / f"{mode}-{seed}.jsonl"))[start:stop]
            ids = [(r["qid"], cluster_key(r["qid"], r["cluster"])) for r in rows]
            if not ids or len({x[0] for x in ids}) != len(ids):
                raise ValueError("Missing or duplicate questions")
            if reference is None:
                reference = ids
            elif ids != reference:
                raise ValueError(
                    "All arms must use identical questions in the same order"
                )
            mat = np.array([[r["metrics"][m] for m in METRICS] for r in rows])
            if not np.isfinite(mat).all():
                raise ValueError("Non-finite score")
            runs.append(mat)
            table.append([mode, seed, len(rows), *mat.mean(0), "", ""])
        data[mode] = np.mean(runs, 0)
        table.append([mode, "mean", len(ids), *data[mode].mean(0), "", ""])
        print(
            f"{mode:16s} n={len(ids)} answer_F1={data[mode][:, 0].mean():.4f}",
            flush=True,
        )
    for left, right in CONTRASTS:
        if {left, right} <= data.keys():
            delta = data[left] - data[right]
            ci = paired(delta[:, :1], [cluster for _, cluster in reference], reps)[:, 0]
            table.append([left + "-" + right, "paired", len(ids), *delta.mean(0), *ci])
            print(
                f"{left}-{right} dF1={delta[:, 0].mean():+.4f} CI95=[{ci[0]:+.4f},{ci[1]:+.4f}]",
                flush=True,
            )
    filename = (
        "scores.csv" if (start, stop) == (0, None) else f"scores_{start}_{stop}.csv"
    )
    with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "n", *METRICS, "f1_low95", "f1_high95"])
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="Dataset folder containing outcomes.json")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    cfg = json.loads((args.folder / "outcomes.json").read_text("utf8"))
    summarize(
        args.folder / "validation",
        cfg["seeds"],
        ["semantic", "binary", "path", "set", *cfg["prompts"]],
        args.start,
        args.stop,
    )
