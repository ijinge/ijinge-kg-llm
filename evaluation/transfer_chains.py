"""Check selected relation chains after prediction. Validation only, no model calls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .chains import reference
from .score import paired, read


def check(base, origin):
    cfg = json.loads((base / "outcomes.json").read_text("utf8"))
    folder = base / "transfer/validation"
    source = base / "validation"
    refs = dict(reference(cfg["name"], origin, 0))
    decisions = read(folder / "graph_decisions.jsonl")
    seeds = cfg["seeds"]
    streams = [read(source / f"{m}-{s}.jsonl") for s in seeds for m in ("set", "graph")]
    rows = []
    groups = []
    for bundle in zip(*streams, strict=True):
        qid = bundle[0]["qid"]
        scores = []
        for seed, rank, choice in zip(seeds, bundle[::2], bundle[1::2], strict=True):
            selected = next(decisions)
            if selected["seed"] != seed or any(
                r["qid"] != qid for r in (rank, choice, selected)
            ):
                raise ValueError("Mismatched qid/seed")
            if qid not in refs:
                continue
            entity, paths, group = refs[qid]

            def hit(row, entity=entity, paths=paths):
                return row["start"] == entity and tuple(row["path"]) in paths

            j = choice["selected"]
            scores.append([j is not None and hit(rank["ranked"][j]), hit(selected)])
        if scores:
            rows.append(np.mean(scores, 0))
            groups.append(group)
    if not rows or next(decisions, None) is not None:
        raise ValueError("No matches or misaligned decisions")
    a, b = np.array(rows).T
    lo, hi = paired((b - a)[:, None], groups, 10000)[:, 0]
    print(
        base,
        "reference subset",
        len(a),
        "graph",
        a.mean(),
        "transfer",
        b.mean(),
        "diff",
        (b - a).mean(),
        "CI",
        lo,
        hi,
    )
    with (folder / "chain_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eligible", "graph", "transfer", "delta", "low95", "high95"])
        w.writerow([len(a), a.mean(), b.mean(), (b - a).mean(), lo, hi])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--origin", type=Path, required=True)
    a = p.parse_args()
    check(a.folder, a.origin)
