"""Diagnose reference-chain coverage after inference, plus fixed-checkpoint search controls."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from kgqa.choose import Selector
from kgqa.data import read as questions
from kgqa.data import schema
from kgqa.denotation import candidates
from kgqa.encoder import Encoder
from kgqa.graph import Graph
from kgqa.outcomes import model_for, rank, scored
from kgqa.progress import Progress

from .chains import reference
from .outcomes import cluster_key
from .score import paired, read


def trace_chain(g, reference_row, groups, ranked, chosen):
    start, paths, _ = reference_row

    def executable(path):
        nodes = {start}
        for r in path:
            nodes = {v for e in nodes for v in g.adj.get(e, {}).get(r, ())}
        return bool(nodes)

    def match(row):
        return row["start"] == start and tuple(row["path"]) in paths

    correct = {
        tuple(d["answers"]) for d in groups if any(match(r) for r in d["routes"])
    }
    hits = [match(x) for x in ranked]
    result = [
        any(executable(p) for p in paths),
        bool(correct),
        any(tuple(r["answers"]) in correct for r in ranked),
        any(hits),
        hits[chosen] if chosen is not None else False,
    ]
    if sorted(result, reverse=True) != result:
        raise ValueError("Inconsistent chain trace")
    return result


def evaluate(folder, origin, search, selector):
    cfg = json.loads((folder / "outcomes.json").read_text("utf8"))
    ds = cfg["name"]
    if "graph" not in cfg["prompts"]:
        raise ValueError("Saved graph decisions required")
    out = folder / "validation"
    sc = schema(ds)
    refs = dict(reference(ds, origin, cfg["eval_limit"])) if origin else {}
    enc = Encoder("e5", cfg["device"])
    seeds = cfg["seeds"]
    torch.set_num_threads(2)
    models = {s: model_for(folder, "set", s, None, cfg) for s in seeds}
    rankings = [read(out / f"set-{s}.jsonl") for s in seeds]
    choices = [read(out / f"graph-{s}.jsonl") for s in seeds]
    stream = islice(questions(ds, "validation", cfg["eval_limit"]), cfg["offset"], None)
    progress = Progress("Trace", sum(1 for _ in read(out / f"set-{seeds[0]}.jsonl")))
    trace = defaultdict(list)
    scores = defaultdict(list)
    clusters = []
    width = cfg["width"]
    baseline = cfg.get("allow_reverse", False)
    if search and baseline:
        raise ValueError(
            "Reversal controls require a forward-pruned baseline. Omit --search and --qwen for chain tracing."
        )
    variants = [(width, baseline)]
    if search:
        variants.extend([(width, True), (width * 2, False), (width * 2, True)])
    for i, (q, *items) in enumerate(zip(stream, *rankings, *choices, strict=True), 1):
        qid = q["id"]
        if any(r["qid"] != qid for r in items):
            raise ValueError("Mismatched questions")
        ref = refs.get(qid)
        g = Graph(q["graph"], sc) if ref else None
        clusters.append(cluster_key(qid, q.get("cluster", qid)))
        for w, allow in variants:
            groups = candidates(
                q["question"],
                q["seeds"],
                q["graph"],
                sc,
                enc,
                cfg["depth"],
                w,
                allow_reverse=allow,
            )
            quality, decisions = [], []
            for j, s in enumerate(seeds):
                ranked = rank(groups, models[s], "set")[: cfg["options"]]
                if (w, allow) == variants[0]:
                    if [(x["start"], x["path"], x["answers"]) for x in ranked] != [
                        (x["start"], x["path"], x["answers"])
                        for x in items[j]["ranked"]
                    ]:
                        raise ValueError(f"Replayed ranking differs for {qid}")
                    if ref:
                        chosen = items[len(seeds) + j]["selected"]
                        row = trace_chain(g, ref, groups, ranked, chosen)
                        trace["all"].append(row)
                        trace[min(map(len, ref[1]))].append(row)
                m = scored(items[j], ranked)["metrics"]
                quality.append([m["f1"], m["pool_recall"], m["best_available"]])
                if selector and w == width:
                    if allow:
                        index = selector.choose(q["question"], ranked, "graph")
                        f = scored(items[j], ranked, index)["metrics"]["f1"]
                    else:
                        f = items[len(seeds) + j]["metrics"]["f1"]
                    decisions.append(f)
            if decisions:
                scores[w, allow, "qwen"].append([np.mean(decisions)])
            scores[w, allow, "ranker"].append(np.mean(quality, axis=0))
        progress.update(i)
    if origin:
        if not trace:
            raise ValueError("No eligible chains")
        with (out / "stages.csv").open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "min_hops",
                    "eligible",
                    "executable",
                    "generated",
                    "retained_group",
                    "shown",
                    "selected",
                ]
            )
            for key, vals in trace.items():
                row = [key, len(vals) // len(seeds), *np.mean(vals, 0)]
                writer.writerow(row)
                print(row)
    if search:
        with (out / "search_controls.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "stage",
                    "width",
                    "allow_reverse",
                    "metric",
                    "value",
                    "difference",
                    "low95",
                    "high95",
                ]
            )
            for (w, allow, stage), vals in scores.items():
                diff = np.asarray(vals) - np.asarray(scores[width, False, stage])
                ci = paired(diff, clusters, 10000)
                for k, metric in enumerate(
                    ("f1", "pool_recall", "best_available")[: diff.shape[1]]
                ):
                    writer.writerow(
                        [
                            stage,
                            w,
                            allow,
                            metric,
                            np.mean(vals, 0)[k],
                            diff.mean(0)[k],
                            *ci[:, k],
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--origin",
        type=Path,
        help="ChatKBQA data directory for reference-chain tracing",
    )
    parser.add_argument("--search", action="store_true")
    parser.add_argument(
        "--qwen",
        action="store_true",
        help="Compare both directions using frozen Qwen for all seeds",
    )
    args = parser.parse_args()
    if not (args.origin or args.search or args.qwen):
        parser.error(
            "Specify --origin for chain tracing or --search for the checkpoint controls"
        )
    with ExitStack() as stack:
        chooser = Selector(args.folder.name, stack) if args.qwen else None
        evaluate(args.folder, args.origin, args.search or args.qwen, chooser)
